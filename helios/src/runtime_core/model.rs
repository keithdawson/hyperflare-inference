/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! A model core owns a disjoint resource bundle for every tensor-parallel rank.

use super::{
    AuthorizedCore, LoadOptions, NativeResources,
    format::{Memory, Core, Reservation, invalid},
    payload::Files,
    protection::AuthorizedKind,
    protection::FilesRef,
    protobuf,
};
use crate::{Result, execution::ExecutionManifest, startup::StartupProgress};
use blake2::{Blake2b, Digest, digest::consts::U32};
use std::{
    collections::HashSet,
    sync::{Arc, Condvar, Mutex},
    thread,
    time::Duration,
};

const ERGO_NUM_MOE_LAYERS: usize = 63;
const ERGO_NUM_EXPERTS: usize = 256;
const ERGO_TABLE_ELEMS: usize = ERGO_NUM_MOE_LAYERS * ERGO_NUM_EXPERTS;
const ERGO_TABLE_BYTES: usize = ERGO_TABLE_ELEMS * 4;

fn parse_ergo_sensitivity_bytes(raw: &[u8]) -> Result<Vec<f32>> {
    if raw.len() == ERGO_TABLE_BYTES && !raw.starts_with(b"{") && !raw.starts_with(b"[") {
        let mut out = Vec::with_capacity(ERGO_TABLE_ELEMS);
        for chunk in raw.chunks_exact(4) {
            let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            out.push(if v.is_finite() && v >= 0.0 { v } else { 0.0 });
        }
        return Ok(out);
    }
    let parsed: serde_json::Value = serde_json::from_slice(raw).map_err(|err| {
        invalid(format!(
            "invalid FLARE_ERGO_CPU_MOE_SENSITIVITY_FILE JSON: {err}"
        ))
    })?;
    let mut table = vec![0.0f32; ERGO_TABLE_ELEMS];
    if let Some(layers_obj) = parsed.get("layers").and_then(|v| v.as_object()) {
        for layer_1based in 1..=ERGO_NUM_MOE_LAYERS {
            if let Some(arr) = layers_obj
                .get(&layer_1based.to_string())
                .and_then(|v| v.as_array())
            {
                let row_off = (layer_1based - 1) * ERGO_NUM_EXPERTS;
                for (e, val) in arr.iter().take(ERGO_NUM_EXPERTS).enumerate() {
                    let f = val.as_f64().unwrap_or(0.0) as f32;
                    table[row_off + e] = if f.is_finite() && f >= 0.0 { f } else { 0.0 };
                }
            }
        }
        return Ok(table);
    }
    if let Some(rows) = parsed
        .get("table")
        .and_then(|v| v.as_array())
        .or_else(|| parsed.as_array())
    {
        for (li, row) in rows.iter().take(ERGO_NUM_MOE_LAYERS).enumerate() {
            if let Some(arr) = row.as_array() {
                let row_off = li * ERGO_NUM_EXPERTS;
                for (e, val) in arr.iter().take(ERGO_NUM_EXPERTS).enumerate() {
                    let f = val.as_f64().unwrap_or(0.0) as f32;
                    table[row_off + e] = if f.is_finite() && f >= 0.0 { f } else { 0.0 };
                }
            }
        }
        return Ok(table);
    }
    Err(invalid(
        "FLARE_ERGO_CPU_MOE_SENSITIVITY_FILE must be 63x256 raw f32 or JSON with 'layers'/'table'",
    ))
}

fn format_ergo_route_log_json(merged: &[u64], world_size: usize) -> String {
    let mut layers_map = serde_json::Map::with_capacity(ERGO_NUM_MOE_LAYERS);
    let mut total_routes = 0u64;
    for li in 0..ERGO_NUM_MOE_LAYERS {
        let slice = &merged[li * ERGO_NUM_EXPERTS..(li + 1) * ERGO_NUM_EXPERTS];
        total_routes += slice.iter().sum::<u64>();
        let arr = slice
            .iter()
            .map(|&v| serde_json::Value::from(v))
            .collect::<Vec<_>>();
        layers_map.insert((li + 1).to_string(), serde_json::Value::Array(arr));
    }
    serde_json::json!({
        "format": "ergo-route-log-v1",
        "world_size": world_size,
        "num_layers": ERGO_NUM_MOE_LAYERS,
        "num_experts": ERGO_NUM_EXPERTS,
        "total_routes": total_routes,
        "layers": layers_map,
    })
    .to_string()
}

fn write_route_log_atomic(path: &std::path::Path, body: &str) {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        let _ = std::fs::create_dir_all(parent);
    }
    let tmp = path.with_extension("json.tmp");
    if std::fs::write(&tmp, body.as_bytes()).is_ok() {
        let _ = std::fs::rename(&tmp, path);
    }
}

struct ErgoRouteLogger {
    stop: Arc<(Mutex<bool>, Condvar)>,
    thread: Option<thread::JoinHandle<()>>,
    driver: Arc<super::driver::Driver>,
    targets: Vec<(usize, u64, usize)>,
    path: std::path::PathBuf,
}

impl ErgoRouteLogger {
    fn snapshot_and_write(
        driver: &super::driver::Driver,
        targets: &[(usize, u64, usize)],
        path: &std::path::Path,
        sync_copy: bool,
    ) {
        let mut merged = vec![0u64; ERGO_TABLE_ELEMS];
        let mut host_buf = vec![0u32; ERGO_TABLE_ELEMS];
        let mut any_ok = false;
        for &(ctx_addr, dev_addr, nbytes) in targets {
            if nbytes < ERGO_TABLE_BYTES {
                continue;
            }
            host_buf.fill(0);
            let ok = unsafe {
                if (driver.context_set)(ctx_addr as super::driver::Handle) != 0 {
                    false
                } else if sync_copy {
                    (driver.download)(host_buf.as_mut_ptr().cast(), dev_addr, ERGO_TABLE_BYTES) == 0
                } else {
                    let mut stream = std::ptr::null_mut();
                    if (driver.stream_create)(&mut stream, 1) != 0 {
                        false
                    } else {
                        let st = (driver.download_async)(
                            host_buf.as_mut_ptr().cast(),
                            dev_addr,
                            ERGO_TABLE_BYTES,
                            stream,
                        );
                        let sy = if st == 0 {
                            (driver.stream_sync)(stream)
                        } else {
                            st
                        };
                        let _ = (driver.stream_destroy)(stream);
                        sy == 0
                    }
                }
            };
            if ok {
                any_ok = true;
                for (dst, &src) in merged.iter_mut().zip(host_buf.iter()) {
                    *dst = dst.saturating_add(u64::from(src));
                }
            }
        }
        if any_ok {
            let body = format_ergo_route_log_json(&merged, targets.len());
            write_route_log_atomic(path, &body);
        }
    }

    fn start(
        driver: Arc<super::driver::Driver>,
        targets: Vec<(usize, u64, usize)>,
        path: std::path::PathBuf,
        interval: Duration,
    ) -> Self {
        let stop = Arc::new((Mutex::new(false), Condvar::new()));
        let bg_stop = stop.clone();
        let bg_driver = driver.clone();
        let bg_targets = targets.clone();
        let bg_path = path.clone();
        let handle = thread::Builder::new()
            .name("ergo-route-log".into())
            .spawn(move || {
                let (lock, cv) = &*bg_stop;
                let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                while !*guard {
                    let (g, _) = cv
                        .wait_timeout(guard, interval)
                        .unwrap_or_else(|e| e.into_inner());
                    guard = g;
                    if *guard {
                        break;
                    }
                    drop(guard);
                    Self::snapshot_and_write(&bg_driver, &bg_targets, &bg_path, false);
                    guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                }
            })
            .ok();
        Self {
            stop,
            thread: handle,
            driver,
            targets,
            path,
        }
    }

    fn stop_and_flush(&mut self) {
        {
            let (lock, cv) = &*self.stop;
            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            *guard = true;
            cv.notify_all();
        }
        if let Some(handle) = self.thread.take() {
            let _ = handle.join();
        }
        Self::snapshot_and_write(&self.driver, &self.targets, &self.path, true);
    }
}

pub struct NativeModel {
    pub(super) ranks: Vec<NativeResources>,
    _core_files: Vec<std::sync::Arc<std::fs::File>>,
    pub(super) server_config: serde_json::Value,
    engram: Vec<(std::sync::Arc<crate::engram::Shared>, usize)>,
    pub(super) offload: flare_selene::offload::Startup,
    copy_gate: Option<std::sync::Arc<crate::offload::CopyEngineGate>>,
    gpu_codec_cubins: Vec<std::sync::Arc<Vec<u8>>>,
    cluster: Option<ClusterRank>,
    roce: Vec<Option<RoceSpec>>,
    route_logger: Option<ErgoRouteLogger>,
}

/// The rank this host serves of a model whose ranks run on separate hosts.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ClusterRank {
    pub world: usize,
    pub rank: usize,
    /// Names the export; every host must load the same one.
    pub export_id: String,
}

/// A RoCEnante transport a rank's graphs launch: the pinned region and device counters (restored
/// at these addresses and zeroed), the transport geometry the kernels were compiled for, and the
/// HCAs and per-peer rails preparation verified.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct RoceSpec {
    pub proxy_abi: u32,
    pub world: usize,
    pub rank: usize,
    pub region_address: u64,
    pub region_bytes: u64,
    pub counters_address: u64,
    pub counters_bytes: u64,
    pub slot_bytes: u64,
    pub pipe_bytes: u64,
    /// Per-rank capacity of the variable-length all-gather area (0 without one).
    pub varlen_bytes: u64,
    pub ctrl_offset: u64,
}

fn roce_spec(
    wire: protobuf::wire::RoceTransport,
    core: &super::format::Core,
) -> Result<RoceSpec> {
    let spec = RoceSpec {
        proxy_abi: wire.proxy_abi,
        world: wire.world as usize,
        rank: wire.rank as usize,
        region_address: wire.region_address,
        region_bytes: wire.region_bytes,
        counters_address: wire.counters_address,
        counters_bytes: wire.counters_bytes,
        slot_bytes: wire.slot_bytes,
        pipe_bytes: wire.pipe_bytes,
        varlen_bytes: wire.varlen_bytes,
        ctrl_offset: wire.ctrl_offset,
    };
    let within = |address: u64, nbytes: u64, memory: super::format::Memory| {
        core.allocations.iter().any(|a| {
            std::mem::discriminant(&a.memory) == std::mem::discriminant(&memory)
                && a.address.is_some_and(|base| {
                    base <= address
                        && address
                            .checked_add(nbytes)
                            .is_some_and(|end| end <= base + a.nbytes as u64)
                })
        })
    };
    if !(2..=16).contains(&spec.world) || spec.rank >= spec.world {
        return Err(invalid("RoCE transport geometry is inconsistent"));
    }
    if spec.region_bytes == 0
        || spec
            .ctrl_offset
            .checked_add(4096)
            .is_none_or(|end| end > spec.region_bytes)
        || !within(
            spec.region_address,
            spec.region_bytes,
            super::format::Memory::MappedHost,
        )
        || !within(
            spec.counters_address,
            spec.counters_bytes,
            super::format::Memory::Device,
        )
    {
        return Err(invalid(
            "RoCE transport memory must lie in the rank's mapped host and device allocations",
        ));
    }
    Ok(spec)
}

fn validate_persistent_worker_topology(
    cores: &[Core],
    cluster: Option<&ClusterRank>,
) -> Result<()> {
    let has_worker = cores.iter().any(|core| {
        core.execution
            .as_ref()
            .is_some_and(|execution| !execution.persistent_workers.is_empty())
    });
    if has_worker && (cores.len() > 1 || cluster.is_some()) {
        return Err(invalid(
            "persistent workers are only supported on single-rank cores",
        ));
    }
    Ok(())
}

/// Returns true only when every distinct pair of local GPUs has pairwise NVLink P2P access.
/// Falls back to `false` (treat as PCIe) when fewer than two ranks are local or NVML cannot
/// confirm NVLink connectivity.
fn all_nvlink_p2p(pci_bus_ids: &[String]) -> bool {
    if pci_bus_ids.len() < 2 {
        return false;
    }
    let Ok(nvml) = crate::nvml::Nvml::load() else {
        return false;
    };
    let mut handles = Vec::with_capacity(pci_bus_ids.len());
    for bus_id in pci_bus_ids {
        let Ok(c_bus_id) = std::ffi::CString::new(bus_id.as_str()) else {
            return false;
        };
        let Ok(handle) = nvml.device_by_pci_bus_id(&c_bus_id) else {
            return false;
        };
        handles.push(handle);
    }
    for i in 0..handles.len() {
        for j in (i + 1)..handles.len() {
            let forward = nvml.device_p2p_status(
                handles[i],
                handles[j],
                crate::nvml::P2P_CAPS_INDEX_NVLINK,
            );
            let reverse = nvml.device_p2p_status(
                handles[j],
                handles[i],
                crate::nvml::P2P_CAPS_INDEX_NVLINK,
            );
            if forward != Some(Ok(crate::nvml::P2P_STATUS_OK))
                || reverse != Some(Ok(crate::nvml::P2P_STATUS_OK))
            {
                return false;
            }
        }
    }
    true
}

/// Decides whether `CopyEngineGate` is required and whether single-host PCIe multi-rank
/// kernel peer-access graphs must be gated alongside Copy Engine `Node::Copy(Memory::Peer)` graphs.
fn copy_gate_policy(
    local_ranks: usize,
    all_nvlink: bool,
    has_peer_copy_nodes: bool,
    has_peer_access_graphs: bool,
) -> (bool, bool) {
    let gate_peer_access = local_ranks > 1 && !all_nvlink;
    let enable_gate = has_peer_copy_nodes || (gate_peer_access && has_peer_access_graphs);
    (gate_peer_access, enable_gate)
}

/// The cluster an authorized core's ranks form: (world, export id), or None
/// when every rank runs on one host.
pub fn core_cluster(core: &AuthorizedCore) -> Option<(usize, String)> {
    match &core.kind {
        AuthorizedKind::Legacy { index, .. } => index
            .cluster
            .as_ref()
            .map(|c| (c.world as usize, c.export_id.clone())),
        AuthorizedKind::Payload(payload) => {
            payload.cluster().map(|c| (c.world as usize, c.export_id))
        }
    }
}

/// What one rank's bundle needs from its GPU before its KV cache is allocated.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RankNeeds {
    /// The compute capability the bundle was prepared for, as (major, minor).
    pub architecture: [i32; 2],
    /// Device bytes of the bundle's fixed allocations; capacity-sized allocations add their KV
    /// and state storage at load.
    pub device_bytes: u64,
}

/// Every rank bundle's needs, in index order: one entry per host of a multi-host core, or
/// one per GPU of a single-host tensor-parallel core.
pub fn rank_needs(core: &AuthorizedCore) -> Vec<RankNeeds> {
    let index = match &core.kind {
        AuthorizedKind::Legacy { index, .. } => index,
        AuthorizedKind::Payload(payload) => return payload.rank_needs(),
    };
    index
        .ranks
        .iter()
        .map(|bundle| RankNeeds {
            architecture: [
                bundle.architecture.first().copied().unwrap_or(0),
                bundle.architecture.get(1).copied().unwrap_or(0),
            ],
            device_bytes: bundle
                .allocations
                .iter()
                .filter(|a| {
                    protobuf::wire::Memory::try_from(a.memory) == Ok(protobuf::wire::Memory::Device)
                })
                .map(|a| a.nbytes)
                .sum(),
        })
        .collect()
}

/// Bytes the core's serving contract reserves on each GPU beyond its allocations.
pub fn reserve_bytes(core: &AuthorizedCore) -> u64 {
    let index = match &core.kind {
        AuthorizedKind::Legacy { index, .. } => index,
        AuthorizedKind::Payload(payload) => return payload.reserve_bytes(),
    };
    index
        .contract
        .as_ref()
        .and_then(|c| c.reserve_bytes)
        .unwrap_or(0)
}

/// The byte ranges of an authorized multi-host core, in offset order, that the host serving
/// `rank` reads. A copy holding only these, at the same offsets and length, verifies completely
/// and loads as that rank.
pub fn rank_ranges(
    core: &AuthorizedCore,
    rank: usize,
) -> Result<Vec<super::archive::CoreFile>> {
    let (archive, index) = match &core.kind {
        AuthorizedKind::Legacy { archive, index } => (archive, index),
        AuthorizedKind::Payload(payload) => return payload.rank_ranges(rank),
    };
    if index.cluster.is_none() {
        return Err(invalid(
            "only a multi-host core has ranks for separate hosts",
        ));
    }
    archive.rank_ranges(index, rank)
}

/// Startup agreement between ranks: register and approve pool memory before choosing the
/// smallest cache capacity every host can back.
pub trait CacheAgreement {
    fn caches(&mut self, local: (u64, u64)) -> Result<(u64, u64)>;

    fn pool(
        &mut self,
        offer: crate::offload::shard::PoolOffer,
    ) -> Result<Option<crate::offload::shard::PoolPeers>> {
        if offer.enabled {
            return Err(invalid("a multi-host pool requires a rank rendezvous"));
        }
        Ok(None)
    }

    fn pool_approved(&mut self, approved: bool, _world: usize) -> Result<bool> {
        Ok(approved)
    }

    /// Called immediately after local GPUs finish CUDA initialization and before
    /// model memory allocation or weight loading, with each rank's PCI bus ID.
    fn after_gpu_init(&mut self, _pci_bus_ids: &[String]) -> Result<()> {
        Ok(())
    }
}

impl<F: FnMut((u64, u64)) -> Result<(u64, u64)>> CacheAgreement for F {
    fn caches(&mut self, local: (u64, u64)) -> Result<(u64, u64)> {
        self(local)
    }
}

impl NativeModel {
    /// # Safety
    /// All rank bundles must be trusted and obey the CUDA execution contract.
    pub unsafe fn load(
        authorized: AuthorizedCore,
        devices: &[i32],
        options: &LoadOptions,
        progress: &StartupProgress,
    ) -> Result<Self> {
        unsafe { Self::load_agreeing(authorized, devices, options, progress, &mut Ok) }
    }

    /// Load an accepted core from either format, sizing caches through `agree`.
    ///
    /// # Safety
    /// All rank cores must be trusted and obey the CUDA execution contract.
    pub unsafe fn load_model_agreeing(
        core: super::ModelCore,
        devices: &[i32],
        options: &LoadOptions,
        progress: &StartupProgress,
        agree: &mut dyn CacheAgreement,
    ) -> Result<Self> {
        match core {
            super::ModelCore::Legacy(authorized) => unsafe {
                Self::load_agreeing(authorized, devices, options, progress, agree)
            },
            super::ModelCore::Payload(payload) => unsafe {
                let loadable = payload.is_loadable();
                Self::load_agreeing(
                    AuthorizedCore {
                        kind: AuthorizedKind::Payload(payload),
                        loadable,
                    },
                    devices,
                    options,
                    progress,
                    agree,
                )
            },
        }
    }

    /// Load as [`NativeModel::load`] does, sizing caches through `agree`.
    ///
    /// # Safety
    /// All rank bundles must be trusted and obey the CUDA execution contract.
    pub unsafe fn load_agreeing(
        authorized: AuthorizedCore,
        devices: &[i32],
        options: &LoadOptions,
        progress: &StartupProgress,
        agree: &mut dyn CacheAgreement,
    ) -> Result<Self> {
        authorized.require_loadable()?;
        let device_labels = options.device_labels.as_deref().unwrap_or(devices);
        if device_labels.len() != devices.len() {
            return Err(invalid("GPU label count must match selected devices"));
        }
        let phase = progress.phase("Prepare model", None);
        let (mut descriptor, mut legacy_bundles, mut ready_cores, files) = match authorized.kind {
            AuthorizedKind::Legacy { archive, index } => {
                let (descriptor, bundles) = super::protection::LoadedModelDescriptor::from_legacy(index);
                (descriptor, Some(bundles), None, FilesRef::Legacy(archive))
            }
            AuthorizedKind::Payload(core) => {
                let descriptor = core.loaded_descriptor()?;
                let (source, cores) = core.into_parts();
                (descriptor, None, Some(cores), FilesRef::Payload(source))
            }
        };
        // A multi-host core holds every rank; each host keeps only the bundle it serves, so
        // it never maps another rank's storage.
        let cluster = match (descriptor.cluster.take(), options.cluster_rank) {
            (Some(c), rank) => {
                let rank = rank.unwrap_or(0);
                // Verification checked that the core holds every rank of its cluster.
                if !(2..=16).contains(&(c.world as usize)) || c.export_id.is_empty() {
                    return Err(invalid(
                        "a multi-host core must hold every rank of its cluster",
                    ));
                }
                let position = files.rank_position(rank)?;
                if rank >= c.world as usize || position >= descriptor.rank_roce.len() {
                    return Err(invalid(format!(
                        "rank {rank} is outside the core's {} ranks",
                        c.world
                    )));
                }
                let selected_roce = descriptor.rank_roce.swap_remove(position);
                descriptor.rank_roce = vec![selected_roce];
                if let Some(bundles) = legacy_bundles.as_mut()
                    && position < bundles.len()
                {
                    let bundle = bundles.swap_remove(position);
                    *bundles = vec![bundle];
                }
                if let Some(cores) = ready_cores.as_mut()
                    && position < cores.len()
                {
                    // A cluster host serves exactly the rank it selected.
                    let selected = cores.swap_remove(position);
                    *cores = vec![selected];
                }
                Some(ClusterRank {
                    world: c.world as usize,
                    rank,
                    export_id: c.export_id,
                })
            }
            (None, Some(_)) => {
                return Err(invalid("--rank applies only to a multi-host core"));
            }
            (None, None) => None,
        };
        let transports = std::mem::take(&mut descriptor.rank_roce);
        if devices.len() != transports.len()
            || devices.iter().collect::<HashSet<_>>().len() != devices.len()
        {
            return Err(invalid(
                "model rank count must match distinct selected devices",
            ));
        }
        let mut cores = match ready_cores {
            Some(cores) => cores,
            None => legacy_bundles
                .unwrap_or_default()
                .into_iter()
                .map(protobuf::decode)
                .collect::<Result<Vec<_>>>()?,
        };
        if cores.is_empty() || cores.len() != devices.len() {
            return Err(invalid("model rank count differs from its cores"));
        }
        for core in &cores {
            core.validate()?;
            Files::validate(&files, core)?;
        }
        validate_persistent_worker_topology(&cores, cluster.as_ref())?;
        let roce = transports
            .into_iter()
            .zip(&cores)
            .map(|(wire, core)| wire.map(|w| roce_spec(w, core)).transpose())
            .collect::<Result<Vec<_>>>()?;
        if roce.iter().flatten().any(|spec| {
            cluster
                .as_ref()
                .is_none_or(|c| (c.world, c.rank) != (spec.world, spec.rank))
        }) {
            return Err(invalid(
                "a RoCE transport requires its rank's cluster identity",
            ));
        }
        let mut server_config = protobuf::serving_contract(
            descriptor
                .contract
                .take()
                .ok_or_else(|| invalid("model core lacks a typed serving contract"))?,
            cores
                .first()
                .and_then(|core| core.execution.as_ref())
                .ok_or_else(|| invalid("model core has no serving contract"))?
                .max_active,
        )?;
        server_config["sampling_defaults"] = protobuf::sampling_defaults(
            descriptor
                .sampling_defaults
                .take()
                .ok_or_else(|| invalid("model core lacks sampling defaults"))?,
        )?;
        server_config["frontend"] = protobuf::frontend_settings(
            descriptor
                .frontend
                .take()
                .ok_or_else(|| invalid("model core lacks frontend settings"))?,
        )?;
        let mut assets = serde_json::Map::new();
        for asset in descriptor.assets {
            if !matches!(asset.name.as_str(), "tokenizer" | "chat_template") {
                return Err(invalid("unsupported runtime frontend asset"));
            }
            let span = asset
                .payload
                .ok_or_else(|| invalid("frontend asset lacks a payload"))?;
            let (_, offset) = files.source(&span)?;
            let asset_path = files.asset_path(&span)?;
            let value = serde_json::json!({ "path": asset_path, "offset": offset,
                "nbytes": span.nbytes, "sha256": asset.sha256 });
            if assets.insert(asset.name, value).is_some() {
                return Err(invalid("duplicate frontend asset"));
            }
        }
        server_config["assets"] = assets.into();
        let active = options.select(&mut cores, &mut server_config)?;
        let table_count = descriptor
            .engram
            .as_ref()
            .map_or(0, |catalog| catalog.tables.len());
        let mut engram: Vec<(crate::engram::Index, Vec<usize>)> = Vec::new();
        if let Some(catalog) = descriptor.engram.take() {
            for (local, core) in cores.iter().enumerate() {
                let (rank, world) = cluster
                    .as_ref()
                    .map_or((local, cores.len()), |c| (c.rank, c.world));
                let index = super::engram::decode(
                    catalog.clone(),
                    &files,
                    std::slice::from_ref(core),
                    rank,
                    world,
                )?;
                if let Some((_, ranks)) = engram.iter_mut().find(|(existing, _)| existing == &index)
                {
                    ranks.push(local);
                } else {
                    engram.push((index, vec![local]));
                }
            }
        }
        if options
            .embedding_table_cache_bytes
            .is_some_and(|bytes| bytes != 0)
            && engram.is_empty()
        {
            return Err(invalid(
                "embedding row cache requires an embedding table catalog",
            ));
        }
        if options.embedding_table_resident_scales == Some(true) && engram.is_empty() {
            return Err(invalid(
                "resident embedding scales require an embedding table catalog",
            ));
        }
        let ram = options.embedding_table_storage == Some(crate::engram::Storage::Ram);
        let engram_tokens = engram.iter().map(|(_, ranks)| {
            ranks.iter().flat_map(|rank| cores[*rank].execution.as_ref().unwrap().graphs.iter())
                .filter(|graph| crate::execution::GraphKind::try_from(graph.kind.as_str())
                    .is_ok_and(crate::engram::consumes))
                .map(|graph| super::protobuf::size(graph.packed_tokens()))
                .collect::<Result<Vec<_>>>()?.into_iter().max()
                .ok_or_else(|| invalid("embedding tables lack a consuming graph"))
        }).collect::<Result<Vec<_>>>()?;
        let staging_bytes = engram.iter().zip(&engram_tokens).try_fold(0u64,
            |total, ((index, _), tokens)| total.checked_add(crate::engram::staging_bytes(index, *tokens)?)
                .ok_or_else(|| invalid("embedding staging exceeds the memory budget")))?;
        let prepared: crate::model::PreparedContract =
            serde_json::from_value(server_config["model_contract"].clone())
                .map_err(|error| invalid(format!("invalid prepared contract: {error}")))?;
        if prepared
            .graphs
            .iter()
            .flat_map(|g| &g.embedding_tables)
            .any(|table| *table as usize >= table_count)
        {
            return Err(invalid("graph requires an absent embedding-table resource"));
        }
        let state_rows = server_config["state_rows"]
            .as_u64()
            .filter(|rows| *rows > 0 && *rows < i32::MAX as u64)
            .ok_or_else(|| invalid("model configuration requires a shared state-row pool"))?;
        for core in &cores {
            core.validate()?;
            let pool = core
                .execution
                .as_ref()
                .unwrap()
                .buffers
                .iter()
                .find(|buffer| buffer.name == "state_pool")
                .ok_or_else(|| invalid("rank lacks continuation pool geometry"))?;
            if pool.dtype != "uint8"
                || pool.shape.len() != 2
                || pool.shape[0] != state_rows + 1
                || pool.shape[1] == 0
                || pool.strides != [pool.shape[1], 1]
                || pool.nbytes != pool.shape[0].checked_mul(pool.shape[1]).unwrap_or(0)
            {
                return Err(invalid(
                    "rank continuation pool differs from its serving capacity",
                ));
            }
            let reference = pool
                .reference
                .as_ref()
                .filter(|r| r.offset == 0)
                .ok_or_else(|| invalid("continuation storage must start at its allocation base"))?;
            if !core.allocations.iter().any(|a| {
                a.name == reference.allocation
                    && a.sizing.as_ref().is_some_and(|s| {
                        s.capacity == 0
                            && s.unit_bytes == pool.shape[1]
                            && s.maximum >= pool.shape[0]
                    })
            }) {
                return Err(invalid(
                    "continuation storage requires a matching runtime-sized allocation",
                ));
            }
            let capacity = core
                .execution
                .as_ref()
                .unwrap()
                .buffers
                .iter()
                .find(|b| b.name == "memory_capacity")
                .filter(|b| {
                    b.dtype == "int64" && b.shape == [2] && b.strides == [1] && b.nbytes == 16
                })
                .and_then(|b| b.reference.as_ref())
                .ok_or_else(|| invalid("model requires a runtime memory capacity binding"))?;
            if !core.allocations.iter().any(|a| {
                a.name == capacity.allocation
                    && a.sizing.is_none()
                    && capacity
                        .offset
                        .checked_add(16)
                        .is_some_and(|n| n <= a.nbytes as u64)
            }) {
                return Err(invalid(
                    "runtime memory capacity must fit a fixed allocation",
                ));
            }
        }
        let mut allocations = Vec::new();
        let mut ranges = Vec::new();
        for core in &mut cores {
            // Peer allocations name storage another rank owns and are checked against the model index below.
            for allocation in core
                .allocations
                .iter()
                .filter(|a| !matches!(a.memory, Memory::Peer))
            {
                let address = allocation
                    .address
                    .ok_or_else(|| invalid("model allocations require recorded addresses"))?;
                let end = address
                    .checked_add(allocation.extent() as u64)
                    .ok_or_else(|| invalid("allocation range overflow"))?;
                allocations.push((address, end));
            }
            for reservation in core.reservations.drain(..) {
                ranges.push((
                    reservation.address,
                    reservation.address + reservation.nbytes as u64,
                ));
            }
        }
        allocations.sort_unstable();
        if allocations.windows(2).any(|pair| pair[0].1 > pair[1].0) {
            return Err(invalid("rank allocation addresses overlap"));
        }
        ranges.sort_unstable();
        let mut merged: Vec<Reservation> = Vec::new();
        for (start, end) in ranges {
            if let Some(previous) = merged
                .last_mut()
                .filter(|r| start <= r.address + r.nbytes as u64)
            {
                previous.nbytes = (end.max(previous.address + previous.nbytes as u64)
                    - previous.address) as usize;
            } else {
                merged.push(Reservation {
                    address: start,
                    nbytes: (end - start) as usize,
                });
            }
        }
        cores[0].reservations = merged;
        validate_peer_memory(&cores, &descriptor.peer_memory)?;
        let peer_readers = actual_peer_readers(&cores, &descriptor.peer_memory);
        // Distribution and verification can fill shared DRAM before CUDA creates its context.
        Files::release_page_cache(&files);
        phase.finish(format!(
            "{} rank{}",
            devices.len(),
            if devices.len() == 1 { "" } else { "s" }
        ));
        // Windows direct reads can stall while any buffered handle remains open.
        // Keep every shard's write/delete exclusion through unbuffered guards;
        // the buffered startup readers close when loading returns.
        let core_files = files.retained_files()?;
        let codec_gpu_module = super::selection::codec_gpu_module(&server_config).map(str::to_owned);
        let gpu_codec_cubins = if options.prefix_cache.compression == crate::offload::KvCompression::Gpu
        {
            let name = codec_gpu_module.as_deref().ok_or_else(|| {
                invalid(
                    "GPU checkpoint compression requested, but this core was exported without embedded GPU codec kernels; use --lossless-kv-compression cpu or re-export the core",
                )
            })?;
            let mut cubins = Vec::with_capacity(cores.len());
            for (rank_idx, core) in cores.iter().enumerate() {
                let module = core
                    .modules
                    .iter()
                    .find(|m| m.name == name)
                    .ok_or_else(|| {
                        invalid(format!(
                            "rank {rank_idx} core is missing embedded GPU codec module {name:?}"
                        ))
                    })?;
                let image = files.read(core, &module.file)?;
                if !image.starts_with(b"\x7fELF") {
                    return Err(invalid(format!(
                        "rank {rank_idx} GPU codec module {name:?} is not a compiled cubin"
                    )));
                }
                cubins.push(std::sync::Arc::new(image));
            }
            cubins
        } else {
            Vec::new()
        };
        let mut model = Self {
            _core_files: core_files,
            ranks: Vec::new(),
            server_config,
            engram: Vec::new(),
            offload: Default::default(),
            copy_gate: None,
            gpu_codec_cubins,
            cluster,
            roce,
            route_logger: None,
        };
        unsafe {
            let before_contexts = if matches!(
                options.memory_limit,
                Some(super::MemoryLimit::Bytes(_) | super::MemoryLimit::Fraction(_))
            ) {
                Some(
                    devices
                        .iter()
                        .map(|&device| NativeResources::memory_before_context(device))
                        .collect::<Result<Vec<_>>>()?,
                )
            } else {
                None
            };
            let phase = progress.phase(
                if devices.len() == 1 {
                    "Initialize GPU"
                } else {
                    "Initialize GPUs"
                },
                None,
            );
            for (core, device) in cores.iter().zip(devices) {
                model
                    .ranks
                    .push(NativeResources::initialize(core, *device)?);
            }
            let rank_devices: Vec<_> = model.ranks.iter().map(|rank| rank.device).collect();
            for (owner, rank) in model.ranks.iter_mut().enumerate() {
                rank.rank = owner;
                for (&address, readers) in &peer_readers[owner] {
                    rank.peer_readers.insert(
                        address,
                        readers
                            .iter()
                            .map(|&reader| (reader, rank_devices[reader]))
                            .collect(),
                    );
                }
            }
            phase.finish(
                cores
                    .iter()
                    .zip(device_labels)
                    .map(|(core, device)| {
                        format!(
                            "GPU {device} · SM{}{}",
                            core.architecture[0], core.architecture[1]
                        )
                    })
                    .collect::<Vec<_>>()
                    .join(" / "),
            );
            let pci_bus_ids = model
                .ranks
                .iter()
                .map(NativeResources::pci_bus_id)
                .collect::<Result<Vec<_>>>()?;
            agree.after_gpu_init(&pci_bus_ids)?;
            let embedding_table_resident_scales = options.embedding_resident_scales(
                !engram.is_empty(),
                model.ranks.iter().any(|rank| rank.integrated),
            );
            let resident_bytes = engram
                .iter()
                .flat_map(|(index, _)| &index.tables)
                .flat_map(|table| table.planes.iter().enumerate())
                .filter(|(ordinal, _)| {
                    ram || (embedding_table_resident_scales && *ordinal == 1)
                })
                .try_fold(0u64, |bytes, (_, plane)| {
                    bytes
                        .checked_add(plane.resident_bytes()? as u64)
                        .ok_or_else(|| invalid("resident embedding tables exceed the memory budget"))
                })?;
            let embedding_table_cache_bytes = options.embedding_cache_bytes(
                !engram.is_empty(),
                model.ranks.iter().any(|rank| rank.integrated),
            );
            let embedding_table_prefetch = options.embedding_prefetch(embedding_table_cache_bytes);
            let prefetch_queue_bytes = if embedding_table_prefetch {
                engram.iter().try_fold(0u64, |total, (index, _)| {
                    total
                        .checked_add(crate::engram::prefetch_queue_bytes(index)?)
                        .ok_or_else(|| {
                            invalid("embedding prefetch queue exceeds the memory budget")
                        })
                })?
            } else {
                0
            };
            let embedding_host_bytes = resident_bytes
                .checked_add(staging_bytes)
                .and_then(|bytes| bytes.checked_add(embedding_table_cache_bytes))
                .and_then(|bytes| bytes.checked_add(prefetch_queue_bytes))
                .ok_or_else(|| {
                    invalid("embedding tables, staging, and row cache exceed the memory budget")
                })?;
            let initial = match before_contexts {
                Some(initial) => initial,
                None => model
                    .ranks
                    .iter()
                    .map(|rank| rank.memory_snapshot())
                    .collect::<Result<Vec<_>>>()?,
            };
            model.check_memory_limit(&cores, options, &initial, embedding_host_bytes)?;
            let (mut gpu_bytes, mut host_bytes, mut payload_bytes) = (0u64, 0u64, 0u64);
            for allocation in cores.iter().flat_map(|core| &core.allocations) {
                match allocation.memory {
                    Memory::Device => gpu_bytes += allocation.nbytes as u64,
                    Memory::MappedHost => host_bytes += allocation.nbytes as u64,
                    Memory::Peer => {}
                }
                payload_bytes += allocation.stored_bytes() as u64;
            }
            let elastic_contract = prepared
                .elastic_expert_cache
                .as_ref()
                .map(|spec| super::elastic::validate_contract(spec).map(|bands| (spec, bands)))
                .transpose()?;
            let phase = progress.phase("Allocate model memory", Some(gpu_bytes + host_bytes));
            // Reservations cover all ranks and must exist before parallel mapping.
            model.ranks[0].reserve(&cores[0])?;
            let elastic_arg = elastic_contract
                .as_ref()
                .map(|(spec, bands)| (*spec, bands.as_slice()));
            model.parallel(&cores, &files, |rank, core, _| {
                rank.allocate(core, &phase, elastic_arg)
            })?;
            phase.finish(format!(
                "{:.1} GiB GPU · {:.1} GiB host",
                gpu_bytes as f64 / (1u64 << 30) as f64,
                host_bytes as f64 / (1u64 << 30) as f64,
            ));
            if let Some(pool) = &options.prefix_cache.pool {
                let phase = progress.phase("Reach prefix cache pool", None);
                pool.reach(flare_selene::pool::STARTUP_WAIT)?;
                phase.finish("manager reached");
            }
            let phase = progress.phase("Load weights", Some(payload_bytes));
            phase.advance_bytes(0);
            model.parallel(&cores, &files, |rank, core, path| {
                rank.load_payload(path, core, &phase, devices.len())
            })?;
            if model.ranks.iter().any(|rank| rank.integrated) {
                Files::release_page_cache(&files);
            }
            phase.finish(format!(
                "{:.1} GiB",
                payload_bytes as f64 / (1u64 << 30) as f64
            ));
            let kernels = cores
                .iter()
                .map(|p| p.functions.len() as u64)
                .sum::<u64>();
            let modules = cores.iter().map(|p| p.modules.len() as u64).sum::<u64>();
            let phase = progress.phase("Prepare kernels", Some(kernels + modules));
            let reserve_codec_partition = options.prefix_cache.enabled()
                && options.prefix_cache.compression == crate::offload::KvCompression::Gpu;
            model.parallel(&cores, &files, |rank, core, path| {
                rank.prepare_kernels(
                    path,
                    core,
                    &phase,
                    codec_gpu_module.as_deref(),
                    reserve_codec_partition,
                )
            })?;
            phase.finish(format!("{kernels} kernels"));
            let nodes = cores
                .iter()
                .flat_map(|p| &p.graphs)
                .map(|graph| graph.node_count as u64 + 1)
                .sum();
            let phase = progress.phase("Prepare execution", Some(nodes));
            model.parallel(&cores, &files, |rank, core, files| {
                rank.prepare_graphs(files, core, &phase)
            })?;
            let has_peer_copy_nodes = model
                .ranks
                .iter()
                .any(NativeResources::has_any_peer_copy_graphs);
            let has_peer_access_graphs = model
                .ranks
                .iter()
                .any(NativeResources::has_any_peer_access_graphs);
            let (gate_peer_access, enable_copy_gate) = copy_gate_policy(
                model.ranks.len(),
                all_nvlink_p2p(&pci_bus_ids),
                has_peer_copy_nodes,
                has_peer_access_graphs,
            );
            if gate_peer_access {
                for rank in &mut model.ranks {
                    rank.set_gate_peer_access(true);
                }
            }
            model.copy_gate = enable_copy_gate
                .then(|| std::sync::Arc::new(crate::offload::CopyEngineGate::new()));
            phase.finish(format!("concurrency {active}"));
            if !engram.is_empty() {
                let phase = progress.phase("Prepare embedding tables", None);
                let storage = options.embedding_table_storage.unwrap_or_default();
                let group_budget = embedding_table_cache_bytes / engram.len() as u64;
                // Open direct-I/O handles only for containers that actually carry embedding
                // planes rather than every weight companion in the deployment.
                let mut mapped_files = std::collections::BTreeMap::new();
                let mut direct_files = Vec::new();
                for (index, _) in &mut engram {
                    for table in &mut index.tables {
                        for plane in &mut table.planes {
                            let target = match mapped_files.entry(plane.file) {
                                std::collections::btree_map::Entry::Occupied(entry) => {
                                    *entry.get()
                                }
                                std::collections::btree_map::Entry::Vacant(slot) => {
                                    let next = direct_files.len();
                                    direct_files.push(files.direct_file(plane.file)?);
                                    *slot.insert(next)
                                }
                            };
                            plane.file = target;
                        }
                    }
                }
                let has_prefetch_mailbox = engram
                    .iter()
                    .flat_map(|(index, _)| &index.tables)
                    .any(|table| table.prefetch.is_some());
                let mut bindings = Vec::new();
                for ((index, ranks), tokens) in engram.into_iter().zip(engram_tokens) {
                    let first = ranks[0];
                    let shared = crate::engram::Shared::new(
                        index,
                        &direct_files,
                        ranks.len(),
                        tokens,
                        model.ranks[first].context as usize,
                        devices[first],
                        storage,
                        group_budget,
                        options.embedding_workers(),
                        embedding_table_resident_scales,
                        embedding_table_prefetch,
                    )?;
                    for (delivery_rank, local) in ranks.into_iter().enumerate() {
                        bindings.push((local, shared.clone(), delivery_rank));
                    }
                }
                bindings.sort_by_key(|(local, _, _)| *local);
                model.engram = bindings
                    .into_iter()
                    .map(|(_, shared, rank)| (shared, rank))
                    .collect();
                let label = match storage {
                    crate::engram::Storage::Disk if embedding_table_resident_scales => {
                        "disk weights, RAM scales"
                    }
                    crate::engram::Storage::Disk => "disk",
                    crate::engram::Storage::Ram => "RAM",
                };
                let cache_bytes: u64 = model
                    .engram
                    .iter()
                    .filter(|(_, rank)| *rank == 0)
                    .map(|(shared, _)| shared.cache_bytes())
                    .sum();
                let prefetch_note = if embedding_table_prefetch && has_prefetch_mailbox {
                    " · lookahead prefetch"
                } else {
                    ""
                };
                phase.finish(if cache_bytes == 0 {
                    label.to_owned()
                } else {
                    format!(
                        "{label} · {:.0} MiB row cache{prefetch_note}",
                        cache_bytes as f64 / (1u64 << 20) as f64
                    )
                });
            }
            Files::release_page_cache(&files);
            let planned_offload_host = model.allocate_caches(
                &mut cores,
                progress,
                active,
                agree,
                options,
                &initial,
                embedding_host_bytes,
            )?;
            // Improvement 2.6: optional runtime sensitivity table upload into ergo.cpu_moe_sensitivity.
            if let Some(sens_path) = super::env_nonempty("FLARE_ERGO_CPU_MOE_SENSITIVITY_FILE") {
                let raw = std::fs::read(&sens_path).map_err(|err| {
                    invalid(format!(
                        "cannot read FLARE_ERGO_CPU_MOE_SENSITIVITY_FILE {sens_path:?}: {err}"
                    ))
                })?;
                let table = parse_ergo_sensitivity_bytes(&raw)?;
                let mut uploaded_ranks = 0usize;
                for (rank, core) in model.ranks.iter().zip(&cores) {
                    if let Some((addr, nbytes)) =
                        rank.resolve_execution_buffer_addr(core, "ergo.cpu_moe_sensitivity")
                        && nbytes >= ERGO_TABLE_BYTES
                    {
                        rank.driver.check(
                            "cuCtxSetCurrent",
                            (rank.driver.context_set)(rank.context),
                        )?;
                        rank.driver.check(
                            "cuMemcpyHtoD_v2",
                            (rank.driver.upload)(addr, table.as_ptr().cast(), ERGO_TABLE_BYTES),
                        )?;
                        uploaded_ranks += 1;
                    }
                }
                if uploaded_ranks == 0 {
                    eprintln!(
                        "[helios] WARN: FLARE_ERGO_CPU_MOE_SENSITIVITY_FILE={sens_path:?} was set, \
                         but this .core does not export 'ergo.cpu_moe_sensitivity'; clearing use_sensitivity=0"
                    );
                    for rank in &model.ranks {
                        if let Some(mb) = rank.allocations.get(super::ERGO_CPU_MOE_MAILBOX_NAME)
                            && mb.nbytes >= 4096
                            && matches!(mb.memory, Memory::MappedHost)
                        {
                            let ptr = (mb.address as *mut u8).add(super::ERGO_CPU_MOE_OFF_RUNTIME_CFG + 28) as *mut u32;
                            std::ptr::write_unaligned(ptr, 0u32);
                        }
                    }
                }
            }
            // Improvement 3.4: optional periodic + shutdown merged route logging.
            if let Some(log_path) = super::env_nonempty("FLARE_ERGO_ROUTE_LOG") {
                let targets: Vec<(usize, u64, usize)> = model
                    .ranks
                    .iter()
                    .zip(&cores)
                    .filter_map(|(rank, core)| {
                        let (addr, nbytes) =
                            rank.resolve_execution_buffer_addr(core, "ergo.route_log_counts")?;
                        Some((rank.context as usize, addr, nbytes))
                    })
                    .collect();
                if !targets.is_empty() && !model.ranks.is_empty() {
                    let secs = super::env_nonempty("FLARE_ERGO_ROUTE_LOG_INTERVAL_SECS")
                        .and_then(|v| v.parse::<u64>().ok())
                        .filter(|&s| s >= 5)
                        .unwrap_or(300);
                    model.route_logger = Some(ErgoRouteLogger::start(
                        model.ranks[0].driver.clone(),
                        targets,
                        std::path::PathBuf::from(log_path),
                        Duration::from_secs(secs),
                    ));
                }
            }
            model.prepare_offload(options, progress, active, planned_offload_host)?;
        }
        Ok(model)
    }

    /// Resolve the host prefix store configuration, map and register its
    /// pools, and scan its record directory.
    unsafe fn prepare_offload(
        &mut self,
        options: &LoadOptions,
        progress: &StartupProgress,
        max_active: usize,
        planned_host_budget: Option<u64>,
    ) -> Result<()> {
        if !options.prefix_cache.enabled() {
            return Ok(());
        }
        let phase = progress.phase("Prepare host prefix cache", None);
        let identity = offload_identity(&self.server_config)?;
        let geometry = self
            .ranks
            .iter()
            .map(|rank| {
                rank.cache_geometry()
                    .cloned()
                    .ok_or_else(|| invalid("rank lacks cache geometry"))
            })
            .collect::<Result<Vec<_>>>()?;
        let contexts: Vec<_> = self
            .ranks
            .iter()
            .map(|rank| (rank.offload_context() as usize, rank.device))
            .collect();
        let contract: crate::model::PreparedContract =
            serde_json::from_value(self.server_config["model_contract"].clone())
                .map_err(|error| invalid(format!("invalid prepared contract: {error}")))?;
        let manifest = self.ranks[0].execution_manifest()?;
        let staging = crate::offload::input_staging_bytes(&contract, |name| {
            manifest
                .buffers
                .iter()
                .find(|buffer| buffer.name == name)
                .map(|buffer| buffer.nbytes as u64)
        })?;
        let shard = self
            .cluster
            .as_ref()
            .map(|cluster| (cluster.rank, cluster.world));
        let integrated = self.ranks.iter().any(|rank| rank.integrated);
        let prepared = crate::offload::prepare_with_inputs_budget_with_progress(
            &options.prefix_cache,
            identity,
            geometry,
            contexts,
            crate::offload::PrepareInputs {
                max_active,
                input_staging: staging,
                shard,
                integrated,
            },
            planned_host_budget,
            |step| phase.detail(step),
        )?;
        phase.finish(self.attach_offload(prepared)?);
        Ok(())
    }

    fn attach_offload(&mut self, prepared: crate::offload::Preparation) -> Result<String> {
        let copiers = crate::offload::transfer::Copiers::with_gate(
            self.gpu_codec_cubins.clone(),
            self.copy_gate.clone(),
        );
        Ok(self.offload.attach(prepared, &copiers)?)
    }

    pub fn copy_gate(&self) -> Option<std::sync::Arc<crate::offload::CopyEngineGate>> {
        self.copy_gate.clone()
    }

    fn parallel<F: super::payload::Files>(
        &mut self,
        cores: &[Core],
        archive: &F,
        operation: impl Fn(&mut NativeResources, &Core, &F) -> Result<()> + Sync,
    ) -> Result<()> {
        thread::scope(|scope| {
            let mut workers = Vec::new();
            for (index, (rank, core)) in self.ranks.iter_mut().zip(cores).enumerate() {
                let operation = &operation;
                workers.push(
                    thread::Builder::new()
                        .name(format!("flare-load-{index}"))
                        .spawn_scoped(scope, move || {
                            operation(rank, core, archive)
                                .map_err(|error| invalid(format!("rank {index}: {error}")))
                        })
                        .map_err(|error| error.to_string())?,
                );
            }
            // Join every rank before any error can release shared reservations.
            let results: Vec<_> = workers
                .into_iter()
                .map(|worker| {
                    worker
                        .join()
                        .unwrap_or_else(|_| Err(invalid("rank loader panicked")))
                })
                .collect();
            results.into_iter().collect()
        })
    }

    pub fn manifests(&self) -> Result<Vec<ExecutionManifest>> {
        self.ranks
            .iter()
            .enumerate()
            .map(|(index, rank)| {
                let mut manifest = rank.execution_manifest()?;
                manifest.offload = self.offload.binding(index).map(|b| {
                    crate::offload::Binding::new(
                        b,
                        self.gpu_codec_cubins.clone(),
                        self.copy_gate.clone(),
                    )
                });
                if let Some((shared, delivery_rank)) = self.engram.get(index) {
                    let events = shared
                        .index
                        .tables
                        .iter()
                        .map(|t| {
                            rank.events
                                .get(&t.event)
                                .map(|event| *event as usize)
                                .ok_or_else(|| invalid("Engram readiness event missing"))
                        })
                        .collect::<Result<_>>()?;
                    manifest.engram = Some(crate::engram::Binding {
                        shared: shared.clone(),
                        rank: *delivery_rank,
                        events,
                    });
                }
                Ok(manifest)
            })
            .collect()
    }

    pub fn server_config(&self) -> &serde_json::Value {
        &self.server_config
    }

    /// This file's rank of a multi-host model, or None when every rank is local.
    pub fn cluster(&self) -> Option<&ClusterRank> {
        self.cluster.as_ref()
    }

    /// The host prefix store this process prepared, before the model worker opens it.
    pub fn offload(&self) -> Option<&crate::offload::Shared> {
        self.offload.shared()
    }

    /// Embedded per-rank GPU KV codec cubins loaded when `--lossless-kv-compression gpu` is active.
    pub fn gpu_codec_cubins(&self) -> &[std::sync::Arc<Vec<u8>>] {
        &self.gpu_codec_cubins
    }

    /// The RoCE transport local rank `rank` launches, if any.
    pub fn roce(&self, rank: usize) -> Option<&RoceSpec> {
        self.roce.get(rank).and_then(Option::as_ref)
    }
}

/// Three-phase cross-rank teardown barrier:
/// 1. Drain every rank (stop workers/transfers without short-circuiting and synchronize contexts)
///    before any rank unmaps peer-accessible `Memory::Device` or `Memory::MappedHost` allocations.
/// 2. Join Engram threads and reset host offload while `MappedHost` mailboxes and CUDA contexts
///    remain live, then destroy graphs, modules, and allocations across every rank.
/// 3. Release green contexts, shared VA reservations, and CUDA contexts (rank zero last).
///
/// Returns `false` without executing later phases if any rank fails to confirm drain.
fn teardown_model_ranks<R>(
    ranks: &mut Vec<R>,
    mut drain_rank: impl FnMut(&mut R) -> bool,
    release_host_subsystems: impl FnOnce(),
    mut destroy_rank: impl FnMut(&mut R) -> bool,
    mut release_rank_context: impl FnMut(R),
) -> bool {
    let mut all_drained = true;
    for rank in ranks.iter_mut().rev() {
        let drained = drain_rank(rank);
        all_drained &= drained;
    }
    if !all_drained {
        return false;
    }
    release_host_subsystems();
    let mut all_destroyed = true;
    for rank in ranks.iter_mut().rev() {
        let destroyed = destroy_rank(rank);
        all_destroyed &= destroyed;
    }
    if !all_destroyed {
        return false;
    }
    while let Some(rank) = ranks.pop() {
        release_rank_context(rank);
    }
    true
}

impl Drop for NativeModel {
    fn drop(&mut self) {
        let engram = &mut self.engram;
        let offload = &mut self.offload;
        let route_logger = &mut self.route_logger;
        let completed = teardown_model_ranks(
            &mut self.ranks,
            NativeResources::drain_execution_context,
            || {
                // Flush final route-log counts and join background threads while
                // `MappedHost` mailboxes and CUDA contexts remain live on every rank.
                if let Some(mut logger) = route_logger.take() {
                    logger.stop_and_flush();
                }
                engram.clear();
                offload.reset();
            },
            NativeResources::destroy_execution_resources,
            |mut rank| rank.release_reservations_and_context(),
        );
        if !completed {
            let retained_logger = self.route_logger.take();
            let retained_offload = std::mem::take(&mut self.offload);
            let retained_engram = std::mem::take(&mut self.engram);
            let retained = std::mem::take(&mut self.ranks);
            std::mem::forget(retained_logger);
            std::mem::forget(retained_offload);
            std::mem::forget(retained_engram);
            std::mem::forget(retained);
        }
    }
}

/// Namespace host records by model and the continuation state maintained by selected graphs.
pub(super) fn offload_identity(config: &serde_json::Value) -> Result<[u8; 32]> {
    let text = config["identity"]
        .as_str()
        .ok_or_else(|| invalid("model core lacks an identity"))?;
    if text.len() != 64 || !text.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(invalid("model identity must be 64 hexadecimal characters"));
    }
    let mut digest = [0u8; 32];
    for (index, byte) in digest.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&text[index * 2..index * 2 + 2], 16)
            .map_err(|_| invalid("model identity must be hexadecimal"))?;
    }
    let widths = config["speculative_widths"]
        .as_array()
        .ok_or_else(|| invalid("selected speculative_widths must be an array"))?;
    let state = if widths.is_empty() { 0u8 } else { 1u8 };
    let mut hash = Blake2b::<U32>::new();
    hash.update(b"flare-prefix-state-v1\0");
    hash.update(digest);
    hash.update([state]);
    Ok(hash.finalize().into())
}

/// Validated imports determine access; reader declarations may include unused ranks.
fn actual_peer_readers(
    cores: &[Core],
    peers: &[protobuf::wire::PeerMemory],
) -> Vec<std::collections::HashMap<u64, Vec<usize>>> {
    let mut readers = vec![std::collections::HashMap::new(); cores.len()];
    for peer in peers {
        let owner = peer.owner as usize;
        let actual = cores
            .iter()
            .enumerate()
            .filter_map(|(rank, core)| {
                (rank == owner
                    || core.allocations.iter().any(|allocation| {
                        matches!(allocation.memory, Memory::Peer)
                            && allocation.address == Some(peer.address)
                    }))
                .then_some(rank)
            })
            .collect();
        readers[owner].insert(peer.address, actual);
    }
    readers
}

fn validate_peer_memory(cores: &[Core], peers: &[protobuf::wire::PeerMemory]) -> Result<()> {
    let mut shared = HashSet::new();
    for peer in peers {
        let owner = cores
            .get(peer.owner as usize)
            .ok_or_else(|| invalid("invalid peer-memory owner"))?;
        if !shared.insert(peer.address)
            || !peer.readers.contains(&peer.owner)
            || peer.readers.iter().collect::<HashSet<_>>().len() != peer.readers.len()
            || peer.readers.is_empty()
            || peer.readers.iter().any(|r| *r as usize >= cores.len())
            || !owner.allocations.iter().any(|a| {
                a.address == Some(peer.address)
                    && a.extent() as u64 == peer.nbytes
                    && matches!(a.memory, Memory::Device)
            })
        {
            return Err(invalid(
                "peer memory must name one owned device allocation and valid readers",
            ));
        }
    }
    for (rank, core) in cores.iter().enumerate() {
        for allocation in core
            .allocations
            .iter()
            .filter(|a| matches!(a.memory, Memory::Peer))
        {
            if !peers.iter().any(|peer| {
                peer.owner as usize != rank
                    && Some(peer.address) == allocation.address
                    && peer.nbytes == allocation.nbytes as u64
                    && peer.readers.contains(&(rank as u32))
            }) {
                return Err(invalid(
                    "peer allocation must name another rank's shared memory this rank reads",
                ));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use protobuf::wire;

    #[test]
    fn actual_imports_preserve_tp16_static_access_and_scope_dcp_cache_access() {
        for group_size in [8, 16] {
            for overdeclared in [false, true] {
                let address = |owner: usize, dynamic: bool| {
                    0x200000000000 + ((owner * 2 + usize::from(dynamic)) as u64) * (1 << 30)
                };
                let mut peers = Vec::new();
                for owner in 0..16 {
                    for dynamic in [false, true] {
                        peers.push(wire::PeerMemory {
                            owner: owner as u32,
                            address: address(owner, dynamic),
                            nbytes: 8 << 20,
                            readers: (0..16)
                                .filter(|rank| {
                                    overdeclared
                                        || !dynamic
                                        || rank / group_size == owner / group_size
                                })
                                .map(|rank| rank as u32)
                                .collect(),
                        });
                    }
                }
                let cores: Vec<_> = (0..16)
                    .map(|rank| {
                        let allocations = peers
                            .iter()
                            .filter(|peer| {
                                let dynamic = peer.address == address(peer.owner as usize, true);
                                !dynamic || rank / group_size == peer.owner as usize / group_size
                            })
                            .map(|peer| {
                                let owned = peer.owner as usize == rank;
                                let dynamic = peer.address == address(peer.owner as usize, true);
                                wire::Allocation {
                                    name: format!("allocation-{:x}", peer.address),
                                    address: Some(peer.address),
                                    alignment: 2 << 20,
                                    nbytes: if owned && dynamic { 0 } else { peer.nbytes },
                                    memory: if owned {
                                        wire::Memory::Device
                                    } else {
                                        wire::Memory::Peer
                                    } as i32,
                                    sizing: (owned && dynamic).then_some(wire::Sizing {
                                        capacity: 1,
                                        unit_bytes: 2 << 20,
                                        maximum: 4,
                                    }),
                                    ..Default::default()
                                }
                            })
                            .collect();
                        protobuf::decode(wire::BundleIndex {
                            architecture: vec![12, 0],
                            context: Some(Default::default()),
                            allocations,
                            ..Default::default()
                        })
                        .unwrap()
                    })
                    .collect();
                validate_peer_memory(&cores, &peers).unwrap();
                let actual = actual_peer_readers(&cores, &peers);
                for owner in 0..16 {
                    assert_eq!(actual[owner].len(), 2);
                    assert_eq!(
                        actual[owner][&address(owner, false)],
                        (0..16).collect::<Vec<_>>()
                    );
                    let first = owner / group_size * group_size;
                    assert_eq!(
                        actual[owner][&address(owner, true)],
                        (first..first + group_size).collect::<Vec<_>>()
                    );
                }
            }
        }
    }

    #[test]
    fn disabled_offload_needs_no_model_metadata_or_cuda_resources() {
        let progress = StartupProgress::silent();
        let mut model = NativeModel {
            _core_files: Vec::new(),
            ranks: Vec::new(),
            server_config: serde_json::Value::Null,
            engram: Vec::new(),
            offload: Default::default(),
            copy_gate: None,
            cluster: None,
            roce: Vec::new(),
            gpu_codec_cubins: Vec::new(),
            route_logger: None,
        };
        for prefix_cache in [
            crate::offload::PrefixCacheOffload::default(),
            crate::offload::PrefixCacheOffload {
                compression: Default::default(),
                memory_bytes: Some(0),
                disk: Some("unopened-prefix-cache".into()),
                disk_limit: Some(0),
                drain_on_shutdown: Default::default(),
                max_age: std::time::Duration::ZERO,
                pool: None,
            },
        ] {
            let options = LoadOptions {
                prefix_cache,
                ..Default::default()
            };
            unsafe {
                model.prepare_offload(&options, &progress, 1, None).unwrap();
            }
            assert!(model.offload.shared().is_none());
        }
        let options = LoadOptions {
            prefix_cache: crate::offload::PrefixCacheOffload {
                memory_bytes: Some(1 << 30),
                ..Default::default()
            },
            ..Default::default()
        };
        let error = unsafe { model.prepare_offload(&options, &progress, 1, None) }.unwrap_err();
        assert!(error.to_string().contains("lacks an identity"));
    }

    #[test]
    fn peer_ownership_covers_virtual_extents_before_cache_backing() {
        let address = 0x200000000000;
        for dynamic in [false, true] {
            let extent = if dynamic { 8 << 20 } else { 2 << 20 };
            let allocation = wire::Allocation {
                name: "cache".into(),
                address: Some(address),
                alignment: 65536,
                nbytes: if dynamic { 0 } else { extent },
                sizing: dynamic.then_some(wire::Sizing {
                    capacity: 1,
                    unit_bytes: 2 << 20,
                    maximum: 4,
                }),
                ..Default::default()
            };
            let import = wire::Allocation {
                name: "peer-cache".into(),
                address: Some(address),
                alignment: 65536,
                nbytes: extent,
                memory: wire::Memory::Peer as i32,
                ..Default::default()
            };
            let cores: Vec<_> = [allocation, import]
                .into_iter()
                .map(|allocation| {
                    protobuf::decode(wire::BundleIndex {
                        architecture: vec![12, 0],
                        context: Some(Default::default()),
                        allocations: vec![allocation],
                        ..Default::default()
                    })
                    .unwrap()
                })
                .collect();
            let mut peers = vec![wire::PeerMemory {
                owner: 0,
                address,
                nbytes: extent,
                readers: vec![0, 1],
            }];
            validate_peer_memory(&cores, &peers).unwrap();
            assert_eq!(actual_peer_readers(&cores, &peers)[0][&address], [0, 1]);
            peers[0].nbytes /= 2;
            assert!(validate_peer_memory(&cores, &peers).is_err());
            peers[0].nbytes = extent;
            peers[0].readers.pop();
            assert!(validate_peer_memory(&cores, &peers).is_err());
            let owner_only = &cores[..1];
            validate_peer_memory(owner_only, &peers).unwrap();
            assert_eq!(actual_peer_readers(owner_only, &peers)[0][&address], [0]);
        }
    }

    #[test]
    fn copy_gate_policy_gates_pcie_kernel_peer_access_without_blocking_nvlink_or_single_rank() {
        // Single-host PCIe TP>=2 with kernel-only Memory::Peer access (no Node::Copy(Peer))
        // must enable CopyEngineGate and gate all peer-access graphs.
        assert_eq!(copy_gate_policy(4, false, false, true), (true, true));
        // Single-host PCIe TP>=2 with both Node::Copy(Peer) and kernel peer access.
        assert_eq!(copy_gate_policy(4, false, true, true), (true, true));
        // Single-host PCIe TP>=2 with no peer-touching graphs does not enable the gate.
        assert_eq!(copy_gate_policy(4, false, false, false), (true, false));
        // All-NVLink TP>=2 with SM kernel P2P (no Node::Copy(Peer)) skips PCIe gating.
        assert_eq!(copy_gate_policy(4, true, false, true), (false, false));
        // All-NVLink TP>=2 with explicit Node::Copy(Peer) still gates those copy graphs.
        assert_eq!(copy_gate_policy(4, true, true, true), (false, true));
        // Single-rank / multi-host RoCE rank does not enable PCIe peer-access gating.
        assert_eq!(copy_gate_policy(1, false, false, false), (false, false));
    }

    #[test]
    fn teardown_model_ranks_enforces_three_phase_cross_rank_barrier() {
        let events = std::cell::RefCell::new(Vec::new());
        let mut ranks = vec![0usize, 1, 2, 3];
        let ok = teardown_model_ranks(
            &mut ranks,
            |rank| {
                events.borrow_mut().push(format!("drain-{rank}"));
                true
            },
            || events.borrow_mut().push("host-subsystems".into()),
            |rank| {
                events.borrow_mut().push(format!("destroy-{rank}"));
                true
            },
            |rank| events.borrow_mut().push(format!("release-ctx-{rank}")),
        );
        assert!(ok);
        assert!(ranks.is_empty());
        assert_eq!(
            events.into_inner(),
            vec![
                "drain-3",
                "drain-2",
                "drain-1",
                "drain-0",
                "host-subsystems",
                "destroy-3",
                "destroy-2",
                "destroy-1",
                "destroy-0",
                "release-ctx-3",
                "release-ctx-2",
                "release-ctx-1",
                "release-ctx-0",
            ]
        );
    }

    #[test]
    fn teardown_model_ranks_drains_all_ranks_and_retains_resources_on_failed_drain() {
        let events = std::cell::RefCell::new(Vec::new());
        let mut ranks = vec![0usize, 1, 2, 3];
        let ok = teardown_model_ranks(
            &mut ranks,
            |rank| {
                events.borrow_mut().push(format!("drain-{rank}"));
                *rank != 2
            },
            || events.borrow_mut().push("host-subsystems".into()),
            |rank| {
                events.borrow_mut().push(format!("destroy-{rank}"));
                true
            },
            |rank| events.borrow_mut().push(format!("release-ctx-{rank}")),
        );
        assert!(!ok);
        assert_eq!(ranks, vec![0, 1, 2, 3]);
        // Every rank still attempts Phase 1 drain without short-circuiting, while Phases 2 and 3
        // are skipped so P2P Device memory, MappedHost mailboxes, and Engram/offload stay live.
        assert_eq!(
            events.into_inner(),
            vec!["drain-3", "drain-2", "drain-1", "drain-0"]
        );
    }
}

/// Verified identity of an authorized core, taken from signed metadata only.
///
/// Distribution uses this to place a core by its actual model, hardware, and
/// tensor-parallel deployment rather than by file names or unverified claims.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CoreIdentity {
    /// Signed model identity, e.g. `deepseek-v4.1-flash`.
    pub model: String,
    /// Signed hardware identity when the core records one.
    pub hardware: String,
    /// Selected deployment's tensor-parallel size.
    pub tensor_parallel: u32,
    /// Selected deployment's compute capabilities as `[major, minor]`.
    pub architecture: Vec<i32>,
    /// `true` when the core uses the payload format.
    pub payload_format: bool,
    /// Signed multi-host topology, when the core declares a cluster.
    pub cluster: Option<ClusterIdentity>,
}

/// Signed cluster topology of a prepared deployment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClusterIdentity {
    pub world: u32,
    pub export: String,
}

/// Identity of an authenticated legacy model index.
///
/// Only signed index fields are read: the contract's model id, the rank count as
/// the tensor-parallel size, and the first rank's compute capability. Legacy
/// cores carry no separate hardware identity, so the field stays empty rather
/// than borrowing the core identity string.
pub(crate) fn legacy_identity(
    index: &crate::runtime_core::protobuf::wire::ModelIndex,
) -> crate::Result<CoreIdentity> {
    let contract = index.contract.as_ref();
    let model = contract
        .map(|contract| contract.model_id.clone())
        .filter(|model| !model.is_empty())
        .ok_or_else(|| crate::Error::from("legacy core has no model identity"))?;
    let architecture = index
        .ranks
        .first()
        .map(|rank| rank.architecture.clone())
        .unwrap_or_default();
    // A copy holding one separately served rank of a multi-host core carries
    // only that rank's bundle, so the signed cluster world size is the deployment's
    // tensor-parallel size. Cores without a cluster keep the rank count.
    let tensor_parallel = match index.cluster.as_ref() {
        Some(cluster) if cluster.world != 0 => cluster.world,
        _ => u32::try_from(index.ranks.len())
            .map_err(|_| crate::Error::from("legacy core rank count overflow"))?,
    };
    Ok(CoreIdentity {
        model,
        hardware: String::new(),
        tensor_parallel,
        architecture,
        payload_format: false,
        cluster: index.cluster.as_ref().map(|cluster| ClusterIdentity {
            world: cluster.world,
            export: cluster.export_id.clone(),
        }),
    })
}

impl AuthorizedCore {
    /// The verified identity of this core's selected deployment.
    pub fn identity(&self) -> crate::Result<CoreIdentity> {
        match &self.kind {
            crate::runtime_core::protection::AuthorizedKind::Payload(core) => {
                let (model, hardware, tensor_parallel, architecture) = core.identity_parts()?;
                Ok(CoreIdentity {
                    model,
                    hardware,
                    tensor_parallel,
                    architecture,
                    payload_format: true,
                    cluster: core.cluster_identity(),
                })
            }
            crate::runtime_core::protection::AuthorizedKind::Legacy { index, .. } => {
                legacy_identity(index)
            }
        }
    }
}

#[cfg(test)]
mod identity_tests {
    use super::*;
    use crate::core::{PayloadId, container, export, schema::wire};
    use crate::runtime_core::Publisher;
    use ring::signature::{Ed25519KeyPair, KeyPair};

    fn published(
        dir: &std::path::Path,
        model: &str,
        hardware: &str,
        tp: u32,
    ) -> (Publisher, Vec<u8>) {
        let payload = b"identity payload".to_vec();
        let id = PayloadId::of(&payload);
        let raw = dir.join("weights.bin");
        std::fs::write(&raw, &payload).unwrap();
        let graph = dir.join("graph.bin");
        std::fs::write(&graph, b"graph-bytes").unwrap();
        let rng = ring::rand::SystemRandom::new();
        let pkcs8 = Ed25519KeyPair::generate_pkcs8(&rng).unwrap();
        let key = Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap();
        let public_key: [u8; 32] = key.public_key().as_ref().try_into().unwrap();
        let publisher = Publisher {
            name: "Identity".into(),
            namespace: "identity".into(),
            public_key,
            development: false,
        };
        let contract = crate::runtime_core::wire::ServingContract {
            model_id: model.into(),
            served_names: vec!["recipe-alias".into()],
            identity: format!("{model}-{hardware}"),
            max_sequence_tokens: 8,
            prefill_chunk_size: 1,
            pages: 1,
            state_rows: 1,
            page_tokens: 1,
            model_contract: Some(crate::runtime_core::wire::ModelContract {
                vocabulary: 8,
                graphs: vec![crate::runtime_core::wire::GraphContract {
                    graph: "decode".into(),
                    ..Default::default()
                }],
                ..Default::default()
            }),
            ..Default::default()
        };
        let rank = wire::RankBody {
            rank: 0,
            deployment_id: format!("{hardware}-tp{tp}"),
            context: Some(Default::default()),
            allocations: vec![wire::Allocation {
                name: "device-0".into(),
                nbytes: payload.len() as u64,
                alignment: 4096,
                ..Default::default()
            }],
            initializers: vec![wire::Initializer {
                allocation: "device-0".into(),
                destination_offset: 0,
                source: Some(wire::PayloadUse {
                    slice: Some(wire::PayloadSlice {
                        payload_id: id.as_bytes().to_vec(),
                        offset: 0,
                        nbytes: payload.len() as u64,
                    }),
                    role: wire::PayloadRole::Weights as i32,
                }),
            }],
            graphs: vec![wire::Graph {
                name: "decode".into(),
                resource: 0,
                node_count: 1,
                ..Default::default()
            }],
            ..Default::default()
        };
        let request = export::PublishRequest {
            core: wire::CoreBody {
                model_identity: model.into(),
                hardware_identity: hardware.into(),
                frontend: Some(crate::runtime_core::wire::FrontendSettings::default()),
                sampling_defaults: Some(
                    crate::runtime_core::wire::DefaultSamplingParameters::default(),
                ),
                publisher: Some(wire::PublisherMetadata {
                    namespace: "identity".into(),
                    official_source: "https://huggingface.co/identity/model".into(),
                    ..Default::default()
                }),
                ..Default::default()
            },
            payloads: vec![],
            deployments: vec![export::PublishDeployment {
                payloads: vec![],
                body: wire::DeploymentBody {
                    deployment_id: format!("{hardware}-tp{tp}"),
                    architecture: vec![12, 0],
                    tensor_parallel: tp,
                    contract: Some(contract),
                    ..Default::default()
                },
                ranks: (0..tp)
                    .map(|index| export::PublishRank {
                        body: wire::RankBody {
                            rank: index,
                            ..rank.clone()
                        },
                        payloads: if index == 0 {
                            vec![export::PublishPayload {
                                role: wire::PayloadRole::Weights,
                                relative: "weights/layer-000.safetensors".into(),
                                tensor: Some(container::COMPANION_TENSOR.into()),
                                source: container::Slice::new(
                                    std::sync::Arc::new(std::fs::File::open(&raw).unwrap()),
                                    0,
                                    payload.len() as u64,
                                )
                                .unwrap(),
                                id,
                            }]
                        } else {
                            Vec::new()
                        },
                        resources: vec![export::PublishResource {
                            kind: wire::ExecutableKind::Graph,
                            path: graph.clone(),
                            nbytes: 11,
                        }],
                    })
                    .collect(),
            }],
            core_id: [21u8; 32],
            public_key,
            accepted: "identity".into(),
            no_weights: false,
        };
        export::publish(&request, &key, export::Destination::Directory(dir)).unwrap();
        let metadata = crate::core::reader::Metadata::open(dir).unwrap();
        (publisher, metadata.envelope)
    }

    #[test]
    fn legacy_identity_reads_the_signed_index_fields() {
        let mut index = crate::runtime_core::protobuf::wire::ModelIndex {
            version: 4,
            ..Default::default()
        };
        index.contract = Some(crate::runtime_core::wire::ServingContract {
            model_id: "qwen3.8-flash".into(),
            identity: "core-identity".into(),
            ..Default::default()
        });
        for (architecture, rank) in [(vec![12, 0], 0u32), (vec![12, 0], 1)] {
            let mut bundle = crate::runtime_core::protobuf::wire::BundleIndex::default();
            bundle.architecture = architecture;
            bundle.execution = None;
            index.ranks.push(bundle);
            let _ = rank;
        }
        // Architecture is recorded per rank's bundle header in the index itself.
        let identity = legacy_identity(&index).unwrap();
        assert_eq!(identity.model, "qwen3.8-flash");
        assert!(!identity.payload_format);
        assert_eq!(identity.tensor_parallel, 2);
        assert!(
            identity.hardware.is_empty(),
            "legacy has no hardware identity"
        );

        // A separately served rank of a multi-host legacy core holds one rank
        // bundle; the signed cluster world size is the deployment's TP.
        let mut single = index.clone();
        single.ranks.truncate(1);
        single.cluster = Some(crate::runtime_core::protobuf::wire::Cluster {
            world: 4,
            export_id: "cluster".into(),
        });
        let identity = legacy_identity(&single).unwrap();
        assert_eq!(identity.tensor_parallel, 4, "single-host copy reported 1");

        // A legacy index without a signed contract model id is rejected, never guessed.
        index.contract = None;
        assert!(legacy_identity(&index).is_err());
    }

    #[test]
    fn payload_identity_comes_from_signed_metadata() {
        let scratch = std::env::temp_dir().join(format!("helios-identity-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&scratch);
        std::fs::create_dir_all(&scratch).unwrap();
        let (publisher, _envelope) = published(&scratch, "deepseek-v4.1-flash", "gb202", 2);
        let verified = crate::runtime_core::VerifiedCore::open(
            &scratch,
            std::slice::from_ref(&publisher),
            None,
        )
        .unwrap();
        let authorized = verified.authorize("identity", false).unwrap();
        assert_eq!(authorized.model_names().unwrap(), vec!["deepseek-v4.1-flash", "recipe-alias"]);
        let identity = authorized.identity().unwrap();
        assert_eq!(identity.model, "deepseek-v4.1-flash");
        assert_eq!(identity.hardware, "gb202");
        assert_eq!(identity.tensor_parallel, 2);
        assert_eq!(identity.architecture, vec![12, 0]);
        assert!(identity.payload_format);

        // A single served rank of a multi-host deployment still reports the full
        // deployment TP, both before and after authorization.
        let single = crate::runtime_core::VerifiedCore::open(
            &scratch,
            std::slice::from_ref(&publisher),
            Some(1),
        )
        .unwrap();
        let before = single.identity().unwrap();
        assert_eq!(before.model, "deepseek-v4.1-flash");
        assert_eq!(before.tensor_parallel, 2);
        assert!(before.cluster.is_none());
        let single = single.authorize("identity", false).unwrap();
        let after = single.identity().unwrap();
        assert_eq!(after.tensor_parallel, 2);
        assert_eq!(
            after,
            CoreIdentity {
                cluster: None,
                ..before
            }
        );
        let _ = std::fs::remove_dir_all(&scratch);
    }

    #[test]
    fn persistent_worker_topology_rejects_multi_rank_and_cluster_cores() {
        let worker_core = || Core {
            resources: std::collections::HashMap::new(),
            events: vec![],
            architecture: [10, 3],
            allocations: vec![],
            modules: vec![],
            functions: vec![],
            graphs: vec![],
            reservations: vec![],
            execution: Some(protobuf::wire::Execution {
                persistent_workers: vec![protobuf::wire::PersistentWorker {
                    worker_sm_count: 8,
                    graph: "worker_loop".into(),
                    stop_flag: Some(protobuf::wire::Reference {
                        allocation: "worker_ctrl".into(),
                        offset: 0,
                    }),
                    metrics: None,
                    metrics_count: 0,
                }],
                ..Default::default()
            }),
            context: super::super::format::Context::default(),
        };
        let plain_core = || Core {
            execution: Some(protobuf::wire::Execution::default()),
            ..worker_core()
        };
        let cluster = ClusterRank {
            world: 2,
            rank: 0,
            export_id: "cluster-export".into(),
        };

        validate_persistent_worker_topology(&[worker_core()], None).unwrap();
        validate_persistent_worker_topology(&[plain_core(), plain_core()], None).unwrap();
        validate_persistent_worker_topology(&[plain_core()], Some(&cluster)).unwrap();

        let multi_err = validate_persistent_worker_topology(&[worker_core(), worker_core()], None)
            .unwrap_err()
            .to_string();
        assert!(multi_err.contains("single-rank"), "{multi_err}");

        let cluster_err = validate_persistent_worker_topology(&[worker_core()], Some(&cluster))
            .unwrap_err()
            .to_string();
        assert!(cluster_err.contains("single-rank"), "{cluster_err}");
    }

    #[test]
    fn parse_ergo_sensitivity_and_format_route_log_roundtrip() {
        let json = r#"{"layers":{"1":[0.25, 0.5], "63":[1.75]}}"#;
        let parsed = parse_ergo_sensitivity_bytes(json.as_bytes()).unwrap();
        assert_eq!(parsed.len(), ERGO_TABLE_ELEMS);
        assert!((parsed[0] - 0.25).abs() < 1e-6);
        assert!((parsed[1] - 0.5).abs() < 1e-6);
        assert!((parsed[62 * ERGO_NUM_EXPERTS] - 1.75).abs() < 1e-6);

        let mut raw_bin = Vec::with_capacity(ERGO_TABLE_BYTES);
        for &v in &parsed {
            raw_bin.extend_from_slice(&v.to_le_bytes());
        }
        let reparsed = parse_ergo_sensitivity_bytes(&raw_bin).unwrap();
        assert_eq!(parsed, reparsed);

        let mut merged = vec![0u64; ERGO_TABLE_ELEMS];
        merged[5] = 42;
        merged[62 * ERGO_NUM_EXPERTS + 255] = 99;
        let rendered = format_ergo_route_log_json(&merged, 4);
        let val: serde_json::Value = serde_json::from_str(&rendered).unwrap();
        assert_eq!(val["format"], "ergo-route-log-v1");
        assert_eq!(val["world_size"], 4);
        assert_eq!(val["total_routes"], 141);
        assert_eq!(val["layers"]["1"][5], 42);
        assert_eq!(val["layers"]["63"][255], 99);
    }
}
