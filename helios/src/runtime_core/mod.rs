/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Native ownership and reconstruction of prepared CUDA graph cores.

mod archive;
mod cache_memory;
#[cfg(test)]
mod cooperative_tests;
mod describe;
pub use describe::InspectionOptions;
pub mod address_space;
mod device_memory;
pub mod driver;
mod elastic;
mod engram;
#[cfg(test)]
mod event_tests;
mod format;
#[cfg(any(windows, test))]
mod host;
mod limits;
mod metadata;
#[cfg(test)]
mod node_priority_tests;
#[cfg(test)]
mod programmatic_edge_tests;
pub use metadata::{unverified_metadata, unverified_metadata_selected};
mod memory;
mod model;
mod payload;
mod peer_access;
mod persistent_worker;
pub use persistent_worker::WorkerState;
pub mod preparation;
mod protection;
mod protobuf;
pub use protobuf::wire;
pub use preparation::{
    PREPARATION_MANIFEST_VERSION, compatible_for_combine, compatible_for_weight_reuse,
    from_legacy_rebuild_manifest, resolve_preparation, validate_preparation_manifest,
};
pub fn validate_sampling_defaults(value: &wire::DefaultSamplingParameters) -> crate::Result<()> {
    protobuf::sampling_defaults(value.clone()).map(|_| ())
}
pub fn validate_core_parameters(value: &wire::ModelContract) -> crate::Result<()> {
    protobuf::validate_core_parameters(value)
}
pub const WIRE_DESCRIPTOR: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/runtime_core_descriptor.bin"));
mod publishers;
pub fn embedded_publishers() -> Result<Vec<Publisher>> {
    publishers::embedded()
}
#[cfg(any(test, feature = "test-tools"))]
pub mod test_support;
pub use protection::{
    AuthorizedCore, CoreClaim, CoreLicense, PayloadAuthorizedCore, PayloadSource,
    PayloadVerifiedCore, Publisher, VerifiedCore, verify_core_metadata,
};
use std::path::Path;
mod selection;
mod serving;
#[cfg(test)]
mod shared_memory_tests;
pub use archive::{
    CoreFile, LegacyHeader, LegacyLayout, MAX_LEGACY_HEADER, MAX_LEGACY_INDEX, MAX_LEGACY_PAYLOAD,
    core_companions, is_snapshot_blob_name, read_legacy_header, validate_companion_filename,
};
pub use limits::{KvCacheLimit, MemoryLimit};
pub use model::{
    CacheAgreement, ClusterRank, NativeModel, RankNeeds, RoceSpec, core_cluster, rank_needs,
    rank_ranges, reserve_bytes,
};
pub use selection::LoadOptions;

use std::collections::{HashMap, HashSet};
use std::ffi::CString;
use std::ptr::{null, null_mut};
use std::sync::{
    Arc,
    atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering},
};

const ERGO_CPU_MOE_MAILBOX_NAME: &str = "ergo_cpu_moe_mailbox";
const ERGO_CPU_MOE_HOT_MASKS_NAME: &str = "ergo_cpu_moe_hot_masks";
#[allow(dead_code)]
const ERGO_CPU_MOE_MAGIC: u32 = 0x4543_5055; // "ECPU"
#[allow(dead_code)]
const ERGO_CPU_MOE_VERSION: u32 = 3;
#[allow(dead_code)]
const ERGO_CPU_MOE_HIDDEN: u32 = 8192;
#[allow(dead_code)]
const ERGO_CPU_MOE_MAX_TOKENS: u32 = 128;
#[allow(dead_code)]
const ERGO_CPU_MOE_MAX_ROUTES: u32 = 1024;
#[allow(dead_code)]
const ERGO_CPU_MOE_DEFAULT_TIMEOUT_NS: u64 = 250_000_000; // 250 ms (M5)
#[allow(dead_code)]
const ERGO_CPU_MOE_OFF_ABANDONED_SEQ: usize = 48;
#[allow(dead_code)]
const ERGO_CPU_MOE_OFF_REQ: usize = 64;
#[allow(dead_code)]
const ERGO_CPU_MOE_OFF_READY: usize = 128;
#[allow(dead_code)]
const ERGO_CPU_MOE_OFF_STATS: usize = 192;
#[allow(dead_code)]
const ERGO_CPU_MOE_OFF_RUNTIME_CFG: usize = 256;
#[allow(dead_code)]
const ERGO_CPU_MOE_RUNTIME_CFG_MAGIC: u32 = 0x4F56_4631; // "OVF1"
#[allow(dead_code)]
const ERGO_CPU_MOE_DAEMON_ATTACHED: u32 = 1;

/// Live count of EP ranks currently attached & enabled on the CPU-MoE sidecar.
/// Read by `scheduler::elastic` so Elastic VMM picks CPU-offload priors only when actually attached.
static ERGO_CPU_MOE_ATTACHED_RANKS: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

#[allow(dead_code)]
pub(crate) fn ergo_cpu_moe_is_attached() -> bool {
    ERGO_CPU_MOE_ATTACHED_RANKS.load(Ordering::Acquire) > 0
}

/// Generate a fresh, non-zero per-load session ID (P3: mixes atomic generation counter so
/// in-process reloads never reuse a session ID and wedge `REQUIRE_ATTACH=1`).
#[allow(dead_code)]
fn ergo_cpu_moe_session_id() -> u64 {
    static SESSION_GEN: AtomicU64 = AtomicU64::new(0);
    let seq_gen = SESSION_GEN.fetch_add(1, Ordering::Relaxed) + 1;
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(1);
    let pid = u64::from(std::process::id());
    let id = nanos
        ^ pid.rotate_left(32)
        ^ seq_gen.wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ 0x9E37_79B9_7F4A_7C15;
    if id == 0 { 1 } else { id }
}

pub(super) fn env_nonempty(key: &str) -> Option<String> {
    std::env::var(key).ok().and_then(|v| {
        let t = v.trim();
        if t.is_empty() { None } else { Some(t.to_owned()) }
    })
}

#[allow(dead_code)]
fn env_f32_or(key: &str, default: f32) -> f32 {
    env_nonempty(key)
        .and_then(|v| v.parse::<f32>().ok())
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(default)
}

#[allow(dead_code)]
fn env_u32_or(key: &str, default: u32) -> u32 {
    env_nonempty(key)
        .and_then(|v| v.parse::<u32>().ok())
        .unwrap_or(default)
}

#[allow(dead_code)]
fn env_flag_enabled(key: &str) -> bool {
    env_nonempty(key).is_some_and(|v| {
        !matches!(
            v.to_ascii_lowercase().as_str(),
            "0" | "false" | "no" | "off"
        )
    })
}

/// Parse `FLARE_ERGO_CPU_MOE_FORCE_COLD` specs like `"5:206"`, `"L05/E206"`, or `"5:206,12:7"`
/// into `(layer_idx_0based, global_expert_id)` pairs (layer 1..=63 -> 0..63, expert 0..256).
#[allow(dead_code)]
fn parse_ergo_force_cold_spec(raw: &str) -> Result<Vec<(usize, usize)>> {
    let mut out = Vec::new();
    for item in raw.split(|c: char| c == ',' || c == ';' || c.is_whitespace()) {
        let tok = item.trim();
        if tok.is_empty() {
            continue;
        }
        let (l_raw, e_raw) = tok
            .split_once(':')
            .or_else(|| tok.split_once('/'))
            .ok_or_else(|| {
                invalid(format!(
                    "invalid FLARE_ERGO_CPU_MOE_FORCE_COLD entry {tok:?}; expected 'layer:expert' (e.g. '5:206' or 'L05/E206')"
                ))
            })?;
        let l_str = l_raw.trim().trim_start_matches(['L', 'l']);
        let e_str = e_raw.trim().trim_start_matches(['E', 'e']);
        let layer_1b: usize = l_str.parse().map_err(|_| {
            invalid(format!(
                "invalid layer in FLARE_ERGO_CPU_MOE_FORCE_COLD entry {tok:?}"
            ))
        })?;
        let expert: usize = e_str.parse().map_err(|_| {
            invalid(format!(
                "invalid expert in FLARE_ERGO_CPU_MOE_FORCE_COLD entry {tok:?}"
            ))
        })?;
        if !(1..=63).contains(&layer_1b) || expert >= 256 {
            return Err(invalid(format!(
                "out-of-range FLARE_ERGO_CPU_MOE_FORCE_COLD entry {tok:?} (layer must be 1..=63, expert 0..255)"
            )));
        }
        out.push((layer_1b - 1, expert));
    }
    Ok(out)
}

/// Initialize the 4 KiB shared `ergo_cpu_moe_hot_masks` page:
///   - bytes `[0..2048)`    : live peer hot bitmasks `u64[63][4]`, initialized `0xFF` (all-hot before Step 1)
///   - bytes `[2048..4096)` : static force-cold bitmasks `u64[63][4]` from `FLARE_ERGO_CPU_MOE_FORCE_COLD`
#[allow(dead_code)]
unsafe fn init_ergo_cpu_moe_hot_masks(
    base: *mut u8,
    nbytes: usize,
    rank: usize,
    force_cold_env: Option<&str>,
) -> Result<()> {
    if base.is_null() || nbytes < 4096 {
        return Ok(());
    }
    let pairs = match force_cold_env {
        Some(raw) if !raw.trim().is_empty() => parse_ergo_force_cold_spec(raw)?,
        _ => Vec::new(),
    };
    unsafe {
        std::ptr::write_bytes(base, 0xFF, 2048);
        std::ptr::write_bytes(base.add(2048), 0x00, nbytes - 2048);
        for &(layer0, ge) in &pairs {
            let rk = ge >> 6;
            let le = ge & 63;
            let off = 2048 + (layer0 * 4 + rk) * 8;
            let cur = std::ptr::read_unaligned(base.add(off) as *const u64);
            std::ptr::write_unaligned(base.add(off) as *mut u64, cur | (1u64 << le));
        }
    }
    if rank == 0 && !pairs.is_empty() {
        let labels: Vec<String> = pairs
            .iter()
            .map(|(l0, ge)| format!("L{:02}/E{:03}", l0 + 1, ge))
            .collect();
        eprintln!(
            "[helios] ergo-cpu-moe force-cold MXFP4 experts ({}): {}",
            labels.len(),
            labels.join(", ")
        );
    }
    Ok(())
}

/// Per-rank watchdog state for B1 attach handshake, timeout/error telemetry, dead-daemon early
/// disable (>50ms stale heartbeat), and automatic re-arm.
#[allow(dead_code)]
struct ErgoCpuMoeWatchdogState {
    rank: usize,
    session_id: u64,
    armed_once: bool,
    counted_attached: bool,
    last_hb_at_disable: u64,
    last_seen_hb: u64,
    hb_stale_since: Option<std::time::Instant>,
    was_disabled: bool,
    last_timeouts: u32,
    last_errors: u32,
    error_log_count: u32,
    last_error_log_at: Option<std::time::Instant>,
    consecutive_errors: u32,
}

#[allow(dead_code)]
impl ErgoCpuMoeWatchdogState {
    fn new(rank: usize, session_id: u64) -> Self {
        Self {
            rank,
            session_id,
            armed_once: false,
            counted_attached: false,
            last_hb_at_disable: 0,
            last_seen_hb: 0,
            hb_stale_since: None,
            was_disabled: true,
            last_timeouts: 0,
            last_errors: 0,
            error_log_count: 0,
            last_error_log_at: None,
            consecutive_errors: 0,
        }
    }

    fn set_attached_metric(&mut self, attached: bool) {
        if attached && !self.counted_attached {
            self.counted_attached = true;
            ERGO_CPU_MOE_ATTACHED_RANKS.fetch_add(1, Ordering::AcqRel);
        } else if !attached && self.counted_attached {
            self.counted_attached = false;
            let _ = ERGO_CPU_MOE_ATTACHED_RANKS.fetch_update(
                Ordering::AcqRel,
                Ordering::Acquire,
                |cur| Some(cur.saturating_sub(1)),
            );
        }
    }

    /// Single poll tick over the mapped 4 KiB header of `ergo_cpu_moe_mailbox`.
    /// Returns `true` iff this tick transitioned `ctrl.enabled` from 0 -> 1.
    unsafe fn poll_once(&mut self, base: *mut u8) -> bool {
        unsafe {
            let enabled_atom = &*(base.add(8) as *const AtomicU32);
            let req_seq_atom = &*(base.add(ERGO_CPU_MOE_OFF_REQ) as *const AtomicU64);
            let ready_seq_atom = &*(base.add(ERGO_CPU_MOE_OFF_READY) as *const AtomicU64);
            let stats = base.add(ERGO_CPU_MOE_OFF_STATS);
            let attached_sid = (&*(stats.add(0) as *const AtomicU64)).load(Ordering::Acquire);
            let hb_ns = (&*(stats.add(8) as *const AtomicU64)).load(Ordering::Acquire);
            let timeouts = (&*(stats.add(24) as *const AtomicU32)).load(Ordering::Acquire);
            let errors = (&*(stats.add(28) as *const AtomicU32)).load(Ordering::Acquire);
            let rearm_atom = &*(stats.add(32) as *const AtomicU32);
            let daemon_state = (&*(stats.add(36) as *const AtomicU32)).load(Ordering::Acquire);

            if timeouts > self.last_timeouts {
                eprintln!(
                    "[helios] WARN: ergo-cpu-moe rank {} GPU wait timed out (timeouts={}, errors={}); \
                     running GPU PCIe fallback until daemon heartbeat advances and catches up",
                    self.rank, timeouts, errors
                );
                self.last_timeouts = timeouts;
            }
            if errors > self.last_errors {
                let delta = errors - self.last_errors;
                self.consecutive_errors = self.consecutive_errors.saturating_add(delta);
                self.last_errors = errors;
                self.error_log_count = self.error_log_count.saturating_add(1);
                let now = std::time::Instant::now();
                let should_log = self.error_log_count <= 3
                    || self.last_error_log_at
                        .is_none_or(|t| now.duration_since(t) >= std::time::Duration::from_secs(5));
                if should_log {
                    eprintln!(
                        "[helios] WARN: ergo-cpu-moe rank {} daemon reported error status (errors={}, consecutive={}); \
                         GPU took per-layer PCIe fallback",
                        self.rank, errors, self.consecutive_errors
                    );
                    self.last_error_log_at = Some(now);
                }
                // P3: Disable rank after 16 consecutive daemon errors to stop persistent spam/fallback churn.
                if self.consecutive_errors >= 16 && enabled_atom.load(Ordering::Acquire) != 0 {
                    enabled_atom.store(0, Ordering::Release);
                    self.was_disabled = true;
                    self.last_hb_at_disable = hb_ns;
                    self.set_attached_metric(false);
                    eprintln!(
                        "[helios] WARN: ergo-cpu-moe rank {} disabled after {} consecutive daemon errors; \
                         serving via GPU PCIe fallback",
                        self.rank, self.consecutive_errors
                    );
                }
            } else {
                self.consecutive_errors = 0;
            }

            let cur_enabled = enabled_atom.load(Ordering::Acquire);
            if cur_enabled != 0 {
                self.was_disabled = false;
                self.armed_once = true;
                self.set_attached_metric(true);
                // P3: Proactively disable if daemon detached or heartbeat went stale > 50 ms so
                // a crashed sidecar never stalls the next cold layer for a full 250 ms timeout!
                let now = std::time::Instant::now();
                if hb_ns != self.last_seen_hb {
                    self.last_seen_hb = hb_ns;
                    self.hb_stale_since = Some(now);
                } else {
                    let stale_since = *self.hb_stale_since.get_or_insert(now);
                    let detached = attached_sid != self.session_id
                        || daemon_state != ERGO_CPU_MOE_DAEMON_ATTACHED;
                    if detached
                        || now.duration_since(stale_since) >= std::time::Duration::from_millis(50)
                    {
                        enabled_atom.store(0, Ordering::Release);
                        self.was_disabled = true;
                        self.last_hb_at_disable = hb_ns;
                        self.hb_stale_since = None;
                        self.set_attached_metric(false);
                        eprintln!(
                            "[helios] WARN: ergo-cpu-moe rank {} daemon heartbeat stale/detached (state={}); \
                             proactively disabled to avoid 250ms GPU wait stall",
                            self.rank, daemon_state
                        );
                    }
                }
                return false;
            }

            self.set_attached_metric(false);
            self.hb_stale_since = None;
            if !self.was_disabled {
                self.was_disabled = true;
                self.last_hb_at_disable = hb_ns;
                return false;
            }

            if attached_sid == self.session_id
                && daemon_state == ERGO_CPU_MOE_DAEMON_ATTACHED
                && hb_ns > self.last_hb_at_disable
            {
                let req_seq = req_seq_atom.load(Ordering::Acquire);
                let ready_seq = ready_seq_atom.load(Ordering::Acquire);
                if ready_seq >= req_seq {
                    let rearms = if self.armed_once {
                        rearm_atom.fetch_add(1, Ordering::AcqRel) + 1
                    } else {
                        rearm_atom.load(Ordering::Acquire)
                    };
                    enabled_atom.store(1, Ordering::Release);
                    self.was_disabled = false;
                    self.armed_once = true;
                    self.last_seen_hb = hb_ns;
                    self.hb_stale_since = Some(std::time::Instant::now());
                    self.consecutive_errors = 0;
                    self.set_attached_metric(true);
                    eprintln!(
                        "[helios] ergo-cpu-moe rank {} {} (session=0x{:016x}, seq={}, timeouts={}, errors={}, rearms={})",
                        self.rank,
                        if rearms > 0 { "re-armed" } else { "attached & enabled" },
                        self.session_id,
                        ready_seq,
                        timeouts,
                        errors,
                        rearms
                    );
                    return true;
                }
            }
            false
        }
    }
}

#[allow(dead_code)]
struct ErgoCpuMoeWatchdog {
    stop: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

#[allow(dead_code)]
impl ErgoCpuMoeWatchdog {
    fn spawn(base: usize, rank: usize, session_id: u64, initial_state: ErgoCpuMoeWatchdogState) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = stop.clone();
        let mut st = initial_state;
        let handle = std::thread::Builder::new()
            .name(format!("ergo-cpu-moe-wd-{rank}"))
            .spawn(move || {
                let mut warn_ticks: u32 = 0;
                while !stop_bg.load(Ordering::Acquire) {
                    std::thread::sleep(std::time::Duration::from_millis(25));
                    if stop_bg.load(Ordering::Acquire) {
                        break;
                    }
                    unsafe {
                        let _ = st.poll_once(base as *mut u8);
                    }
                    if st.was_disabled && !st.armed_once {
                        warn_ticks += 1;
                        if warn_ticks % 200 == 0 {
                            eprintln!(
                                "[helios] WARN: ergo-cpu-moe rank {} still waiting for daemon attach (session=0x{:016x}); \
                                 serving via GPU PCIe fallback",
                                rank, session_id
                            );
                        }
                    }
                }
                st.set_attached_metric(false);
            })
            .ok();
        Self { stop, handle }
    }

    fn stop_and_join(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

/// Initialize the Ergo hybrid CPU-MoE mailbox header (cache line 0) and runtime config
/// (cache line 4) after the backing region has been zeroed, perform B1 attach handshake,
/// and return an active watchdog when `cpu_shm_active` is true.
#[allow(dead_code)]
unsafe fn init_ergo_cpu_moe_mailbox(
    base: *mut u8,
    nbytes: usize,
    rank: usize,
    cpu_shm_active: bool,
) -> Option<ErgoCpuMoeWatchdog> {
    if base.is_null() || nbytes < 4096 {
        return None;
    }
    unsafe {
        std::ptr::write_bytes(base, 0, 4096);
        let cfg = base.add(ERGO_CPU_MOE_OFF_RUNTIME_CFG);
        let ovf_enabled = env_flag_enabled("FLARE_ERGO_CPU_MOE_OVERFLOW");
        let ovf_max = if ovf_enabled {
            env_u32_or("FLARE_ERGO_CPU_MOE_OVERFLOW_MAX", 4).min(16)
        } else {
            0
        };
        let a_gpu = env_f32_or("FLARE_ERGO_CPU_MOE_A_GPU", 20.2);
        let b_gpu = env_f32_or("FLARE_ERGO_CPU_MOE_B_GPU", 1.2);
        let a_cpu = env_f32_or("FLARE_ERGO_CPU_MOE_A_CPU", 60.0);
        let b_cpu = env_f32_or("FLARE_ERGO_CPU_MOE_B_CPU", 2.5);
        let sync_us = env_f32_or("FLARE_ERGO_CPU_MOE_SYNC_US", 20.0);
        let use_sens: u32 = u32::from(env_nonempty("FLARE_ERGO_CPU_MOE_SENSITIVITY_FILE").is_some());
        let route_log: u32 = u32::from(env_nonempty("FLARE_ERGO_ROUTE_LOG").is_some());

        std::ptr::write_unaligned(cfg.add(0) as *mut u32, ERGO_CPU_MOE_RUNTIME_CFG_MAGIC);
        std::ptr::write_unaligned(cfg.add(4) as *mut u32, ovf_max);
        std::ptr::write_unaligned(cfg.add(8) as *mut f32, a_gpu);
        std::ptr::write_unaligned(cfg.add(12) as *mut f32, b_gpu);
        std::ptr::write_unaligned(cfg.add(16) as *mut f32, a_cpu);
        std::ptr::write_unaligned(cfg.add(20) as *mut f32, b_cpu);
        std::ptr::write_unaligned(cfg.add(24) as *mut f32, sync_us);
        std::ptr::write_unaligned(cfg.add(28) as *mut u32, use_sens);
        std::ptr::write_unaligned(cfg.add(32) as *mut u32, route_log);

        if cpu_shm_active {
            let world_size = env_u32_or("FLARE_ERGO_CPU_MOE_WORLD_SIZE", 4);
            let timeout_ns = env_nonempty("FLARE_ERGO_CPU_MOE_TIMEOUT_MS")
                .and_then(|v| v.parse::<u64>().ok())
                .map(|ms| ms.saturating_mul(1_000_000))
                .unwrap_or(ERGO_CPU_MOE_DEFAULT_TIMEOUT_NS);
            let session_id = ergo_cpu_moe_session_id();
            let require_attach = env_flag_enabled("FLARE_ERGO_CPU_MOE_REQUIRE_ATTACH");

            std::ptr::write_unaligned(base.add(4) as *mut u32, ERGO_CPU_MOE_VERSION);
            (&*(base.add(8) as *const AtomicU32)).store(0, Ordering::Relaxed);
            std::ptr::write_unaligned(base.add(12) as *mut u32, rank as u32);
            std::ptr::write_unaligned(base.add(16) as *mut u32, world_size);
            std::ptr::write_unaligned(base.add(20) as *mut u32, ERGO_CPU_MOE_HIDDEN);
            std::ptr::write_unaligned(base.add(24) as *mut u32, ERGO_CPU_MOE_MAX_TOKENS);
            std::ptr::write_unaligned(base.add(28) as *mut u32, ERGO_CPU_MOE_MAX_ROUTES);
            std::ptr::write_unaligned(base.add(40) as *mut u64, timeout_ns);
            (&*(base.add(32) as *const AtomicU64)).store(session_id, Ordering::Release);
            (&*(base.add(0) as *const AtomicU32)).store(ERGO_CPU_MOE_MAGIC, Ordering::Release);

            let mut wd_state = ErgoCpuMoeWatchdogState::new(rank, session_id);
            let start = std::time::Instant::now();
            let mut last_log = start;
            let mut attached = false;
            loop {
                if wd_state.poll_once(base) {
                    attached = true;
                    break;
                }
                if !require_attach && start.elapsed() >= std::time::Duration::from_millis(250) {
                    break;
                }
                if require_attach && last_log.elapsed() >= std::time::Duration::from_secs(2) {
                    eprintln!(
                        "[helios] FLARE_ERGO_CPU_MOE_REQUIRE_ATTACH=1: waiting for ergo-cpu-moe daemon to attach rank {} (session=0x{:016x})...",
                        rank, session_id
                    );
                    last_log = std::time::Instant::now();
                }
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            if !attached {
                eprintln!(
                    "[helios] WARN: ergo-cpu-moe daemon not yet attached on rank {} after 250ms (session=0x{:016x}); \
                     running GPU PCIe fallback and polling in background until daemon attaches",
                    rank, session_id
                );
            }
            return Some(ErgoCpuMoeWatchdog::spawn(base as usize, rank, session_id, wd_state));
        }
        None
    }
}

#[allow(dead_code)]
pub(super) unsafe fn disable_ergo_cpu_moe_mailbox(base: *mut u8, nbytes: usize) {
    if base.is_null() || nbytes < 64 {
        return;
    }
    unsafe {
        if std::ptr::read_unaligned(base as *const u32) == ERGO_CPU_MOE_MAGIC {
            let enabled_ptr = &*(base.add(8) as *const AtomicU32);
            enabled_ptr.store(0, Ordering::Release);
        }
    }
}

use crate::{
    BufferSpan, GraphBundle, Result,
    startup::{Phase, StartupProgress},
};
use driver::{
    AllocationProperties, CopyEndpoint, CopyParams, Driver, Handle, KernelParams, Location,
    MemsetParams, TensorMap,
};
use format::{Blob, Core, Memory, Node, Reference, Relocation, RelocationKind, invalid};

struct Storage {
    base: u64,
    address: u64,
    nbytes: usize,
    memory: Memory,
    fixed: bool,
    mappings: Vec<(u64, usize)>,
}

/// Owns a CUDA context and every allocation, module, and graph loaded into it.
/// Borrowed handles remain valid until this owner is dropped, after replay drains.
pub struct NativeResources {
    driver: Arc<Driver>,
    context: Handle,
    primary_context: bool,
    device: i32,
    rank: usize,
    // Allocation base -> (local rank, CUDA device) readers, including the owner.
    peer_readers: HashMap<u64, Vec<(usize, i32)>>,
    allocations: HashMap<String, Storage>,
    modules: Vec<Handle>,
    functions: HashMap<usize, Handle>,
    templates: Vec<Handle>,
    executables: Vec<Handle>,
    names: Vec<String>,
    /// Graphs containing at least one Copy Engine `Node::Copy` with a `Memory::Peer` endpoint.
    peer_copy_graphs: Vec<bool>,
    /// Graphs referencing `Memory::Peer` through any copy, memset, kernel argument/attribute,
    /// indirect peer-pointer table allocation, or module global.
    peer_access_graphs: Vec<bool>,
    /// True on single-host PCIe multi-rank deployments where all peer-access graphs must
    /// serialize against host prefix-cache Copy Engine batches.
    gate_peer_access: bool,
    /// Allocations whose stored payload bytes contain an address inside a `Memory::Peer` range.
    peer_table_allocations: HashSet<String>,
    /// Transitive closure of `Memory::Peer` and peer-pointer-table allocations, computed in
    /// `prepare_kernels` and consumed in `prepare_graphs`.
    peer_refs: Option<(HashSet<String>, Vec<(u64, u64)>)>,
    /// Loaded CUDA modules whose globals reference `Memory::Peer` storage.
    peer_modules: HashSet<String>,
    reservations: Vec<(u64, usize)>,
    execution: Option<protobuf::wire::Execution>,
    // An integrated GPU (GB10) registers host memory without pinning it.
    integrated: bool,
    events: HashMap<String, Handle>,
    cache: Option<flare_selene::CacheGeometry>,
    elastic_handles: Vec<elastic::ElasticPhysicalHandle>,
    elastic: Option<crate::execution::ElasticManifest>,
    #[cfg(windows)]
    host_mappings: Vec<(u64, usize)>,
    green_partition: Option<persistent_worker::GreenContextPartition>,
    persistent_worker: Option<Arc<persistent_worker::PersistentWorkerRuntime>>,
    #[allow(dead_code)]
    cpu_moe_watchdog: Option<ErgoCpuMoeWatchdog>,
}

// SAFETY: CUDA contexts may move between threads. Resource operations bind the
// owning context, and mutable ownership serializes loading and destruction.
unsafe impl Send for NativeResources {}

pub(super) fn merge_sorted_intervals(mut intervals: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    intervals.retain(|&(start, end)| start < end);
    intervals.sort_unstable();
    let mut merged: Vec<(u64, u64)> = Vec::new();
    for (start, end) in intervals {
        if let Some(last) = merged.last_mut().filter(|last| start <= last.1) {
            last.1 = last.1.max(end);
        } else {
            merged.push((start, end));
        }
    }
    merged
}

fn storage_intervals<'a>(storages: impl Iterator<Item = &'a Storage>) -> Vec<(u64, u64)> {
    let intervals = storages
        .filter(|storage| storage.nbytes > 0)
        .filter_map(|storage| {
            storage
                .address
                .checked_add(storage.nbytes as u64)
                .map(|end| (storage.address, end))
        })
        .collect();
    merge_sorted_intervals(intervals)
}

fn peer_address_intervals(allocations: &HashMap<String, Storage>) -> Vec<(u64, u64)> {
    storage_intervals(
        allocations
            .values()
            .filter(|storage| matches!(storage.memory, Memory::Peer)),
    )
}

#[inline]
fn address_in_intervals(value: u64, intervals: &[(u64, u64)], floor: u64, ceiling: u64) -> bool {
    if value < floor || value >= ceiling {
        return false;
    }
    let idx = intervals.partition_point(|&(start, _)| start <= value);
    idx > 0 && value < intervals[idx - 1].1
}

/// Returns true if any little-endian 64-bit value in `bytes` falls inside a sorted, disjoint
/// address interval in `intervals`.
///
/// When `aligned_start` is `Some(alloc_offset)`, scans 8-byte boundaries aligned to the
/// allocation start (fast path for large stored payload buffers such as pointer tables).
/// When `None`, scans every 8-byte window (used for small kernel parameter blobs).
pub(super) fn contains_interval_address(
    bytes: &[u8],
    intervals: &[(u64, u64)],
    aligned_start: Option<usize>,
) -> bool {
    if intervals.is_empty() || bytes.len() < 8 {
        return false;
    }
    let floor = intervals[0].0;
    let ceiling = intervals.last().unwrap().1;
    if let Some(alloc_offset) = aligned_start {
        let skip = (8 - (alloc_offset % 8)) % 8;
        if skip >= bytes.len() {
            return false;
        }
        for chunk in bytes[skip..].chunks_exact(8) {
            let value = u64::from_le_bytes(chunk.try_into().unwrap());
            if address_in_intervals(value, intervals, floor, ceiling) {
                return true;
            }
        }
        false
    } else {
        for window in bytes.windows(8) {
            let value = u64::from_le_bytes(window.try_into().unwrap());
            if address_in_intervals(value, intervals, floor, ceiling) {
                return true;
            }
        }
        false
    }
}

/// Computes the set of allocation names that are `Memory::Peer` or hold pointers to `Memory::Peer`
/// (either via explicit `Allocation.relocations` or scanned payload tables), together with their
/// sorted address intervals for matching inline fixed-address kernel parameters.
fn collect_peer_referencing_allocations(
    core: &Core,
    allocations: &HashMap<String, Storage>,
    payload_peer_tables: &HashSet<String>,
) -> (HashSet<String>, Vec<(u64, u64)>) {
    let mut peer_refs: HashSet<String> = allocations
        .iter()
        .filter(|(_, storage)| matches!(storage.memory, Memory::Peer))
        .map(|(name, _)| name.clone())
        .collect();
    for name in payload_peer_tables {
        if allocations.contains_key(name) {
            peer_refs.insert(name.clone());
        }
    }
    loop {
        let before = peer_refs.len();
        for allocation in &core.allocations {
            if !peer_refs.contains(&allocation.name)
                && allocation
                    .relocations
                    .iter()
                    .any(|rel| peer_refs.contains(&rel.target.allocation))
            {
                peer_refs.insert(allocation.name.clone());
            }
        }
        if peer_refs.len() == before {
            break;
        }
    }
    let intervals = storage_intervals(peer_refs.iter().filter_map(|name| allocations.get(name)));
    (peer_refs, intervals)
}

/// Inspect one graph node and return `(has_peer_copy_node, has_peer_access)`.
///
/// `has_peer_copy_node` is true strictly for `Node::Copy` with a `Memory::Peer` endpoint.
/// `has_peer_access` is true whenever the node references `Memory::Peer` through a copy,
/// memset, kernel argument or attribute relocation, inline fixed address into a peer or
/// peer-pointer-table allocation, or a module whose globals reference `Memory::Peer`.
fn node_peer_usage(
    node: &Node,
    function_modules: &HashMap<usize, &str>,
    allocations: &HashMap<String, Storage>,
    peer_refs: &HashSet<String>,
    peer_ref_intervals: &[(u64, u64)],
    peer_modules: &HashSet<String>,
) -> (bool, bool) {
    let is_direct_peer = |reference: &Reference| {
        allocations
            .get(&reference.allocation)
            .is_some_and(|storage| matches!(storage.memory, Memory::Peer))
    };
    let blob_references_peer = |blob: &Blob| {
        blob.relocations
            .iter()
            .any(|rel| peer_refs.contains(&rel.target.allocation))
            || contains_interval_address(&blob.data, peer_ref_intervals, None)
    };
    match node {
        Node::Copy {
            source,
            destination,
            ..
        } => {
            let copy_peer = is_direct_peer(source) || is_direct_peer(destination);
            let access_peer = copy_peer
                || peer_refs.contains(&source.allocation)
                || peer_refs.contains(&destination.allocation);
            (copy_peer, access_peer)
        }
        Node::Memset { destination, .. } => (false, peer_refs.contains(&destination.allocation)),
        Node::Kernel {
            function,
            arguments,
            attributes,
            ..
        } => {
            let module_peer = function_modules
                .get(function)
                .is_some_and(|module| peer_modules.contains(*module));
            let arg_peer = arguments.iter().any(blob_references_peer)
                || attributes
                    .iter()
                    .any(|attr| blob_references_peer(&attr.value));
            (false, module_peer || arg_peer)
        }
        Node::Empty | Node::EventWait { .. } => (false, false),
    }
}

fn clamp_cooperative_grid(mut grid: [u32; 3], capacity: u64) -> Result<[u32; 3]> {
    let axis = (0..3).max_by_key(|&axis| grid[axis]).unwrap();
    let plane = u64::from(grid[(axis + 1) % 3]) * u64::from(grid[(axis + 2) % 3]);
    let max_workers = capacity / plane;
    if max_workers == 0 {
        return Err(invalid(format!(
            "cooperative kernel grid {grid:?} cannot fit {capacity} resident CTAs by reducing one dimension",
        )));
    }
    grid[axis] = u64::from(grid[axis]).min(max_workers) as u32;
    Ok(grid)
}

/// An accepted core from either on-disk format, ready for a loader entry point.
pub enum ModelCore {
    Legacy(AuthorizedCore),
    Payload(PayloadAuthorizedCore),
}

impl ModelCore {
    /// Open and authorize a core, selecting the deployment and rank to serve.
    pub fn open(
        path: &Path,
        publishers: &[Publisher],
        selection: crate::core::protection::Selection,
        accepted: &str,
        verify_weights: bool,
    ) -> Result<Self> {
        match NativeResources::core_format(path)? {
            CoreFormat::Payload => {
                let verified = PayloadVerifiedCore::open(path, publishers, selection)?;
                Ok(Self::Payload(verified.authorize(accepted, verify_weights)?))
            }
            CoreFormat::Legacy => {
                let rank = match selection {
                    crate::core::protection::Selection::Deployment {
                        rank: Some(rank), ..
                    } => rank as usize,
                    _ => 0,
                };
                let verified = VerifiedCore::open(path, publishers, Some(rank))?;
                Ok(Self::Legacy(verified.authorize(accepted, verify_weights)?))
            }
        }
    }
}

/// On-disk prepared-core formats.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoreFormat {
    /// Signed format-4 and format-6 logical-resource cores read through the archive.
    Legacy,
    /// Payload-identity cores read through pinned payload containers.
    Payload,
}

fn payload_selection(deployment: usize, rank: u32) -> crate::core::protection::Selection {
    crate::core::protection::Selection::Deployment {
        deployment,
        rank: Some(rank),
    }
}

impl NativeResources {
    /// Load compiled code and persistent storage, then bind and instantiate graphs.
    ///
    /// # Safety
    /// The core must be trusted. Its kernels and declared bindings must obey
    /// CUDA's memory and execution contracts, including any mapped host access.
    /// Cooperative kernels must tolerate fewer worker CTAs in the largest grid dimension.
    /// This method makes the owner's context current on the calling thread.
    pub unsafe fn load(authorized: AuthorizedCore, ordinal: i32) -> Result<Self> {
        authorized.require_loadable()?;
        let (archive, mut index) = match authorized.kind {
            protection::AuthorizedKind::Legacy { archive, index } => (archive, index),
            protection::AuthorizedKind::Payload(payload) => {
                if payload.rank_count() != 1 {
                    return Err(invalid(
                        "payload core holds several ranks; use the model loader",
                    ));
                }
                return unsafe { payload.load(0, ordinal) };
            }
        };
        if index.ranks.len() != 1 || !index.peer_memory.is_empty() || index.engram.is_some() {
            return Err(invalid("resource loader requires one independent rank"));
        }
        let core = protobuf::decode(index.ranks.remove(0))?;
        unsafe { Self::load_prepared(&archive, core, ordinal) }
    }

    /// Load an accepted core from either format.
    ///
    /// # Safety
    /// The core must be trusted and the selected device must match its architecture.
    pub unsafe fn load_any(core: ModelCore, ordinal: i32) -> Result<Self> {
        match core {
            ModelCore::Legacy(authorized) => unsafe { Self::load(authorized, ordinal) },
            ModelCore::Payload(payload) => {
                if payload.rank_count() != 1 {
                    return Err(invalid(
                        "payload core holds several ranks; use the model loader",
                    ));
                }
                unsafe { payload.load(0, ordinal) }
            }
        }
    }

    /// Detect the carrier from the safetensors header before applying its reader.
    /// Logical-resource and payload readers validate their own framing and metadata.
    pub fn core_format(path: &Path) -> Result<CoreFormat> {
        let path = if path.is_dir() {
            path.join("model.safetensors")
        } else {
            path.to_owned()
        };
        match crate::core::reader::declared_format(&path)? {
            Some(format) if format == crate::core::container::PAYLOAD_FORMAT => {
                Ok(CoreFormat::Payload)
            }
            _ => Ok(CoreFormat::Legacy),
        }
    }

    /// Load one rank of the selected deployment from either format.
    ///
    /// Each carrier authenticates the selected rank and validates its prepared
    /// execution contract before replay.
    ///
    /// # Safety
    /// The core must be trusted and the selected device must match its architecture.
    pub unsafe fn load_selected(
        path: &Path,
        publishers: &[Publisher],
        selection: crate::core::protection::Selection,
        accepted: &str,
        verify_weights: bool,
        ordinal: i32,
    ) -> Result<Self> {
        match Self::core_format(path)? {
            CoreFormat::Payload => {
                let selected = match selection {
                    crate::core::protection::Selection::Deployment {
                        deployment,
                        rank: Some(rank),
                    } => payload_selection(deployment, rank),
                    crate::core::protection::Selection::Deployment { rank: None, .. } => {
                        return Err(invalid(
                            "loading one rank requires a selected rank; use the model loader",
                        ));
                    }
                    crate::core::protection::Selection::Catalog => {
                        return Err(invalid("catalog verification cannot be loaded"));
                    }
                };
                let core = ModelCore::open(path, publishers, selected, accepted, verify_weights)?;
                unsafe { Self::load_any(core, ordinal) }
            }
            CoreFormat::Legacy => {
                let rank = match selection {
                    crate::core::protection::Selection::Deployment {
                        rank: Some(rank), ..
                    } => rank as usize,
                    _ => 0,
                };
                let verified = VerifiedCore::open(path, publishers, Some(rank))?;
                let authorized = verified.authorize(accepted, verify_weights)?;
                unsafe { Self::load(authorized, ordinal) }
            }
        }
    }

    /// Load one already-adapted rank description from files the caller opened and pinned.
    ///
    /// This is the payload-format entry point: the description came from an authenticated core
    /// body, and every resource key resolves inside one of the caller's containers.
    ///
    /// # Safety
    /// The core must be trusted and obey the CUDA execution contract, and the files it reads
    /// must stay open for the returned owner's lifetime.
    pub(in crate::runtime_core) unsafe fn load_prepared<F: payload::Files>(
        files: &F,
        core: Core,
        ordinal: i32,
    ) -> Result<Self> {
        core.validate()?;
        if core.allocations.iter().any(|a| a.sizing.is_some()) {
            return Err(invalid(
                "runtime-sized storage requires a memory model plan",
            ));
        }
        let phase = StartupProgress::silent().phase("Load model", None);
        let mut owner = unsafe { Self::initialize(&core, ordinal)? };
        unsafe {
            owner.reserve(&core)?;
            owner.allocate(&core, &phase, None)?;
            owner.load_payload(files, &core, &phase, 1)?;
            owner.prepare_kernels(files, &core, &phase, None, false)?;
            owner.prepare_graphs(files, &core, &phase)?;
        }
        phase.finish("");
        Ok(owner)
    }

    unsafe fn initialize(core: &Core, ordinal: i32) -> Result<Self> {
        let driver = Arc::new(Driver::load()?);
        // SAFETY: Driver signatures are checked against cuda.h; output storage is
        // valid, and CUDA initialization precedes all context/resource operations.
        unsafe {
            driver.check("cuInit", (driver.init)(0))?;
            let mut device = 0;
            driver.check("cuDeviceGet", (driver.device)(&mut device, ordinal))?;
            for (attribute, expected) in [75, 76].into_iter().zip(core.architecture) {
                let mut value = 0;
                driver.check(
                    "cuDeviceGetAttribute",
                    (driver.device_attribute)(&mut value, attribute, device),
                )?;
                if value != expected {
                    return Err(invalid("core GPU architecture does not match device"));
                }
            }
            let mut integrated = 0;
            driver.check(
                "cuDeviceGetAttribute",
                (driver.device_attribute)(&mut integrated, 18, device),
            )?;
            if let Some(execution) = core.execution.as_ref()
                && execution.persistent_workers.len() > 1
            {
                return Err(invalid(
                    "at most one persistent worker is supported per rank",
                ));
            }
            let wants_worker = core
                .execution
                .as_ref()
                .and_then(|execution| execution.persistent_workers.first());
            let mut context = null_mut();
            let primary_context = if wants_worker.is_some() {
                if driver.green_ctx.is_none() {
                    return Err(invalid(
                        "persistent worker requires CUDA driver Green Context APIs",
                    ));
                }
                // PyTorch records deprecated CU_CTX_MAP_HOST (0x08) from cuCtxGetFlags();
                // CUDA 11+ contexts always map host memory and cuDevicePrimaryCtxSetFlags_v2
                // rejects the bit with CUDA_ERROR_INVALID_VALUE.
                const CU_CTX_MAP_HOST: u32 = 0x08;
                let primary_flags = core.context.flags & !CU_CTX_MAP_HOST;
                if primary_flags != 0 {
                    let status = (driver.primary_ctx_set_flags)(device, primary_flags);
                    if status != 0 && status != driver::CUDA_ERROR_PRIMARY_CONTEXT_ACTIVE {
                        driver.check("cuDevicePrimaryCtxSetFlags_v2", status)?;
                    }
                }
                driver.check(
                    "cuDevicePrimaryCtxRetain",
                    (driver.primary_ctx_retain)(&mut context, device),
                )?;
                true
            } else {
                driver.check(
                    "cuCtxCreate_v2",
                    (driver.context_create)(&mut context, core.context.flags, device),
                )?;
                false
            };
            let owner = Self {
                driver,
                context,
                primary_context,
                device,
                rank: 0,
                peer_readers: HashMap::new(),
                allocations: HashMap::new(),
                modules: vec![],
                functions: HashMap::new(),
                templates: vec![],
                executables: vec![],
                names: vec![],
                peer_copy_graphs: vec![],
                peer_access_graphs: vec![],
                gate_peer_access: false,
                peer_table_allocations: HashSet::new(),
                peer_refs: None,
                peer_modules: HashSet::new(),
                reservations: vec![],
                execution: core.execution.clone(),
                integrated: integrated != 0,
                events: HashMap::new(),
                cache: None,
                elastic_handles: Vec::new(),
                elastic: None,
                #[cfg(windows)]
                host_mappings: Vec::new(),
                green_partition: None,
                persistent_worker: None,
                cpu_moe_watchdog: None,
            };
            if !primary_context {
                let configured = (|| -> Result<()> {
                    for [limit, value] in &core.context.limits {
                        owner.driver.check(
                            "cuCtxSetLimit",
                            (owner.driver.context_limit)(*limit as i32, *value),
                        )?;
                    }
                    owner.driver.check(
                        "cuCtxSetCacheConfig",
                        (owner.driver.context_cache)(core.context.cache),
                    )
                })();
                // Creation pushes the context; later operations bind it without
                // retaining creation-stack entries that could outlive the owner.
                let mut popped = null_mut();
                let restored = owner.driver.check(
                    "cuCtxPopCurrent_v2",
                    (owner.driver.context_pop)(&mut popped),
                );
                configured?;
                restored?;
                if popped != owner.context {
                    return Err(invalid(
                        "CUDA context creation stack differs from its owner",
                    ));
                }
            }
            Ok(owner)
        }
    }

    pub(super) fn pci_bus_id(&self) -> Result<String> {
        let mut buf = [0 as std::ffi::c_char; 32];
        // SAFETY: `self.driver` initialized CUDA and `self.device` is a valid device handle.
        unsafe {
            self.driver.check(
                "cuDeviceGetPCIBusId",
                (self.driver.device_pci_bus_id)(
                    buf.as_mut_ptr(),
                    buf.len() as std::ffi::c_int,
                    self.device,
                ),
            )?;
            Ok(std::ffi::CStr::from_ptr(buf.as_ptr())
                .to_string_lossy()
                .into_owned())
        }
    }

    fn address(&self, reference: &Reference) -> u64 {
        self.allocations[&reference.allocation].address + reference.offset as u64
    }

    fn relocate(&self, data: &mut [u8], relocation: &Relocation, offset: usize) -> Result<()> {
        let address = self.address(&relocation.target);
        match relocation.kind {
            RelocationKind::Pointer => {
                data[offset..offset + 8].copy_from_slice(&address.to_le_bytes())
            }
            RelocationKind::TensorMap => {
                let mut descriptor = TensorMap(data[offset..offset + 128].try_into().unwrap());
                // SAFETY: TensorMap has CUDA's required 64-byte alignment. The
                // descriptor and replacement allocation were validated before use.
                self.driver.check("cuTensorMapReplaceAddress", unsafe {
                    (self.driver.tensor_map_replace)(&mut descriptor, address as Handle)
                })?;
                data[offset..offset + 128].copy_from_slice(&descriptor.0);
            }
        }
        Ok(())
    }

    fn bind(&self, blob: &Blob) -> Result<Vec<u8>> {
        let mut data = blob.data.clone();
        for relocation in &blob.relocations {
            self.relocate(&mut data, relocation, relocation.offset)?;
        }
        Ok(data)
    }

    unsafe fn reserve(&mut self, core: &Core) -> Result<()> {
        let driver = &self.driver;
        unsafe {
            driver.check("cuCtxSetCurrent", (driver.context_set)(self.context))?;
            let bits = address_space::virtual_address_bits(self.device);
            for reservation in &core.reservations {
                address_space::check_fits(
                    "core reservation",
                    reservation.address,
                    reservation.nbytes as u64,
                    bits,
                )
                .map_err(|error| invalid(format!("{error}; re-export the core for this GPU")))?;
                let mut address = 0;
                driver.check(
                    "cuMemAddressReserve",
                    (driver.reserve)(&mut address, reservation.nbytes, 0, reservation.address, 0),
                )?;
                self.reservations.push((address, reservation.nbytes));
                if address != reservation.address {
                    return Err(invalid(format!(
                        "CUDA address collision: requested {:#x}, reserved {address:#x}",
                        reservation.address
                    )));
                }
            }
        }
        Ok(())
    }

    unsafe fn allocate(
        &mut self,
        core: &Core,
        phase: &Phase,
        elastic: Option<(
            &crate::model::contract::ElasticExpertCacheContract,
            &[crate::model::contract::ElasticExpertBandContract],
        )>,
    ) -> Result<()> {
        #[cfg(windows)]
        if self.host_mappings.is_empty() {
            unsafe { self.allocate_host(core)? };
        }
        let driver = self.driver.clone();
        // SAFETY: Core validation bounds all indexes and relocation fields.
        // Every CUDA resource is immediately retained by self for error cleanup.
        unsafe {
            driver.check("cuCtxSetCurrent", (driver.context_set)(self.context))?;
            let footprint = core
                .allocations
                .iter()
                .filter(|allocation| {
                    matches!(allocation.memory, Memory::Device)
                        && !self
                            .allocations
                            .get(&allocation.name)
                            .is_some_and(|a| a.nbytes > 0)
                })
                .try_fold(0usize, |total, allocation| {
                    total.checked_add(allocation.nbytes)
                })
                .ok_or_else(|| invalid("core device footprint overflows address space"))?;
            let free = self.available_memory()?;
            if footprint > free {
                return Err(invalid(format!(
                    "core needs {footprint} device bytes; only {free} are free"
                )));
            }
            for allocation in &core.allocations {
                if self
                    .allocations
                    .get(&allocation.name)
                    .is_some_and(|a| a.nbytes > 0)
                {
                    continue;
                }
                if allocation.sizing.is_some() {
                    self.allocations.insert(
                        allocation.name.clone(),
                        Storage {
                            base: 0,
                            address: allocation.address.unwrap(),
                            nbytes: 0,
                            memory: allocation.memory,
                            fixed: true,
                            mappings: Vec::new(),
                        },
                    );
                    continue;
                }
                if let Some((spec, bands)) = elastic
                    && allocation.address.is_some()
                    && matches!(allocation.memory, Memory::Device)
                    && let Some((layer, kind)) =
                        elastic::parse_elastic_allocation_name(&allocation.name)
                {
                    let address = allocation.address.unwrap();
                    self.allocate_elastic_allocation(allocation, layer, kind, spec, bands)?;
                    self.grant_storage_access(&allocation.name)?;
                    if allocation.stored_bytes() < allocation.nbytes {
                        driver.check(
                            "cuMemsetD8_v2",
                            (driver.zero)(address, 0, allocation.nbytes),
                        )?;
                    }
                    phase.advance(allocation.nbytes as u64);
                    continue;
                }
                let mut base = 0;
                let size = allocation.nbytes + allocation.alignment - 1;
                let address = if let Some(address) = allocation.address {
                    match allocation.memory {
                        Memory::Device => {
                            let properties = AllocationProperties {
                                kind: 1,
                                handles: 0,
                                location: Location {
                                    kind: 1,
                                    device: self.device,
                                },
                                windows: null_mut(),
                                flags: [0; 8],
                            };
                            let mut physical = 0;
                            driver.check(
                                "cuMemCreate",
                                (driver.physical_create)(
                                    &mut physical,
                                    allocation.nbytes,
                                    &properties,
                                    0,
                                ),
                            )?;
                            let mapped = (driver.map)(address, allocation.nbytes, 0, physical, 0);
                            (driver.physical_release)(physical);
                            driver.check("cuMemMap", mapped)?;
                        }
                        Memory::MappedHost => {
                            #[cfg(unix)]
                            {
                                // M6: Assert CPU-MoE shared regions have zero stored payload bytes so
                                // payload restore can never overwrite magic/enabled or hot_masks.
                                let is_cpu_mailbox = allocation.name == ERGO_CPU_MOE_MAILBOX_NAME;
                                let is_cpu_hot_masks = allocation.name == ERGO_CPU_MOE_HOT_MASKS_NAME;
                                if (is_cpu_mailbox || is_cpu_hot_masks) && allocation.stored_bytes() != 0 {
                                    return Err(invalid(format!(
                                        "{} must have stored_bytes == 0 in .core archive, got {}",
                                        allocation.name,
                                        allocation.stored_bytes()
                                    )));
                                }
                                let cpu_moe_shm_path = if is_cpu_mailbox || is_cpu_hot_masks {
                                    env_nonempty("FLARE_ERGO_CPU_MOE_SHM_DIR").map(|shm_dir| {
                                        let fname = if is_cpu_mailbox {
                                            format!("rank_{}.bin", self.rank)
                                        } else {
                                            "hot_masks.bin".to_owned()
                                        };
                                        (shm_dir, fname)
                                    })
                                } else {
                                    None
                                };
                                if let Some((shm_dir, fname)) = cpu_moe_shm_path {
                                    std::fs::create_dir_all(&shm_dir).map_err(|err| {
                                        invalid(format!(
                                            "cannot create FLARE_ERGO_CPU_MOE_SHM_DIR {shm_dir:?}: {err}"
                                        ))
                                    })?;
                                    // R2-P1-3: Verify tmpfs backing before GPU-pinning shared mailbox files!
                                    #[cfg(target_os = "linux")]
                                    if is_cpu_mailbox {
                                        const TMPFS_MAGIC: i64 = 0x0102_1994;
                                        let c_dir = CString::new(shm_dir.as_str()).map_err(|_| {
                                            invalid(format!("invalid FLARE_ERGO_CPU_MOE_SHM_DIR {shm_dir:?}"))
                                        })?;
                                        let mut sfs: libc::statfs = std::mem::zeroed();
                                        if libc::statfs(c_dir.as_ptr(), &mut sfs) == 0 {
                                            let ftype = sfs.f_type as i64;
                                            let is_tmpfs = ftype == TMPFS_MAGIC;
                                            if self.rank == 0 {
                                                eprintln!(
                                                    "[helios] ergo-cpu-moe shm dir {shm_dir:?} filesystem: {} (f_type=0x{:x})",
                                                    if is_tmpfs { "tmpfs" } else { "NON-TMPFS" },
                                                    ftype
                                                );
                                            }
                                            if !is_tmpfs {
                                                let require_tmpfs = env_flag_enabled("FLARE_ERGO_CPU_MOE_REQUIRE_TMPFS");
                                                let msg = format!(
                                                    "FLARE_ERGO_CPU_MOE_SHM_DIR {shm_dir:?} is not on tmpfs (f_type=0x{:x}); \
                                                     GPU pinning regular disk-backed files violates Linux pin_user_pages rules. \
                                                     Mount tmpfs on {shm_dir:?} or use /dev/shm/ergo_cpu_moe",
                                                    ftype
                                                );
                                                if require_tmpfs {
                                                    return Err(invalid(msg));
                                                }
                                                if self.rank == 0 {
                                                    eprintln!("[helios] WARN: {msg}");
                                                }
                                            }
                                        }
                                    }
                                    let file_path = format!("{shm_dir}/{fname}");
                                    let c_path = CString::new(file_path.as_str()).map_err(|_| {
                                        invalid(format!("invalid CPU MoE mailbox path {file_path:?}"))
                                    })?;
                                    // P3: O_NOFOLLOW prevents symlink clobbering; 0o660 + fchmod avoids 0o666 world-write.
                                    let fd = libc::open(
                                        c_path.as_ptr(),
                                        libc::O_RDWR | libc::O_CREAT | libc::O_NOFOLLOW,
                                        0o660 as libc::c_uint,
                                    );
                                    if fd < 0 {
                                        return Err(invalid(format!(
                                            "cannot open CPU MoE mailbox {file_path:?}: {}",
                                            std::io::Error::last_os_error()
                                        )));
                                    }
                                    let _ = libc::fchmod(fd, 0o660);
                                    if libc::ftruncate(fd, allocation.nbytes as libc::off_t) != 0 {
                                        let err = std::io::Error::last_os_error();
                                        libc::close(fd);
                                        return Err(invalid(format!(
                                            "ftruncate({file_path:?}, {}) failed: {err}",
                                            allocation.nbytes
                                        )));
                                    }
                                    let mapped = libc::mmap(
                                        address as Handle,
                                        allocation.nbytes,
                                        libc::PROT_READ | libc::PROT_WRITE,
                                        libc::MAP_SHARED | libc::MAP_FIXED_NOREPLACE,
                                        fd,
                                        0,
                                    );
                                    libc::close(fd);
                                    if mapped != address as Handle {
                                        return Err(invalid(format!(
                                            "CPU MoE mailbox mmap collision at {address:#x}: {}",
                                            std::io::Error::last_os_error()
                                        )));
                                    }
                                    #[cfg(target_os = "linux")]
                                    {
                                        // Sidecar mailbox lives on NUMA node 0 (master coordinator socket).
                                        crate::numa::bind_memory_preferred(
                                            mapped as usize,
                                            allocation.nbytes,
                                            Some(0),
                                        );
                                    }
                                    let status =
                                        (driver.host_register)(mapped, allocation.nbytes, 2);
                                    if status != 0 {
                                        libc::munmap(mapped, allocation.nbytes);
                                    }
                                    driver.check("cuMemHostRegister_v2", status)?;
                                } else {
                                    // On Linux with a P2P-unlocked NVIDIA driver supporting 2 MiB hugetlb pinning, prefer
                                    // explicit MAP_HUGETLB | MAP_HUGE_2MB when 2 MiB aligned (clean
                                    // fallback to regular anonymous mmap if no hugepages are reserved).
                                    // Avoid madvise(MADV_HUGEPAGE) by default because Linux's
                                    // defrag=madvise triggers massive synchronous compact_stall hangs
                                    // when OS page cache is warm while NVIDIA's driver maps THP as
                                    // 4 KiB GPU PTEs anyway.
                                    #[cfg(target_os = "linux")]
                                    let (mapped, used_hugetlb) = {
                                        const HUGE_2M: usize = 2 << 20;
                                        const MAP_HUGE_2MB: libc::c_int = 21 << 26;
                                        let want_hugetlb = std::env::var("FLARE_MAPPED_HOST_HUGETLB")
                                            .map(|v| v != "0")
                                            .unwrap_or(true);
                                        let aligned_2m = (address as usize) % HUGE_2M == 0
                                            && allocation.nbytes >= HUGE_2M
                                            && allocation.nbytes % HUGE_2M == 0;
                                        let mut ptr = libc::MAP_FAILED;
                                        let mut hugetlb = false;
                                        if want_hugetlb && aligned_2m {
                                            ptr = libc::mmap(
                                                address as Handle,
                                                allocation.nbytes,
                                                libc::PROT_READ | libc::PROT_WRITE,
                                                libc::MAP_PRIVATE
                                                    | libc::MAP_ANONYMOUS
                                                    | libc::MAP_FIXED_NOREPLACE
                                                    | libc::MAP_HUGETLB
                                                    | MAP_HUGE_2MB,
                                                -1,
                                                0,
                                            );
                                            if ptr == address as Handle {
                                                hugetlb = true;
                                            }
                                        }
                                        if !hugetlb {
                                            ptr = libc::mmap(
                                                address as Handle,
                                                allocation.nbytes,
                                                libc::PROT_READ | libc::PROT_WRITE,
                                                libc::MAP_PRIVATE
                                                    | libc::MAP_ANONYMOUS
                                                    | libc::MAP_FIXED_NOREPLACE,
                                                -1,
                                                0,
                                            );
                                        }
                                        (ptr, hugetlb)
                                    };
                                    #[cfg(not(target_os = "linux"))]
                                    let (mapped, used_hugetlb) = (
                                        libc::mmap(
                                            address as Handle,
                                            allocation.nbytes,
                                            libc::PROT_READ | libc::PROT_WRITE,
                                            libc::MAP_PRIVATE
                                                | libc::MAP_ANONYMOUS
                                                | libc::MAP_FIXED_NOREPLACE,
                                            -1,
                                            0,
                                        ),
                                        false,
                                    );
                                    if mapped != address as Handle {
                                        return Err(invalid(format!(
                                            "host address collision at {address:#x}: {}",
                                            std::io::Error::last_os_error()
                                        )));
                                    }
                                    #[cfg(target_os = "linux")]
                                    let _pin = {
                                        let want_thp = std::env::var("FLARE_MAPPED_HOST_THP")
                                            .map(|v| v == "1")
                                            .unwrap_or(false);
                                        if !used_hugetlb
                                            && want_thp
                                            && allocation.nbytes >= (2 << 20)
                                        {
                                            let _ = libc::madvise(
                                                mapped,
                                                allocation.nbytes,
                                                libc::MADV_HUGEPAGE,
                                            );
                                        }
                                        let numa = crate::numa::device_numa_node(self.device);
                                        crate::numa::bind_memory_preferred(
                                            mapped as usize,
                                            allocation.nbytes,
                                            numa,
                                        );
                                        crate::numa::pin_scope(numa, "flare-mapped-host-pin")
                                    };
                                    let _ = used_hugetlb;
                                    // Registration does not pin host memory for an integrated GPU, and a
                                    // swapped-out page turns each GPU access during replay into a fault.
                                    if self.integrated
                                        && libc::mlock(mapped, allocation.nbytes) != 0
                                    {
                                        let error = std::io::Error::last_os_error();
                                        libc::munmap(mapped, allocation.nbytes);
                                        return Err(invalid(format!(
                                            "cannot lock {} bytes of mapped host storage: {error}; raise RLIMIT_MEMLOCK",
                                            allocation.nbytes
                                        )));
                                    }
                                    let status =
                                        (driver.host_register)(mapped, allocation.nbytes, 2);
                                    if status != 0 {
                                        libc::munmap(mapped, allocation.nbytes);
                                    }
                                    driver.check("cuMemHostRegister_v2", status)?;
                                }
                            }
                        }
                        // The owning rank maps peer storage and grants this rank access.
                        Memory::Peer => {}
                    }
                    address
                } else {
                    driver.check("cuMemAlloc_v2", (driver.allocate)(&mut base, size))?;
                    (base + allocation.alignment as u64 - 1) & !(allocation.alignment as u64 - 1)
                };
                self.allocations.insert(
                    allocation.name.clone(),
                    Storage {
                        base,
                        address,
                        nbytes: allocation.nbytes,
                        memory: allocation.memory,
                        fixed: allocation.address.is_some(),
                        mappings: if allocation.address.is_some()
                            && matches!(allocation.memory, Memory::Device)
                        {
                            vec![(address, allocation.nbytes)]
                        } else {
                            Vec::new()
                        },
                    },
                );
                if allocation.address.is_some() {
                    match allocation.memory {
                        Memory::Device => {
                            self.grant_storage_access(&allocation.name)?;
                        }
                        Memory::MappedHost => {
                            #[cfg(unix)]
                            {
                                let mut gpu = 0;
                                driver.check(
                                    "cuMemHostGetDevicePointer_v2",
                                    (driver.host_device)(&mut gpu, address as Handle, 0),
                                )?;
                                if gpu != address {
                                    return Err(invalid(
                                        "mapped host address differs from recorded CUDA address",
                                    ));
                                }
                            }
                        }
                        Memory::Peer => {}
                    }
                }
                if allocation.stored_bytes() < allocation.nbytes {
                    match allocation.memory {
                        Memory::MappedHost => {
                            std::ptr::write_bytes(address as *mut u8, 0, allocation.nbytes)
                        }
                        Memory::Device => driver.check(
                            "cuMemsetD8_v2",
                            (driver.zero)(address, 0, allocation.nbytes),
                        )?,
                        Memory::Peer => {}
                    }
                }
                if allocation.name == ERGO_CPU_MOE_HOT_MASKS_NAME
                    && matches!(allocation.memory, Memory::MappedHost)
                {
                    // H6 + FORCE_COLD: Initialize bytes [0..2048) to 0xFF (live peer hot masks)
                    // and bytes [2048..4096) from FLARE_ERGO_CPU_MOE_FORCE_COLD (e.g. "5:206").
                    if self.rank == 0 || allocation.stored_bytes() == 0 {
                        let fc_raw = env_nonempty("FLARE_ERGO_CPU_MOE_FORCE_COLD");
                        init_ergo_cpu_moe_hot_masks(
                            address as *mut u8,
                            allocation.nbytes,
                            self.rank,
                            fc_raw.as_deref(),
                        )?;
                    }
                }
                if allocation.name == ERGO_CPU_MOE_MAILBOX_NAME
                    && matches!(allocation.memory, Memory::MappedHost)
                {
                    #[cfg(unix)]
                    {
                        let cpu_shm_active = env_nonempty("FLARE_ERGO_CPU_MOE_SHM_DIR").is_some();
                        self.cpu_moe_watchdog = init_ergo_cpu_moe_mailbox(
                            address as *mut u8,
                            allocation.nbytes,
                            self.rank,
                            cpu_shm_active,
                        );
                    }
                }
                phase.advance(allocation.nbytes as u64);
            }
            driver.check("cuCtxSynchronize", (driver.context_sync)())?;
        }
        Ok(())
    }

    unsafe fn load_payload<F: payload::Files>(
        &mut self,
        files: &F,
        core: &Core,
        phase: &Phase,
        ranks: usize,
    ) -> Result<()> {
        let driver = self.driver.clone();
        let peer_intervals = peer_address_intervals(&self.allocations);
        unsafe {
            driver.check("cuCtxSetCurrent", (driver.context_set)(self.context))?;
            let peer_tables = payload::load(self, files, core, phase, ranks, &peer_intervals)?;
            self.peer_table_allocations.extend(peer_tables);
            for allocation in &core.allocations {
                for relocation in &allocation.relocations {
                    let address =
                        self.allocations[&allocation.name].address + relocation.offset as u64;
                    let mut bytes = vec![0u8; relocation.width()];
                    driver.check(
                        "cuMemcpyDtoH_v2",
                        (driver.download)(bytes.as_mut_ptr().cast(), address, bytes.len()),
                    )?;
                    self.relocate(&mut bytes, relocation, 0)?;
                    driver.check(
                        "cuMemcpyHtoD_v2",
                        (driver.upload)(address, bytes.as_ptr().cast(), bytes.len()),
                    )?;
                }
            }
        }
        Ok(())
    }

    unsafe fn prepare_kernels<F: payload::Files>(
        &mut self,
        files: &F,
        core: &Core,
        phase: &Phase,
        skip_module: Option<&str>,
        reserve_codec_partition: bool,
    ) -> Result<()> {
        let driver = self.driver.clone();
        unsafe {
            // Configure recorded limits and Green Context partitions after VA
            // reservations and mappings so cuCtxSetLimit cannot claim core VA.
            if self.primary_context {
                apply_context_settings(&driver, self.context, &core.context)?;
                if let Some(worker) = core
                    .execution
                    .as_ref()
                    .and_then(|execution| execution.persistent_workers.first())
                {
                    let partition = persistent_worker::GreenContextPartition::create(
                        &driver,
                        self.device,
                        worker.worker_sm_count,
                        reserve_codec_partition,
                    )?;
                    let (worker_context, compute_context, codec_context) = (
                        partition.worker_context,
                        partition.compute_context,
                        partition.codec_context,
                    );
                    self.green_partition = Some(partition);
                    apply_context_settings(&driver, worker_context, &core.context)?;
                    apply_context_settings(&driver, compute_context, &core.context)?;
                    if !codec_context.is_null() {
                        apply_context_settings(&driver, codec_context, &core.context)?;
                    }
                }
            }
            driver.check("cuCtxSetCurrent", (driver.context_set)(self.context))?;
            let (peer_refs, peer_ref_intervals) = collect_peer_referencing_allocations(
                core,
                &self.allocations,
                &self.peer_table_allocations,
            );
            let mut modules = HashMap::new();
            for module in &core.modules {
                if skip_module == Some(module.name.as_str()) {
                    phase.advance(1);
                    continue;
                }
                let image = files.read(core, &module.file)?;
                if !image.starts_with(b"\x7fELF") {
                    return Err(invalid("module image is not a compiled cubin"));
                }
                let mut handle = null_mut();
                driver.check(
                    "cuModuleLoadData",
                    (driver.module_load)(&mut handle, image.as_ptr().cast()),
                )?;
                self.modules.push(handle);
                modules.insert(&module.name, handle);
                let mut module_uses_peer = false;
                for global in &module.globals {
                    let symbol = CString::new(global.symbol.as_str()).unwrap();
                    let (mut address, mut size) = (0, 0);
                    driver.check(
                        "cuModuleGetGlobal_v2",
                        (driver.module_global)(&mut address, &mut size, handle, symbol.as_ptr()),
                    )?;
                    let mut contents = files.read(core, &global.file)?;
                    if size != global.nbytes || contents.len() != size {
                        return Err(invalid(format!(
                            "module global size mismatch for {}",
                            global.symbol
                        )));
                    }
                    if !peer_ref_intervals.is_empty()
                        && (global
                            .relocations
                            .iter()
                            .any(|rel| peer_refs.contains(&rel.target.allocation))
                            || contains_interval_address(&contents, &peer_ref_intervals, Some(0)))
                    {
                        module_uses_peer = true;
                    }
                    for relocation in &global.relocations {
                        self.relocate(&mut contents, relocation, relocation.offset)?;
                    }
                    driver.check(
                        "cuMemcpyHtoD_v2",
                        (driver.upload)(address, contents.as_ptr().cast(), size),
                    )?;
                }
                if module_uses_peer {
                    self.peer_modules.insert(module.name.clone());
                }
                phase.advance(1);
            }
            for function in &core.functions {
                let symbol = CString::new(function.symbol.as_str()).unwrap();
                let mut handle = null_mut();
                driver.check(
                    "cuModuleGetFunction",
                    (driver.function)(&mut handle, modules[&function.module], symbol.as_ptr()),
                )?;
                driver.check("cuFuncLoad", (driver.function_load)(handle))?;
                for (index, expected) in function.parameter_sizes.iter().enumerate() {
                    let (mut offset, mut size) = (0, 0);
                    driver.check(
                        "cuFuncGetParamInfo",
                        (driver.parameter_info)(handle, index, &mut offset, &mut size),
                    )?;
                    if size != *expected {
                        return Err(invalid("loaded kernel parameter layout differs from core"));
                    }
                }
                let (mut offset, mut size) = (0, 0);
                let status = (driver.parameter_info)(
                    handle,
                    function.parameter_sizes.len(),
                    &mut offset,
                    &mut size,
                );
                if status != 1 {
                    return Err(invalid("loaded kernel parameter count differs from core"));
                }
                for [attribute, value] in &function.attributes {
                    driver.check(
                        "cuFuncSetAttribute",
                        (driver.function_attribute)(handle, *attribute, *value),
                    )?;
                }
                self.functions.insert(function.id, handle);
                phase.advance(1);
            }
            self.peer_refs = Some((peer_refs, peer_ref_intervals));
        }
        Ok(())
    }

    unsafe fn prepare_graphs<F: payload::Files>(
        &mut self,
        files: &F,
        core: &Core,
        phase: &Phase,
    ) -> Result<()> {
        let driver = self.driver.clone();
        unsafe {
            driver.check("cuCtxSetCurrent", (driver.context_set)(self.context))?;
            for name in &core.events {
                let mut event = null_mut();
                driver.check("cuEventCreate", (driver.event_create)(&mut event, 2))?;
                self.events.insert(name.clone(), event);
            }
            let mut dynamic_shared = HashMap::new();
            for &function in self.functions.values() {
                let mut bytes = 0;
                driver.check(
                    "cuFuncGetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)",
                    (driver.function_get_attribute)(&mut bytes, 8, function),
                )?;
                dynamic_shared.insert(function as usize, bytes as u32);
            }
            let (peer_refs, peer_ref_intervals) = self.peer_refs.take().unwrap_or_else(|| {
                collect_peer_referencing_allocations(
                    core,
                    &self.allocations,
                    &self.peer_table_allocations,
                )
            });
            let function_modules: HashMap<usize, &str> = core
                .functions
                .iter()
                .map(|entry| (entry.id, entry.module.as_str()))
                .collect();
            let worker_graph_name = core
                .execution
                .as_ref()
                .and_then(|execution| execution.persistent_workers.first())
                .map(|worker| worker.graph.as_str());
            for graph in &core.graphs {
                let (graph_context, upload_stream, partition_sms) =
                    if let Some(partition) = self.green_partition.as_ref() {
                        if worker_graph_name == Some(graph.name.as_str()) {
                            (
                                partition.worker_context,
                                partition.worker_stream,
                                Some(partition.worker_sm_count),
                            )
                        } else {
                            (
                                partition.compute_context,
                                partition.compute_stream,
                                Some(partition.compute_sm_count),
                            )
                        }
                    } else {
                        (self.context, null_mut(), None)
                    };
                driver.check("cuCtxSetCurrent", (driver.context_set)(graph_context))?;
                let mut handle = null_mut();
                driver.check("cuGraphCreate", (driver.graph_create)(&mut handle, 0))?;
                self.templates.push(handle);
                let mut nodes = Vec::with_capacity(graph.node_count);
                let mut has_peer_copies = false;
                let mut has_peer_access = false;
                let mut records = files.records(core, &graph.resource)?;
                for _ in 0..graph.node_count {
                    let node = protobuf::node(records.read()?)?;
                    core.validate_node(&node)?;
                    if let Node::Kernel { function, .. } = &node {
                        if !graph.functions.contains(function) {
                            return Err(invalid(
                                "graph kernel is absent from its dependency index",
                            ));
                        }
                    }
                    let (node_copy_peer, node_access_peer) = node_peer_usage(
                        &node,
                        &function_modules,
                        &self.allocations,
                        &peer_refs,
                        &peer_ref_intervals,
                        &self.peer_modules,
                    );
                    has_peer_copies |= node_copy_peer;
                    has_peer_access |= node_access_peer;
                    let node = &node;
                    let mut result = null_mut();
                    match node {
                        Node::Kernel {
                            function,
                            grid,
                            block,
                            shared,
                            arguments,
                            attributes,
                        } => {
                            let function_handle = self.functions[function];
                            let allowance =
                                dynamic_shared.get_mut(&(function_handle as usize)).unwrap();
                            // Captured nodes retain their launch requirements even if later
                            // preparation lowers the function's dynamic shared-memory allowance.
                            if *shared > *allowance {
                                let bytes = i32::try_from(*shared).map_err(|_| {
                                    invalid(
                                        "kernel shared-memory size exceeds CUDA's attribute range",
                                    )
                                })?;
                                driver.check(
                                    "cuFuncSetAttribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)",
                                    (driver.function_attribute)(function_handle, 8, bytes),
                                )?;
                                *allowance = *shared;
                            }
                            let mut storage = arguments
                                .iter()
                                .map(|a| self.bind(a))
                                .collect::<Result<Vec<_>>>()?;
                            let mut pointers: Vec<_> =
                                storage.iter_mut().map(|a| a.as_mut_ptr().cast()).collect();
                            let mut params = KernelParams {
                                function: function_handle,
                                grid: *grid,
                                block: *block,
                                shared: *shared,
                                arguments: pointers.as_mut_ptr(),
                                extra: null_mut(),
                                kernel: null_mut(),
                                context: null_mut(),
                            };
                            let status =
                                (driver.graph_kernel)(&mut result, handle, null(), 0, &params);
                            if status != 0 {
                                let symbol = core
                                    .functions
                                    .iter()
                                    .find(|entry| entry.id == *function)
                                    .map(|entry| entry.symbol.as_str())
                                    .unwrap_or("unknown");
                                driver.check(
                                    &format!(
                                        "cuGraphAddKernelNode_v2 for graph {} node {} kernel {symbol} (grid {grid:?}, block {block:?}, shared {shared})",
                                        graph.name, nodes.len()
                                    ),
                                    status,
                                )?;
                            }
                            for attribute in attributes {
                                let bytes = self.bind(&attribute.value)?;
                                let mut value = [0u64; 8];
                                std::ptr::copy_nonoverlapping(
                                    bytes.as_ptr(),
                                    value.as_mut_ptr().cast(),
                                    64,
                                );
                                let mut status = (driver.graph_attribute)(
                                    result,
                                    attribute.id,
                                    value.as_ptr().cast(),
                                );
                                if attribute.id == 2
                                    && value[0] as u32 != 0
                                    && (status == 720 || (status == 0 && partition_sms.is_some()))
                                {
                                    self.clamp_cooperative_launch(&mut params, partition_sms)?;
                                    driver.check(
                                        "cuGraphKernelNodeSetParams_v2",
                                        (driver.graph_kernel_params)(result, &params),
                                    )?;
                                    status = (driver.graph_attribute)(
                                        result,
                                        attribute.id,
                                        value.as_ptr().cast(),
                                    );
                                }
                                driver.check("cuGraphKernelNodeSetAttribute", status)?;
                            }
                        }
                        Node::Memset {
                            destination,
                            pitch,
                            value,
                            element_size,
                            width,
                            height,
                        } => {
                            let params = MemsetParams {
                                destination: self.address(destination),
                                pitch: *pitch,
                                value: *value,
                                element_size: *element_size,
                                width: *width,
                                height: *height,
                            };
                            let status = (driver.graph_memset)(
                                &mut result,
                                handle,
                                null(),
                                0,
                                &params,
                                graph_context,
                            );
                            if status == 1 {
                                // Tegra CUDA 12.6 rejects VMM addresses in cuGraphAddMemsetNode
                                // directly, but accepts the same memset captured as a child graph.
                                let mut stream = null_mut();
                                driver.check("cuStreamCreate", (driver.stream_create)(&mut stream, 1))?;
                                let mut child = null_mut();
                                let captured = (|| -> Result<()> {
                                    driver.check(
                                        "cuStreamBeginCapture_v2",
                                        (driver.stream_begin_capture)(stream, 2),
                                    )?;
                                    let memset_status = if params.height <= 1 {
                                        match params.element_size {
                                            1 => (driver.memset_d8_async)(
                                                params.destination,
                                                params.value as u8,
                                                params.width,
                                                stream,
                                            ),
                                            2 => (driver.memset_d16_async)(
                                                params.destination,
                                                params.value as u16,
                                                params.width,
                                                stream,
                                            ),
                                            4 => (driver.memset_d32_async)(
                                                params.destination,
                                                params.value,
                                                params.width,
                                                stream,
                                            ),
                                            _ => 1,
                                        }
                                    } else {
                                        match params.element_size {
                                            1 => (driver.memset_d2d8_async)(
                                                params.destination,
                                                params.pitch,
                                                params.value as u8,
                                                params.width,
                                                params.height,
                                                stream,
                                            ),
                                            2 => (driver.memset_d2d16_async)(
                                                params.destination,
                                                params.pitch,
                                                params.value as u16,
                                                params.width,
                                                params.height,
                                                stream,
                                            ),
                                            4 => (driver.memset_d2d32_async)(
                                                params.destination,
                                                params.pitch,
                                                params.value,
                                                params.width,
                                                params.height,
                                                stream,
                                            ),
                                            _ => 1,
                                        }
                                    };
                                    let end_status = (driver.stream_end_capture)(stream, &mut child);
                                    driver.check("cuMemsetAsync(graph capture)", memset_status)?;
                                    driver.check("cuStreamEndCapture", end_status)?;
                                    driver.check(
                                        "cuGraphAddChildGraphNode",
                                        (driver.graph_child)(&mut result, handle, null(), 0, child),
                                    )
                                })();
                                if !child.is_null() {
                                    let _ = (driver.graph_destroy)(child);
                                }
                                let _ = (driver.stream_destroy)(stream);
                                captured?;
                            } else {
                                driver.check("cuGraphAddMemsetNode", status)?;
                            }
                        }
                        Node::Empty => {
                            driver.check(
                                "cuGraphAddEmptyNode",
                                (driver.graph_empty)(&mut result, handle, null(), 0),
                            )?;
                        }
                        Node::EventWait { event } => {
                            driver.check(
                                "cuGraphAddEventWaitNode",
                                (driver.graph_event_wait)(
                                    &mut result,
                                    handle,
                                    null(),
                                    0,
                                    self.events[event],
                                ),
                            )?;
                        }
                        Node::Copy {
                            source,
                            destination,
                            nbytes,
                        } => {
                            let endpoint = |reference| CopyEndpoint {
                                memory_type: 2,
                                device: self.address(reference),
                                pitch: *nbytes,
                                height: 1,
                                ..CopyEndpoint::default()
                            };
                            let params = CopyParams {
                                source: endpoint(source),
                                destination: endpoint(destination),
                                width: *nbytes,
                                height: 1,
                                depth: 1,
                            };
                            driver.check(
                                "cuGraphAddMemcpyNode",
                                (driver.graph_copy)(
                                    &mut result,
                                    handle,
                                    null(),
                                    0,
                                    &params,
                                    graph_context,
                                ),
                            )?;
                        }
                    }
                    nodes.push(result);
                    phase.advance(1);
                }
                let mut dependencies = format::Dependencies::new(graph.node_count);
                let add_dependencies = |sources: &mut Vec<Handle>,
                                        destinations: &mut Vec<Handle>,
                                        data: &mut Vec<[u8; 8]>|
                 -> Result<()> {
                    if sources.is_empty() {
                        return Ok(());
                    }
                    driver.check(
                        "cuGraphAddDependencies_v2",
                        (driver.graph_edges)(
                            handle,
                            sources.as_ptr(),
                            destinations.as_ptr(),
                            data.as_ptr(),
                            data.len(),
                        ),
                    )?;
                    sources.clear();
                    destinations.clear();
                    data.clear();
                    Ok(())
                };
                for begin in (0..graph.edge_count).step_by(4096) {
                    let mut sources = Vec::new();
                    let mut destinations = Vec::new();
                    let mut data = Vec::new();
                    for _ in begin..(begin + 4096).min(graph.edge_count) {
                        let edge = protobuf::edge(records.read()?)?;
                        dependencies.add(&edge)?;
                        if data.last().is_some_and(|previous| previous != &edge.data) {
                            // A mixed batch can apply its first annotation to every
                            // edge. Flush at each change so programmatic ports and
                            // types survive without changing captured edge order.
                            add_dependencies(&mut sources, &mut destinations, &mut data)?;
                        }
                        sources.push(nodes[edge.source]);
                        destinations.push(nodes[edge.destination]);
                        data.push(edge.data);
                    }
                    add_dependencies(&mut sources, &mut destinations, &mut data)?;
                }
                dependencies.finish()?;
                records.finish()?;
                let mut executable = null_mut();
                driver.check(
                    "cuGraphInstantiateWithFlags",
                    (driver.graph_instantiate)(&mut executable, handle, graph.flags),
                )?;
                self.executables.push(executable);
                self.names.push(graph.name.clone());
                self.peer_copy_graphs.push(has_peer_copies);
                self.peer_access_graphs.push(has_peer_access);
                driver.check(
                    "cuGraphUpload",
                    (driver.graph_upload)(executable, upload_stream),
                )?;
                if upload_stream.is_null() {
                    driver.check("cuCtxSynchronize", (driver.context_sync)())?;
                } else {
                    driver.check("cuStreamSynchronize", (driver.stream_sync)(upload_stream))?;
                }
                driver.check("cuGraphDestroy", (driver.graph_destroy)(handle))?;
                self.templates.pop();
                phase.advance(1);
            }
            self.functions.clear();
            driver.check("cuCtxSetCurrent", (driver.context_set)(self.context))?;
            driver.check("cuCtxSynchronize", (driver.context_sync)())?;
            if let Some(worker) = core
                .execution
                .as_ref()
                .and_then(|execution| execution.persistent_workers.first())
            {
                let partition = self.green_partition.as_ref().ok_or_else(|| {
                    invalid("persistent worker requires an initialized green context partition")
                })?;
                let index = self
                    .names
                    .iter()
                    .position(|name| *name == worker.graph)
                    .ok_or_else(|| invalid("persistent worker references an unknown graph"))?;
                let stop_flag = worker
                    .stop_flag
                    .as_ref()
                    .ok_or_else(|| invalid("persistent worker requires a stop_flag reference"))?;
                let stop_alloc = self.allocation(&stop_flag.allocation)?;
                let stop_offset = protobuf::size(stop_flag.offset)?;
                if stop_offset % 4 != 0
                    || stop_offset
                        .checked_add(4)
                        .is_none_or(|end| end > stop_alloc.nbytes)
                {
                    return Err(invalid(
                        "persistent worker stop flag offset must be 4-byte aligned and in bounds",
                    ));
                }
                let stop_flag_address = stop_alloc.address + stop_offset;
                let (metrics_address, metrics_count) = match (
                    worker.metrics.as_ref(),
                    worker.metrics_count,
                ) {
                    (None, 0) => (0usize, 0usize),
                    (Some(_), 0) => {
                        return Err(invalid(
                            "persistent worker metrics reference requires a positive metrics_count",
                        ));
                    }
                    (None, _) => {
                        return Err(invalid(
                            "persistent worker metrics_count requires a metrics reference",
                        ));
                    }
                    (Some(metrics), count) => {
                        let metrics_alloc =
                            self.allocations.get(&metrics.allocation).ok_or_else(|| {
                                invalid(format!("unknown allocation {:?}", metrics.allocation))
                            })?;
                        if !matches!(metrics_alloc.memory, Memory::MappedHost) {
                            return Err(invalid(
                                "persistent worker metrics must reside in a mapped host allocation",
                            ));
                        }
                        let metrics_offset = protobuf::size(metrics.offset)?;
                        let count = count as usize;
                        let metrics_bytes = count
                            .checked_mul(std::mem::size_of::<u64>())
                            .ok_or_else(|| invalid("persistent worker metrics size overflow"))?;
                        if metrics_offset % std::mem::align_of::<u64>() != 0
                            || metrics_offset
                                .checked_add(metrics_bytes)
                                .is_none_or(|end| end > metrics_alloc.nbytes)
                        {
                            return Err(invalid(
                                "persistent worker metrics offset must be 8-byte aligned and in bounds",
                            ));
                        }
                        let address = (metrics_alloc.address as usize)
                            .checked_add(metrics_offset)
                            .ok_or_else(|| {
                                invalid("persistent worker metrics address overflow")
                            })?;
                        (address, count)
                    }
                };
                self.persistent_worker = Some(persistent_worker::PersistentWorkerRuntime::new(
                    worker.graph.clone(),
                    partition.worker_sm_count,
                    self.driver.clone(),
                    partition.worker_context,
                    partition.worker_stream,
                    self.executables[index],
                    stop_flag_address,
                    metrics_address,
                    metrics_count,
                ));
            }
        }
        Ok(())
    }

    /// True when at least one graph contains a Copy Engine `Node::Copy` targeting `Memory::Peer`.
    /// Used by `Execution.async_transfers` compatibility validation, independent of PCIe
    /// kernel-collective `CopyEngineGate` gating.
    pub(super) fn has_any_peer_copy_graphs(&self) -> bool {
        self.peer_copy_graphs.iter().any(|&has_peer| has_peer)
    }

    /// True when at least one graph touches `Memory::Peer` via copy, memset, kernel arguments,
    /// indirect pointer tables, or module globals.
    pub(super) fn has_any_peer_access_graphs(&self) -> bool {
        self.peer_access_graphs.iter().any(|&has_peer| has_peer)
    }

    /// Configure whether single-host PCIe multi-rank `CopyEngineGate` gating covers all
    /// peer-access graphs (`peer_access_graphs`) rather than only `Node::Copy(Memory::Peer)`.
    pub(super) fn set_gate_peer_access(&mut self, gate: bool) {
        self.gate_peer_access = gate;
    }

    /// True when prepared graph `index` must acquire `CopyEngineGate` during serving.
    pub(super) fn graph_uses_copy_gate(&self, index: usize) -> bool {
        if self.gate_peer_access {
            self.peer_access_graphs.get(index).copied().unwrap_or(false)
        } else {
            self.peer_copy_graphs.get(index).copied().unwrap_or(false)
        }
    }

    unsafe fn clamp_cooperative_launch(
        &self,
        params: &mut KernelParams,
        partition_sms: Option<u32>,
    ) -> Result<()> {
        let threads = params
            .block
            .iter()
            .try_fold(1i32, |n, &dim| n.checked_mul(i32::try_from(dim).ok()?))
            .ok_or_else(|| invalid("cooperative kernel block size overflow"))?;
        let (mut blocks_per_sm, mut sms) = (0, 0);
        unsafe {
            self.driver.check(
                "cuOccupancyMaxActiveBlocksPerMultiprocessor",
                (self.driver.occupancy)(
                    &mut blocks_per_sm,
                    params.function,
                    threads,
                    params.shared as usize,
                ),
            )?;
            if let Some(partition_sms) = partition_sms {
                sms = i32::try_from(partition_sms)
                    .map_err(|_| invalid("partition SM count exceeds CUDA attribute range"))?;
            } else if let Some(partition) = self.green_partition.as_ref() {
                sms = partition.compute_sm_count as i32;
            } else {
                self.driver.check(
                    "cuDeviceGetAttribute",
                    (self.driver.device_attribute)(&mut sms, 16, self.device),
                )?;
            }
        }
        if blocks_per_sm <= 0 || sms <= 0 {
            return Err(invalid("cooperative kernel has no resident CTA capacity"));
        }
        let capacity = blocks_per_sm as u64 * sms as u64;
        params.grid = clamp_cooperative_grid(params.grid, capacity)?;
        Ok(())
    }

    pub fn graph_names(&self) -> &[String] {
        &self.names
    }

    /// The rank's prefix checkpoint storage, present after cache allocation.
    pub fn cache_geometry(&self) -> Option<&flare_selene::CacheGeometry> {
        self.cache.as_ref()
    }

    pub(super) fn execution_context(&self) -> Handle {
        self.green_partition
            .as_ref()
            .map_or(self.context, |partition| partition.compute_context)
    }

    /// CUDA context for host prefix-cache offload streams and GPU codec kernels.
    ///
    /// Persistent-worker cores with GPU compression reserve a disjoint codec green
    /// context so codec kernels never contend with cooperative compute SMs. Without
    /// a codec partition, offload uses the rank's base context so DMA-only transfers
    /// do not bind to the compute green context.
    pub(super) fn offload_context(&self) -> Handle {
        self.green_partition
            .as_ref()
            .filter(|partition| !partition.codec_context.is_null())
            .map_or(self.context, |partition| partition.codec_context)
    }

    /// Launch the prepared persistent worker graph once on its green-context worker stream.
    /// No-op when the core declares no persistent worker or the worker is already running.
    pub fn start_persistent_worker(&self) -> Result<()> {
        match self.persistent_worker.as_ref() {
            Some(worker) => worker.start(),
            None => Ok(()),
        }
    }

    /// Signal the mapped-host stop flag and drain the persistent worker stream.
    /// Idempotent when already stopped or when no persistent worker was configured.
    pub fn stop_persistent_worker(&self) -> Result<()> {
        match self.persistent_worker.as_ref() {
            Some(worker) => worker.stop(),
            None => Ok(()),
        }
    }

    /// Current lifecycle state of the rank's persistent worker, if declared.
    pub fn persistent_worker_state(&self) -> Option<WorkerState> {
        self.persistent_worker.as_ref().map(|worker| worker.state())
    }

    /// Lock-free telemetry snapshot from the rank's persistent worker, if declared.
    pub fn persistent_worker_snapshot(
        &self,
    ) -> Option<crate::execution::PersistentWorkerSnapshot> {
        self.persistent_worker
            .as_ref()
            .map(|worker| worker.snapshot())
    }
    pub(super) fn persistent_worker_control(
        &self,
    ) -> Option<crate::execution::PersistentWorkerControl> {
        self.persistent_worker
            .as_ref()
            .map(persistent_worker::PersistentWorkerRuntime::control)
    }

    pub fn graph_bundle(&self) -> GraphBundle {
        GraphBundle {
            context: self.execution_context() as usize,
            device: self.device,
            graph_execs: self.executables.iter().map(|v| *v as usize).collect(),
            buffers: self
                .allocations
                .values()
                .filter(|a| !matches!(a.memory, Memory::Peer))
                .map(|a| BufferSpan {
                    address: a.address as usize,
                    nbytes: a.nbytes,
                })
                .collect(),
        }
    }

    pub fn allocation(&self, name: &str) -> Result<BufferSpan> {
        let a = self
            .allocations
            .get(name)
            .ok_or_else(|| invalid(format!("unknown allocation {name:?}")))?;
        Ok(BufferSpan {
            address: a.address as usize,
            nbytes: a.nbytes,
        })
    }

    /// Copy an allocation after the caller has drained every replay that uses it.
    pub fn download(&self, name: &str) -> Result<Vec<u8>> {
        if matches!(
            self.persistent_worker_state(),
            Some(WorkerState::Running | WorkerState::Draining | WorkerState::FailedDrain)
        ) {
            return Err(invalid(
                "cannot synchronize primary context while persistent worker is running",
            ));
        }
        let a = self.allocation(name)?;
        let mut bytes = vec![0u8; a.nbytes];
        // SAFETY: The allocation remains owned by self and the output is sized to it.
        unsafe {
            self.driver
                .check("cuCtxSetCurrent", (self.driver.context_set)(self.context))?;
            self.driver
                .check("cuCtxSynchronize", (self.driver.context_sync)())?;
            self.driver.check(
                "cuMemcpyDtoH_v2",
                (self.driver.download)(bytes.as_mut_ptr().cast(), a.address as u64, bytes.len()),
            )?;
        }
        Ok(bytes)
    }

    /// Replace allocation contents after draining replay on the owned context.
    pub fn upload(&self, name: &str, bytes: &[u8]) -> Result<()> {
        if matches!(
            self.persistent_worker_state(),
            Some(WorkerState::Running | WorkerState::Draining | WorkerState::FailedDrain)
        ) {
            return Err(invalid(
                "cannot synchronize primary context while persistent worker is running",
            ));
        }
        let a = self.allocation(name)?;
        if bytes.len() != a.nbytes {
            return Err(invalid("upload size differs from allocation"));
        }
        // SAFETY: The owned allocation and input span have equal validated sizes.
        unsafe {
            self.driver
                .check("cuCtxSetCurrent", (self.driver.context_set)(self.context))?;
            self.driver
                .check("cuCtxSynchronize", (self.driver.context_sync)())?;
            self.driver.check(
                "cuMemcpyHtoD_v2",
                (self.driver.upload)(a.address as u64, bytes.as_ptr().cast(), bytes.len()),
            )?;
        }
        Ok(())
    }
}

fn stop_rank_workers(
    stop_persistent_worker: impl FnOnce() -> Result<()>,
    stop_async_transfers: impl FnOnce() -> Result<()>,
) -> bool {
    let worker_ok = stop_persistent_worker().is_ok();
    let transfers_ok = stop_async_transfers().is_ok();
    worker_ok && transfers_ok
}

impl NativeResources {
    /// Phase 1 of teardown: stop any persistent worker and all async transfer channels without
    /// short-circuiting, then synchronize this rank's CUDA context while all peer-accessible
    /// device memory, `MappedHost` mailboxes, and host workers remain live.
    ///
    /// Returns `false` when any worker, channel, or context fails to confirm drain, retaining
    /// the driver and preventing subsequent teardown phases from unmapping live memory.
    pub(super) fn drain_execution_context(&mut self) -> bool {
        if self.context.is_null() {
            return true;
        }
        let workers_drained = stop_rank_workers(
            || self.stop_persistent_worker(),
            || Ok(()),
        );
        if !workers_drained {
            std::mem::forget(self.driver.clone());
            self.context = null_mut();
            return false;
        }
        unsafe {
            let mut previous = null_mut();
            let had_previous = (self.driver.context_get)(&mut previous) == 0;
            let synced = (self.driver.context_set)(self.context) == 0
                && (self.driver.context_sync)() == 0;
            if had_previous && previous != self.context {
                let _ = (self.driver.context_set)(previous);
            }
            if !synced {
                std::mem::forget(self.driver.clone());
                self.context = null_mut();
                return false;
            }
            true
        }
    }

    /// Phase 2 of teardown: destroy all graphs, modules, events, streams, and device/host
    /// mappings after every rank has drained and host offload/Engram threads have joined,
    /// while peer contexts and shared VA reservations remain alive.
    pub(super) fn destroy_execution_resources(&mut self) -> bool {
        if self.context.is_null() {
            return true;
        }
        unsafe {
            let mut previous = null_mut();
            let had_previous = (self.driver.context_get)(&mut previous) == 0;
            if (self.driver.context_set)(self.context) != 0 {
                if had_previous && previous != self.context {
                    let _ = (self.driver.context_set)(previous);
                }
                std::mem::forget(self.driver.clone());
                self.context = null_mut();
                return false;
            }
            if let Some(partition) = self.green_partition.as_mut() {
                partition.destroy_streams(&self.driver);
            }
            for executable in self.executables.drain(..).rev() {
                (self.driver.executable_destroy)(executable);
            }
            for graph in self.templates.drain(..).rev() {
                (self.driver.graph_destroy)(graph);
            }
            for (_, event) in std::mem::take(&mut self.events) {
                (self.driver.event_destroy)(event);
            }
            for module in self.modules.drain(..).rev() {
                (self.driver.module_unload)(module);
            }
            if let Some(worker) = &self.persistent_worker {
                worker.invalidate_metrics();
            }
            if let Some(mut wd) = self.cpu_moe_watchdog.take() {
                wd.stop_and_join();
            }
            for (_alloc_name, allocation) in std::mem::take(&mut self.allocations) {
                if allocation.nbytes == 0 {
                    continue;
                }
                match (allocation.memory, allocation.fixed) {
                    (Memory::Device, false) => {
                        (self.driver.free)(allocation.base);
                    }
                    (Memory::Device, true) => {
                        for &(address, bytes) in &allocation.mappings {
                            (self.driver.unmap)(address, bytes);
                        }
                    }
                    (Memory::MappedHost, _) => {
                        #[cfg(unix)]
                        {
                            if _alloc_name == ERGO_CPU_MOE_MAILBOX_NAME {
                                disable_ergo_cpu_moe_mailbox(
                                    allocation.address as *mut u8,
                                    allocation.nbytes,
                                );
                            }
                            (self.driver.host_unregister)(allocation.address as Handle);
                            libc::munmap(allocation.address as Handle, allocation.nbytes);
                        }
                    }
                    (Memory::Peer, _) => {}
                }
            }
            for handle in self.elastic_handles.drain(..) {
                (self.driver.physical_release)(handle.handle);
            }
            #[cfg(windows)]
            for (address, bytes) in self.host_mappings.drain(..).rev() {
                (self.driver.unmap)(address, bytes);
            }
            self.persistent_worker = None;
            if had_previous && previous != self.context {
                (self.driver.context_set)(previous);
            }
            true
        }
    }

    /// Phase 3 of teardown: destroy green contexts, release VA reservations, and destroy or
    /// release this rank's CUDA context.
    fn resolve_execution_buffer_addr(&self, core: &Core, name: &str) -> Option<(u64, usize)> {
        let execution = core.execution.as_ref()?;
        let buffer = execution.buffers.iter().find(|b| b.name == name)?;
        let reference = buffer.reference.as_ref()?;
        let storage = self.allocations.get(&reference.allocation)?;
        let addr = storage.address.checked_add(reference.offset)?;
        let nbytes = usize::try_from(buffer.nbytes).ok()?;
        Some((addr, nbytes))
    }

    pub(super) fn release_reservations_and_context(&mut self) {
        if self.context.is_null() {
            return;
        }
        let context = std::mem::replace(&mut self.context, null_mut());
        unsafe {
            let mut previous = null_mut();
            let had_previous = (self.driver.context_get)(&mut previous) == 0;
            if (self.driver.context_set)(context) != 0 {
                std::mem::forget(self.driver.clone());
                return;
            }
            let mut previous_destroyed = false;
            if let Some(mut partition) = self.green_partition.take() {
                if previous == partition.worker_context
                    || previous == partition.compute_context
                    || (!partition.codec_context.is_null() && previous == partition.codec_context)
                {
                    previous_destroyed = true;
                }
                partition.destroy_green_contexts(&self.driver);
            }
            for (address, size) in self.reservations.drain(..).rev() {
                (self.driver.release_address)(address, size);
            }
            if self.primary_context {
                if !had_previous || previous == context || previous_destroyed {
                    let _ = (self.driver.context_set)(null_mut());
                }
                (self.driver.primary_ctx_release)(self.device);
            } else {
                (self.driver.context_destroy)(context);
            }
            if had_previous && previous != context && !previous_destroyed {
                (self.driver.context_set)(previous);
            }
        }
    }
}

impl Drop for NativeResources {
    fn drop(&mut self) {
        // SAFETY: This owner is the sole resource destroyer. On a failed drain,
        // retain the driver and all GPU resources until process termination.
        if self.drain_execution_context() && self.destroy_execution_resources() {
            self.release_reservations_and_context();
        }
    }
}

unsafe fn apply_context_settings(
    driver: &Driver,
    context: Handle,
    settings: &format::Context,
) -> Result<()> {
    unsafe {
        let mut previous = null_mut();
        let had_previous = (driver.context_get)(&mut previous) == 0;
        driver.check("cuCtxSetCurrent", (driver.context_set)(context))?;
        let configured = (|| -> Result<()> {
            for [limit, value] in &settings.limits {
                driver.check(
                    "cuCtxSetLimit",
                    (driver.context_limit)(*limit as i32, *value),
                )?;
            }
            driver.check(
                "cuCtxSetCacheConfig",
                (driver.context_cache)(settings.cache),
            )
        })();
        if had_previous && previous != context {
            let _ = (driver.context_set)(previous);
        }
        configured
    }
}

#[cfg(test)]
mod peer_usage_tests {
    use super::*;
    use format::{Allocation, Attribute, Function, Module};

    fn storage(address: u64, nbytes: usize, memory: Memory) -> Storage {
        Storage {
            base: address,
            address,
            nbytes,
            memory,
            fixed: true,
            mappings: Vec::new(),
        }
    }

    fn minimal_core(allocations: Vec<Allocation>, functions: Vec<Function>) -> Core {
        Core {
            resources: HashMap::new(),
            architecture: [12, 0],
            allocations,
            modules: vec![Module {
                name: "mod0".into(),
                file: "mod0.cubin".into(),
                globals: Vec::new(),
            }],
            functions,
            graphs: Vec::new(),
            reservations: Vec::new(),
            execution: None,
            context: format::Context::default(),
            events: Vec::new(),
        }
    }

    fn alloc_desc(name: &str, address: u64, nbytes: usize, memory: Memory, relocations: Vec<Relocation>) -> Allocation {
        Allocation {
            name: name.into(),
            nbytes,
            alignment: 256,
            file: None,
            data_spans: Vec::new(),
            sources: Vec::new(),
            relocations,
            address: Some(address),
            memory,
            sizing: None,
        }
    }

    #[test]
    fn node_peer_usage_distinguishes_peer_copy_nodes_from_kernel_and_table_peer_access() {
        let peer_addr = 0x0000_7f00_1000_0000u64;
        let table_addr = 0x0000_7f00_2000_0000u64;
        let reloc_table_addr = 0x0000_7f00_3000_0000u64;
        let local_addr = 0x0000_7f00_4000_0000u64;

        let mut allocations = HashMap::new();
        allocations.insert("peer_slab".into(), storage(peer_addr, 4096, Memory::Peer));
        allocations.insert("rank_data".into(), storage(table_addr, 4096, Memory::Device));
        allocations.insert(
            "reloc_table".into(),
            storage(reloc_table_addr, 4096, Memory::Device),
        );
        allocations.insert("local_buf".into(), storage(local_addr, 4096, Memory::Device));

        let core = minimal_core(
            vec![
                alloc_desc("peer_slab", peer_addr, 4096, Memory::Peer, vec![]),
                alloc_desc("rank_data", table_addr, 4096, Memory::Device, vec![]),
                alloc_desc(
                    "reloc_table",
                    reloc_table_addr,
                    4096,
                    Memory::Device,
                    vec![Relocation {
                        offset: 0,
                        target: Reference {
                            allocation: "peer_slab".into(),
                            offset: 64,
                        },
                        kind: RelocationKind::Pointer,
                    }],
                ),
                alloc_desc("local_buf", local_addr, 4096, Memory::Device, vec![]),
            ],
            vec![
                Function {
                    id: 0,
                    module: "mod0".into(),
                    symbol: "k0".into(),
                    parameter_sizes: vec![],
                    attributes: vec![],
                },
                Function {
                    id: 1,
                    module: "peer_mod".into(),
                    symbol: "k1".into(),
                    parameter_sizes: vec![],
                    attributes: vec![],
                },
            ],
        );

        let peer_intervals = peer_address_intervals(&allocations);
        let mut table_bytes = vec![0u8; 32];
        table_bytes[8..16].copy_from_slice(&(peer_addr + 128).to_le_bytes());
        assert!(contains_interval_address(&table_bytes, &peer_intervals, Some(0)));
        assert!(!contains_interval_address(&[0u8; 32], &peer_intervals, Some(0)));

        let payload_peer_tables: HashSet<String> = ["rank_data".to_string()].into_iter().collect();
        let (peer_refs, peer_ref_intervals) =
            collect_peer_referencing_allocations(&core, &allocations, &payload_peer_tables);
        assert!(peer_refs.contains("peer_slab"));
        assert!(peer_refs.contains("rank_data"));
        assert!(peer_refs.contains("reloc_table"));
        assert!(!peer_refs.contains("local_buf"));

        let function_modules: HashMap<usize, &str> =
            core.functions.iter().map(|f| (f.id, f.module.as_str())).collect();
        let peer_modules: HashSet<String> = ["peer_mod".to_string()].into_iter().collect();

        // 1. Copy Engine Node::Copy with Memory::Peer sets BOTH flags.
        let peer_copy = Node::Copy {
            source: Reference {
                allocation: "local_buf".into(),
                offset: 0,
            },
            destination: Reference {
                allocation: "peer_slab".into(),
                offset: 0,
            },
            nbytes: 64,
        };
        assert_eq!(
            node_peer_usage(
                &peer_copy,
                &function_modules,
                &allocations,
                &peer_refs,
                &peer_ref_intervals,
                &peer_modules,
            ),
            (true, true)
        );

        // 2. Local Node::Copy sets neither flag.
        let local_copy = Node::Copy {
            source: Reference {
                allocation: "local_buf".into(),
                offset: 0,
            },
            destination: Reference {
                allocation: "local_buf".into(),
                offset: 128,
            },
            nbytes: 64,
        };
        assert_eq!(
            node_peer_usage(
                &local_copy,
                &function_modules,
                &allocations,
                &peer_refs,
                &peer_ref_intervals,
                &peer_modules,
            ),
            (false, false)
        );

        // 3. Kernel passing raw fixed Memory::Peer address (e.g., PCIeTwoShotBF16) sets peer_access only.
        let kernel_inline_peer = Node::Kernel {
            function: 0,
            grid: [1, 1, 1],
            block: [32, 1, 1],
            shared: 0,
            arguments: vec![Blob {
                data: (peer_addr + 256).to_le_bytes().to_vec(),
                relocations: vec![],
            }],
            attributes: vec![],
        };
        assert_eq!(
            node_peer_usage(
                &kernel_inline_peer,
                &function_modules,
                &allocations,
                &peer_refs,
                &peer_ref_intervals,
                &peer_modules,
            ),
            (false, true)
        );

        // 4. Kernel passing raw address into payload-scanned rank_data table (e.g., PCIeOneshotAllReducePool).
        let kernel_rank_data = Node::Kernel {
            function: 0,
            grid: [1, 1, 1],
            block: [32, 1, 1],
            shared: 0,
            arguments: vec![Blob {
                data: (table_addr + 128).to_le_bytes().to_vec(),
                relocations: vec![],
            }],
            attributes: vec![],
        };
        assert_eq!(
            node_peer_usage(
                &kernel_rank_data,
                &function_modules,
                &allocations,
                &peer_refs,
                &peer_ref_intervals,
                &peer_modules,
            ),
            (false, true)
        );

        // 5. Kernel with relocation into reloc_table or peer_slab via attribute.
        let kernel_attr_reloc = Node::Kernel {
            function: 0,
            grid: [1, 1, 1],
            block: [32, 1, 1],
            shared: 0,
            arguments: vec![Blob {
                data: local_addr.to_le_bytes().to_vec(),
                relocations: vec![],
            }],
            attributes: vec![Attribute {
                id: 1,
                value: Blob {
                    data: vec![0u8; 64],
                    relocations: vec![Relocation {
                        offset: 0,
                        target: Reference {
                            allocation: "reloc_table".into(),
                            offset: 0,
                        },
                        kind: RelocationKind::Pointer,
                    }],
                },
            }],
        };
        assert_eq!(
            node_peer_usage(
                &kernel_attr_reloc,
                &function_modules,
                &allocations,
                &peer_refs,
                &peer_ref_intervals,
                &peer_modules,
            ),
            (false, true)
        );

        // 6. Kernel in a module whose global references Memory::Peer.
        let kernel_peer_module = Node::Kernel {
            function: 1,
            grid: [1, 1, 1],
            block: [32, 1, 1],
            shared: 0,
            arguments: vec![Blob {
                data: local_addr.to_le_bytes().to_vec(),
                relocations: vec![],
            }],
            attributes: vec![],
        };
        assert_eq!(
            node_peer_usage(
                &kernel_peer_module,
                &function_modules,
                &allocations,
                &peer_refs,
                &peer_ref_intervals,
                &peer_modules,
            ),
            (false, true)
        );

        // 7. Purely local kernel sets neither flag.
        let local_kernel = Node::Kernel {
            function: 0,
            grid: [1, 1, 1],
            block: [32, 1, 1],
            shared: 0,
            arguments: vec![Blob {
                data: local_addr.to_le_bytes().to_vec(),
                relocations: vec![],
            }],
            attributes: vec![],
        };
        assert_eq!(
            node_peer_usage(
                &local_kernel,
                &function_modules,
                &allocations,
                &peer_refs,
                &peer_ref_intervals,
                &peer_modules,
            ),
            (false, false)
        );
    }

    #[test]
    fn stop_rank_workers_evaluates_both_stops_without_short_circuiting() {
        let mut transfers_stopped = false;
        let ok = stop_rank_workers(
            || Err(invalid("persistent worker drain failed")),
            || {
                transfers_stopped = true;
                Ok(())
            },
        );
        assert!(!ok);
        assert!(
            transfers_stopped,
            "stop_async_transfers must run even when stop_persistent_worker fails"
        );

        let mut worker_stopped = false;
        let ok = stop_rank_workers(
            || {
                worker_stopped = true;
                Ok(())
            },
            || Err(invalid("async transfer drain failed")),
        );
        assert!(!ok);
        assert!(worker_stopped);

        assert!(stop_rank_workers(|| Ok(()), || Ok(())));
    }

    #[test]
    fn ergo_cpu_moe_watchdog_late_attach_timeout_kill_and_rearm() {
        let mut buf = vec![0u8; 4096];
        let base = buf.as_mut_ptr();
        let sid: u64 = 0xCAFE_BABE_1234_5678;
        let mut wd = ErgoCpuMoeWatchdogState::new(0, sid);
        unsafe {
            std::ptr::write_unaligned(base.add(0) as *mut u32, ERGO_CPU_MOE_MAGIC);
            std::ptr::write_unaligned(base.add(8) as *mut u32, 0u32);
            std::ptr::write_unaligned(base.add(32) as *mut u64, sid);

            assert!(!wd.poll_once(base));
            assert_eq!(std::ptr::read_unaligned(base.add(8) as *const u32), 0);

            let stats = base.add(ERGO_CPU_MOE_OFF_STATS);
            std::ptr::write_unaligned(stats.add(0) as *mut u64, sid);
            std::ptr::write_unaligned(stats.add(8) as *mut u64, 1_000_000u64);
            std::ptr::write_unaligned(stats.add(36) as *mut u32, ERGO_CPU_MOE_DAEMON_ATTACHED);
            assert!(wd.poll_once(base));
            assert_eq!(std::ptr::read_unaligned(base.add(8) as *const u32), 1);
            assert_eq!(std::ptr::read_unaligned(stats.add(32) as *const u32), 0);
            assert!(ergo_cpu_moe_is_attached());

            std::ptr::write_unaligned(base.add(ERGO_CPU_MOE_OFF_REQ) as *mut u64, 42u64);
            std::ptr::write_unaligned(base.add(ERGO_CPU_MOE_OFF_READY) as *mut u64, 41u64);
            std::ptr::write_unaligned(stats.add(24) as *mut u32, 1u32);
            std::ptr::write_unaligned(base.add(8) as *mut u32, 0u32);

            assert!(!wd.poll_once(base));
            assert!(!wd.poll_once(base));
            assert_eq!(std::ptr::read_unaligned(base.add(8) as *const u32), 0);

            std::ptr::write_unaligned(stats.add(8) as *mut u64, 2_000_000u64);
            assert!(!wd.poll_once(base));
            assert_eq!(std::ptr::read_unaligned(base.add(8) as *const u32), 0);

            std::ptr::write_unaligned(base.add(ERGO_CPU_MOE_OFF_READY) as *mut u64, 42u64);
            assert!(wd.poll_once(base));
            assert_eq!(std::ptr::read_unaligned(base.add(8) as *const u32), 1);
            assert_eq!(std::ptr::read_unaligned(stats.add(32) as *const u32), 1);

            // P3: Stale heartbeat (>50ms) while enabled proactively disables the rank!
            wd.hb_stale_since = Some(std::time::Instant::now() - std::time::Duration::from_millis(80));
            assert!(!wd.poll_once(base));
            assert_eq!(std::ptr::read_unaligned(base.add(8) as *const u32), 0);
            wd.set_attached_metric(false);
        }

        // P3: Session IDs must be strictly unique across reloads (never OnceLock-cached).
        let s1 = ergo_cpu_moe_session_id();
        let s2 = ergo_cpu_moe_session_id();
        assert_ne!(s1, 0);
        assert_ne!(s2, 0);
        assert_ne!(s1, s2);
    }

    #[test]
    fn dtype_int16_parses_for_elastic_freq_table() {
        let dt = crate::execution::Dtype::try_from("int16").expect("int16 dtype must be accepted");
        assert_eq!(dt, crate::execution::Dtype::Int16);
        assert_eq!(dt.size(), 2);
    }

    #[test]
    fn parse_and_init_ergo_force_cold_masks() {
        let mut page = vec![0x5Au8; 4096];
        unsafe {
            init_ergo_cpu_moe_hot_masks(page.as_mut_ptr(), page.len(), 0, Some("5:206, L01/E000"))
                .expect("valid force_cold spec must succeed");
        }
        // Bytes [0..2048) must all be 0xFF (all-hot default prior to Step 1).
        assert!(page[..2048].iter().all(|&b| b == 0xFF));
        // L05/E206 -> layer0=4, rk=3 (206>>6), le=14 (206&63) -> offset = 2048 + (4*4 + 3)*8
        let off_l5_r3 = 2048 + (4 * 4 + 3) * 8;
        let m_l5_r3 = u64::from_le_bytes(page[off_l5_r3..off_l5_r3 + 8].try_into().unwrap());
        assert_eq!(m_l5_r3, 1u64 << 14);
        // L01/E000 -> layer0=0, rk=0, le=0 -> offset = 2048
        let m_l1_r0 = u64::from_le_bytes(page[2048..2056].try_into().unwrap());
        assert_eq!(m_l1_r0, 1u64);
        // Unspecified slot must remain 0.
        let off_l5_r2 = 2048 + (4 * 4 + 2) * 8;
        let m_l5_r2 = u64::from_le_bytes(page[off_l5_r2..off_l5_r2 + 8].try_into().unwrap());
        assert_eq!(m_l5_r2, 0u64);
        // Out-of-range layer/expert must fail loudly.
        assert!(parse_ergo_force_cold_spec("64:0").is_err());
        assert!(parse_ergo_force_cold_spec("5:256").is_err());
    }
}
