/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Static double-mapped CUDA VMM aliasing for elastic GPU LRU expert caches.
//!
//! Upper expert slot bands in `elastic-L{layer}-{w13,w2}` are backed by
//! `2 MiB`-aligned `CUmemGenericAllocationHandle`s retained during fixed memory
//! allocation and double-mapped at `offset = 0` for their full size into upper
//! `kv_packed` pages during cache allocation (satisfying NVIDIA Linux driver
//! 615.71.x full-handle alias rules with zero runtime `cuMemMap` and zero CUDA
//! graph recapture).

use std::collections::{BTreeMap, HashSet};
use std::ffi::c_void;
use std::ptr::null_mut;

use crate::Result;
use crate::execution::{ElasticBandSpec, ElasticManifest};
use crate::model::contract::{ElasticExpertBandContract, ElasticExpertCacheContract};

use super::driver::{AllocationProperties, Driver, Location};
use super::format::{Allocation, Core, Memory, invalid};
use super::{NativeResources, Storage};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum ElasticTensorKind {
    W13,
    W2,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct ElasticPhysicalHandle {
    pub band_id: u32,
    pub layer: u32,
    pub kind: ElasticTensorKind,
    pub handle: u64,
    pub nbytes: usize,
}

/// Match `"elastic-L{layer}-w13"` or `"elastic-L{layer}-w2"`.
pub(super) fn parse_elastic_allocation_name(name: &str) -> Option<(u32, ElasticTensorKind)> {
    let rest = name.strip_prefix("elastic-L")?;
    if let Some(layer_str) = rest.strip_suffix("-w13") {
        return Some((layer_str.parse().ok()?, ElasticTensorKind::W13));
    }
    if let Some(layer_str) = rest.strip_suffix("-w2") {
        return Some((layer_str.parse().ok()?, ElasticTensorKind::W2));
    }
    None
}

/// Validate `elastic_expert_cache` and return bands in shrink yield order
/// (highest `band_id` / highest slot range first).
pub(super) fn validate_contract(
    spec: &ElasticExpertCacheContract,
) -> Result<Vec<ElasticExpertBandContract>> {
    if spec.num_experts == 0
        || spec.min_slots == 0
        || spec.min_slots >= spec.max_slots
        || spec.max_slots > spec.num_experts
    {
        return Err(invalid(format!(
            "invalid elastic expert cache slot bounds: num_experts={}, min_slots={}, max_slots={}",
            spec.num_experts, spec.min_slots, spec.max_slots
        )));
    }
    if spec.w13_bytes_per_slot == 0 {
        return Err(invalid("elastic expert cache w13_bytes_per_slot must be positive"));
    }
    if spec.bands.is_empty() || spec.layers.is_empty() {
        return Err(invalid("elastic expert cache requires at least one band and one layer"));
    }
    let unique_layers: HashSet<u32> = spec.layers.iter().copied().collect();
    if unique_layers.len() != spec.layers.len() {
        return Err(invalid("elastic expert cache declares duplicate layer indices"));
    }
    for (&layer, &sb) in &spec.layer_w13_bytes_per_slot {
        if !unique_layers.contains(&layer) || sb == 0 {
            return Err(invalid(format!(
                "invalid layer_w13_bytes_per_slot override for layer {layer}: {sb}"
            )));
        }
    }
    for (&layer, &sb) in &spec.layer_w2_bytes_per_slot {
        if !unique_layers.contains(&layer) || (spec.w2_bytes_per_slot == 0 && sb > 0) || (spec.w2_bytes_per_slot > 0 && sb == 0) {
            return Err(invalid(format!(
                "invalid layer_w2_bytes_per_slot override for layer {layer}: {sb}"
            )));
        }
    }
    let mut ascending = spec.bands.clone();
    ascending.sort_by_key(|band| band.slot_start);
    let mut cursor = spec.min_slots;
    let mut seen_ids = HashSet::with_capacity(ascending.len());
    let mut prev_id: Option<u32> = None;
    for band in &ascending {
        if band.slot_start != cursor || band.slot_end <= band.slot_start {
            return Err(invalid(format!(
                "elastic bands must contiguously partition [{}..{}); band {} has [{}..{})",
                spec.min_slots, spec.max_slots, band.band_id, band.slot_start, band.slot_end
            )));
        }
        if !seen_ids.insert(band.band_id) {
            return Err(invalid(format!("duplicate elastic band_id {}", band.band_id)));
        }
        if let Some(prev) = prev_id
            && band.band_id <= prev
        {
            return Err(invalid(
                "elastic band_id must increase monotonically with slot_start",
            ));
        }
        prev_id = Some(band.band_id);
        cursor = band.slot_end;
    }
    if cursor != spec.max_slots {
        return Err(invalid(format!(
            "elastic bands end at slot {cursor}, expected max_slots {}",
            spec.max_slots
        )));
    }
    ascending.reverse();
    Ok(ascending)
}

/// Valid discrete active slot states in descending order (`[max_slots, ..., min_slots]`).
pub(super) fn discrete_slot_levels(
    spec: &ElasticExpertCacheContract,
    bands_yield_order: &[ElasticExpertBandContract],
) -> Vec<u32> {
    let mut levels = Vec::with_capacity(bands_yield_order.len() + 1);
    levels.push(spec.max_slots);
    for band in bands_yield_order {
        levels.push(band.slot_start);
    }
    levels
}

/// Snap a requested slot count to the smallest valid discrete band boundary `>= requested`
/// (clamped to `[min_slots, max_slots]`).
pub(super) fn snap_slots_to_band(levels_desc: &[u32], requested: u32) -> u32 {
    let min_slots = *levels_desc.last().unwrap_or(&0);
    let max_slots = *levels_desc.first().unwrap_or(&0);
    let clamped = requested.clamp(min_slots, max_slots);
    // Walk ascending (reverse of levels_desc) to pick the smallest boundary >= clamped.
    for &level in levels_desc.iter().rev() {
        if level >= clamped {
            return level;
        }
    }
    max_slots
}

/// Resolve the startup seeded active slot count, honoring `FLARE_ELASTIC_FORCE_SLOTS`
/// and `FLARE_ELASTIC_MAX_SLOTS` when set.
pub(super) fn resolve_initial_active_slots(
    spec: &ElasticExpertCacheContract,
    bands_yield_order: &[ElasticExpertBandContract],
) -> Result<u32> {
    let levels = discrete_slot_levels(spec, bands_yield_order);
    if let Ok(raw) = std::env::var("FLARE_ELASTIC_FORCE_SLOTS") {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            let value: u32 = trimmed.parse().map_err(|_| {
                invalid(format!("invalid FLARE_ELASTIC_FORCE_SLOTS={trimmed:?}"))
            })?;
            return Ok(snap_slots_to_band(&levels, value));
        }
    }
    if let Ok(raw) = std::env::var("FLARE_ELASTIC_MAX_SLOTS") {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            let value: u32 = trimmed.parse().map_err(|_| {
                invalid(format!("invalid FLARE_ELASTIC_MAX_SLOTS={trimmed:?}"))
            })?;
            return Ok(snap_slots_to_band(&levels, value));
        }
    }
    Ok(spec.max_slots)
}

/// Validate per-rank elastic handles and compute each band's byte total in yield order.
pub(super) fn band_byte_totals(
    ranks: &[NativeResources],
    bands_yield_order: &[ElasticExpertBandContract],
    alignment: u64,
) -> Result<(Vec<u64>, u64)> {
    if ranks.is_empty() {
        return Err(invalid("elastic expert cache requires at least one rank"));
    }
    let mut expected: Option<Vec<u64>> = None;
    for (rank_idx, rank) in ranks.iter().enumerate() {
        let mut by_band: BTreeMap<u32, u64> = BTreeMap::new();
        for h in &rank.elastic_handles {
            let entry = by_band.entry(h.band_id).or_insert(0);
            *entry = entry
                .checked_add(h.nbytes as u64)
                .ok_or_else(|| invalid("elastic band byte total overflow"))?;
        }
        let mut totals = Vec::with_capacity(bands_yield_order.len());
        for band in bands_yield_order {
            let bytes = by_band.remove(&band.band_id).ok_or_else(|| {
                invalid(format!(
                    "rank {rank_idx} is missing elastic physical handles for band {}",
                    band.band_id
                ))
            })?;
            if bytes == 0 || bytes % alignment != 0 {
                return Err(invalid(format!(
                    "rank {rank_idx} elastic band {} size {bytes} is not aligned to {alignment}",
                    band.band_id
                )));
            }
            totals.push(bytes);
        }
        if !by_band.is_empty() {
            return Err(invalid(format!(
                "rank {rank_idx} retained elastic handles for undeclared bands"
            )));
        }
        if let Some(prev) = &expected {
            if prev != &totals {
                return Err(invalid(format!(
                    "rank {rank_idx} elastic band byte totals differ from rank 0"
                )));
            }
        } else {
            expected = Some(totals);
        }
    }
    let totals = expected.unwrap();
    let total_bytes = totals
        .iter()
        .try_fold(0u64, |acc, &n| acc.checked_add(n))
        .ok_or_else(|| invalid("total elastic bytes overflow"))?;
    Ok((totals, total_bytes))
}

/// Build the runtime [`ElasticManifest`] from the validated contract and mapped KV layout.
#[allow(clippy::too_many_arguments)]
pub(super) fn build_manifest(
    spec: &ElasticExpertCacheContract,
    bands_yield_order: &[ElasticExpertBandContract],
    band_bytes: &[u64],
    base_bytes_aligned: u64,
    kv_unit_bytes: u64,
    page_tokens: u64,
    total_pages: u64,
    initial_active_slots: u32,
) -> Result<ElasticManifest> {
    let total_pages_u32 = u32::try_from(total_pages)
        .map_err(|_| invalid("total KV pages exceed u32 page ids"))?;
    let base_kv_pages = u32::try_from((base_bytes_aligned / kv_unit_bytes).min(total_pages))
        .map_err(|_| invalid("base KV pages exceed u32 page ids"))?;
    let mut cursor = base_bytes_aligned;
    let mut bands = Vec::with_capacity(bands_yield_order.len());
    for (band, &bytes) in bands_yield_order.iter().zip(band_bytes) {
        let byte_lo = cursor;
        let byte_hi = cursor
            .checked_add(bytes)
            .ok_or_else(|| invalid("elastic KV band byte offset overflow"))?;
        let page_lo = (byte_lo / kv_unit_bytes).min(total_pages) as u32;
        let page_hi = byte_hi.div_ceil(kv_unit_bytes).min(total_pages) as u32;
        bands.push(ElasticBandSpec {
            band_id: band.band_id,
            slot_start: band.slot_start,
            slot_end: band.slot_end,
            kv_pages: page_lo..page_hi.min(total_pages_u32),
        });
        cursor = byte_hi;
    }
    Ok(ElasticManifest {
        num_experts: spec.num_experts,
        min_slots: spec.min_slots,
        max_slots: spec.max_slots,
        initial_active_slots,
        kv_unit_bytes,
        page_tokens,
        base_kv_pages,
        bands,
        layers: spec.layers.clone(),
    })
}

struct StreamGuard<'a> {
    driver: &'a Driver,
    handle: *mut c_void,
}

impl Drop for StreamGuard<'_> {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            // SAFETY: The stream was created in this context and synchronized or failed cleanly.
            unsafe {
                (self.driver.stream_destroy)(self.handle);
            }
        }
    }
}

#[derive(Clone, Debug)]
pub(super) struct LayerPinPlan {
    pub slot_to_expert: Vec<i32>,
    pub expert_to_slot: Vec<i32>,
    pub pinned_mask: u64,
    pub freq_seed: Vec<u16>,
}

/// Parse an Improvement 3 work-domain pin file (`FLARE_ERGO_EXL3_PIN_FILE`) for one EP rank.
///
/// Maps global expert IDs to this rank's contiguous local slice `[rank*E_l .. (rank+1)*E_l)`.
/// Places the top `min_slots` local experts into slots `0..min_slots-1` (protected from both
/// TinyLFU eviction via `pinned_mask` and Elastic VMM shrink, which only drops upper slots
/// `>= min_slots`), and fills slots `min_slots..seed_slots-1` with the next highest-ranked
/// local experts. Any missing local experts fall back to ascending local-id order.
pub(super) fn parse_ergo_pin_file_json(
    raw_json: &str,
    num_local_experts: usize,
    rank: usize,
    min_slots: usize,
    max_slots: usize,
    seed_slots: usize,
    layers: &[u32],
) -> Result<BTreeMap<u32, LayerPinPlan>> {
    let parsed: serde_json::Value = serde_json::from_str(raw_json)
        .map_err(|err| invalid(format!("invalid FLARE_ERGO_EXL3_PIN_FILE JSON: {err}")))?;
    let layers_obj = parsed
        .get("layers")
        .and_then(|v| v.as_object())
        .ok_or_else(|| invalid("FLARE_ERGO_EXL3_PIN_FILE missing top-level 'layers' object"))?;

    let base_ge = rank * num_local_experts;
    let end_ge = base_ge + num_local_experts;
    let pin_count = min_slots.min(seed_slots).min(num_local_experts).min(64);
    let pinned_mask: u64 = if pin_count >= 64 {
        u64::MAX
    } else if pin_count == 0 {
        0
    } else {
        (1u64 << pin_count) - 1
    };

    let mut out = BTreeMap::new();
    for &layer in layers {
        let mut ranked: Vec<(usize, f64)> = Vec::with_capacity(num_local_experts);
        let mut seen = vec![false; num_local_experts];
        if let Some(entries) = layers_obj
            .get(&layer.to_string())
            .and_then(|v| v.as_array())
        {
            for (idx, item) in entries.iter().enumerate() {
                let (ge_opt, score) = if let Some(obj) = item.as_object() {
                    let ge = obj.get("expert").and_then(|v| v.as_u64()).map(|v| v as usize);
                    let cnt = obj
                        .get("count")
                        .and_then(|v| v.as_f64())
                        .unwrap_or_else(|| (entries.len().saturating_sub(idx)) as f64);
                    (ge, cnt.max(0.0))
                } else {
                    let ge = item.as_u64().map(|v| v as usize);
                    (ge, (entries.len().saturating_sub(idx)) as f64)
                };
                if let Some(ge) = ge_opt
                    && ge >= base_ge
                    && ge < end_ge
                {
                    let le = ge - base_ge;
                    if !seen[le] {
                        seen[le] = true;
                        ranked.push((le, score));
                    }
                }
            }
        }
        // Fill any omitted local experts deterministically in ascending local-id order.
        for (le, was_seen) in seen.iter().enumerate() {
            if !was_seen {
                ranked.push((le, 0.0));
            }
        }

        let mut slot_to_expert = vec![-1i32; max_slots];
        let mut expert_to_slot = vec![-1i32; num_local_experts];
        for (slot, &(le, _)) in ranked.iter().take(seed_slots).enumerate() {
            slot_to_expert[slot] = le as i32;
            expert_to_slot[le] = slot as i32;
        }

        // Seed TinyLFU freq_table scaled into [1..64] so periodic halving keeps adapting smoothly.
        let max_score = ranked
            .iter()
            .map(|(_, s)| *s)
            .fold(0.0f64, f64::max);
        let mut freq_seed = vec![0u16; num_local_experts];
        if max_score > 0.0 {
            for &(le, s) in &ranked {
                if s > 0.0 {
                    let scaled = ((s / max_score) * 63.0).round() as u16 + 1;
                    freq_seed[le] = scaled.min(64);
                }
            }
        } else {
            for (rank_pos, &(le, _)) in ranked.iter().take(seed_slots).enumerate() {
                freq_seed[le] = (64usize.saturating_sub(rank_pos)).max(1) as u16;
            }
        }

        out.insert(
            layer,
            LayerPinPlan {
                slot_to_expert,
                expert_to_slot,
                pinned_mask,
                freq_seed,
            },
        );
    }
    Ok(out)
}

impl NativeResources {
    /// Allocate an elastic expert tensor (`elastic-L{layer}-{w13,w2}`) as one pinned base
    /// handle `[0..min_slots)` plus one retained physical handle per elastic band.
    ///
    /// # Safety
    /// Caller must hold `self.context` current and ensure `allocation.address` lies within a
    /// live CUDA VA reservation.
    pub(super) unsafe fn allocate_elastic_allocation(
        &mut self,
        allocation: &Allocation,
        layer: u32,
        kind: ElasticTensorKind,
        spec: &ElasticExpertCacheContract,
        bands_yield_order: &[ElasticExpertBandContract],
    ) -> Result<()> {
        if !spec.layers.contains(&layer) {
            return Err(invalid(format!(
                "allocation {:?} references undeclared elastic layer {layer}",
                allocation.name
            )));
        }
        let address = allocation
            .address
            .ok_or_else(|| invalid("elastic allocation requires a fixed virtual address"))?;
        if !matches!(allocation.memory, Memory::Device) {
            return Err(invalid("elastic allocation must reside in device memory"));
        }
        let raw_bytes_per_slot = match kind {
            ElasticTensorKind::W13 => spec.w13_bytes_per_slot_for_layer(layer),
            ElasticTensorKind::W2 => {
                let w2_sb = spec.w2_bytes_per_slot_for_layer(layer);
                if w2_sb == 0 {
                    return Err(invalid(format!(
                        "allocation {:?} uses W2 slot storage, but contract declares w2_bytes_per_slot == 0 (single-tensor layout)",
                        allocation.name
                    )));
                }
                w2_sb
            }
        };
        let bytes_per_slot = usize::try_from(raw_bytes_per_slot)
            .map_err(|_| invalid("elastic slot bytes overflow usize"))?;
        let alignment = allocation.alignment;
        if alignment == 0 || (address as usize) % alignment != 0 {
            return Err(invalid(format!(
                "elastic allocation {:?} address {address:#x} is not aligned to {alignment}",
                allocation.name
            )));
        }
        let base_bytes = (spec.min_slots as usize)
            .checked_mul(bytes_per_slot)
            .ok_or_else(|| invalid("elastic base bytes overflow"))?;
        let max_bytes = (spec.max_slots as usize)
            .checked_mul(bytes_per_slot)
            .ok_or_else(|| invalid("elastic max bytes overflow"))?;
        if base_bytes == 0 || base_bytes % alignment != 0 {
            return Err(invalid(format!(
                "elastic base size {base_bytes} for {:?} is not aligned to {alignment}",
                allocation.name
            )));
        }
        if allocation.nbytes < max_bytes || (allocation.nbytes - max_bytes) % alignment != 0 {
            return Err(invalid(format!(
                "elastic allocation {:?} size {} incompatible with max_bytes {max_bytes} and alignment {alignment}",
                allocation.name, allocation.nbytes
            )));
        }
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
        // Insert the Storage record first so any subsequent mapping failure is unmapped on Drop.
        self.allocations.insert(
            allocation.name.clone(),
            Storage {
                base: 0,
                address,
                nbytes: allocation.nbytes,
                memory: Memory::Device,
                fixed: true,
                mappings: Vec::with_capacity(bands_yield_order.len() + 2),
            },
        );
        unsafe {
            // 1. Pinned base handle [0 .. min_slots) — never aliased to KV, release handle immediately.
            let mut physical = 0u64;
            self.driver.check(
                "cuMemCreate",
                (self.driver.physical_create)(&mut physical, base_bytes, &properties, 0),
            )?;
            let mapped = (self.driver.map)(address, base_bytes, 0, physical, 0);
            (self.driver.physical_release)(physical);
            self.driver.check("cuMemMap", mapped)?;
            self.allocations
                .get_mut(&allocation.name)
                .unwrap()
                .mappings
                .push((address, base_bytes));

            // 2. One retained physical handle per elastic band (ascending slot order).
            for band in bands_yield_order.iter().rev() {
                let offset_bytes = (band.slot_start as usize)
                    .checked_mul(bytes_per_slot)
                    .ok_or_else(|| invalid("elastic band offset overflow"))?;
                let band_bytes = ((band.slot_end - band.slot_start) as usize)
                    .checked_mul(bytes_per_slot)
                    .ok_or_else(|| invalid("elastic band size overflow"))?;
                if band_bytes == 0 || band_bytes % alignment != 0 || offset_bytes % alignment != 0 {
                    return Err(invalid(format!(
                        "elastic band {} in {:?} ({offset_bytes}+{band_bytes}) is not aligned to {alignment}",
                        band.band_id, allocation.name
                    )));
                }
                let mut handle = 0u64;
                self.driver.check(
                    "cuMemCreate",
                    (self.driver.physical_create)(&mut handle, band_bytes, &properties, 0),
                )?;
                // Retain before mapping so Drop always releases `handle` even if `cuMemMap` fails.
                self.elastic_handles.push(ElasticPhysicalHandle {
                    band_id: band.band_id,
                    layer,
                    kind,
                    handle,
                    nbytes: band_bytes,
                });
                let va = address + offset_bytes as u64;
                self.driver
                    .check("cuMemMap", (self.driver.map)(va, band_bytes, 0, handle, 0))?;
                self.allocations
                    .get_mut(&allocation.name)
                    .unwrap()
                    .mappings
                    .push((va, band_bytes));
            }

            // 3. Optional alignment padding tail above max_slots (unaliased).
            if max_bytes < allocation.nbytes {
                let tail_bytes = allocation.nbytes - max_bytes;
                let mut physical = 0u64;
                self.driver.check(
                    "cuMemCreate",
                    (self.driver.physical_create)(&mut physical, tail_bytes, &properties, 0),
                )?;
                let va = address + max_bytes as u64;
                let mapped = (self.driver.map)(va, tail_bytes, 0, physical, 0);
                (self.driver.physical_release)(physical);
                self.driver.check("cuMemMap", mapped)?;
                self.allocations
                    .get_mut(&allocation.name)
                    .unwrap()
                    .mappings
                    .push((va, tail_bytes));
            }
        }
        Ok(())
    }

    /// Double-map all retained elastic physical handles into `kv_plane` starting at
    /// `base_bytes_aligned`, ordered by yield order (`bands_yield_order`: Band 5, 4, ..., 0).
    /// Every handle is mapped at `offset = 0` for its full `nbytes` and released afterward.
    ///
    /// # Safety
    /// Caller must hold `self.context` current and ensure `[plane_address + base_bytes_aligned ..]`
    /// is unmapped inside `plane_name`'s reserved VA range.
    pub(super) unsafe fn map_elastic_handles_into_kv(
        &mut self,
        plane_name: &str,
        plane_address: u64,
        base_bytes_aligned: u64,
        bands_yield_order: &[ElasticExpertBandContract],
    ) -> Result<u64> {
        let drained = std::mem::take(&mut self.elastic_handles);
        let mut by_band: BTreeMap<u32, Vec<ElasticPhysicalHandle>> = BTreeMap::new();
        for h in drained {
            by_band.entry(h.band_id).or_default().push(h);
        }
        for handles in by_band.values_mut() {
            handles.sort_by_key(|h| (h.layer, h.kind));
        }
        let mut ordered = Vec::new();
        for band in bands_yield_order {
            if let Some(handles) = by_band.remove(&band.band_id) {
                ordered.extend(handles);
            }
        }
        // Release any leftover handles belonging to unknown bands (should be impossible after validation).
        let extra: Vec<ElasticPhysicalHandle> = by_band.into_values().flatten().collect();
        if !extra.is_empty() {
            unsafe {
                for h in extra.into_iter().chain(ordered) {
                    (self.driver.physical_release)(h.handle);
                }
            }
            return Err(invalid("retained elastic handles contain undeclared band_id"));
        }

        let mut cursor = base_bytes_aligned;
        let mut result = Ok(());
        unsafe {
            for h in ordered {
                if result.is_ok() {
                    let va = plane_address + cursor;
                    let status = (self.driver.map)(va, h.nbytes, 0, h.handle, 0);
                    match self.driver.check("cuMemMap", status) {
                        Ok(()) => {
                            self.allocations
                                .get_mut(plane_name)
                                .unwrap()
                                .mappings
                                .push((va, h.nbytes));
                            cursor += h.nbytes as u64;
                        }
                        Err(err) => result = Err(err),
                    }
                }
                // Always release every physical handle (both virtual mappings now hold references).
                (self.driver.physical_release)(h.handle);
            }
        }
        result?;
        Ok(cursor - base_bytes_aligned)
    }

    /// Bulk-seed experts `0..seed_slots` from canonical host RAM into VRAM and initialize
    /// the per-layer elastic LRU metadata buffers across all layers on this rank.
    ///
    /// # Safety
    /// Caller must ensure `self.context` and all mapped allocations are live and idle.
    pub(super) unsafe fn warm_seed_elastic(
        &mut self,
        core: &Core,
        spec: &ElasticExpertCacheContract,
        seed_slots: u32,
    ) -> Result<()> {
        let execution = core
            .execution
            .as_ref()
            .ok_or_else(|| invalid("elastic warm-seed requires an execution manifest"))?;
        let seed = seed_slots as usize;
        let num_experts = spec.num_experts as usize;
        let max_slots = spec.max_slots as usize;
        if seed > max_slots || max_slots > num_experts {
            return Err(invalid("elastic warm-seed slot count exceeds bounds"));
        }

        let resolve = |name: &str| -> Result<(u64, usize, Memory, &str)> {
            let buffer = execution
                .buffers
                .iter()
                .find(|b| b.name == name)
                .ok_or_else(|| invalid(format!("missing elastic execution buffer {name:?}")))?;
            let reference = buffer
                .reference
                .as_ref()
                .ok_or_else(|| invalid(format!("elastic buffer {name:?} lacks storage reference")))?;
            let storage = self.allocations.get(&reference.allocation).ok_or_else(|| {
                invalid(format!(
                    "elastic buffer {name:?} references unknown allocation {:?}",
                    reference.allocation
                ))
            })?;
            let addr = storage
                .address
                .checked_add(reference.offset)
                .ok_or_else(|| invalid(format!("elastic buffer {name:?} address overflow")))?;
            let nbytes = usize::try_from(buffer.nbytes)
                .map_err(|_| invalid(format!("elastic buffer {name:?} size overflow")))?;
            Ok((addr, nbytes, storage.memory, buffer.dtype.as_str()))
        };

        // Optional Improvement 3 runtime pin file override (`FLARE_ERGO_EXL3_PIN_FILE`).
        let runtime_pin_plans = match std::env::var("FLARE_ERGO_EXL3_PIN_FILE") {
            Ok(raw) if !raw.trim().is_empty() => {
                // L2 + R2-P3: Verify from the `.core` execution manifest itself (not merely env vars!)
                // that Parallax LFU pinning buffers (`elastic.L{layer}.pinned_mask`) exist in this core.
                if let Some(&first_layer) = spec.layers.first() {
                    let pm_name = format!("elastic.L{first_layer}.pinned_mask");
                    if !execution.buffers.iter().any(|b| b.name == pm_name) {
                        return Err(invalid(format!(
                            "FLARE_ERGO_EXL3_PIN_FILE requires a Parallax LFU `.core` exporting {pm_name:?} \
                             (re-export with FLARE_ERGO_EP8_PARALLAX_LFU=1, FLARE_ERGO_EP8_STATIC_HOT=0, FLARE_ERGO_EP8_K_SPARE=0)"
                        )));
                    }
                }
                if let Ok(raw_sh) = std::env::var("FLARE_ERGO_EP8_STATIC_HOT")
                    && raw_sh.trim().parse::<u32>().unwrap_or(0) > 0
                {
                    return Err(invalid(format!(
                        "FLARE_ERGO_EXL3_PIN_FILE requires static_hot=0, got FLARE_ERGO_EP8_STATIC_HOT={raw_sh:?}"
                    )));
                }
                let path = raw.trim();
                let body = std::fs::read_to_string(path).map_err(|err| {
                    invalid(format!(
                        "cannot read FLARE_ERGO_EXL3_PIN_FILE {path:?}: {err}"
                    ))
                })?;
                Some(parse_ergo_pin_file_json(
                    &body,
                    num_experts,
                    self.rank,
                    spec.min_slots as usize,
                    max_slots,
                    seed,
                    &spec.layers,
                )?)
            }
            _ => None,
        };

        // Keep host staging buffers alive past `cuStreamSynchronize` below!
        let mut default_e2s = vec![-1i32; num_experts];
        let mut default_s2e = vec![-1i32; max_slots];
        let mut slot_last_used_i32 = vec![0i32; max_slots];
        let mut slot_last_used_i64 = vec![0i64; max_slots];
        for i in 0..seed {
            default_e2s[i] = i as i32;
            default_s2e[i] = i as i32;
            slot_last_used_i32[i] = 1;
            slot_last_used_i64[i] = 1;
        }
        let active_slots_val: [i32; 1] = [seed_slots as i32];
        // Retain per-layer staging vectors alive until stream_sync completes!
        let mut staged_e2s: Vec<Vec<i32>> = Vec::with_capacity(spec.layers.len());
        let mut staged_s2e: Vec<Vec<i32>> = Vec::with_capacity(spec.layers.len());
        let mut staged_masks: Vec<Box<u64>> = Vec::with_capacity(spec.layers.len());
        let mut staged_freqs: Vec<Vec<u16>> = Vec::with_capacity(spec.layers.len());

        unsafe {
            self.driver
                .check("cuCtxSetCurrent", (self.driver.context_set)(self.context))?;
            let mut stream_handle = null_mut();
            self.driver.check(
                "cuStreamCreate",
                (self.driver.stream_create)(&mut stream_handle, 1),
            )?;
            let stream = StreamGuard {
                driver: &self.driver,
                handle: stream_handle,
            };

            let resolve_opt = |name: &str| -> Result<Option<(u64, usize, Memory, &str)>> {
                if execution.buffers.iter().any(|b| b.name == name) {
                    resolve(name).map(Some)
                } else {
                    Ok(None)
                }
            };

            let copy_src = |dst: u64, src: u64, src_mem: Memory, nbytes: usize| -> Result<()> {
                if nbytes == 0 {
                    return Ok(());
                }
                match src_mem {
                    Memory::MappedHost => self.driver.check(
                        "cuMemcpyHtoDAsync_v2",
                        (self.driver.upload_async)(dst, src as *const c_void, nbytes, stream.handle),
                    ),
                    Memory::Device => self.driver.check(
                        "cuMemcpyDtoDAsync_v2",
                        (self.driver.copy_dtod_async)(dst, src, nbytes, stream.handle),
                    ),
                    Memory::Peer => Err(invalid("elastic warm-seed source cannot be peer memory")),
                }
            };

            for &layer in &spec.layers {
                let w13_sb = usize::try_from(spec.w13_bytes_per_slot_for_layer(layer))
                    .map_err(|_| invalid("elastic layer w13 slot bytes overflow usize"))?;
                let w2_sb = usize::try_from(spec.w2_bytes_per_slot_for_layer(layer))
                    .map_err(|_| invalid("elastic layer w2 slot bytes overflow usize"))?;
                let w13_copy_bytes = seed
                    .checked_mul(w13_sb)
                    .ok_or_else(|| invalid("elastic w13 seed bytes overflow"))?;
                let w2_copy_bytes = seed
                    .checked_mul(w2_sb)
                    .ok_or_else(|| invalid("elastic w2 seed bytes overflow"))?;
                let prefix = format!("elastic.L{layer}");
                let (vram_w13, vram_w13_nbytes, _, _) = resolve(&format!("{prefix}.vram_w13"))?;
                let (host_w13, host_w13_nbytes, host_w13_mem, _) =
                    resolve(&format!("{prefix}.host_w13"))?;
                let w2_pair = if w2_sb > 0 {
                    let vram_w2 = resolve(&format!("{prefix}.vram_w2"))?;
                    let host_w2 = resolve(&format!("{prefix}.host_w2"))?;
                    Some((vram_w2, host_w2))
                } else {
                    None
                };
                let w13_gs_pair = match (
                    resolve_opt(&format!("{prefix}.all_w13_gscale"))?,
                    resolve_opt(&format!("{prefix}.vram_w13_gscale"))?,
                ) {
                    (Some(all), Some(vram)) => Some((all, vram)),
                    (None, None) => None,
                    _ => {
                        return Err(invalid(format!(
                            "elastic layer {layer} must declare both all_w13_gscale and vram_w13_gscale or neither"
                        )));
                    }
                };
                let w2_gs_pair = if spec.w2_bytes_per_slot > 0 {
                    match (
                        resolve_opt(&format!("{prefix}.all_w2_gscale"))?,
                        resolve_opt(&format!("{prefix}.vram_w2_gscale"))?,
                    ) {
                        (Some(all), Some(vram)) => Some((all, vram)),
                        (None, None) => None,
                        _ => {
                            return Err(invalid(format!(
                                "elastic layer {layer} must declare both all_w2_gscale and vram_w2_gscale or neither"
                            )));
                        }
                    }
                } else {
                    None
                };
                let (e2s_addr, e2s_nbytes, _, e2s_dtype) =
                    resolve(&format!("{prefix}.expert_to_slot"))?;
                let (s2e_addr, s2e_nbytes, _, s2e_dtype) =
                    resolve(&format!("{prefix}.slot_to_expert"))?;
                let (slu_addr, slu_nbytes, _, slu_dtype) =
                    resolve(&format!("{prefix}.slot_last_used"))?;
                let (act_addr, act_nbytes, _, act_dtype) =
                    resolve(&format!("{prefix}.active_slots"))?;

                if w13_copy_bytes > vram_w13_nbytes || w13_copy_bytes > host_w13_nbytes {
                    return Err(invalid(format!(
                        "elastic layer {layer} w13 seed bytes {w13_copy_bytes} exceed buffer extent"
                    )));
                }
                if let Some(((_, vram_w2_nbytes, _, _), (_, host_w2_nbytes, _, _))) = w2_pair
                    && (w2_copy_bytes > vram_w2_nbytes || w2_copy_bytes > host_w2_nbytes)
                {
                    return Err(invalid(format!(
                        "elastic layer {layer} w2 seed bytes {w2_copy_bytes} exceed buffer extent"
                    )));
                }
                let mut gscale_copies = Vec::with_capacity(2);
                for pair in [w13_gs_pair, w2_gs_pair].into_iter().flatten() {
                    let ((all_gs, all_gs_nbytes, all_gs_mem, _), (vram_gs, vram_gs_nbytes, _, _)) =
                        pair;
                    if vram_gs_nbytes % max_slots != 0 {
                        return Err(invalid(format!(
                            "elastic layer {layer} vram gscale size is not divisible by max_slots {max_slots}"
                        )));
                    }
                    let gs_copy = seed * (vram_gs_nbytes / max_slots);
                    if gs_copy > all_gs_nbytes {
                        return Err(invalid(format!(
                            "elastic layer {layer} gscale seed bytes exceed source extent"
                        )));
                    }
                    gscale_copies.push((vram_gs, all_gs, all_gs_mem, gs_copy));
                }
                if e2s_dtype != "int32"
                    || e2s_nbytes < num_experts * 4
                    || s2e_dtype != "int32"
                    || s2e_nbytes < max_slots * 4
                    || act_dtype != "int32"
                    || act_nbytes < 4
                {
                    return Err(invalid(format!(
                        "elastic layer {layer} metadata buffers have unexpected dtype or size"
                    )));
                }

                // Determine per-layer initial slot->expert mapping:
                //   1) Runtime `FLARE_ERGO_EXL3_PIN_FILE` override (allows v2 pin reload without re-export),
                //   2) Export-time non-default `slot_to_expert` baked into the `.core` payload, or
                //   3) Default sequential `0..seed` (identical to stock behavior).
                let mut custom_mapping: Option<(Vec<i32>, Vec<i32>)> = None;
                let mut runtime_mask: Option<u64> = None;
                let mut runtime_freq: Option<Vec<u16>> = None;
                if let Some(plans) = &runtime_pin_plans
                    && let Some(plan) = plans.get(&layer)
                {
                    custom_mapping = Some((plan.expert_to_slot.clone(), plan.slot_to_expert.clone()));
                    runtime_mask = Some(plan.pinned_mask);
                    runtime_freq = Some(plan.freq_seed.clone());
                } else {
                    // Check if the exported `.core` already stored a non-identity permutation in `slot_to_expert`.
                    let mut exported_s2e = vec![-1i32; max_slots];
                    self.driver.check(
                        "cuMemcpyDtoH_v2",
                        (self.driver.download)(
                            exported_s2e.as_mut_ptr().cast(),
                            s2e_addr,
                            max_slots * 4,
                        ),
                    )?;
                    let mut seen_exp = vec![false; num_experts];
                    let mut valid_custom = seed > 0;
                    let mut is_identity = true;
                    for (slot, &exp_id) in exported_s2e.iter().take(seed).enumerate() {
                        if exp_id < 0 || (exp_id as usize) >= num_experts || seen_exp[exp_id as usize] {
                            valid_custom = false;
                            break;
                        }
                        seen_exp[exp_id as usize] = true;
                        if exp_id != slot as i32 {
                            is_identity = false;
                        }
                    }
                    if valid_custom && !is_identity {
                        let mut e2s_vec = vec![-1i32; num_experts];
                        let mut s2e_vec = vec![-1i32; max_slots];
                        for (slot, &exp_id) in exported_s2e.iter().take(seed).enumerate() {
                            s2e_vec[slot] = exp_id;
                            e2s_vec[exp_id as usize] = slot as i32;
                        }
                        custom_mapping = Some((e2s_vec, s2e_vec));
                    }
                }

                let (e2s_ptr, s2e_ptr) = if let Some((e2s_vec, s2e_vec)) = custom_mapping {
                    for (slot, &exp_id) in s2e_vec.iter().take(seed).enumerate() {
                        let e = exp_id as usize;
                        copy_src(
                            vram_w13 + (slot * w13_sb) as u64,
                            host_w13 + (e * w13_sb) as u64,
                            host_w13_mem,
                            w13_sb,
                        )?;
                        if let Some(((vram_w2, _, _, _), (host_w2, _, host_w2_mem, _))) = w2_pair {
                            copy_src(
                                vram_w2 + (slot * w2_sb) as u64,
                                host_w2 + (e * w2_sb) as u64,
                                host_w2_mem,
                                w2_sb,
                            )?;
                        }
                        for &(vram_gs, all_gs, all_gs_mem, gs_copy) in &gscale_copies {
                            let gs_sb = gs_copy / seed.max(1);
                            copy_src(
                                vram_gs + (slot * gs_sb) as u64,
                                all_gs + (e * gs_sb) as u64,
                                all_gs_mem,
                                gs_sb,
                            )?;
                        }
                    }
                    staged_e2s.push(e2s_vec);
                    staged_s2e.push(s2e_vec);
                    (
                        staged_e2s.last().unwrap().as_ptr(),
                        staged_s2e.last().unwrap().as_ptr(),
                    )
                } else {
                    copy_src(vram_w13, host_w13, host_w13_mem, w13_copy_bytes)?;
                    if let Some(((vram_w2, _, _, _), (host_w2, _, host_w2_mem, _))) = w2_pair {
                        copy_src(vram_w2, host_w2, host_w2_mem, w2_copy_bytes)?;
                    }
                    for (vram_gs, all_gs, all_gs_mem, gs_copy) in gscale_copies {
                        copy_src(vram_gs, all_gs, all_gs_mem, gs_copy)?;
                    }
                    (default_e2s.as_ptr(), default_s2e.as_ptr())
                };

                if let Some(mask) = runtime_mask
                    && let Some((pm_addr, pm_nbytes, _, _)) =
                        resolve_opt(&format!("{prefix}.pinned_mask"))?
                    && pm_nbytes >= 8
                {
                    staged_masks.push(Box::new(mask));
                    self.driver.check(
                        "cuMemcpyHtoDAsync_v2",
                        (self.driver.upload_async)(
                            pm_addr,
                            (staged_masks.last().unwrap().as_ref() as *const u64).cast(),
                            8,
                            stream.handle,
                        ),
                    )?;
                }
                if let Some(freq_vec) = runtime_freq
                    && let Some((ft_addr, ft_nbytes, _, ft_dtype)) =
                        resolve_opt(&format!("{prefix}.freq_table"))?
                    && matches!(ft_dtype, "int16" | "uint8")
                    && ft_nbytes >= freq_vec.len() * 2
                {
                    staged_freqs.push(freq_vec);
                    let fref = staged_freqs.last().unwrap();
                    self.driver.check(
                        "cuMemcpyHtoDAsync_v2",
                        (self.driver.upload_async)(
                            ft_addr,
                            fref.as_ptr().cast(),
                            fref.len() * 2,
                            stream.handle,
                        ),
                    )?;
                }

                self.driver.check(
                    "cuMemcpyHtoDAsync_v2",
                    (self.driver.upload_async)(
                        e2s_addr,
                        e2s_ptr.cast(),
                        num_experts * 4,
                        stream.handle,
                    ),
                )?;
                self.driver.check(
                    "cuMemcpyHtoDAsync_v2",
                    (self.driver.upload_async)(
                        s2e_addr,
                        s2e_ptr.cast(),
                        max_slots * 4,
                        stream.handle,
                    ),
                )?;
                match slu_dtype {
                    "int32" => {
                        if slu_nbytes < slot_last_used_i32.len() * 4 {
                            return Err(invalid(format!(
                                "elastic layer {layer} int32 slot_last_used too small"
                            )));
                        }
                        self.driver.check(
                            "cuMemcpyHtoDAsync_v2",
                            (self.driver.upload_async)(
                                slu_addr,
                                slot_last_used_i32.as_ptr().cast(),
                                slot_last_used_i32.len() * 4,
                                stream.handle,
                            ),
                        )?;
                    }
                    "int64" => {
                        if slu_nbytes < slot_last_used_i64.len() * 8 {
                            return Err(invalid(format!(
                                "elastic layer {layer} int64 slot_last_used too small"
                            )));
                        }
                        self.driver.check(
                            "cuMemcpyHtoDAsync_v2",
                            (self.driver.upload_async)(
                                slu_addr,
                                slot_last_used_i64.as_ptr().cast(),
                                slot_last_used_i64.len() * 8,
                                stream.handle,
                            ),
                        )?;
                    }
                    other => {
                        return Err(invalid(format!(
                            "elastic layer {layer} unsupported slot_last_used dtype {other:?}"
                        )));
                    }
                }
                self.driver.check(
                    "cuMemcpyHtoDAsync_v2",
                    (self.driver.upload_async)(
                        act_addr,
                        active_slots_val.as_ptr().cast(),
                        4,
                        stream.handle,
                    ),
                )?;
            }

            self.driver
                .check("cuStreamSynchronize", (self.driver.stream_sync)(stream.handle))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_contract() -> ElasticExpertCacheContract {
        ElasticExpertCacheContract {
            num_experts: 352,
            min_slots: 176,
            max_slots: 352,
            w13_bytes_per_slot: 786_432,
            w2_bytes_per_slot: 393_216,
            bands: vec![
                ElasticExpertBandContract { band_id: 5, slot_start: 320, slot_end: 352 },
                ElasticExpertBandContract { band_id: 4, slot_start: 288, slot_end: 320 },
                ElasticExpertBandContract { band_id: 3, slot_start: 256, slot_end: 288 },
                ElasticExpertBandContract { band_id: 2, slot_start: 224, slot_end: 256 },
                ElasticExpertBandContract { band_id: 1, slot_start: 192, slot_end: 224 },
                ElasticExpertBandContract { band_id: 0, slot_start: 176, slot_end: 192 },
            ],
            layers: (3..91).collect(),
            layer_w13_bytes_per_slot: Default::default(),
            layer_w2_bytes_per_slot: Default::default(),
        }
    }

    #[test]
    fn parse_allocation_names_strictly() {
        assert_eq!(
            parse_elastic_allocation_name("elastic-L3-w13"),
            Some((3, ElasticTensorKind::W13))
        );
        assert_eq!(
            parse_elastic_allocation_name("elastic-L90-w2"),
            Some((90, ElasticTensorKind::W2))
        );
        assert_eq!(parse_elastic_allocation_name("device-0"), None);
        assert_eq!(parse_elastic_allocation_name("elastic-L3-w1"), None);
        assert_eq!(parse_elastic_allocation_name("elastic-Labc-w13"), None);
    }

    #[test]
    fn validate_and_build_manifest_computes_exact_band_pages() {
        let contract = sample_contract();
        let yield_order = validate_contract(&contract).unwrap();
        assert_eq!(
            yield_order.iter().map(|b| b.band_id).collect::<Vec<_>>(),
            vec![5, 4, 3, 2, 1, 0]
        );
        let levels = discrete_slot_levels(&contract, &yield_order);
        assert_eq!(levels, vec![352, 320, 288, 256, 224, 192, 176]);
        assert_eq!(snap_slots_to_band(&levels, 264), 288);
        assert_eq!(snap_slots_to_band(&levels, 256), 256);
        assert_eq!(snap_slots_to_band(&levels, 100), 176);
        assert_eq!(snap_slots_to_band(&levels, 400), 352);

        let alignment = 2u64 << 20;
        let unit_bytes = 1_318_912u64; // Step-5 DCP2 KV page bytes
        let base_bytes = 2100 * alignment; // ~4.20 GiB (~3,340 pages)
        let band_bytes: Vec<u64> = yield_order
            .iter()
            .map(|b| {
                let slots = (b.slot_end - b.slot_start) as u64;
                88 * slots * (contract.w13_bytes_per_slot + contract.w2_bytes_per_slot)
            })
            .collect();
        let total_bytes = base_bytes + band_bytes.iter().sum::<u64>();
        let total_pages = total_bytes / unit_bytes;
        let manifest = build_manifest(
            &contract,
            &yield_order,
            &band_bytes,
            base_bytes,
            unit_bytes,
            256,
            total_pages,
            352,
        )
        .unwrap();
        assert_eq!(manifest.bands.len(), 6);
        assert_eq!(manifest.bands[0].band_id, 5);
        assert_eq!(manifest.bands[0].kv_pages.start, manifest.base_kv_pages);
        // Adjacent bands share at most 1 straddling boundary page and stay contiguous.
        for pair in manifest.bands.windows(2) {
            assert!(pair[1].kv_pages.start <= pair[0].kv_pages.end);
            assert!(pair[0].kv_pages.end - pair[1].kv_pages.start <= 1);
        }
        assert_eq!(manifest.bands.last().unwrap().kv_pages.end, total_pages as u32);
    }

    #[test]
    fn ergo_tp8_single_tensor_contract_validates_and_builds_manifest() {
        // Ergo TP8 TFQ5: 256 experts, 63 MoE layers, 3.0 MiB/expert/layer packed into a single
        // vram_w_packed tensor (`w2_bytes_per_slot == 0`), 16 bands x 8 experts (24 MiB/L = 1,512 MiB/band).
        let bands: Vec<ElasticExpertBandContract> = (0..16u32)
            .map(|i| ElasticExpertBandContract {
                band_id: i,
                slot_start: 64 + i * 8,
                slot_end: 64 + (i + 1) * 8,
            })
            .collect();
        let spec = ElasticExpertCacheContract {
            num_experts: 256,
            min_slots: 64,
            max_slots: 192,
            w13_bytes_per_slot: 3 * 1024 * 1024,
            w2_bytes_per_slot: 0,
            layers: (1..64u32).collect(),
            bands,
            layer_w13_bytes_per_slot: Default::default(),
            layer_w2_bytes_per_slot: Default::default(),
        };
        let yield_order = validate_contract(&spec).expect("Ergo single-tensor contract must validate");
        assert_eq!(yield_order.len(), 16);
        assert_eq!(yield_order[0].band_id, 15);
        assert_eq!(yield_order[0].slot_start, 184);
        assert_eq!(yield_order[0].slot_end, 192);
        assert_eq!(yield_order[15].band_id, 0);
        assert_eq!(yield_order[15].slot_start, 64);
        assert_eq!(yield_order[15].slot_end, 72);

        // 63L * 24 MiB = 1,512 MiB/band; DSpark TP8 KV page = 851,968 B (128 tok/page).
        let band_bytes = vec![63u64 * 24 * 1024 * 1024; 16];
        let base_bytes = 3u64 * 1024 * 1024 * 1024; // ~3 GiB base KV (~461k tok)
        let kv_unit_bytes = 851_968u64;
        let total_bytes = base_bytes + 16 * band_bytes[0];
        let total_pages = total_bytes / kv_unit_bytes;
        let manifest = build_manifest(
            &spec,
            &yield_order,
            &band_bytes,
            base_bytes,
            kv_unit_bytes,
            128,
            total_pages,
            192,
        )
        .expect("Ergo manifest must build cleanly");
        assert_eq!(manifest.bands.len(), 16);
        assert_eq!(manifest.layers.len(), 63);
        assert_eq!(manifest.initial_active_slots, 192);
        // 16 bands * 1,512 MiB / 851,968 B * 128 tok ≈ 3.81M elastic KV + ~461k base ≈ 4.27M tok!
        let total_kv_tokens = total_pages * 128;
        assert!(total_kv_tokens > 4_000_000, "expected >4M KV tokens, got {total_kv_tokens}");
    }

    #[test]
    fn ergo_exl3_ep8_unequal_w13_w2_quantum_1_validates_and_builds_manifest() {
        // Mia-AiLab Ergo-1.1T EXL3 2.50 bpw EP8: 32 local experts/GPU, 63 MoE layers,
        // unequal dual-tensor slots: w13 (up_proj 2 bpw) = 8 MiB, w2 (down_proj 3 bpw) = 12 MiB
        // -> 20 MiB/slot/layer, 17 single-slot bands (band_quantum = 1) partitioning [12..29).
        let w13_slot = 8u64 * 1024 * 1024;
        let w2_slot = 12u64 * 1024 * 1024;
        let vmm_gran = 2u64 * 1024 * 1024;
        assert_eq!(w13_slot % vmm_gran, 0);
        assert_eq!(w2_slot % vmm_gran, 0);
        let bands: Vec<ElasticExpertBandContract> = (0..17u32)
            .map(|i| ElasticExpertBandContract {
                band_id: i,
                slot_start: 12 + i,
                slot_end: 12 + i + 1,
            })
            .collect();
        let spec = ElasticExpertCacheContract {
            num_experts: 32,
            min_slots: 12,
            max_slots: 29,
            w13_bytes_per_slot: w13_slot,
            w2_bytes_per_slot: w2_slot,
            layers: (1..64u32).collect(),
            bands,
            layer_w13_bytes_per_slot: Default::default(),
            layer_w2_bytes_per_slot: Default::default(),
        };
        let yield_order =
            validate_contract(&spec).expect("Mia EXL3 EP8 dual-tensor contract must validate");
        assert_eq!(yield_order.len(), 17);
        assert_eq!(yield_order[0].band_id, 16);
        assert_eq!((yield_order[0].slot_start, yield_order[0].slot_end), (28, 29));
        assert_eq!(yield_order[16].band_id, 0);
        assert_eq!((yield_order[16].slot_start, yield_order[16].slot_end), (12, 13));

        let levels = discrete_slot_levels(&spec, &yield_order);
        assert_eq!(levels, (12..=29u32).rev().collect::<Vec<_>>());
        assert_eq!(snap_slots_to_band(&levels, 20), 20);
        assert_eq!(snap_slots_to_band(&levels, 32), 29);
        assert_eq!(snap_slots_to_band(&levels, 4), 12);

        // 63L * (8 + 12) MiB = 1,260 MiB/band (exact 2 MiB multiple); KV unit = 851,968 B.
        let per_band_bytes = 63u64 * (w13_slot + w2_slot);
        assert_eq!(per_band_bytes, 1_260 * 1024 * 1024);
        assert_eq!(per_band_bytes % vmm_gran, 0);
        let band_bytes = vec![per_band_bytes; 17];
        let base_bytes = 1_636_302_848u64; // ~1.52 GiB base KV (1,920 pages = ~245.8k tok)
        let kv_unit_bytes = 851_968u64;
        let total_bytes = base_bytes + 17 * per_band_bytes;
        let total_pages = total_bytes / kv_unit_bytes;

        let manifest = build_manifest(
            &spec,
            &yield_order,
            &band_bytes,
            base_bytes,
            kv_unit_bytes,
            128,
            total_pages,
            29,
        )
        .expect("Mia EXL3 EP8 manifest must build cleanly");

        assert_eq!(manifest.num_experts, 32);
        assert_eq!(manifest.min_slots, 12);
        assert_eq!(manifest.max_slots, 29);
        assert_eq!(manifest.initial_active_slots, 29);
        assert_eq!(manifest.bands.len(), 17);
        assert_eq!(manifest.layers.len(), 63);
        assert_eq!(manifest.bands.last().unwrap().kv_pages.end, total_pages as u32);
        // Adjacent bands overlap by at most 1 straddling KV page (refcounted via page_elastic_refs).
        for pair in manifest.bands.windows(2) {
            assert!(pair[0].kv_pages.end <= pair[1].kv_pages.start + 1);
            assert!(pair[0].kv_pages.end >= pair[1].kv_pages.start);
        }
        let total_kv_tokens = total_pages * 128;
        assert!(
            total_kv_tokens > 3_500_000,
            "expected >3.5M KV tokens at S=12, got {total_kv_tokens}"
        );
    }

    #[test]
    fn parse_ergo_pin_file_maps_ep4_ranks_and_protects_s_min_slots() {
        let json = r#"{
            "format": "ergo-pin-v1",
            "layers": {
                "1": [
                    {"expert": 63, "count": 1000},
                    {"expert": 5, "count": 500},
                    {"expert": 127, "count": 900},
                    {"expert": 70, "count": 300},
                    {"expert": 12, "count": 200}
                ]
            }
        }"#;
        // Rank 0 owns global experts 0..64 -> local 63, 5, 12 ranked first, then fallback 0, 1, ...
        let plans_r0 = parse_ergo_pin_file_json(json, 64, 0, 36, 48, 48, &[1]).unwrap();
        let p0 = &plans_r0[&1];
        assert_eq!(p0.slot_to_expert[0], 63);
        assert_eq!(p0.slot_to_expert[1], 5);
        assert_eq!(p0.slot_to_expert[2], 12);
        assert_eq!(p0.slot_to_expert[3], 0);
        assert_eq!(p0.expert_to_slot[63], 0);
        assert_eq!(p0.expert_to_slot[5], 1);
        assert_eq!(p0.expert_to_slot[12], 2);
        assert_eq!(p0.pinned_mask, (1u64 << 36) - 1);
        assert_eq!(p0.freq_seed[63], 64);
        assert!(p0.freq_seed[5] < p0.freq_seed[63] && p0.freq_seed[5] > p0.freq_seed[12]);

        // Rank 1 owns global experts 64..128 -> local 63 (=127-64) and 6 (=70-64) ranked first.
        let plans_r1 = parse_ergo_pin_file_json(json, 64, 1, 36, 48, 48, &[1]).unwrap();
        let p1 = &plans_r1[&1];
        assert_eq!(p1.slot_to_expert[0], 63);
        assert_eq!(p1.slot_to_expert[1], 6);
        assert_eq!(p1.expert_to_slot[63], 0);
        assert_eq!(p1.expert_to_slot[6], 1);
        assert_eq!(p1.pinned_mask, (1u64 << 36) - 1);
    }

    #[test]
    fn per_layer_w13_slot_bytes_override_parses_and_validates() {
        let json = r#"{
            "num_experts": 64,
            "min_slots": 36,
            "max_slots": 48,
            "w13_bytes_per_slot": 8388608,
            "w2_bytes_per_slot": 12582912,
            "bands": [{"band_id": 0, "slot_start": 36, "slot_end": 48}],
            "layers": [1, 2, 3, 4, 5, 6],
            "layer_w13_bytes_per_slot": {"5": 16777216}
        }"#;
        let spec: ElasticExpertCacheContract =
            serde_json::from_str(json).expect("per-layer w13 override JSON must parse");
        validate_contract(&spec).expect("per-layer w13 override must validate");
        assert_eq!(spec.w13_bytes_per_slot_for_layer(1), 8 * 1024 * 1024);
        assert_eq!(spec.w13_bytes_per_slot_for_layer(5), 16 * 1024 * 1024);
        assert_eq!(spec.w2_bytes_per_slot_for_layer(5), 12 * 1024 * 1024);
    }
}
