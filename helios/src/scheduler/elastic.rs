/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! Online goodput crossover controller for elastic VMM-aliased GPU LRU expert caches.
//!
//! Decides at runtime whether to trade upper expert slot bands (`E ∈ [E_min..E_max]`)
//! for additional GPU KV cache pages or hold higher expert residency and let Selene
//! page excess concurrency through host RAM.

use std::collections::HashMap;
use std::ops::Range;

use crate::cache::PageId;
use crate::execution::{ElasticBandSpec, ElasticManifest};

/// Ownership state of one elastic VMM-aliased band.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BandState {
    /// Physical backing holds resident routed expert weights; KV pages are locked out.
    ExpertsOwned,
    /// Physical backing is unlocked into the scheduler's KV page pool.
    KvOwned,
    /// Band is being drained of KV pages so it can be reclaimed for expert weights.
    DrainingForExperts,
}

/// Runtime state tracked per elastic band inside [`super::RequestScheduler`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ElasticBandRuntime {
    pub band_id: u32,
    pub slot_start: u32,
    pub slot_end: u32,
    pub kv_pages: Range<u32>,
    pub state: BandState,
    /// Monotonic timestamp (ns) when this band entered [`BandState::DrainingForExperts`].
    pub draining_since_ns: Option<u64>,
}

/// Planned GPU-to-GPU KV page relocation out of a draining elastic band into lower free pages.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ElasticRelocationPlan {
    pub band_idx: usize,
    /// `(src_page, dst_page)` pairs to copy on GPU via `cuMemcpyDtoDAsync_v2`.
    pub copies: Vec<(u32, u32)>,
    /// Subset of `copies` belonging to the prefix cache (and any active requests' `shared_pages`).
    pub cache_remap: HashMap<PageId, PageId>,
    /// Active requests' written `private_pages` remaps: `(slot_idx, [(vec_idx, src, dst)])`.
    pub private_remaps: Vec<(usize, Vec<(usize, PageId, PageId)>)>,
    /// Active requests' unwritten `reserved_pages` swaps: `(slot_idx, [(vec_idx, src, dst)])` (no GPU copy).
    pub reserved_swaps: Vec<(usize, Vec<(usize, PageId, PageId)>)>,
}

impl ElasticRelocationPlan {
    pub fn empty(band_idx: usize) -> Self {
        Self {
            band_idx,
            copies: Vec::new(),
            cache_remap: HashMap::new(),
            private_remaps: Vec::new(),
            reserved_swaps: Vec::new(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.copies.is_empty() && self.reserved_swaps.is_empty()
    }

    pub fn relocated_pages(&self) -> usize {
        self.copies.len()
    }
}

/// Tunable policy parameters and environment overrides for [`ElasticGoodputController`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ElasticConfig {
    /// Hard pin to a specific active slot count (from `FLARE_ELASTIC_FORCE_SLOTS`).
    pub force_slots: Option<u32>,
    /// Minimum allowed active expert slots (from `FLARE_ELASTIC_MIN_SLOTS`).
    pub min_slots: Option<u32>,
    /// Maximum allowed active expert slots (from `FLARE_ELASTIC_MAX_SLOTS`).
    pub max_slots: Option<u32>,
    /// Required sustained hold duration before a goodput-driven shrink (seconds).
    pub shrink_hold_s: f64,
    /// Clamped shrink hold duration (seconds) when pending/parked requests are actively blocked
    /// on KV admission and shrinking unlocks immediate admission (`FLARE_ELASTIC_BLOCKED_SHRINK_HOLD_S`).
    pub blocked_shrink_hold_s: f64,
    /// Required sustained hold duration before initiating a grow drain (seconds).
    pub grow_hold_s: f64,
    /// Minimum relative goodput multiplier required to justify a non-floor shrink.
    pub shrink_gain: f64,
    /// Hold duration before evicting `< 5%` straggler requests from a draining band (seconds).
    pub straggler_hold_s: f64,
    /// Initial Selene host KV transfer bandwidth per GPU (bytes/sec, default 18 GB/s).
    pub initial_selene_bw_bytes_per_sec: f64,
    /// Initial rolling mean output tokens per turn (default 500).
    pub initial_mean_output_tokens: f64,
    /// EWMA smoothing factor for live decode/prefill/bandwidth observations.
    pub ewma_alpha: f64,
}

impl Default for ElasticConfig {
    fn default() -> Self {
        Self {
            force_slots: None,
            min_slots: None,
            max_slots: None,
            shrink_hold_s: 10.0,
            blocked_shrink_hold_s: 1.0,
            grow_hold_s: 30.0,
            shrink_gain: 1.10,
            straggler_hold_s: 30.0,
            initial_selene_bw_bytes_per_sec: 18.0e9,
            initial_mean_output_tokens: 500.0,
            ewma_alpha: 0.15,
        }
    }
}

impl ElasticConfig {
    pub fn from_env() -> Self {
        let mut cfg = Self::default();
        if let Some(v) = parse_env_u32("FLARE_ELASTIC_FORCE_SLOTS") {
            cfg.force_slots = Some(v);
        }
        if let Some(v) = parse_env_u32("FLARE_ELASTIC_MIN_SLOTS") {
            cfg.min_slots = Some(v);
        }
        if let Some(v) = parse_env_u32("FLARE_ELASTIC_MAX_SLOTS") {
            cfg.max_slots = Some(v);
        }
        if let Some(v) = parse_env_f64("FLARE_ELASTIC_SHRINK_HOLD_S") {
            cfg.shrink_hold_s = v.max(0.0);
        }
        if let Some(v) = parse_env_f64("FLARE_ELASTIC_BLOCKED_SHRINK_HOLD_S") {
            cfg.blocked_shrink_hold_s = v.max(0.0);
        }
        if let Some(v) = parse_env_f64("FLARE_ELASTIC_GROW_HOLD_S") {
            cfg.grow_hold_s = v.max(0.0);
        }
        if let Some(v) = parse_env_f64("FLARE_ELASTIC_SHRINK_GAIN") {
            cfg.shrink_gain = v.max(1.0);
        }
        if let Some(v) = parse_env_f64("FLARE_ELASTIC_STRAGGLER_HOLD_S") {
            cfg.straggler_hold_s = v.max(0.0);
        }
        cfg
    }
}

fn parse_env_u32(name: &str) -> Option<u32> {
    std::env::var(name)
        .ok()
        .and_then(|raw| raw.trim().parse::<u32>().ok())
}

fn parse_env_f64(name: &str) -> Option<f64> {
    std::env::var(name)
        .ok()
        .and_then(|raw| raw.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite())
}

/// Instantaneous workload demand snapshot fed to [`ElasticGoodputController::evaluate`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ElasticDemand {
    /// Total active + queued (pending/parked) concurrent requests.
    pub total_concurrency: usize,
    /// Currently admitted active requests.
    pub active_concurrency: usize,
    /// Maximum concurrency permitted by the serving engine (`max_active`).
    pub max_concurrency: usize,
    /// Total KV tokens required across active + queued requests.
    pub total_kv_tokens: u64,
    /// Largest single request's required KV length (active, pending, or parked).
    pub max_request_kv_tokens: u64,
    /// Unprefilled prompt tokens waiting across active + queued requests.
    pub waiting_prefill_tokens: u64,
    /// Active decode step token budget (e.g. `active_concurrency * decode_width`).
    pub active_decode_budget_tokens: u64,
    /// Optional explicit mean output tokens per turn override (uses rolling EWMA when `None`).
    pub mean_output_tokens_override: Option<f64>,
}

/// Reason a shrink transition was triggered.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShrinkReason {
    /// A single request cannot fit in the current band's KV ceiling (immediate override).
    HardAdmissionFloor,
    /// Sustained higher effective goodput at a lower expert count.
    Goodput,
    /// Explicit manual pin (`FLARE_ELASTIC_FORCE_SLOTS` / `FLARE_ELASTIC_MAX_SLOTS`).
    Forced,
}

/// Action returned by [`ElasticGoodputController::evaluate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ElasticDecision {
    /// Keep current expert slot count; `goodput_target_slots` is reported to Prometheus.
    Hold { goodput_target_slots: u32 },
    /// Shrink active expert slots down to `target_slots` and unlock their KV bands.
    Shrink {
        target_slots: u32,
        reason: ShrinkReason,
        goodput_target_slots: u32,
    },
    /// Begin/continue draining KV bands up to `target_slots` to reclaim expert capacity.
    Grow {
        target_slots: u32,
        forced: bool,
        goodput_target_slots: u32,
    },
}

const CONCURRENCY_ANCHORS: [usize; 6] = [1, 4, 8, 12, 16, 32];

// Measured 8x RTX 4090 D Step-5-Preview-NVFP4 (ECC OFF + 2 MiB HugeTLB + DCP2) decode tok/s curve.
const PRIOR_DECODE_HIGH: [f64; 6] = [178.6, 410.0, 548.4, 602.6, 685.4, 720.0]; // E = 352 (100%)
const PRIOR_DECODE_MID: [f64; 6] = [148.2, 365.0, 512.0, 574.6, 635.1, 665.0]; // E = 256/264 knee
const PRIOR_DECODE_LOW: [f64; 6] = [112.3, 245.0, 329.6, 335.4, 374.6, 385.0]; // E = 176 (50%)

const PRIOR_PREFILL_HIGH: f64 = 4174.0;
const PRIOR_PREFILL_MID: f64 = 3052.0;
const PRIOR_PREFILL_LOW: f64 = 2594.0;

// Measured 8x RTX 4090 D Ergo-TFQ-Balanced TP8 (ECC OFF + 2 MiB HugeTLB + DSpark,
// SM89 E=180 / E=164 anchors) decode & prefill tok/s priors for S in [64..192..200].
const PRIOR_ERGO_DECODE_HIGH: [f64; 6] = [74.0, 124.0, 154.0, 168.0, 178.0, 210.0]; // E = 192/200
const PRIOR_ERGO_DECODE_MID: [f64; 6] = [42.0, 78.0, 102.0, 112.0, 120.0, 138.0]; // E = 128 knee
const PRIOR_ERGO_DECODE_LOW: [f64; 6] = [24.0, 44.0, 58.0, 64.0, 68.0, 78.0]; // E = 64 floor

const PRIOR_ERGO_PREFILL_HIGH: f64 = 900.0;
const PRIOR_ERGO_PREFILL_MID: f64 = 620.0;
const PRIOR_ERGO_PREFILL_LOW: f64 = 380.0;

// Measured 8x RTX 4090 D Ergo-TFQ-Balanced v9b-EP2xTP4 (128 routed experts/socket,
// ECC OFF + 2 MiB HugeTLB + DSpark, S in [32..96]) decode & prefill tok/s priors.
const PRIOR_ERGO_EP2TP4_DECODE_HIGH: [f64; 6] = [68.3, 125.8, 177.4, 203.0, 228.6, 311.5]; // S = 96
const PRIOR_ERGO_EP2TP4_DECODE_MID: [f64; 6] = [47.7, 74.2, 80.6, 95.1, 109.7, 143.2]; // S = 64
const PRIOR_ERGO_EP2TP4_DECODE_LOW: [f64; 6] = [28.4, 38.1, 42.3, 47.8, 53.2, 75.9]; // S = 32

const PRIOR_ERGO_EP2TP4_PREFILL_HIGH: f64 = 2668.8; // S = 96
const PRIOR_ERGO_EP2TP4_PREFILL_MID: f64 = 2143.1; // S = 64
const PRIOR_ERGO_EP2TP4_PREFILL_LOW: f64 = 1710.9; // S = 32

// Calibrated 8x RTX 4090 D Ergo EP8 (32 routed experts/GPU, e.g. Mia-AiLab EXL3 2.50 bpw
// mcg up=2/dn=3 = 20 MiB/expert/layer, S in [12..29], ECC OFF + 2 MiB HugeTLB + DSpark +
// 2-MB ping-pong prefill) decode & prefill tok/s priors anchored to live EXLR8 K2 v2 EP8
// (32/32 all-VRAM: 94/239/347/583/733 dec, 4,431 pf) and EP8 Zipfian cold-H2D scaling.
const PRIOR_ERGO_EXL3_EP8_DECODE_HIGH: [f64; 6] = [85.0, 210.0, 310.0, 410.0, 505.0, 625.0]; // S = 29 (90.6%)
const PRIOR_ERGO_EXL3_EP8_DECODE_MID: [f64; 6] = [58.0, 122.0, 160.0, 205.0, 245.0, 305.0]; // S ~ 20 (62.5%)
const PRIOR_ERGO_EXL3_EP8_DECODE_LOW: [f64; 6] = [39.0, 68.0, 84.0, 105.0, 126.0, 162.0]; // S = 12 (37.5%)

const PRIOR_ERGO_EXL3_EP8_PREFILL_HIGH: f64 = 4150.0; // S = 29 (3 cold exp = 60 MiB/L, 0 ms exposed H2D)
const PRIOR_ERGO_EXL3_EP8_PREFILL_MID: f64 = 3320.0; // S ~ 20 (12 cold exp = 240 MiB/L)
const PRIOR_ERGO_EXL3_EP8_PREFILL_LOW: f64 = 2570.0; // S = 12 (20 cold exp = 400 MiB/L)

// Estimated 4x RTX PRO 6000 Blackwell SM120 Ergo EP4 (64 routed experts/GPU, Mia-AiLab EXL3 2.50 bpw
// mcg up=2/dn=3 = 20 MiB/expert/layer, S in [24..58]) over a single shared PCIe Gen5 x16 uplink
// (~52 GB/s aggregate = ~13 GB/s/GPU under 4-way H2D). Steeper low-S slope than 8-uplink EP8 so the
// goodput controller preserves high residency unless KV admission genuinely requires shedding bands;
// online EMA adapts these priors once live measurements arrive.
const PRIOR_ERGO_EXL3_EP4_DECODE_HIGH: [f64; 6] = [75.0, 175.0, 250.0, 320.0, 385.0, 470.0]; // S = 58 (90.6%)
const PRIOR_ERGO_EXL3_EP4_DECODE_MID: [f64; 6] = [38.0, 72.0, 92.0, 112.0, 130.0, 155.0]; // S ~ 40 (62.5%)
const PRIOR_ERGO_EXL3_EP4_DECODE_LOW: [f64; 6] = [18.0, 32.0, 40.0, 48.0, 56.0, 68.0]; // S = 24 (37.5%)

const PRIOR_ERGO_EXL3_EP4_PREFILL_HIGH: f64 = 3500.0; // S = 58 (6 cold exp/GPU = 480 MiB/L across 4 GPUs)
const PRIOR_ERGO_EXL3_EP4_PREFILL_MID: f64 = 2200.0; // S ~ 40 (24 cold exp/GPU)
const PRIOR_ERGO_EXL3_EP4_PREFILL_LOW: f64 = 1300.0; // S = 24 (40 cold exp/GPU)

// Calibrated 4x RTX PRO 6000 Blackwell SM120 Ergo EP4 + Dual-Socket EPYC 9665 MXFP4 CPU-offload
// hybrid priors (~650 GB/s dual-socket DDR5, intermediate split 2048+2048 -> ~55 us/expert, running
// in parallel with GPU hot EXL3 experts). At S=48-50 T_CPU_cold <= T_GPU_hot (near all-VRAM speed);
// at S=36 (~2.4M GPU KV) and S=20 (~4.0M GPU KV) decode stays 2.2-2.6x faster than shared 52 GB/s
// PCIe paging, allowing Elastic VMM to trade upper bands for long-context KV cleanly. Prefill remains
// 100% GPU 2-MB ping-pong streaming (CPU idle during prefill).
const PRIOR_ERGO_EXL3_EP4_CPU_DECODE_HIGH: [f64; 6] = [88.0, 205.0, 305.0, 395.0, 475.0, 560.0]; // S = 48-50 (equilibrium)
const PRIOR_ERGO_EXL3_EP4_CPU_DECODE_MID: [f64; 6] = [62.0, 128.0, 170.0, 205.0, 235.0, 275.0]; // S ~ 36 (~2.4M KV)
const PRIOR_ERGO_EXL3_EP4_CPU_DECODE_LOW: [f64; 6] = [40.0, 78.0, 102.0, 122.0, 140.0, 165.0]; // S = 20 (~4.0M KV)

#[derive(Clone, Copy)]
struct PriorCurves {
    decode_high: [f64; 6],
    decode_mid: [f64; 6],
    decode_low: [f64; 6],
    prefill_high: f64,
    prefill_mid: f64,
    prefill_low: f64,
    knee_ratio: f64,
}

fn cpu_moe_offload_enabled() -> bool {
    #[cfg(feature = "runtime-core")]
    {
        crate::runtime_core::ergo_cpu_moe_is_attached()
    }
    #[cfg(not(feature = "runtime-core"))]
    {
        std::env::var("FLARE_ERGO_CPU_MOE_SHM_DIR")
            .ok()
            .is_some_and(|v| !v.trim().is_empty())
    }
}

fn select_prior_curves(manifest: &ElasticManifest) -> PriorCurves {
    select_prior_curves_with_cpu_offload(manifest, cpu_moe_offload_enabled())
}

fn select_prior_curves_with_cpu_offload(
    manifest: &ElasticManifest,
    cpu_offload: bool,
) -> PriorCurves {
    // Ergo EP8 (32 routed experts/GPU, e.g. Mia-AiLab EXL3 2.5 bpw S in [12..29]),
    // Ergo EP4 (64 routed experts/GPU, PCIe paging OR dual-socket MXFP4 CPU offload),
    // Ergo-TFQ-Balanced v9b-EP2xTP4 (128 experts/socket, S <= 96),
    // Ergo-TFQ-Balanced TP8 (256 experts, partial VRAM LRU S <= 200),
    // vs Step-5 (352 experts).
    if manifest.num_experts == 32 && manifest.max_slots <= manifest.num_experts {
        PriorCurves {
            decode_high: PRIOR_ERGO_EXL3_EP8_DECODE_HIGH,
            decode_mid: PRIOR_ERGO_EXL3_EP8_DECODE_MID,
            decode_low: PRIOR_ERGO_EXL3_EP8_DECODE_LOW,
            prefill_high: PRIOR_ERGO_EXL3_EP8_PREFILL_HIGH,
            prefill_mid: PRIOR_ERGO_EXL3_EP8_PREFILL_MID,
            prefill_low: PRIOR_ERGO_EXL3_EP8_PREFILL_LOW,
            knee_ratio: 0.5,
        }
    } else if manifest.num_experts == 64 && manifest.max_slots <= manifest.num_experts {
        if cpu_offload {
            PriorCurves {
                decode_high: PRIOR_ERGO_EXL3_EP4_CPU_DECODE_HIGH,
                decode_mid: PRIOR_ERGO_EXL3_EP4_CPU_DECODE_MID,
                decode_low: PRIOR_ERGO_EXL3_EP4_CPU_DECODE_LOW,
                prefill_high: PRIOR_ERGO_EXL3_EP4_PREFILL_HIGH,
                prefill_mid: PRIOR_ERGO_EXL3_EP4_PREFILL_MID,
                prefill_low: PRIOR_ERGO_EXL3_EP4_PREFILL_LOW,
                knee_ratio: 0.5,
            }
        } else {
            PriorCurves {
                decode_high: PRIOR_ERGO_EXL3_EP4_DECODE_HIGH,
                decode_mid: PRIOR_ERGO_EXL3_EP4_DECODE_MID,
                decode_low: PRIOR_ERGO_EXL3_EP4_DECODE_LOW,
                prefill_high: PRIOR_ERGO_EXL3_EP4_PREFILL_HIGH,
                prefill_mid: PRIOR_ERGO_EXL3_EP4_PREFILL_MID,
                prefill_low: PRIOR_ERGO_EXL3_EP4_PREFILL_LOW,
                knee_ratio: 0.5,
            }
        }
    } else if manifest.num_experts == 128 && manifest.max_slots <= 96 {
        PriorCurves {
            decode_high: PRIOR_ERGO_EP2TP4_DECODE_HIGH,
            decode_mid: PRIOR_ERGO_EP2TP4_DECODE_MID,
            decode_low: PRIOR_ERGO_EP2TP4_DECODE_LOW,
            prefill_high: PRIOR_ERGO_EP2TP4_PREFILL_HIGH,
            prefill_mid: PRIOR_ERGO_EP2TP4_PREFILL_MID,
            prefill_low: PRIOR_ERGO_EP2TP4_PREFILL_LOW,
            knee_ratio: 0.5,
        }
    } else if manifest.num_experts == 256 && manifest.max_slots < manifest.num_experts {
        PriorCurves {
            decode_high: PRIOR_ERGO_DECODE_HIGH,
            decode_mid: PRIOR_ERGO_DECODE_MID,
            decode_low: PRIOR_ERGO_DECODE_LOW,
            prefill_high: PRIOR_ERGO_PREFILL_HIGH,
            prefill_mid: PRIOR_ERGO_PREFILL_MID,
            prefill_low: PRIOR_ERGO_PREFILL_LOW,
            knee_ratio: 0.5,
        }
    } else {
        PriorCurves {
            decode_high: PRIOR_DECODE_HIGH,
            decode_mid: PRIOR_DECODE_MID,
            decode_low: PRIOR_DECODE_LOW,
            prefill_high: PRIOR_PREFILL_HIGH,
            prefill_mid: PRIOR_PREFILL_MID,
            prefill_low: PRIOR_PREFILL_LOW,
            knee_ratio: 80.0 / 176.0,
        }
    }
}

#[derive(Clone, Debug)]
struct LevelState {
    slots: u32,
    kv_bands_active: usize,
    kv_pages: u32,
    kv_tokens: u64,
    /// Fixed strictly monotonic per-slot decode efficiency relative to `E = max_slots` (`in (0.1, 1.0]`).
    decode_rel: [f64; 6],
    /// Fixed strictly monotonic per-slot prefill efficiency relative to `E = max_slots` (`in (0.1, 1.0]`).
    prefill_rel: f64,
}

/// Pure, deterministic online goodput crossover controller.
#[derive(Clone, Debug)]
pub struct ElasticGoodputController {
    config: ElasticConfig,
    num_experts: u32,
    kv_bytes_per_token: f64,
    page_tokens: u64,
    /// Model-specific prior decode curve at `E = max_slots` (used for live EWMA scaling/clamping).
    prior_decode_high: [f64; 6],
    /// Model-specific prior prefill rate at `E = max_slots` (used for live EWMA clamping).
    prior_prefill_high: f64,
    /// Shared context-dependent live decode throughput baseline at `E = max_slots`.
    base_decode_tok_s: [f64; 6],
    /// Shared context-dependent live prefill throughput baseline at `E = max_slots`.
    base_prefill_tok_s: f64,
    /// Discrete operating levels ordered descending by `slots` (`[max_slots, ..., min_slots]`).
    levels: Vec<LevelState>,
    current_slots: u32,
    effective_min_slots: u32,
    effective_max_slots: u32,
    forced_slots: Option<u32>,
    selene_bw_bytes_per_sec: f64,
    mean_output_tokens: f64,
    shrink_candidate_since_ns: Option<u64>,
    grow_candidate_since_ns: Option<u64>,
    last_goodput_target_slots: u32,
}

fn interpolate_prior_decode(
    curves: &PriorCurves,
    slots: u32,
    min_slots: u32,
    max_slots: u32,
) -> [f64; 6] {
    let ratio = if max_slots > min_slots {
        (slots.saturating_sub(min_slots)) as f64 / (max_slots - min_slots) as f64
    } else {
        1.0
    };
    let knee = curves.knee_ratio;
    std::array::from_fn(|i| {
        if ratio <= knee {
            let t = (ratio / knee).clamp(0.0, 1.0);
            curves.decode_low[i] + t * (curves.decode_mid[i] - curves.decode_low[i])
        } else {
            let t = ((ratio - knee) / (1.0 - knee)).clamp(0.0, 1.0);
            curves.decode_mid[i] + t * (curves.decode_high[i] - curves.decode_mid[i])
        }
    })
}

fn interpolate_prior_prefill(
    curves: &PriorCurves,
    slots: u32,
    min_slots: u32,
    max_slots: u32,
) -> f64 {
    let ratio = if max_slots > min_slots {
        (slots.saturating_sub(min_slots)) as f64 / (max_slots - min_slots) as f64
    } else {
        1.0
    };
    let knee = curves.knee_ratio;
    if ratio <= knee {
        let t = (ratio / knee).clamp(0.0, 1.0);
        curves.prefill_low + t * (curves.prefill_mid - curves.prefill_low)
    } else {
        let t = ((ratio - knee) / (1.0 - knee)).clamp(0.0, 1.0);
        curves.prefill_mid + t * (curves.prefill_high - curves.prefill_mid)
    }
}

fn interpolate_concurrency(curve: &[f64; 6], concurrency: usize) -> f64 {
    let c = concurrency.max(1);
    if c <= CONCURRENCY_ANCHORS[0] {
        return curve[0];
    }
    let last = CONCURRENCY_ANCHORS.len() - 1;
    if c >= CONCURRENCY_ANCHORS[last] {
        // Above C=32, keep gentle saturation bounded by the C=32 throughput.
        return curve[last];
    }
    for i in 0..last {
        let c0 = CONCURRENCY_ANCHORS[i];
        let c1 = CONCURRENCY_ANCHORS[i + 1];
        if c >= c0 && c <= c1 {
            let t = (c - c0) as f64 / (c1 - c0) as f64;
            return curve[i] + t * (curve[i + 1] - curve[i]);
        }
    }
    curve[last]
}

fn nearest_concurrency_bucket(concurrency: usize) -> usize {
    let c = concurrency.max(1);
    let mut best_idx = 0;
    let mut best_dist = usize::MAX;
    for (idx, &anchor) in CONCURRENCY_ANCHORS.iter().enumerate() {
        let dist = c.abs_diff(anchor);
        if dist < best_dist {
            best_dist = dist;
            best_idx = idx;
        }
    }
    best_idx
}

fn compute_level_kv_pages(
    base_kv_pages: u32,
    bands: &[ElasticBandSpec],
    kv_bands_active: usize,
) -> u32 {
    if kv_bands_active == 0 {
        return bands.first().map_or(base_kv_pages, |b| b.kv_pages.start);
    }
    if kv_bands_active < bands.len() {
        return bands[kv_bands_active].kv_pages.start;
    }
    bands.last().map_or(base_kv_pages, |b| b.kv_pages.end)
}

impl ElasticGoodputController {
    pub fn new(manifest: &ElasticManifest, config: ElasticConfig) -> Self {
        let curves = select_prior_curves(manifest);
        let page_tokens = manifest.page_tokens.max(1);
        let kv_bytes_per_token = manifest.kv_unit_bytes as f64 / page_tokens as f64;
        let mut levels = Vec::with_capacity(manifest.bands.len() + 1);
        for k in 0..=manifest.bands.len() {
            let slots = if k == 0 {
                manifest.max_slots
            } else {
                manifest.bands[k - 1].slot_start
            };
            let kv_pages = compute_level_kv_pages(manifest.base_kv_pages, &manifest.bands, k);
            let kv_tokens = u64::from(kv_pages).saturating_mul(page_tokens);
            let decode_rel = if slots >= manifest.max_slots {
                [1.0; 6]
            } else {
                let prior = interpolate_prior_decode(
                    &curves,
                    slots,
                    manifest.min_slots,
                    manifest.max_slots,
                );
                std::array::from_fn(|i| (prior[i] / curves.decode_high[i]).clamp(0.100_001, 1.0))
            };
            let prefill_rel = if slots >= manifest.max_slots {
                1.0
            } else {
                (interpolate_prior_prefill(
                    &curves,
                    slots,
                    manifest.min_slots,
                    manifest.max_slots,
                ) / curves.prefill_high)
                    .clamp(0.100_001, 1.0)
            };
            levels.push(LevelState {
                slots,
                kv_bands_active: k,
                kv_pages,
                kv_tokens,
                decode_rel,
                prefill_rel,
            });
        }

        let snap = |requested: u32| -> u32 {
            let clamped = requested.clamp(manifest.min_slots, manifest.max_slots);
            for level in levels.iter().rev() {
                if level.slots >= clamped {
                    return level.slots;
                }
            }
            manifest.max_slots
        };

        let forced_slots = config.force_slots.map(snap);
        let effective_min_slots = config
            .min_slots
            .map(snap)
            .unwrap_or(manifest.min_slots);
        let effective_max_slots = config
            .max_slots
            .map(snap)
            .unwrap_or(manifest.max_slots)
            .max(effective_min_slots);
        let current_slots = snap(manifest.initial_active_slots);

        Self {
            selene_bw_bytes_per_sec: config.initial_selene_bw_bytes_per_sec.clamp(2.0e9, 40.0e9),
            mean_output_tokens: config.initial_mean_output_tokens.clamp(16.0, 16384.0),
            config,
            num_experts: manifest.num_experts,
            kv_bytes_per_token,
            page_tokens,
            prior_decode_high: curves.decode_high,
            prior_prefill_high: curves.prefill_high,
            base_decode_tok_s: curves.decode_high,
            base_prefill_tok_s: curves.prefill_high,
            levels,
            current_slots,
            effective_min_slots,
            effective_max_slots,
            forced_slots,
            shrink_candidate_since_ns: None,
            grow_candidate_since_ns: None,
            last_goodput_target_slots: current_slots,
        }
    }

    pub fn current_slots(&self) -> u32 {
        self.current_slots
    }

    pub fn last_goodput_target_slots(&self) -> u32 {
        self.last_goodput_target_slots
    }

    pub fn straggler_hold_ns(&self) -> u64 {
        (self.config.straggler_hold_s.max(0.0) * 1e9) as u64
    }

    pub fn kv_bands_active_for(&self, slots: u32) -> usize {
        self.levels
            .iter()
            .find(|level| level.slots == slots)
            .map_or(0, |level| level.kv_bands_active)
    }

    pub fn kv_tokens_for(&self, slots: u32) -> u64 {
        self.levels
            .iter()
            .find(|level| level.slots == slots)
            .map_or(0, |level| level.kv_tokens)
    }

    pub fn set_current_slots(&mut self, slots: u32) {
        self.current_slots = slots;
        self.shrink_candidate_since_ns = None;
        self.grow_candidate_since_ns = None;
    }

    fn raw_decode(&self, level: &LevelState, concurrency: usize) -> f64 {
        interpolate_concurrency(&self.base_decode_tok_s, concurrency)
            * interpolate_concurrency(&level.decode_rel, concurrency)
    }

    fn raw_prefill(&self, level: &LevelState) -> f64 {
        self.base_prefill_tok_s * level.prefill_rel
    }

    /// Update the shared context-dependent decode baseline EWMA from live completed step timing.
    ///
    /// Scales all concurrency buckets proportionally to the observed live context factor so
    /// long-context observations at one concurrency/slot level never break monotonicity across
    /// slot levels OR across concurrency buckets.
    pub fn observe_decode(&mut self, active_slots: u32, concurrency: usize, tokens_per_sec: f64) {
        if !tokens_per_sec.is_finite() || tokens_per_sec <= 1.0 || concurrency == 0 {
            return;
        }
        let alpha = self.config.ewma_alpha.clamp(0.01, 0.5);
        let bucket = nearest_concurrency_bucket(concurrency);
        let Some(rel) = self
            .levels
            .iter()
            .find(|l| l.slots == active_slots)
            .map(|l| l.decode_rel[bucket])
        else {
            return;
        };
        if !rel.is_finite() || rel <= 0.0 {
            return;
        }
        let prior_bucket = self.prior_decode_high[bucket];
        let implied_base = (tokens_per_sec / rel).clamp(prior_bucket * 0.15, prior_bucket * 2.5);
        let implied_scale = implied_base / prior_bucket;
        for (idx, base) in self.base_decode_tok_s.iter_mut().enumerate() {
            let target = if idx == bucket {
                implied_base
            } else {
                implied_scale * self.prior_decode_high[idx]
            };
            *base = (1.0 - alpha) * *base + alpha * target;
        }
    }

    /// Update the shared context-dependent prefill baseline EWMA from live completed prefill steps.
    pub fn observe_prefill(&mut self, active_slots: u32, tokens_per_sec: f64) {
        if !tokens_per_sec.is_finite() || tokens_per_sec <= 10.0 {
            return;
        }
        let alpha = self.config.ewma_alpha.clamp(0.01, 0.5);
        let Some(rel) = self
            .levels
            .iter()
            .find(|l| l.slots == active_slots)
            .map(|l| l.prefill_rel)
        else {
            return;
        };
        if !rel.is_finite() || rel <= 0.0 {
            return;
        }
        let implied_base = (tokens_per_sec / rel)
            .clamp(self.prior_prefill_high * 0.15, self.prior_prefill_high * 2.5);
        self.base_prefill_tok_s = (1.0 - alpha) * self.base_prefill_tok_s + alpha * implied_base;
    }

    /// Update live Selene host KV transfer bandwidth per GPU (bytes/sec).
    pub fn observe_selene_bandwidth(&mut self, bytes_per_sec_per_gpu: f64) {
        if !bytes_per_sec_per_gpu.is_finite() || bytes_per_sec_per_gpu < 1.0e8 {
            return;
        }
        let alpha = self.config.ewma_alpha.clamp(0.01, 0.5);
        let clamped = bytes_per_sec_per_gpu.clamp(2.0e9, 40.0e9);
        self.selene_bw_bytes_per_sec =
            (1.0 - alpha) * self.selene_bw_bytes_per_sec + alpha * clamped;
    }

    /// Update rolling mean generated tokens per completed request.
    pub fn observe_output_tokens(&mut self, generated_tokens: u32) {
        if generated_tokens == 0 {
            return;
        }
        let alpha = self.config.ewma_alpha.clamp(0.01, 0.5);
        let sample = f64::from(generated_tokens).clamp(16.0, 16384.0);
        self.mean_output_tokens = (1.0 - alpha) * self.mean_output_tokens + alpha * sample;
    }

    /// Closed-form effective decode goodput `U_dec(E)` in tokens/sec from plan §2.1.
    pub fn effective_decode_goodput(&self, slots: u32, demand: &ElasticDemand) -> f64 {
        let Some(level) = self.levels.iter().find(|l| l.slots == slots) else {
            return 0.0;
        };
        let c_demand = demand.total_concurrency.max(1);
        let c_max = demand.max_concurrency.max(1);
        let mean_l = if demand.total_kv_tokens > 0 {
            (demand.total_kv_tokens as f64 / c_demand as f64).max(1.0)
        } else {
            1.0
        };
        let fit_c = if demand.total_kv_tokens == 0 {
            c_demand
        } else {
            ((level.kv_tokens as f64 / mean_l).floor() as usize).max(1)
        };
        let c_eff = c_demand.min(c_max).min(fit_c);
        let r_dec = self.raw_decode(level, c_eff);
        let paging = c_eff < c_demand.min(c_max) && demand.total_kv_tokens > level.kv_tokens;
        if !paging {
            return r_dec;
        }
        let mean_g = demand
            .mean_output_tokens_override
            .unwrap_or(self.mean_output_tokens)
            .max(16.0);
        let t_swap = (2.0 * mean_l * self.kv_bytes_per_token) / self.selene_bw_bytes_per_sec;
        let t_turn = (mean_g * c_eff as f64) / r_dec.max(1.0);
        let overhead = if t_turn > 0.0 { t_swap / t_turn } else { 0.0 };
        r_dec / (1.0 + overhead)
    }

    fn effective_score(&self, slots: u32, demand: &ElasticDemand, cur_dec: f64, cur_pf: f64) -> f64 {
        let u_dec = self.effective_decode_goodput(slots, demand);
        let prefill_heavy =
            demand.waiting_prefill_tokens > 4 * demand.active_decode_budget_tokens.max(1);
        if !prefill_heavy {
            return u_dec;
        }
        // Queued incoming prompts do not slow GPU prefill throughput once a single request fits;
        // use a path-independent geometric blend (`norm_dec^0.7 * norm_pf^0.3`) so the argmax
        // never shifts with `current_slots`, still shrinks smoothly toward the decode goodput
        // knee during bursts, and cleanly holds the knee instead of over-shrinking to E_min.
        let u_pf = self.effective_prefill_goodput(slots);
        let norm_dec = (u_dec / cur_dec.max(1.0)).max(0.0);
        let norm_pf = (u_pf / cur_pf.max(1.0)).max(0.0);
        norm_dec.powf(0.7) * norm_pf.powf(0.3)
    }

    fn effective_prefill_goodput(&self, slots: u32) -> f64 {
        let Some(level) = self.levels.iter().find(|l| l.slots == slots) else {
            return 0.0;
        };
        // Once `level.kv_tokens >= required_single` (enforced by caller), queuing additional
        // incoming prompts does not reduce GPU prefill throughput.
        self.raw_prefill(level)
    }

    /// Evaluate the current demand at monotonic timestamp `now_ns` and return the next action.
    pub fn evaluate(&mut self, demand: &ElasticDemand, now_ns: u64) -> ElasticDecision {
        // 0. Manual pin (`FLARE_ELASTIC_FORCE_SLOTS`): overrides goodput and hysteresis.
        if let Some(forced) = self.forced_slots {
            self.last_goodput_target_slots = forced;
            self.shrink_candidate_since_ns = None;
            self.grow_candidate_since_ns = None;
            if forced < self.current_slots {
                return ElasticDecision::Shrink {
                    target_slots: forced,
                    reason: ShrinkReason::Forced,
                    goodput_target_slots: forced,
                };
            }
            if forced > self.current_slots {
                return ElasticDecision::Grow {
                    target_slots: forced,
                    forced: true,
                    goodput_target_slots: forced,
                };
            }
            return ElasticDecision::Hold {
                goodput_target_slots: forced,
            };
        }

        // Enforce effective [min_slots, max_slots] envelope if narrowed via env overrides.
        if self.current_slots > self.effective_max_slots {
            self.last_goodput_target_slots = self.effective_max_slots;
            return ElasticDecision::Shrink {
                target_slots: self.effective_max_slots,
                reason: ShrinkReason::Forced,
                goodput_target_slots: self.effective_max_slots,
            };
        }
        if self.current_slots < self.effective_min_slots {
            self.last_goodput_target_slots = self.effective_min_slots;
            return ElasticDecision::Grow {
                target_slots: self.effective_min_slots,
                forced: true,
                goodput_target_slots: self.effective_min_slots,
            };
        }

        // 1. Hard Admission Floor: overrides throughput immediately (zero hold wait).
        let headroom = if demand.max_request_kv_tokens > 0 {
            2 * self.page_tokens
        } else {
            0
        };
        let required_single = demand.max_request_kv_tokens.saturating_add(headroom);
        let cur_kv = self.kv_tokens_for(self.current_slots);
        if required_single > cur_kv {
            // Pick the largest allowed E whose KV ceiling covers `required_single`,
            // falling back to `effective_min_slots`.
            let floor_target = self
                .levels
                .iter()
                .filter(|l| l.slots >= self.effective_min_slots && l.slots <= self.effective_max_slots)
                .find(|l| l.kv_tokens >= required_single)
                .map_or(self.effective_min_slots, |l| l.slots);
            self.last_goodput_target_slots = floor_target;
            self.grow_candidate_since_ns = None;
            if floor_target < self.current_slots {
                self.shrink_candidate_since_ns = None;
                return ElasticDecision::Shrink {
                    target_slots: floor_target,
                    reason: ShrinkReason::HardAdmissionFloor,
                    goodput_target_slots: floor_target,
                };
            }
        }

        // 2. Closed-form goodput maximization over all feasible allowed bands.
        let cur_dec = self.effective_decode_goodput(self.current_slots, demand);
        let cur_pf = self.effective_prefill_goodput(self.current_slots);
        let cur_score = self.effective_score(self.current_slots, demand, cur_dec, cur_pf);

        let mut best_slots = self.current_slots;
        let mut best_score = cur_score;
        for level in &self.levels {
            if level.slots < self.effective_min_slots || level.slots > self.effective_max_slots {
                continue;
            }
            if level.kv_tokens < required_single {
                continue;
            }
            let score = self.effective_score(level.slots, demand, cur_dec, cur_pf);
            // Tie-break in favor of higher expert residency (levels are sorted descending).
            if score > best_score + 1e-9 || (score >= best_score - 1e-9 && level.slots > best_slots)
            {
                best_score = score;
                best_slots = level.slots;
            }
        }
        self.last_goodput_target_slots = best_slots;

        // 3. Shrink hysteresis: require `shrink_gain` (1.10x) sustained for `shrink_hold_s` (10 s).
        //    When pending/parked requests are actively blocked on KV admission
        //    (`active_concurrency < total_concurrency.min(max_concurrency)` and `total_kv_tokens > cur_kv`)
        //    and `best_slots` unlocks immediate admission (`best_kv >= total_kv_tokens` or
        //    `best_kv >= cur_kv + required_single`), clamp `hold_ns` to `blocked_shrink_hold_s`
        //    (default 1.0 s) so `C4/C8 @ 300k` shrinks after the first chunk instead of waiting 10 s.
        if best_slots < self.current_slots && best_score > self.config.shrink_gain * cur_score {
            self.grow_candidate_since_ns = None;
            let since = *self.shrink_candidate_since_ns.get_or_insert(now_ns);
            let mut hold_s = self.config.shrink_hold_s.max(0.0);
            let has_blocked_admission = demand.active_concurrency
                < demand.total_concurrency.min(demand.max_concurrency)
                && demand.total_kv_tokens > cur_kv;
            if has_blocked_admission {
                let best_kv = self.kv_tokens_for(best_slots);
                let unlocks_admission = best_kv >= demand.total_kv_tokens
                    || best_kv >= cur_kv.saturating_add(required_single);
                if unlocks_admission {
                    hold_s = hold_s.min(self.config.blocked_shrink_hold_s.max(0.0));
                }
            }
            let hold_ns = (hold_s * 1e9) as u64;
            if now_ns.saturating_sub(since) >= hold_ns {
                self.shrink_candidate_since_ns = None;
                return ElasticDecision::Shrink {
                    target_slots: best_slots,
                    reason: ShrinkReason::Goodput,
                    goodput_target_slots: best_slots,
                };
            }
            return ElasticDecision::Hold {
                goodput_target_slots: best_slots,
            };
        }
        self.shrink_candidate_since_ns = None;

        // 4. Grow hysteresis: grow when demand + decode-growth headroom fits in a higher-E band
        // for `>= grow_hold_s` (30 s). Never allow a higher `best_slots` to bypass KV feasibility
        // (which would reclaim KV still needed by active requests and trigger preemptions).
        let grow_required_kv = demand
            .total_kv_tokens
            .saturating_add((demand.active_concurrency as u64).saturating_mul(256));
        let highest_fitting_slots = self
            .levels
            .iter()
            .filter(|l| l.slots > self.current_slots && l.slots <= self.effective_max_slots)
            .filter(|l| l.kv_tokens >= required_single)
            .filter(|l| grow_required_kv <= l.kv_tokens)
            .map(|l| l.slots)
            .max();

        if let Some(grow_target) = highest_fitting_slots {
            let target = if best_slots > self.current_slots {
                best_slots.min(grow_target)
            } else {
                grow_target
            };
            let target_score = self.effective_score(target, demand, cur_dec, cur_pf);
            if target > self.current_slots && target_score >= cur_score * 0.99 {
                let since = *self.grow_candidate_since_ns.get_or_insert(now_ns);
                let hold_ns = (self.config.grow_hold_s.max(0.0) * 1e9) as u64;
                if now_ns.saturating_sub(since) >= hold_ns {
                    return ElasticDecision::Grow {
                        target_slots: target,
                        forced: false,
                        goodput_target_slots: best_slots,
                    };
                }
                return ElasticDecision::Hold {
                    goodput_target_slots: best_slots,
                };
            }
        }
        self.grow_candidate_since_ns = None;

        ElasticDecision::Hold {
            goodput_target_slots: best_slots,
        }
    }

    pub fn num_experts(&self) -> u32 {
        self.num_experts
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SEC: u64 = 1_000_000_000;

    fn step5_manifest(initial_active_slots: u32) -> ElasticManifest {
        // Exact 8x RTX 4090 D Step-5 v2 DCP2 geometry: base 3,114 pages (~0.80M),
        // 11 x 16-expert bands ([336..352) down to [176..192), ~1,259 pages/band,
        // total 16,967 pages = ~4.34M KV tokens).
        let base = 3_114u32;
        let band_pages = 1_259u32;
        let mut cursor = base;
        let mut bands = Vec::with_capacity(11);
        for k in 0..11u32 {
            let band_id = 10 - k;
            let slot_end = 352 - k * 16;
            let slot_start = slot_end - 16;
            let end = if k == 10 { 16_967 } else { cursor + band_pages };
            bands.push(ElasticBandSpec {
                band_id,
                slot_start,
                slot_end,
                kv_pages: cursor..end,
            });
            cursor = end;
        }
        ElasticManifest {
            num_experts: 352,
            min_slots: 176,
            max_slots: 352,
            initial_active_slots,
            kv_unit_bytes: 1_318_912,
            page_tokens: 256,
            base_kv_pages: base,
            bands,
            layers: (3..91).collect(),
        }
    }

    #[test]
    fn holds_352_under_low_kv_demand() {
        let mut ctrl = ElasticGoodputController::new(&step5_manifest(352), ElasticConfig::default());
        let demand = ElasticDemand {
            total_concurrency: 8,
            active_concurrency: 8,
            max_concurrency: 16,
            total_kv_tokens: 600_000,
            max_request_kv_tokens: 100_000,
            waiting_prefill_tokens: 0,
            active_decode_budget_tokens: 32,
            mean_output_tokens_override: Some(500.0),
        };
        for t in [0, 5 * SEC, 15 * SEC, 60 * SEC] {
            assert_eq!(
                ctrl.evaluate(&demand, t),
                ElasticDecision::Hold {
                    goodput_target_slots: 352
                }
            );
        }
    }

    #[test]
    fn shrinks_352_to_256_under_medium_multi_session_load_after_hold_window() {
        let mut ctrl = ElasticGoodputController::new(&step5_manifest(352), ElasticConfig::default());
        // 16 x 160k = 2.56M KV demand exceeds E=272 (~2.41M) and fits comfortably inside E=256 (~2.73M KV).
        let demand = ElasticDemand {
            total_concurrency: 16,
            active_concurrency: 16,
            max_concurrency: 16,
            total_kv_tokens: 2_560_000,
            max_request_kv_tokens: 160_000,
            waiting_prefill_tokens: 0,
            active_decode_budget_tokens: 64,
            mean_output_tokens_override: Some(500.0),
        };
        // Must hold during the 10 s hysteresis window.
        assert_eq!(
            ctrl.evaluate(&demand, 0),
            ElasticDecision::Hold {
                goodput_target_slots: 256
            }
        );
        assert_eq!(
            ctrl.evaluate(&demand, 9 * SEC),
            ElasticDecision::Hold {
                goodput_target_slots: 256
            }
        );
        // After 10 s sustained, shrinks 352 -> 256.
        assert_eq!(
            ctrl.evaluate(&demand, 10 * SEC),
            ElasticDecision::Shrink {
                target_slots: 256,
                reason: ShrinkReason::Goodput,
                goodput_target_slots: 256,
            }
        );
    }

    #[test]
    fn crossover_prefers_256_plus_selene_paging_over_shrinking_to_176() {
        let mut ctrl = ElasticGoodputController::new(&step5_manifest(256), ElasticConfig::default());
        // 16 x 200k = 3.2M KV, 500 output tokens/turn: E=256 + Selene (~583 tok/s) beats E=176 (~375 tok/s)
        // and E=224 (~531 tok/s).
        let demand = ElasticDemand {
            total_concurrency: 16,
            active_concurrency: 13,
            max_concurrency: 16,
            total_kv_tokens: 3_200_000,
            max_request_kv_tokens: 200_000,
            waiting_prefill_tokens: 0,
            active_decode_budget_tokens: 52,
            mean_output_tokens_override: Some(500.0),
        };
        let u256 = ctrl.effective_decode_goodput(256, &demand);
        let u224 = ctrl.effective_decode_goodput(224, &demand);
        let u176 = ctrl.effective_decode_goodput(176, &demand);
        assert!(
            u256 > u224 && u256 > u176 * 1.45,
            "expected E=256+Selene ({u256:.1}) > E=224 ({u224:.1}) and >> E=176 ({u176:.1})"
        );
        for t in [0, 15 * SEC, 60 * SEC] {
            assert_eq!(
                ctrl.evaluate(&demand, t),
                ElasticDecision::Hold {
                    goodput_target_slots: 256
                }
            );
        }
    }

    #[test]
    fn hard_admission_floor_immediately_overrides_goodput() {
        let mut ctrl = ElasticGoodputController::new(&step5_manifest(256), ElasticConfig::default());
        // Single 3.0M prompt exceeds KV(256) (~2.73M) and fits in E=240 (~3.05M) -> immediate shrink without 10 s hold.
        let prompt_3m = ElasticDemand {
            total_concurrency: 1,
            active_concurrency: 0,
            max_concurrency: 16,
            total_kv_tokens: 3_000_000,
            max_request_kv_tokens: 3_000_000,
            waiting_prefill_tokens: 3_000_000,
            active_decode_budget_tokens: 4,
            mean_output_tokens_override: Some(500.0),
        };
        assert_eq!(
            ctrl.evaluate(&prompt_3m, 0),
            ElasticDecision::Shrink {
                target_slots: 240,
                reason: ShrinkReason::HardAdmissionFloor,
                goodput_target_slots: 240,
            }
        );
        ctrl.set_current_slots(240);

        // Single 4.1M prompt exceeds KV(192) (~4.02M) -> immediately shrinks all the way to E=176 (~4.34M KV).
        let prompt_4_1m = ElasticDemand {
            total_kv_tokens: 4_100_000,
            max_request_kv_tokens: 4_100_000,
            waiting_prefill_tokens: 4_100_000,
            ..prompt_3m
        };
        assert_eq!(
            ctrl.evaluate(&prompt_4_1m, 0),
            ElasticDecision::Shrink {
                target_slots: 176,
                reason: ShrinkReason::HardAdmissionFloor,
                goodput_target_slots: 176,
            }
        );
    }

    #[test]
    fn grows_back_to_352_after_drain_with_anti_flapping_hysteresis() {
        let mut ctrl = ElasticGoodputController::new(&step5_manifest(176), ElasticConfig::default());
        let idle = ElasticDemand {
            total_concurrency: 0,
            active_concurrency: 0,
            max_concurrency: 16,
            total_kv_tokens: 0,
            max_request_kv_tokens: 0,
            waiting_prefill_tokens: 0,
            active_decode_budget_tokens: 0,
            mean_output_tokens_override: None,
        };
        // Holds during the 30 s grow hysteresis window.
        assert_eq!(
            ctrl.evaluate(&idle, 0),
            ElasticDecision::Hold {
                goodput_target_slots: 352
            }
        );
        assert_eq!(
            ctrl.evaluate(&idle, 20 * SEC),
            ElasticDecision::Hold {
                goodput_target_slots: 352
            }
        );
        // A transient high-KV spike at t=25s resets the grow timer (anti-flapping!).
        let spike = ElasticDemand {
            total_concurrency: 1,
            active_concurrency: 1,
            max_concurrency: 16,
            total_kv_tokens: 4_100_000,
            max_request_kv_tokens: 4_100_000,
            waiting_prefill_tokens: 0,
            active_decode_budget_tokens: 4,
            mean_output_tokens_override: None,
        };
        assert_eq!(
            ctrl.evaluate(&spike, 25 * SEC),
            ElasticDecision::Hold {
                goodput_target_slots: 176
            }
        );
        // Back to idle at t=30s -> must hold another full 30 s (until t=60s) before growing!
        assert_eq!(
            ctrl.evaluate(&idle, 30 * SEC),
            ElasticDecision::Hold {
                goodput_target_slots: 352
            }
        );
        assert_eq!(
            ctrl.evaluate(&idle, 59 * SEC),
            ElasticDecision::Hold {
                goodput_target_slots: 352
            }
        );
        assert_eq!(
            ctrl.evaluate(&idle, 60 * SEC),
            ElasticDecision::Grow {
                target_slots: 352,
                forced: false,
                goodput_target_slots: 352,
            }
        );
        ctrl.set_current_slots(352);
        assert_eq!(ctrl.current_slots(), 352);
    }

    #[test]
    fn force_slots_pins_cleanly_regardless_of_demand() {
        let cfg = ElasticConfig {
            force_slots: Some(256),
            ..ElasticConfig::default()
        };
        let mut ctrl = ElasticGoodputController::new(&step5_manifest(352), cfg);
        let idle = ElasticDemand::default();
        // Immediately moves 352 -> 256.
        assert_eq!(
            ctrl.evaluate(&idle, 0),
            ElasticDecision::Shrink {
                target_slots: 256,
                reason: ShrinkReason::Forced,
                goodput_target_slots: 256,
            }
        );
        ctrl.set_current_slots(256);
        // Stays pinned at 256 under both idle AND a 3.5M single-request spike.
        assert_eq!(
            ctrl.evaluate(&idle, 100 * SEC),
            ElasticDecision::Hold {
                goodput_target_slots: 256
            }
        );
        let huge = ElasticDemand {
            total_concurrency: 1,
            max_concurrency: 16,
            total_kv_tokens: 3_500_000,
            max_request_kv_tokens: 3_500_000,
            ..ElasticDemand::default()
        };
        assert_eq!(
            ctrl.evaluate(&huge, 200 * SEC),
            ElasticDecision::Hold {
                goodput_target_slots: 256
            }
        );
    }

    #[test]
    fn long_context_observations_never_break_monotonicity_or_cause_spurious_shrink() {
        let mut ctrl = ElasticGoodputController::new(&step5_manifest(256), ElasticConfig::default());
        for _ in 0..50 {
            ctrl.observe_decode(256, 16, 280.0);
            ctrl.observe_prefill(256, 1800.0);
        }

        // Strict monotonicity must hold across every slot level for decode (at every concurrency)
        // and prefill, regardless of how many slow long-context samples were observed at E=256.
        for pair in ctrl.levels.windows(2) {
            let (hi, lo) = (&pair[0], &pair[1]);
            assert!(hi.slots > lo.slots);
            assert!(
                ctrl.raw_prefill(hi) > ctrl.raw_prefill(lo),
                "prefill monotonicity broken between {} and {}",
                hi.slots,
                lo.slots
            );
            for c in CONCURRENCY_ANCHORS {
                assert!(
                    ctrl.raw_decode(hi, c) > ctrl.raw_decode(lo, c),
                    "decode monotonicity broken at C={c} between {} and {}",
                    hi.slots,
                    lo.slots
                );
            }
        }
        assert_eq!(ctrl.levels[0].decode_rel, [1.0; 6]);
        assert_eq!(ctrl.levels[0].prefill_rel, 1.0);

        // 16 x 160k = 2.56M KV fits in E=256 (~2.73M) and exceeds E=272 (~2.41M): must hold E=256
        // cleanly (NEVER shrink to 240/224 and NEVER bounce upward to 272/288/320!).
        let load_256 = ElasticDemand {
            total_concurrency: 16,
            active_concurrency: 16,
            max_concurrency: 16,
            total_kv_tokens: 2_560_000,
            max_request_kv_tokens: 160_000,
            waiting_prefill_tokens: 0,
            active_decode_budget_tokens: 64,
            mean_output_tokens_override: Some(500.0),
        };
        for t in [0, 15 * SEC, 60 * SEC] {
            assert_eq!(
                ctrl.evaluate(&load_256, t),
                ElasticDecision::Hold {
                    goodput_target_slots: 256
                }
            );
        }

        // 16 x 128k = 2.21M KV fits in both E=256 (~2.73M) and E=272 (~2.41M): NEVER shrinks
        // below 256 (to 240/224), and at E=272 with 50 slow observations holds E=272 cleanly.
        let load_128k = ElasticDemand {
            total_concurrency: 16,
            active_concurrency: 16,
            max_concurrency: 16,
            total_kv_tokens: 2_210_000,
            max_request_kv_tokens: 138_125,
            waiting_prefill_tokens: 0,
            active_decode_budget_tokens: 64,
            mean_output_tokens_override: Some(500.0),
        };
        assert_eq!(
            ctrl.evaluate(&load_128k, 65 * SEC),
            ElasticDecision::Hold {
                goodput_target_slots: 272
            }
        );
        let mut ctrl_272 =
            ElasticGoodputController::new(&step5_manifest(272), ElasticConfig::default());
        for _ in 0..50 {
            ctrl_272.observe_decode(272, 16, 280.0);
            ctrl_272.observe_prefill(272, 1800.0);
        }
        for t in [0, 15 * SEC, 60 * SEC] {
            assert_eq!(
                ctrl_272.evaluate(&load_128k, t),
                ElasticDecision::Hold {
                    goodput_target_slots: 272
                }
            );
        }

        // When idle, target must ALWAYS be E_max = 352 (NEVER 336/320!).
        let idle = ElasticDemand {
            max_concurrency: 16,
            ..ElasticDemand::default()
        };
        assert_eq!(
            ctrl.evaluate(&idle, 70 * SEC),
            ElasticDecision::Hold {
                goodput_target_slots: 352
            }
        );
        assert_eq!(
            ctrl.evaluate(&idle, 100 * SEC),
            ElasticDecision::Grow {
                target_slots: 352,
                forced: false,
                goodput_target_slots: 352,
            }
        );
    }

    #[test]
    fn ergo_tp8_elastic_priors_and_levels_are_monotonic() {
        let base_pages = 3_520u32; // ~450k tokens @ 128 tok/page
        let pages_per_band = 1_861u32; // ~238.2k tokens/band (1,512 MiB / 851,968 B)
        let bands: Vec<ElasticBandSpec> = (0..16u32)
            .map(|k| {
                let band_id = 15 - k;
                let lo = base_pages + k * pages_per_band;
                ElasticBandSpec {
                    band_id,
                    slot_start: 64 + band_id * 8,
                    slot_end: 64 + (band_id + 1) * 8,
                    kv_pages: lo..(lo + pages_per_band),
                }
            })
            .collect();
        let manifest = ElasticManifest {
            num_experts: 256,
            min_slots: 64,
            max_slots: 192,
            initial_active_slots: 192,
            kv_unit_bytes: 851_968,
            page_tokens: 128,
            base_kv_pages: base_pages,
            bands,
            layers: (1..64u32).collect(),
        };
        let mut ctrl = ElasticGoodputController::new(&manifest, ElasticConfig::default());
        assert_eq!(ctrl.current_slots(), 192);
        assert_eq!(ctrl.kv_tokens_for(192), u64::from(base_pages) * 128);
        assert!(ctrl.kv_tokens_for(64) > 4_000_000);
        // Verify strictly monotonic decode & prefill priors across all 17 levels (192 -> 64).
        for win in ctrl.levels.windows(2) {
            assert!(win[0].slots > win[1].slots);
            assert!(win[0].kv_tokens < win[1].kv_tokens);
            assert!(win[0].prefill_rel > win[1].prefill_rel);
            for i in 0..6 {
                assert!(win[0].decode_rel[i] > win[1].decode_rel[i]);
            }
        }
        // Single 512k-token request exceeds base 450k -> HardAdmissionFloor shrinks immediately!
        let decision = ctrl.evaluate(
            &ElasticDemand {
                total_concurrency: 1,
                active_concurrency: 1,
                max_concurrency: 16,
                total_kv_tokens: 512_000,
                max_request_kv_tokens: 512_000,
                waiting_prefill_tokens: 512_000,
                active_decode_budget_tokens: 9,
                mean_output_tokens_override: None,
            },
            1_000_000_000,
        );
        assert!(matches!(
            decision,
            ElasticDecision::Shrink {
                target_slots: 184,
                reason: ShrinkReason::HardAdmissionFloor,
                ..
            }
        ));
    }

    fn ergo_ep2tp4_manifest(initial_active_slots: u32) -> ElasticManifest {
        // Exact v9b-EP2xTP4 geometry: 128 routed experts/socket, S in [32..96] (16 bands x 4 slots),
        // base 1,715 KV pages (~219.5k tok) + 16 x 1,861 pages/band (~238.2k tok/band) = 4.03M KV.
        let base_pages = 1_715u32;
        let pages_per_band = 1_861u32;
        let bands: Vec<ElasticBandSpec> = (0..16u32)
            .map(|k| {
                let band_id = 15 - k;
                let lo = base_pages + k * pages_per_band;
                ElasticBandSpec {
                    band_id,
                    slot_start: 32 + band_id * 4,
                    slot_end: 32 + (band_id + 1) * 4,
                    kv_pages: lo..(lo + pages_per_band),
                }
            })
            .collect();
        ElasticManifest {
            num_experts: 128,
            min_slots: 32,
            max_slots: 96,
            initial_active_slots,
            kv_unit_bytes: 851_968,
            page_tokens: 128,
            base_kv_pages: base_pages,
            bands,
            layers: (1..64u32).collect(),
        }
    }

    #[test]
    fn ergo_ep2tp4_stops_shrinking_at_goodput_knee_and_queues() {
        let manifest = ergo_ep2tp4_manifest(96);
        let mut ctrl = ElasticGoodputController::new(&manifest, ElasticConfig::default());
        assert_eq!(ctrl.current_slots(), 96);
        assert_eq!(ctrl.prior_decode_high, PRIOR_ERGO_EP2TP4_DECODE_HIGH);
        assert_eq!(ctrl.prior_prefill_high, PRIOR_ERGO_EP2TP4_PREFILL_HIGH);
        assert_eq!(ctrl.kv_tokens_for(96), 1_715 * 128);
        assert!(ctrl.kv_tokens_for(32) > 4_000_000);

        // Live observations at exact v9b-EP2xTP4 rates must not drift toward Step-5 priors.
        for _ in 0..50 {
            ctrl.observe_decode(96, 16, 228.6);
            ctrl.observe_prefill(96, 2668.8);
        }
        for (i, &expected) in PRIOR_ERGO_EP2TP4_DECODE_HIGH.iter().enumerate() {
            assert!(
                (ctrl.base_decode_tok_s[i] - expected).abs() < 1e-6,
                "decode prior bucket {i} drifted: got {}, expected {expected}",
                ctrl.base_decode_tok_s[i]
            );
        }
        assert!((ctrl.base_prefill_tok_s - PRIOR_ERGO_EP2TP4_PREFILL_HIGH).abs() < 1e-6);

        // Verify strict monotonicity across all 17 levels (96 -> 32).
        for win in ctrl.levels.windows(2) {
            assert!(win[0].slots > win[1].slots);
            assert!(win[0].kv_tokens < win[1].kv_tokens);
            assert!(win[0].prefill_rel > win[1].prefill_rel);
            for i in 0..6 {
                assert!(win[0].decode_rel[i] > win[1].decode_rel[i]);
            }
        }

        // Sweep 64k-token concurrency ramp C = 1,2,4,8,12,16,24,32,48 in BOTH decode-heavy
        // AND prefill-heavy (queued prompts waiting_prefill_tokens > 0) modes.
        let prompt_len = 65_536u64;
        for prefill_heavy in [false, true] {
            let mode = if prefill_heavy { "prefill_heavy" } else { "decode_heavy" };
            let mut probe_from_96 = ElasticGoodputController::new(&manifest, ElasticConfig::default());
            let mut ramped = ElasticGoodputController::new(&manifest, ElasticConfig::default());
            let mut t_ns = 0u64;
            for c in [1usize, 2, 4, 8, 12, 16, 24, 32, 48] {
                let total_kv = (c as u64) * prompt_len;
                let fit_at_cur = (ramped.kv_tokens_for(ramped.current_slots()) / prompt_len)
                    .max(1) as usize;
                let active = c.min(32).min(fit_at_cur);
                let queued = c.saturating_sub(active) as u64;
                let waiting_pf = if prefill_heavy {
                    queued.max(1) * prompt_len
                } else {
                    0
                };
                let demand = ElasticDemand {
                    total_concurrency: c,
                    active_concurrency: active,
                    max_concurrency: 32,
                    total_kv_tokens: total_kv,
                    max_request_kv_tokens: prompt_len,
                    waiting_prefill_tokens: waiting_pf,
                    active_decode_budget_tokens: (active as u64) * 9,
                    mean_output_tokens_override: Some(500.0),
                };

                // Stateless check from S=96 + sustained ramp evaluation (past 10s hold window).
                let d_from_96 = probe_from_96.evaluate(&demand, 0);
                let tgt_from_96 = match d_from_96 {
                    ElasticDecision::Hold { goodput_target_slots }
                    | ElasticDecision::Shrink { goodput_target_slots, .. }
                    | ElasticDecision::Grow { goodput_target_slots, .. } => goodput_target_slots,
                };
                let _ = ramped.evaluate(&demand, t_ns);
                t_ns += 12 * SEC;
                let d_ramped = ramped.evaluate(&demand, t_ns);
                if let ElasticDecision::Shrink { target_slots, .. } = d_ramped {
                    ramped.set_current_slots(target_slots);
                }
                let tgt_ramped = ramped.last_goodput_target_slots();
                let u_tgt = ramped.effective_decode_goodput(tgt_ramped, &demand);
                let u_64 = ramped.effective_decode_goodput(64, &demand);
                let u_32 = ramped.effective_decode_goodput(32, &demand);
                eprintln!(
                    "EP2TP4[{mode:13}] C={c:2} kv={:.2}M | tgt96=S{tgt_from_96:2} tgt_ramp=S{tgt_ramped:2} act=S{:2} | U(tgt)={u_tgt:6.1} U(64)={u_64:6.1} U(32)={u_32:6.1}",
                    total_kv as f64 / 1e6,
                    ramped.current_slots()
                );

                // Path independence: target slot never depends on starting slot!
                assert_eq!(tgt_from_96, tgt_ramped, "{mode} C={c}: path-dependent target");

                match c {
                    1 | 2 => {
                        assert_eq!(tgt_ramped, 96, "{mode} C={c}: expected S=96");
                        assert_eq!(ramped.current_slots(), 96);
                    }
                    4 => assert_eq!(tgt_ramped, 92, "{mode} C=4: expected S=92"),
                    8 | 12 => assert_eq!(tgt_ramped, 88, "{mode} C={c}: expected S=88"),
                    16 => assert_eq!(tgt_ramped, 84, "{mode} C=16: expected S=84"),
                    24 | 32 | 48 => {
                        // CRITICAL: stops shrinking at the goodput knee S=84 (never S<=64)
                        // so Helios queues incoming requests & RAM-pages KV via Selene!
                        assert_eq!(tgt_ramped, 84, "{mode} C={c}: expected knee hold at S=84");
                        assert!(
                            ramped.current_slots() >= 84,
                            "{mode} C={c}: over-shrank below knee to S={}",
                            ramped.current_slots()
                        );
                        assert!(u_tgt > u_64 && u_tgt > u_32 * 2.0);
                    }
                    _ => unreachable!(),
                }
            }

            // Single 1.5M-token request MUST still trigger immediate HardAdmissionFloor -> S=72.
            let single_1_5m = ElasticDemand {
                total_concurrency: 1,
                active_concurrency: 0,
                max_concurrency: 32,
                total_kv_tokens: 1_500_000,
                max_request_kv_tokens: 1_500_000,
                waiting_prefill_tokens: 1_500_000,
                active_decode_budget_tokens: 0,
                mean_output_tokens_override: Some(500.0),
            };
            t_ns += SEC;
            assert_eq!(
                ramped.evaluate(&single_1_5m, t_ns),
                ElasticDecision::Shrink {
                    target_slots: 72,
                    reason: ShrinkReason::HardAdmissionFloor,
                    goodput_target_slots: 72,
                }
            );
            ramped.set_current_slots(72);

            // Idle reclaims cleanly back to S=96 after grow_hold_s (30 s).
            let idle = ElasticDemand {
                max_concurrency: 32,
                ..ElasticDemand::default()
            };
            t_ns += SEC;
            assert_eq!(
                ramped.evaluate(&idle, t_ns),
                ElasticDecision::Hold {
                    goodput_target_slots: 96
                }
            );
            t_ns += 31 * SEC;
            assert_eq!(
                ramped.evaluate(&idle, t_ns),
                ElasticDecision::Grow {
                    target_slots: 96,
                    forced: false,
                    goodput_target_slots: 96,
                }
            );
            ramped.set_current_slots(96);
            assert_eq!(ramped.current_slots(), 96);
        }
    }

    #[test]
    fn grow_rejects_band_when_total_kv_plus_headroom_exceeds_capacity_even_if_best_slots_higher() {
        // Reproduces Exp B Pass-1 t=703s: currently shrunk to S=80 (~1.17M KV), 16 active 65k
        // requests hold ~1.05M KV while S=84 (~934k KV) has higher steady-state Selene-paged
        // goodput (`best_slots == 84 > current_slots == 80`). Growing back to S=84 would exceed
        // its KV ceiling and force live preemptions; controller MUST Hold until demand fits.
        let manifest = ergo_ep2tp4_manifest(80);
        let mut ctrl = ElasticGoodputController::new(&manifest, ElasticConfig::default());
        assert_eq!(ctrl.current_slots(), 80);
        let kv_84 = ctrl.kv_tokens_for(84);
        let kv_80 = ctrl.kv_tokens_for(80);
        assert!(kv_84 < 1_050_000 && kv_80 > 1_050_000);

        let over_84 = ElasticDemand {
            total_concurrency: 24,
            active_concurrency: 16,
            max_concurrency: 32,
            total_kv_tokens: 1_050_000,
            max_request_kv_tokens: 65_536,
            waiting_prefill_tokens: 0,
            active_decode_budget_tokens: 16 * 9,
            mean_output_tokens_override: Some(500.0),
        };
        // Even well past grow_hold_s (30 s), S=84 is infeasible so controller MUST Hold.
        for t in [0, 15 * SEC, 45 * SEC, 90 * SEC] {
            assert_eq!(
                ctrl.evaluate(&over_84, t),
                ElasticDecision::Hold {
                    goodput_target_slots: 84,
                },
                "must not grow into S=84 while total_kv exceeds S=84 capacity"
            );
        }

        // Also check the decode-growth headroom margin (`active_concurrency * 256`):
        // total_kv_tokens == kv_84 - 1_000 fits raw KV but NOT with 16 * 256 = 4,096 headroom.
        let tight_84 = ElasticDemand {
            total_kv_tokens: kv_84 - 1_000,
            ..over_84
        };
        for t in [100 * SEC, 140 * SEC] {
            assert_eq!(
                ctrl.evaluate(&tight_84, t),
                ElasticDecision::Hold {
                    goodput_target_slots: 84,
                },
                "must hold when active decode headroom pushes demand over target band KV"
            );
        }

        // Once total_kv + headroom fits cleanly inside S=84, grow triggers after grow_hold_s.
        let safe_84 = ElasticDemand {
            total_concurrency: 12,
            active_concurrency: 12,
            total_kv_tokens: kv_84 - 12 * 256 - 1_000,
            ..over_84
        };
        assert!(matches!(
            ctrl.evaluate(&safe_84, 200 * SEC),
            ElasticDecision::Hold { .. }
        ));
        assert!(matches!(
            ctrl.evaluate(&safe_84, 231 * SEC),
            ElasticDecision::Grow {
                target_slots: 84,
                forced: false,
                ..
            }
        ));
    }

    fn ergo_exl3_ep8_manifest(initial_active_slots: u32) -> ElasticManifest {
        // Exact Mia-AiLab Ergo-1.1T EXL3 2.50 bpw EP8 geometry:
        // 32 routed experts/GPU, S in [12..29] (17 bands x 1 slot, band_quantum = 1),
        // w13 = 8 MiB/slot (up 2 bpw) + w2 = 12 MiB/slot (down 3 bpw) = 20 MiB/slot/L
        // -> 63L * 20 MiB = 1,260 MiB/band (~1,551 KV pages = ~198.5k tok/band @ 851,968 B/page),
        // base 1,920 KV pages (~245.8k tok) + 17 bands -> ~3.62M max GPU KV.
        let kv_unit_bytes = 851_968u64;
        let base_bytes = 1_636_302_848u64; // 780 x 2 MiB + alignment -> 1,920 base pages (~245.8k tok)
        let base_pages = (base_bytes / kv_unit_bytes) as u32;
        let band_bytes = 63u64 * 20 * 1024 * 1024; // 1,260 MiB = 1,321,205,760 B
        let total_pages = (base_bytes + 17 * band_bytes) / kv_unit_bytes;
        let mut cursor = base_bytes;
        let mut bands = Vec::with_capacity(17);
        for k in 0..17u32 {
            let band_id = 16 - k;
            let byte_lo = cursor;
            let byte_hi = cursor + band_bytes;
            let page_lo = (byte_lo / kv_unit_bytes).min(total_pages) as u32;
            let page_hi = byte_hi.div_ceil(kv_unit_bytes).min(total_pages) as u32;
            bands.push(ElasticBandSpec {
                band_id,
                slot_start: 12 + band_id,
                slot_end: 12 + band_id + 1,
                kv_pages: page_lo..page_hi,
            });
            cursor = byte_hi;
        }
        ElasticManifest {
            num_experts: 32,
            min_slots: 12,
            max_slots: 29,
            initial_active_slots,
            kv_unit_bytes,
            page_tokens: 128,
            base_kv_pages: base_pages,
            bands,
            layers: (1..64u32).collect(),
        }
    }

    #[test]
    fn ergo_exl3_ep8_priors_monotonic_and_goodput_knee_with_quantum_1() {
        let manifest = ergo_exl3_ep8_manifest(29);
        let mut ctrl = ElasticGoodputController::new(&manifest, ElasticConfig::default());
        assert_eq!(ctrl.current_slots(), 29);
        assert_eq!(ctrl.prior_decode_high, PRIOR_ERGO_EXL3_EP8_DECODE_HIGH);
        assert_eq!(ctrl.prior_prefill_high, PRIOR_ERGO_EXL3_EP8_PREFILL_HIGH);
        assert_eq!(ctrl.levels.len(), 18); // [29, 28, ..., 12]
        assert_eq!(ctrl.kv_tokens_for(29), u64::from(manifest.base_kv_pages) * 128);
        assert!(
            ctrl.kv_tokens_for(12) > 3_500_000,
            "expected >3.5M elastic KV at S=12, got {}",
            ctrl.kv_tokens_for(12)
        );

        // Live observations at exact EP8 rates must stay anchored (zero drift toward Step-5 priors).
        for _ in 0..50 {
            ctrl.observe_decode(29, 16, 505.0);
            ctrl.observe_prefill(29, 4150.0);
        }
        for (i, &expected) in PRIOR_ERGO_EXL3_EP8_DECODE_HIGH.iter().enumerate() {
            assert!((ctrl.base_decode_tok_s[i] - expected).abs() < 1e-6);
        }
        assert!((ctrl.base_prefill_tok_s - PRIOR_ERGO_EXL3_EP8_PREFILL_HIGH).abs() < 1e-6);

        // Strict monotonicity across all 18 single-slot levels (29 -> 12).
        for win in ctrl.levels.windows(2) {
            assert_eq!(win[0].slots, win[1].slots + 1);
            assert!(win[0].kv_tokens < win[1].kv_tokens);
            assert!(win[0].prefill_rel > win[1].prefill_rel);
            for i in 0..6 {
                assert!(win[0].decode_rel[i] > win[1].decode_rel[i]);
            }
        }

        // Sweep 64k concurrency ramp in both decode-heavy and prefill-heavy modes:
        // must remain path-independent and hold a high-residency goodput knee (never cratering to S=12).
        let prompt_len = 65_536u64;
        for prefill_heavy in [false, true] {
            let mut probe_from_29 = ElasticGoodputController::new(&manifest, ElasticConfig::default());
            let mut ramped = ElasticGoodputController::new(&manifest, ElasticConfig::default());
            let mut t_ns = 0u64;
            for c in [1usize, 2, 4, 8, 12, 16, 24, 32, 48] {
                let total_kv = (c as u64) * prompt_len;
                let fit_at_cur = (ramped.kv_tokens_for(ramped.current_slots()) / prompt_len)
                    .max(1) as usize;
                let active = c.min(32).min(fit_at_cur);
                let queued = c.saturating_sub(active) as u64;
                let waiting_pf = if prefill_heavy {
                    queued.max(1) * prompt_len
                } else {
                    0
                };
                let demand = ElasticDemand {
                    total_concurrency: c,
                    active_concurrency: active,
                    max_concurrency: 32,
                    total_kv_tokens: total_kv,
                    max_request_kv_tokens: prompt_len,
                    waiting_prefill_tokens: waiting_pf,
                    active_decode_budget_tokens: (active as u64) * 9,
                    mean_output_tokens_override: Some(500.0),
                };
                let d_from_29 = probe_from_29.evaluate(&demand, 0);
                let tgt_from_29 = match d_from_29 {
                    ElasticDecision::Hold { goodput_target_slots }
                    | ElasticDecision::Shrink { goodput_target_slots, .. }
                    | ElasticDecision::Grow { goodput_target_slots, .. } => goodput_target_slots,
                };
                let _ = ramped.evaluate(&demand, t_ns);
                t_ns += 12 * SEC;
                let d_ramped = ramped.evaluate(&demand, t_ns);
                if let ElasticDecision::Shrink { target_slots, .. } = d_ramped {
                    ramped.set_current_slots(target_slots);
                }
                let tgt_ramped = ramped.last_goodput_target_slots();
                assert_eq!(tgt_from_29, tgt_ramped, "EP8 path-dependent target at C={c}");
                if c <= 2 {
                    assert_eq!(tgt_ramped, 29, "C={c} @ 64k fits in base 245k KV -> stay S=29");
                } else if c >= 16 {
                    assert!(
                        tgt_ramped >= 22 && tgt_ramped <= 27,
                        "expected EP8 goodput knee in [22..27] at C={c}, got S={tgt_ramped}"
                    );
                    let u_tgt = ramped.effective_decode_goodput(tgt_ramped, &demand);
                    let u_12 = ramped.effective_decode_goodput(12, &demand);
                    assert!(u_tgt > u_12 * 1.8, "expected U(S={tgt_ramped})={u_tgt:.1} >> U(S=12)={u_12:.1}");
                }
            }
        }
    }

    #[test]
    fn ergo_exl3_ep8_hard_admission_floor_and_grow_back() {
        let manifest = ergo_exl3_ep8_manifest(29);
        let mut ctrl = ElasticGoodputController::new(&manifest, ElasticConfig::default());

        // Single 1.0M-token prompt exceeds base 245k -> immediate HardAdmissionFloor shrink without 10s hold.
        let prompt_1m = ElasticDemand {
            total_concurrency: 1,
            active_concurrency: 0,
            max_concurrency: 32,
            total_kv_tokens: 1_000_000,
            max_request_kv_tokens: 1_000_000,
            waiting_prefill_tokens: 1_000_000,
            active_decode_budget_tokens: 9,
            mean_output_tokens_override: Some(500.0),
        };
        let d_1m = ctrl.evaluate(&prompt_1m, 0);
        match d_1m {
            ElasticDecision::Shrink {
                target_slots,
                reason: ShrinkReason::HardAdmissionFloor,
                ..
            } => {
                assert_eq!(target_slots, 25, "1.0M prompt needs 4 elastic bands (29 -> 25)");
                assert!(ctrl.kv_tokens_for(target_slots) >= 1_000_256);
                assert!(ctrl.kv_tokens_for(target_slots + 1) < 1_000_256);
                ctrl.set_current_slots(target_slots);
            }
            other => panic!("expected HardAdmissionFloor shrink to S=25, got {other:?}"),
        }

        // Single 3.5M-token prompt shrinks all the way to floor S=12 immediately.
        let prompt_3_5m = ElasticDemand {
            total_kv_tokens: 3_500_000,
            max_request_kv_tokens: 3_500_000,
            waiting_prefill_tokens: 3_500_000,
            ..prompt_1m
        };
        assert_eq!(
            ctrl.evaluate(&prompt_3_5m, 1 * SEC),
            ElasticDecision::Shrink {
                target_slots: 12,
                reason: ShrinkReason::HardAdmissionFloor,
                goodput_target_slots: 12,
            }
        );
        ctrl.set_current_slots(12);

        // Drain to idle -> holds during 30s hysteresis, then grows cleanly back to S=29.
        let idle = ElasticDemand {
            max_concurrency: 32,
            ..ElasticDemand::default()
        };
        assert_eq!(
            ctrl.evaluate(&idle, 10 * SEC),
            ElasticDecision::Hold {
                goodput_target_slots: 29
            }
        );
        assert_eq!(
            ctrl.evaluate(&idle, 35 * SEC),
            ElasticDecision::Hold {
                goodput_target_slots: 29
            }
        );
        assert_eq!(
            ctrl.evaluate(&idle, 40 * SEC),
            ElasticDecision::Grow {
                target_slots: 29,
                forced: false,
                goodput_target_slots: 29,
            }
        );
    }

    #[test]
    fn blocked_admission_clamps_shrink_hold_to_one_second_for_300k_batches() {
        let mut ctrl =
            ElasticGoodputController::new(&ergo_exl3_ep8_manifest(29), ElasticConfig::default());
        let batch_4x300k = ElasticDemand {
            total_concurrency: 4,
            active_concurrency: 1,
            max_concurrency: 32,
            total_kv_tokens: 1_200_000,
            max_request_kv_tokens: 300_000,
            waiting_prefill_tokens: 900_000,
            active_decode_budget_tokens: 9,
            mean_output_tokens_override: Some(500.0),
        };
        // Step 1: HardAdmissionFloor immediately shrinks S=29 -> floor_slots for 300k single request.
        let floor_slots = match ctrl.evaluate(&batch_4x300k, 0) {
            ElasticDecision::Shrink {
                target_slots,
                reason: ShrinkReason::HardAdmissionFloor,
                ..
            } => target_slots,
            other => panic!("expected HardAdmissionFloor shrink for 300k request, got {other:?}"),
        };
        ctrl.set_current_slots(floor_slots);

        // Step 2: 3 requests remain KV-blocked (`active=1 < total=4`, `total_kv=1.20M > cur_kv`).
        // Before 1.0 s -> Hold; at 1.0 s -> Shrink immediately (not 10.0 s!).
        let expected_target = match ctrl.evaluate(&batch_4x300k, 100_000_000) {
            ElasticDecision::Hold {
                goodput_target_slots,
            } => {
                assert!(goodput_target_slots < floor_slots);
                goodput_target_slots
            }
            other => panic!("expected Hold at t=0.1s, got {other:?}"),
        };
        assert_eq!(
            ctrl.evaluate(&batch_4x300k, 900_000_000),
            ElasticDecision::Hold {
                goodput_target_slots: expected_target,
            }
        );
        assert_eq!(
            ctrl.evaluate(&batch_4x300k, 1_100_000_000),
            ElasticDecision::Shrink {
                target_slots: expected_target,
                reason: ShrinkReason::Goodput,
                goodput_target_slots: expected_target,
            }
        );

        // Step 3: When NO requests are blocked (`active_concurrency == total_concurrency`),
        // full 10.0 s shrink_hold_s anti-thrash hysteresis still applies.
        let mut ctrl2 = ElasticGoodputController::new(
            &ergo_exl3_ep8_manifest(floor_slots),
            ElasticConfig::default(),
        );
        let unblocked = ElasticDemand {
            active_concurrency: 4,
            ..batch_4x300k
        };
        assert!(matches!(ctrl2.evaluate(&unblocked, 0), ElasticDecision::Hold { .. }));
        assert!(matches!(ctrl2.evaluate(&unblocked, 5 * SEC), ElasticDecision::Hold { .. }));
        assert!(matches!(
            ctrl2.evaluate(&unblocked, 10 * SEC),
            ElasticDecision::Shrink {
                reason: ShrinkReason::Goodput,
                ..
            }
        ));
    }

    #[test]
    fn ergo_exl3_ep4_priors_monotonic_and_500k_admission() {
        // Pandora 4x RTX PRO 6000 Blackwell SM120 Mia-AiLab EXL3 EP4 geometry (matches Runbook §3.1):
        // 64 routed experts/GPU, S in [20..58] (38 bands x 1 slot, band_quantum = 1),
        // kv_unit_bytes = 1,703,936 B (128 tok @ 52 KiB/tok / 4 GPUs w/ DSpark).
        // At S_max=58 (~71.37 GiB experts), ~3.20 GiB base KV remains (~2,016 pages = ~258k tokens);
        // each reclaimed band (63 x 20 MiB = 1.2305 GiB) adds ~775 pages (~99.2k tokens), so a
        // single 500k request requires 3 bands (S=58 -> S=55) and S_min=20 reaches >= 4.0M KV tokens.
        let kv_unit_bytes = 1_703_936u64;
        let band_bytes = 63u64 * 20 * 1024 * 1024;
        let make_manifest = |max_slots: u32, min_slots: u32, base_pages: u32| {
            let base_bytes = u64::from(base_pages) * kv_unit_bytes;
            let num_bands = max_slots - min_slots;
            let total_pages = (base_bytes + u64::from(num_bands) * band_bytes) / kv_unit_bytes;
            let mut cursor = base_bytes;
            let mut bands = Vec::with_capacity(num_bands as usize);
            for k in 0..num_bands {
                let band_id = num_bands - 1 - k;
                let byte_lo = cursor;
                let byte_hi = cursor + band_bytes;
                let page_lo = (byte_lo / kv_unit_bytes).min(total_pages) as u32;
                let page_hi = byte_hi.div_ceil(kv_unit_bytes).min(total_pages) as u32;
                bands.push(ElasticBandSpec {
                    band_id,
                    slot_start: min_slots + band_id,
                    slot_end: min_slots + band_id + 1,
                    kv_pages: page_lo..page_hi,
                });
                cursor = byte_hi;
            }
            ElasticManifest {
                num_experts: 64,
                min_slots,
                max_slots,
                initial_active_slots: max_slots,
                kv_unit_bytes,
                page_tokens: 128,
                base_kv_pages: base_pages,
                bands,
                layers: (1..64u32).collect(),
            }
        };

        let manifest_58 = make_manifest(58, 20, 2_016); // ~3.20 GiB (~258k tok) base KV at S=58
        let mut ctrl = ElasticGoodputController::new(&manifest_58, ElasticConfig::default());
        assert_eq!(ctrl.prior_decode_high, PRIOR_ERGO_EXL3_EP4_DECODE_HIGH);
        assert_eq!(ctrl.prior_prefill_high, PRIOR_ERGO_EXL3_EP4_PREFILL_HIGH);
        assert_eq!(ctrl.levels.len(), 39); // [58..20]
        assert_eq!(ctrl.kv_tokens_for(58), 2_016 * 128);
        assert!(ctrl.kv_tokens_for(56) < 500_000);
        assert!(ctrl.kv_tokens_for(55) >= 500_000); // 3 bands from S=58
        assert!(ctrl.kv_tokens_for(20) >= 4_000_000);
        for win in ctrl.levels.windows(2) {
            assert_eq!(win[0].slots, win[1].slots + 1);
            assert!(win[0].kv_tokens < win[1].kv_tokens);
            assert!(win[0].prefill_rel > win[1].prefill_rel);
            for i in 0..6 {
                assert!(win[0].decode_rel[i] > win[1].decode_rel[i]);
            }
        }
        // Single 500k prompt from S=58 (~258k base KV) requires 3 bands (shrinks to S=55).
        let single_500k = ElasticDemand {
            total_concurrency: 1,
            active_concurrency: 1,
            max_concurrency: 8,
            total_kv_tokens: 500_000,
            max_request_kv_tokens: 500_000,
            waiting_prefill_tokens: 0,
            active_decode_budget_tokens: 9,
            mean_output_tokens_override: Some(500.0),
        };
        assert!(matches!(
            ctrl.evaluate(&single_500k, 0),
            ElasticDecision::Shrink {
                target_slots: 55,
                reason: ShrinkReason::HardAdmissionFloor,
                ..
            }
        ));

        // Recommended Runbook S_max=56 (~5.7 GiB / ~3,590 pages = ~459.5k base KV) needs 1 band (S=55).
        let manifest_56 = make_manifest(56, 20, 3_590);
        let mut ctrl_56 = ElasticGoodputController::new(&manifest_56, ElasticConfig::default());
        assert!(ctrl_56.kv_tokens_for(56) < 500_000);
        assert!(ctrl_56.kv_tokens_for(55) >= 500_000);
        assert!(matches!(
            ctrl_56.evaluate(&single_500k, 0),
            ElasticDecision::Shrink {
                target_slots: 55,
                reason: ShrinkReason::HardAdmissionFloor,
                ..
            }
        ));
    }

    #[test]
    fn ergo_exl3_ep4_cpu_offload_priors_monotonic_and_dominate_pcie() {
        let kv_unit_bytes = 1_703_936u64;
        let band_bytes = 63u64 * 20 * 1024 * 1024;
        let min_slots = 36u32;
        let max_slots = 48u32;
        let base_pages = 9_680u32; // ~1.24M base KV at S=48
        let base_bytes = u64::from(base_pages) * kv_unit_bytes;
        let num_bands = max_slots - min_slots;
        let total_pages = (base_bytes + u64::from(num_bands) * band_bytes) / kv_unit_bytes;
        let mut cursor = base_bytes;
        let mut bands = Vec::with_capacity(num_bands as usize);
        for k in 0..num_bands {
            let band_id = num_bands - 1 - k;
            let byte_lo = cursor;
            let byte_hi = cursor + band_bytes;
            let page_lo = (byte_lo / kv_unit_bytes).min(total_pages) as u32;
            let page_hi = byte_hi.div_ceil(kv_unit_bytes).min(total_pages) as u32;
            bands.push(ElasticBandSpec {
                band_id,
                slot_start: min_slots + band_id,
                slot_end: min_slots + band_id + 1,
                kv_pages: page_lo..page_hi,
            });
            cursor = byte_hi;
        }
        let manifest = ElasticManifest {
            num_experts: 64,
            min_slots,
            max_slots,
            initial_active_slots: max_slots,
            kv_unit_bytes,
            page_tokens: 128,
            base_kv_pages: base_pages,
            bands,
            layers: (1..64u32).collect(),
        };

        let pcie = select_prior_curves_with_cpu_offload(&manifest, false);
        let cpu = select_prior_curves_with_cpu_offload(&manifest, true);
        assert_eq!(pcie.decode_high, PRIOR_ERGO_EXL3_EP4_DECODE_HIGH);
        assert_eq!(cpu.decode_high, PRIOR_ERGO_EXL3_EP4_CPU_DECODE_HIGH);
        assert_eq!(cpu.decode_mid, PRIOR_ERGO_EXL3_EP4_CPU_DECODE_MID);
        assert_eq!(cpu.decode_low, PRIOR_ERGO_EXL3_EP4_CPU_DECODE_LOW);
        assert_eq!(cpu.prefill_high, pcie.prefill_high);
        for i in 0..6 {
            assert!(cpu.decode_high[i] > cpu.decode_mid[i]);
            assert!(cpu.decode_mid[i] > cpu.decode_low[i]);
            // Dual-socket 650 GB/s CPU offload must strictly outperform 52 GB/s PCIe paging at mid/low S.
            assert!(cpu.decode_mid[i] > pcie.decode_mid[i]);
            assert!(cpu.decode_low[i] > 2.0 * pcie.decode_low[i]);
        }
    }
}
