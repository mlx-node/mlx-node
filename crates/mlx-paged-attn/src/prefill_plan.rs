//! Launch plan of the in-place paged prefill / verify attention
//! (`paged_prefill_attention.metal`): Splash `ops/PagedAttention.cpp`
//! `sharedSplits` / `mostSplits` / `prefillSplits` / `prefillWorkspace`,
//! `kv::verifyAttentionSplits` and `KernelCalibration::of`. Pure functions.

/// Tokens of one page the tile reads per step (Splash `SplashKvPageTokens`).
pub const PAGE_TOKENS: u32 = 32;
/// Query rows of a tile (Splash `SPLASH_PREFILL_ATTENTION_TILE_ROWS`).
pub const TILE_ROWS: u32 = 8;
/// Rows of one prefill chunk (Splash `SPLASH_PREFILL_TOKEN_BUDGET`).
pub const PREFILL_MAX_ROWS: u32 = 2048;
/// Rows of one CUDA paged prefill chunk (CUDA `kPagedPrefillMaxRows`).
/// Above `PREFILL_MAX_ROWS`, `prefill_splits` always returns `1` so Stage 1
/// writes BF16 output directly without touching the split-K reduction workspace.
pub const CUDA_PREFILL_MAX_ROWS: u32 = 4096;

/// Maximum rows in one paged prefill chunk for the active backend.
pub const fn max_prefill_rows(cuda: bool) -> u32 {
    if cuda {
        CUDA_PREFILL_MAX_ROWS
    } else {
        PREFILL_MAX_ROWS
    }
}
/// Splits of a prefill launch (Splash `SPLASH_PREFILL_ATTENTION_MAXIMUM_SPLITS`).
pub const PREFILL_MAX_SPLITS: u32 = 32;
/// Rows of a verify launch (Splash `SPLASH_DRAFT_QUERY_ROWS`).
pub const VERIFY_ROWS: u32 = 8;
/// Maximum rows of a verify-tree launch (Splash `SPLASH_TARGET_VERIFY_ROWS`).
pub const VERIFY_TREE_ROWS: u32 = 16;
/// Maximum rows of an Inkling2 verify-tree launch (`M <= 16` single-tile `_r16` MPP kernel).
pub const INKLING2_VERIFY_ROWS: u32 = 16;
/// Splash `kv::kVerifySplits`, `kVerifyMaximumSplits`, `kVerifyPagesPerSplit`.
pub const VERIFY_MIN_SPLITS: u32 = 32;
pub const VERIFY_MAX_SPLITS: u32 = 128;
pub const VERIFY_PAGES_PER_SPLIT: u32 = 16;
/// Splash `RelativeAttention::kDecodeCorePages`: decode/verify split density numerator.
pub const INKLING2_DECODE_CORE_PAGES: u32 = 80;
/// Inkling-2-Mini KV head count (`8` KV heads; `24` Q heads at `G = 3`).
pub const INKLING2_KV_HEADS: u32 = 8;
/// Active page threshold at or below which SWA / short verify caps splits to
/// `ceil(active_pages / 8)` (`5` splits = `40` TGs = 1 exact full wave on 40 cores at 33 pages).
pub const INKLING2_SHORT_VERIFY_MAX_PAGES: u32 = 64;
/// Active page threshold (`>= 64K` context = `2000` 32-token pages) above which
/// long-context Global verify steps up by one extra full GPU wave of splits.
pub const INKLING2_LONG_VERIFY_PAGES: u32 = 2000;

/// A prefill chunk or a verify block: the split rule and the workspace bound
/// differ (Splash `prefillSplits` vs `verifyAttentionSplits`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Pass {
    Prefill,
    Verify,
    /// 9..=16-row verify tree launch: keeps `Pass::Verify` (`VERIFY_ROWS = 8`)
    /// workspace and split boundaries untouched while giving 16-row trees
    /// `VERIFY_MAX_SPLITS = 128` splits and 2-tile workspace sizing.
    VerifyTree,
}

impl Pass {
    /// The launch's `max_splits` (the kernel's contract and reduce bound).
    pub fn max_splits(self) -> u32 {
        match self {
            Pass::Prefill => PREFILL_MAX_SPLITS,
            Pass::Verify | Pass::VerifyTree => VERIFY_MAX_SPLITS,
        }
    }
}

pub fn tiles(rows: u32) -> u32 {
    rows.div_ceil(TILE_ROWS)
}

/// Splash `sharedSplits`: splits of a launch whose tiles share the GPU.
pub fn shared_splits(tiles: u32) -> u32 {
    (PREFILL_MAX_SPLITS / tiles.max(1)).clamp(1, PREFILL_MAX_SPLITS)
}

/// Splash `mostSplits`: at most a 2048-row chunk's row-splits in flight.
pub fn most_splits(tiles: u32) -> u32 {
    (self::tiles(PREFILL_MAX_ROWS) / tiles.max(1)).clamp(shared_splits(tiles), PREFILL_MAX_SPLITS)
}

/// Splash `prefillSplits` (no window): one split per `pages_per_split`
/// visible pages, floor, between `shared_splits` and `most_splits`.
pub fn prefill_splits(rows: u32, history: u32, pages_per_split: u32) -> u32 {
    let t = tiles(rows);
    let pages = (u64::from(history) + u64::from(rows)).div_ceil(u64::from(PAGE_TOKENS));
    let scaled = pages / u64::from(pages_per_split.max(1));
    scaled.clamp(u64::from(shared_splits(t)), u64::from(most_splits(t))) as u32
}

/// Splash `kv::verifyAttentionSplits` (no window).
pub fn verify_splits(committed: u32) -> u32 {
    let pages = (u64::from(committed) + u64::from(VERIFY_ROWS)).div_ceil(u64::from(PAGE_TOKENS));
    let scaled = pages.div_ceil(u64::from(VERIFY_PAGES_PER_SPLIT));
    scaled.clamp(u64::from(VERIFY_MIN_SPLITS), u64::from(VERIFY_MAX_SPLITS)) as u32
}

/// Page-aware CUDA verify / verify-tree split-K count for `1..=VERIFY_TREE_ROWS`
/// rows (`16` max), tuned for NVIDIA SM80+ Tensor-Core paged prefill/verify
/// kernels (e.g. `mlx_paged_prefill_tc_d128_gqa16_cuda` with 4 base CTAs per
/// 8-row tile):
/// - `pages <= 16` (`<= 512` tokens): returns `1` (direct BF16 store, zero FP32
///   workspace writeback and zero Stage-2 reduce launch).
/// - `17..=65` pages (SWA `<= 2048` committed + up to 16 query rows): returns
///   `ceil(pages / 8)` clamped to `4..=8` splits (`16..=32` CTAs; `8` splits at
///   2048 tokens = 4× less workspace DRAM than Metal's `VERIFY_MIN_SPLITS = 32`).
/// - `pages > 65` (long full-attention contexts `> 2048` tokens): scales by
///   `ceil(pages / 64)` clamped to `12..=32` splits (`48..=128` CTAs, saturating
///   48+ SMs with 4× less workspace DRAM & Stage-2 reduce cost than 128 splits).
pub fn cuda_verify_splits(committed: u32, rows: u32) -> u32 {
    let pages = (u64::from(committed) + u64::from(rows.clamp(1, VERIFY_TREE_ROWS)))
        .div_ceil(u64::from(PAGE_TOKENS));
    if pages <= 16 {
        1
    } else if pages <= 65 {
        pages.div_ceil(8).clamp(4, 8) as u32
    } else {
        pages.div_ceil(64).clamp(12, 32) as u32
    }
}

/// Page-aware verify-tree split count for `1..=VERIFY_TREE_ROWS` rows (`16` max),
/// used exclusively by `Pass::VerifyTree` (leaving `Pass::Verify` / `verify_splits`
/// unchanged):
/// - `pages <= 16` (`<= 512` tokens): returns `1`, hitting `direct_store = true`
///   in `paged_prefill_attention.metal` (zero workspace DRAM, zero `encoder.barrier()`,
///   zero reduce kernel across all layers).
/// - `17..=65` pages (SWA windows `<= 2048` tokens + up to 16 query rows): returns
///   `ceil(pages / 8)` clamped to `2..=8`, avoiding 256 mostly-empty split
///   threadgroups on SWA layers.
/// - `pages > 65` (long full-attention contexts `> 2048` tokens): scales by
///   `VERIFY_PAGES_PER_SPLIT` clamped to `8..=VERIFY_MAX_SPLITS` (`128`).
pub fn verify_tree_splits(committed: u32, rows: u32) -> u32 {
    let pages = (u64::from(committed) + u64::from(rows.clamp(1, VERIFY_TREE_ROWS)))
        .div_ceil(u64::from(PAGE_TOKENS));
    if pages <= 16 {
        1
    } else if pages <= 65 {
        pages.div_ceil(8).clamp(2, 8) as u32
    } else {
        pages
            .div_ceil(u64::from(VERIFY_PAGES_PER_SPLIT))
            .clamp(8, u64::from(VERIFY_MAX_SPLITS)) as u32
    }
}

/// Core- and tile-part-aware Metal verify-tree split count for `Pass::VerifyTree`
/// (`1..=VERIFY_TREE_ROWS` rows):
/// - Falls back to [`verify_tree_splits`] when `cores == 0`, `kv_heads == 0`, or
///   `group == 0`.
/// - `pages <= 16` (`<= 512` tokens): returns `1` (direct store, zero workspace DRAM).
/// - `17..=40` pages (short contexts including `1K` = `33` pages): caps to `2` splits
///   (avoiding `splits = 5` workspace writeback on short decode/verify).
/// - `41..=65` pages (SWA `<= 2048` + up to 16 rows): returns `ceil(pages / 8).clamp(2, 8)`.
/// - `pages > 65` (long full-attention contexts `32K..150K+`): accounts for active
///   tile parts (`TILE_ROWS / tile_parts(group)`) across `kv_heads` (`base_tgs`) and
///   caps splits to target up to `6` threadgroups per GPU core
///   (`cap = ((cores * 6) / base_tgs).clamp(8, VERIFY_MAX_SPLITS)`), scaling at
///   `ceil(pages / 32).clamp(8, cap)` so long-context launches align cleanly to full
///   GPU waves without 2×–4× over-splitting workspace DRAM, serial reduce, or INT8
///   query quantization.
pub fn verify_tree_splits_for_device(
    committed: u32,
    rows: u32,
    kv_heads: u32,
    group: u32,
    cores: u32,
) -> u32 {
    if cores == 0 || kv_heads == 0 || group == 0 {
        return verify_tree_splits(committed, rows);
    }
    let clamped_rows = rows.clamp(1, VERIFY_TREE_ROWS);
    let pages = (u64::from(committed) + u64::from(clamped_rows)).div_ceil(u64::from(PAGE_TOKENS));
    if pages <= 16 {
        1
    } else if pages <= 40 {
        2
    } else if pages <= 65 {
        pages.div_ceil(8).clamp(2, 8) as u32
    } else {
        let parts = tile_parts(group);
        let part_rows = (TILE_ROWS / parts).max(1);
        let active_row_parts = clamped_rows.div_ceil(part_rows);
        let base_tgs = u64::from(kv_heads)
            .saturating_mul(u64::from(active_row_parts))
            .max(1);
        let cap =
            (u64::from(cores).saturating_mul(6) / base_tgs).clamp(8, u64::from(VERIFY_MAX_SPLITS));
        pages.div_ceil(32).clamp(8, cap) as u32
    }
}

/// Wave-aligned split count for one lane in an Apple10 `MatmulLaneQuads` `M = 32`
/// (`4` SGs, `9.2 KiB` TG, `4` TGs/core = `cores * 4` TGs per full GPU wave)
/// solo or single-dispatch multi-lane `VerifyTree` wave.
///
/// `wave_base_tgs` is the sum of `kv_heads * ceil(rows_l / 2)` across all
/// concurrently dispatched lanes sharing the wave (`1` lane for solo, `2..=8`
/// lanes for batched multi-lane).
pub fn verify_tree_m32_wave_splits(active_pages: u32, wave_base_tgs: u32, cores: u32) -> u32 {
    if active_pages <= 16 || cores == 0 || wave_base_tgs == 0 {
        return 1;
    }
    // Short contexts (`17..=40` pages, e.g. `1K` = `33` pages): when the wave's
    // base TGs already fill the GPU (`>= cores`, e.g. conc=4 r=16 = 64 TGs),
    // direct_store (`splits = 1`) eliminates all FP32 workspace DRAM, barrier,
    // and reduce overhead; at `>= cores / 2` (conc=4 r=8 = 32 TGs), `splits = 2`
    // avoids `splits = 5` workspace inflation while beating legacy by ~1.76x.
    if active_pages <= 40 {
        if wave_base_tgs >= cores {
            return 1;
        }
        if wave_base_tgs.saturating_mul(2) >= cores {
            return 2;
        }
    }
    let wave_tgs = u64::from(cores).saturating_mul(4).max(1);
    let base = u64::from(wave_base_tgs).max(1);
    let one_wave = (wave_tgs / base).max(1);
    // Avoid partial-wave cliffs on long contexts: if 1 wave leaves >10% of the
    // GPU idle (e.g. conc=4 r=16: base=64 on 40 cores -> one_wave=2 gives 128/160
    // = 80%, whereas 2 waves gives s=5 -> exact 320 TGs = 2.0 full waves), step
    // up to 2 full waves.
    let target = if active_pages > 65 && base < wave_tgs && one_wave * base * 10 < wave_tgs * 9 {
        (wave_tgs.saturating_mul(2) / base).max(one_wave)
    } else {
        one_wave
    };
    let pages = u64::from(active_pages);
    let page_cap = if active_pages <= 40 {
        pages.div_ceil(4)
    } else if active_pages <= 65 {
        pages.div_ceil(6)
    } else {
        pages.div_ceil(16)
    };
    let raw = target.min(page_cap).clamp(1, u64::from(VERIFY_MAX_SPLITS));
    let per_split = pages.div_ceil(raw).max(1);
    pages.div_ceil(per_split).max(1) as u32
}

/// Exact active 32-token page count read by `muse_verify_attention_batch_*_g16_d128`
/// for one lane at `(committed, rows)` under `sliding_window` (`0` for full attention).
pub fn verify_tree_active_pages(committed: u32, rows: u32, sliding_window: u32) -> u32 {
    let clamped_rows = rows.clamp(1, VERIFY_TREE_ROWS);
    let min_k = if sliding_window > 0 && u64::from(committed) + 1 > u64::from(sliding_window) {
        u64::from(committed) + 1 - u64::from(sliding_window)
    } else {
        0
    };
    let page_begin = min_k / u64::from(PAGE_TOKENS);
    let page_end =
        (u64::from(committed) + u64::from(clamped_rows)).div_ceil(u64::from(PAGE_TOKENS));
    page_end.saturating_sub(page_begin).min(u64::from(u32::MAX)) as u32
}

/// Joint per-lane split counts for a batched Apple10 `M = 32` verify-tree wave.
/// Each entry in `lanes` is `(committed, rows)` and `sliding_window` is `0` for
/// full attention or positive for sliding-window layers.
///
/// Long-context lanes (`active_pages > 65`) size against the sum of base TGs
/// across long-context lanes so a mixed wave (e.g. one `200K` lane plus three
/// `1K` lanes) does not under-split the long lane while short lanes finish
/// immediately with `splits = 1..=2`.
pub fn verify_tree_wave_splits_for_device(
    lanes: &[(u32, u32)],
    sliding_window: u32,
    kv_heads: u32,
    cores: u32,
) -> Vec<u32> {
    if lanes.is_empty() {
        return Vec::new();
    }
    let mut active_pages = Vec::with_capacity(lanes.len());
    let mut total_base_tgs = 0u32;
    let mut long_base_tgs = 0u32;
    for &(committed, rows) in lanes {
        let clamped_rows = rows.clamp(1, VERIFY_TREE_ROWS);
        let pages = verify_tree_active_pages(committed, clamped_rows, sliding_window);
        let lane_base = kv_heads.saturating_mul(clamped_rows.div_ceil(2)).max(1);
        total_base_tgs = total_base_tgs.saturating_add(lane_base);
        if pages > 65 {
            long_base_tgs = long_base_tgs.saturating_add(lane_base);
        }
        active_pages.push(pages);
    }
    active_pages
        .into_iter()
        .map(|pages| {
            let eff_base = if pages > 65 && long_base_tgs > 0 {
                long_base_tgs
            } else {
                total_base_tgs
            };
            verify_tree_m32_wave_splits(pages, eff_base, cores)
        })
        .collect()
}

const fn gcd_u32(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

/// Smallest positive split step such that `INKLING2_KV_HEADS * step` is an exact
/// multiple of `cores` (`5` on 40-core M5 Max, `4` on 32-core, `5` on 20-core, `2` on 16-core).
#[inline]
fn inkling2_wave_split_step(cores: u32) -> u32 {
    let c = cores.max(1);
    c / gcd_u32(c, INKLING2_KV_HEADS)
}

/// Base core-fitted resident split cap (aligned up to a whole GPU wave when `step <= raw`,
/// before the `>= 64K` extra-wave bump).
fn inkling2_verify_base_splits(rows: u32, cores: u32) -> u32 {
    let raw = if rows > TILE_ROWS {
        (cores + 8) / 4
    } else {
        (cores + 16) / 3
    };
    let step = inkling2_wave_split_step(cores);
    let aligned = if step <= raw {
        raw.div_ceil(step) * step
    } else {
        raw
    };
    aligned.clamp(1, VERIFY_MAX_SPLITS)
}

/// Core-fitted resident split cap for one Inkling2 decode/verify lane on a GPU of
/// `reported_cores` cores, aligned to whole GPU waves (`cores / gcd(cores, 8)`) and
/// sized to the `6 TGs/core` long-context saturation wave at `>= 64K` context
/// (`30` splits = `240` TGs on 40-core M5 Max for both `M <= 8` [1 full 6-TG/core
/// wave right before the `s35` wave-2 cliff] and `9 <= M <= 16` [2 full 3-TG/core
/// waves, avoiding the `s20` partial-wave regression]; `24` on 32-core; `15` on 20-core).
pub fn inkling2_verify_most_splits(rows: u32, reported_cores: u32) -> u32 {
    let cores = if reported_cores == 0 {
        ASSUMED_GPU_CORES
    } else {
        reported_cores
    };
    let base = inkling2_verify_base_splits(rows, cores);
    let six_per_core = (cores * 6) / INKLING2_KV_HEADS;
    let step = inkling2_wave_split_step(cores);
    let aligned = if step <= six_per_core {
        (six_per_core / step) * step
    } else {
        six_per_core
    };
    base.max(aligned).clamp(1, VERIFY_MAX_SPLITS)
}

/// Core-fitted split count for Inkling2 MPP verify (`1..=16` rows):
/// - SWA / short verify (`active_pages <= 64`, e.g. `33` pages for `sliding_window = 1024`):
///   capped at `ceil(active_pages / 8)` (`5` splits for `33` pages = `8 * 5 = 40` TGs =
///   1 exact full wave on 40-core M5 Max, ~7 pages/TG).
/// - Long Global verify (`active_pages > 64`): wave-aligned base cap (`20` for `M <= 8`,
///   `15` for `9 <= M <= 16` = 3 TGs/core on 40-core M5 Max), stepping up to the full
///   `6 TGs/core` saturation wave (`30` splits = `240` TGs for both `r8` and `r16`,
///   avoiding the `s20` partial-wave regression on `r16`) at `active_pages >= 2000`
///   (`>= 64K` context), normalized so no split is empty.
pub fn inkling2_verify_splits(active_pages: u32, rows: u32, reported_cores: u32) -> u32 {
    if active_pages <= 1 {
        return 1;
    }
    let cores = if reported_cores == 0 {
        ASSUMED_GPU_CORES
    } else {
        reported_cores
    };
    let cap = if active_pages >= INKLING2_LONG_VERIFY_PAGES {
        u64::from(inkling2_verify_most_splits(rows, cores))
    } else {
        u64::from(inkling2_verify_base_splits(rows, cores))
    };
    let pages = u64::from(active_pages);
    let pages_per_split = u64::from((INKLING2_DECODE_CORE_PAGES / cores).max(2));
    let mut raw = pages.div_ceil(pages_per_split).clamp(1, cap);
    if active_pages <= INKLING2_SHORT_VERIFY_MAX_PAGES {
        let short_cap = pages.div_ceil(8).max(1);
        raw = raw.min(short_cap);
    }
    let per_split = pages.div_ceil(raw).max(1);
    pages.div_ceil(per_split).max(1) as u32
}

/// The launch's split count.
pub fn splits(pass: Pass, rows: u32, history: u32, pages_per_split: u32) -> u32 {
    match pass {
        Pass::Prefill => prefill_splits(rows, history, pages_per_split),
        Pass::Verify => verify_splits(history),
        Pass::VerifyTree => verify_tree_splits(history, rows),
    }
}

/// Splash `SPLASH_ATTENTION_TILE_PARTS`.
pub fn tile_parts(group: u32) -> u32 {
    match group {
        0..=8 => 1,
        9..=16 => 2,
        17..=32 => 4,
        _ => 8,
    }
}

/// Splash `prefillWorkspace`: the most tile-splits any chunk of at most
/// `rows` rows launches, for every history and every device's pages per
/// split.
pub fn prefill_workspace_slots(rows: u32) -> u32 {
    let tiles = tiles(rows.min(PREFILL_MAX_ROWS));
    (1..=tiles).map(|t| t * most_splits(t)).max().unwrap_or(0)
}

/// f32 elements of the workspace one launch writes: partials (8 rows x
/// query heads x head dim per tile-split) then statistics (2 per row).
pub fn workspace_floats(rows: u32, splits: u32, query_heads: u32, head_dim: u32) -> u64 {
    u64::from(tiles(rows))
        * u64::from(splits)
        * u64::from(TILE_ROWS)
        * u64::from(query_heads)
        * (u64::from(head_dim) + 2)
}

/// f32 elements of a workspace that holds every launch of `pass`
/// (Splash `prefillWorkspace` of a 2048-row chunk; `verifyWorkspaceBound`
/// of one lane).
pub fn workspace_bound_floats(pass: Pass, query_heads: u32, head_dim: u32) -> u64 {
    let slots = match pass {
        Pass::Prefill => prefill_workspace_slots(PREFILL_MAX_ROWS),
        Pass::Verify => tiles(VERIFY_ROWS) * VERIFY_MAX_SPLITS,
        Pass::VerifyTree => tiles(VERIFY_TREE_ROWS) * VERIFY_MAX_SPLITS,
    };
    u64::from(slots) * u64::from(TILE_ROWS) * u64::from(query_heads) * (u64::from(head_dim) + 2)
}

/// Extra float32 elements appended after `partials + statistics` in a
/// `Pass::Prefill` workspace to hold non-aliasing per-part INT8 query codes
/// (`[kv_heads * parts, 32, head_dim]` `int8_t`) and per-row float32 scales
/// (`[kv_heads * parts, 32]` `f32`) for multi-pass `muse_chunk_attention_q8q`.
pub fn muse_chunk_q8_tail_floats(rows: u32, query_heads: u32, kv_heads: u32, head_dim: u32) -> u64 {
    const PART_ROWS: u64 = 32;
    if rows == 0 || query_heads == 0 || kv_heads == 0 || head_dim == 0 {
        return 0;
    }
    let group = u64::from(query_heads) / u64::from(kv_heads);
    if group == 0 {
        return 0;
    }
    let parts_per_kv = u64::from(rows).saturating_mul(group).div_ceil(PART_ROWS);
    let total_parts = u64::from(kv_heads).saturating_mul(parts_per_kv);
    let q_i8_floats = total_parts
        .saturating_mul(PART_ROWS)
        .saturating_mul(u64::from(head_dim))
        .div_ceil(4);
    let q_scales_floats = total_parts.saturating_mul(PART_ROWS);
    q_i8_floats.saturating_add(q_scales_floats)
}

/// Balanced `ceil` multi-pass split for `muse_chunk_attention`.
///
/// Returns `(passes, pass_pages)`:
/// - When `total_pages <= single_pass_pages.max(target_pages)` (or `target_pages == 0`),
///   returns `(1, 0)` (single pass avoids all FP32 `partials` state traffic).
/// - Otherwise splits `total_pages` evenly into `ceil(total_pages / target_pages)`
///   passes (capped at `255`), aligning `pass_pages` up to a multiple of `step_pages`
///   so every pass stays `<= target_pages` whenever `total_pages <= 255 * target_pages`
///   (and `target_pages` is a multiple of `step_pages`), with zero empty passes.
pub fn muse_chunk_pass_plan(
    total_pages: u32,
    target_pages: u32,
    single_pass_pages: u32,
    step_pages: u32,
) -> (u32, u32) {
    let step = step_pages.max(1);
    let single_limit = single_pass_pages.max(target_pages);
    if target_pages == 0 || total_pages <= single_limit {
        return (1, 0);
    }
    let raw_passes = total_pages.div_ceil(target_pages).min(255);
    let raw_per_pass = total_pages.div_ceil(raw_passes);
    let pass_pages = raw_per_pass.div_ceil(step) * step;
    let passes = total_pages.div_ceil(pass_pages).clamp(1, 255);
    (passes, pass_pages)
}

/// Bytes the attention of one launch of up to `rows` rows holds: the
/// workspace bound, the KV-head-major query staging (rows rounded up to a
/// page), the bf16 output and the chunk's bf16 K and V rows the store reads
/// (Splash `RuntimeArenas` `AttentionPartials`, `AttentionStatistics`,
/// `FullQueries`, `FullAttention`, `ChunkKeys`, `ChunkValues`). No history
/// term. Rows are one lane's: Splash pads `kRaggedAttentionRows` for four.
pub fn attention_bytes(
    rows: u32,
    query_heads: u32,
    kv_heads: u32,
    head_dim: u32,
    pass: Pass,
) -> u64 {
    let rows = match pass {
        Pass::Prefill => rows.min(PREFILL_MAX_ROWS),
        Pass::Verify => rows.min(VERIFY_ROWS),
        Pass::VerifyTree => rows.min(VERIFY_TREE_ROWS),
    };
    let row_bytes = u64::from(query_heads) * u64::from(head_dim) * 2;
    let kv_row_bytes = u64::from(kv_heads) * u64::from(head_dim) * 2;
    workspace_bound_floats(pass, query_heads, head_dim) * 4
        + u64::from(rows.next_multiple_of(PAGE_TOKENS)) * row_bytes
        + u64::from(rows) * row_bytes
        + 2 * u64::from(rows) * kv_row_bytes
}

/// Splash `DeviceCapabilities::kAssumedGpuCores`: the core count planned for
/// a device that does not report one.
pub const ASSUMED_GPU_CORES: u32 = 32;
/// Splash `kApple9SmallGpuCores`.
pub const APPLE9_SMALL_GPU_CORES: u32 = 10;
/// `mlx_gpu_architecture_gen` of the first Apple10 GPU (M5).
pub const APPLE10_GEN: i32 = 17;

/// Splash `KernelCalibration::of` `prefillPagesPerSplit`: 32 on Apple10 and
/// on Apple9 above 10 cores, 64 on Apple9 with at most 10. `reported_cores`
/// 0 means the device does not report its cores (Splash
/// `plannedGpuCores`). Apple7 and Apple8 (M1, M2) take the Apple9 row, as
/// Splash `gpuClass` maps every family below 10: unmeasured there.
pub fn pages_per_split(gpu_gen: i32, reported_cores: u32) -> u32 {
    let cores = if reported_cores == 0 {
        ASSUMED_GPU_CORES
    } else {
        reported_cores
    };
    if gpu_gen >= APPLE10_GEN || cores > APPLE9_SMALL_GPU_CORES {
        32
    } else {
        64
    }
}

/// Splash `KernelCalibration::of` `int8QueriesFromPages` on Apple10 and
/// later: a split reading at least this many pages (8 * 32 = 256 tokens)
/// scores INT8 queries.
const INT8_QUERIES_FROM_PAGES: u32 = 8;

/// The token position from which a query row over INT8 pages scores INT8
/// query codes, in every pass (prefill, verify, decode) and whatever the
/// rows of its launch: `INT8_QUERIES_FROM_PAGES * PAGE_TOKENS` (256, page-
/// and block-aligned), matching Splash `KernelCalibration.hpp`. `None`
/// (Splash `kNever`) on Apple9 and below, whose matrix operations share the
/// FP32 pipe.
pub fn int8_query_from(gpu_gen: i32) -> Option<u32> {
    (gpu_gen >= APPLE10_GEN).then_some(INT8_QUERIES_FROM_PAGES * PAGE_TOKENS)
}

/// The launches of `rows` rows from position `first`: `(first, rows, int8
/// queries)`, one launch per side of `from`, so no launch holds rows on
/// both sides.
pub fn tile_pieces(first: u32, rows: u32, from: Option<u32>) -> Vec<(u32, u32, bool)> {
    let end = first + rows;
    match from {
        Some(from) if first < from && from < end => {
            vec![(first, from - first, false), (from, end - from, true)]
        }
        Some(from) => vec![(first, rows, first >= from)],
        None => vec![(first, rows, false)],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Splash `paged_attention_plan_test.mm` `checkPlans` and the chunk points
    /// the kernel tests cover.
    #[test]
    fn split_rule_matches_splash() {
        for (rows, history, want) in [
            (2048, 0, 1),
            (2048, 30720, 1),
            (547, 70000, 3),
            (9, 70000, 32),
            (64, 65536, 32),
            (256, 65536, 8),
            (1, 0, 32),
            (9, 0, 16),
            (64, 8192, 8),
            (64, 0, 4),
            (256, 1500, 1),
            (64, 4096, 4),
            (256, 4096, 4),
            (256, 16384, 8),
            (256, 131072, 8),
            (512, 65536, 4),
            (300, 65536, 6),
            (2048, 131072, 1),
        ] {
            assert_eq!(
                prefill_splits(rows, history, 32),
                want,
                "({rows}, {history})"
            );
        }
        assert_eq!(prefill_splits(64, 8192, 64), 4);
        assert_eq!(verify_splits(0), 32);
        assert_eq!(verify_splits(16384), 33);
        assert_eq!(verify_splits(70000), 128);
        assert_eq!(splits(Pass::Verify, 5, 16384, 32), 33);
        for (group, parts) in [(4, 1), (6, 1), (8, 1), (16, 2), (32, 4)] {
            assert_eq!(tile_parts(group), parts, "group {group}");
        }
    }

    #[test]
    fn verify_tree_splits_scales_by_active_pages_and_leaves_verify_splits_unchanged() {
        // Short contexts <= 16 pages (<= 512 tokens) hit `direct_store = true` (`splits == 1`).
        assert_eq!(verify_tree_splits(0, 1), 1);
        assert_eq!(verify_tree_splits(0, 16), 1);
        assert_eq!(verify_tree_splits(496, 16), 1);
        assert_eq!(splits(Pass::VerifyTree, 8, 496, 32), 1);
        assert_eq!(splits(Pass::VerifyTree, 16, 496, 32), 1);
        // SWA range (17..=64 pages -> 2..=8 splits, seamless handoff to 8 at 65 pages).
        assert_eq!(verify_tree_splits(497, 16), 3);
        assert_eq!(verify_tree_splits(1024, 16), 5);
        assert_eq!(verify_tree_splits(2032, 16), 8);
        assert_eq!(verify_tree_splits(2048, 16), 8);
        // Long full-attention contexts scale smoothly up to VERIFY_MAX_SPLITS (128).
        assert_eq!(verify_tree_splits(4080, 16), 8);
        assert_eq!(verify_tree_splits(4096, 16), 9);
        assert_eq!(verify_tree_splits(16384, 16), 33);
        assert_eq!(verify_tree_splits(70000, 16), VERIFY_MAX_SPLITS);
        // Monotonic non-decreasing and always within 1..=VERIFY_MAX_SPLITS.
        for rows in [1, 4, 8, 12, 16] {
            let mut prev = 1u32;
            for committed in [
                0, 32, 256, 496, 512, 1024, 2032, 2048, 4096, 16384, 65536, 1_000_000,
            ] {
                let s = verify_tree_splits(committed, rows);
                assert!(
                    (prev..=VERIFY_MAX_SPLITS).contains(&s),
                    "rows={rows} committed={committed}: {s} not in {prev}..={VERIFY_MAX_SPLITS}"
                );
                prev = s;
            }
        }
        // `Pass::Verify` (`verify_splits`) remains 100% unchanged for Qwen3.5 parity.
        assert_eq!(verify_splits(0), 32);
        assert_eq!(verify_splits(496), 32);
        assert_eq!(verify_splits(2048), 32);
        assert_eq!(verify_splits(16384), 33);
        assert_eq!(verify_splits(70000), 128);
    }

    #[test]
    fn verify_tree_splits_for_device_targets_core_waves_and_falls_back_when_zero() {
        // Fallback when cores == 0, kv_heads == 0, or group == 0 matches `verify_tree_splits`.
        for committed in [0, 496, 1024, 2048, 32768, 65536, 150_000] {
            for rows in [1, 4, 8, 12, 16] {
                let want = verify_tree_splits(committed, rows);
                assert_eq!(
                    verify_tree_splits_for_device(committed, rows, 2, 16, 0),
                    want
                );
                assert_eq!(
                    verify_tree_splits_for_device(committed, rows, 0, 16, 40),
                    want
                );
                assert_eq!(
                    verify_tree_splits_for_device(committed, rows, 2, 0, 40),
                    want
                );
            }
        }

        // Short contexts <= 16 pages (<= 512 tokens): direct store (`splits == 1`).
        assert_eq!(verify_tree_splits_for_device(0, 1, 2, 16, 40), 1);
        assert_eq!(verify_tree_splits_for_device(496, 16, 2, 16, 40), 1);

        // Short contexts 17..=40 pages (including 1K = 33 pages): capped to 2 splits
        // (avoids splits = 5 workspace writeback); SWA 2K (41..=65 pages): up to 8 splits.
        assert_eq!(verify_tree_splits_for_device(497, 16, 2, 16, 40), 2);
        assert_eq!(verify_tree_splits_for_device(1024, 16, 2, 16, 40), 2);
        assert_eq!(verify_tree_splits_for_device(2032, 16, 2, 16, 40), 8);
        assert_eq!(verify_tree_splits_for_device(2048, 16, 2, 16, 40), 8);

        // 40-core M5 Max with Muse-Glimmer `H_kv = 2, G = 16` (`tile_parts = 2`, `part_rows = 4`):
        // caps at 6 TGs/core -> rows 1..=4: 120, 5..=8: 60 (240 TGs), 9..=12: 40 (240 TGs),
        // 13..=16: 30 (240 TGs).
        // 32K (1024 pages at committed = 32752 + 16): ceil(1024 / 32) = 32, capped by rows.
        assert_eq!(verify_tree_splits_for_device(32752, 4, 2, 16, 40), 32);
        assert_eq!(verify_tree_splits_for_device(32752, 8, 2, 16, 40), 32);
        assert_eq!(verify_tree_splits_for_device(32752, 12, 2, 16, 40), 32);
        assert_eq!(verify_tree_splits_for_device(32752, 16, 2, 16, 40), 30);
        assert_eq!(verify_tree_splits_for_device(32768, 8, 2, 16, 40), 33);
        assert_eq!(verify_tree_splits_for_device(32768, 16, 2, 16, 40), 30);

        // 64K (2048 pages at committed = 65520 + 16): ceil(2048 / 32) = 64, capped to 30..60.
        assert_eq!(verify_tree_splits_for_device(65520, 4, 2, 16, 40), 64);
        assert_eq!(verify_tree_splits_for_device(65520, 8, 2, 16, 40), 60);
        assert_eq!(verify_tree_splits_for_device(65520, 12, 2, 16, 40), 40);
        assert_eq!(verify_tree_splits_for_device(65520, 16, 2, 16, 40), 30);
        assert_eq!(verify_tree_splits_for_device(65536, 4, 2, 16, 40), 65);
        assert_eq!(verify_tree_splits_for_device(65536, 8, 2, 16, 40), 60);
        assert_eq!(verify_tree_splits_for_device(65536, 12, 2, 16, 40), 40);
        assert_eq!(verify_tree_splits_for_device(65536, 16, 2, 16, 40), 30);

        // 150K (~4688 pages): exact wave-aligned caps `120 / 60 / 40 / 30` (240 TGs = 6 * 40).
        assert_eq!(verify_tree_splits_for_device(150_000, 1, 2, 16, 40), 120);
        assert_eq!(verify_tree_splits_for_device(150_000, 4, 2, 16, 40), 120);
        assert_eq!(verify_tree_splits_for_device(150_000, 5, 2, 16, 40), 60);
        assert_eq!(verify_tree_splits_for_device(150_000, 8, 2, 16, 40), 60);
        assert_eq!(verify_tree_splits_for_device(150_000, 9, 2, 16, 40), 40);
        assert_eq!(verify_tree_splits_for_device(150_000, 12, 2, 16, 40), 40);
        assert_eq!(verify_tree_splits_for_device(150_000, 13, 2, 16, 40), 30);
        assert_eq!(verify_tree_splits_for_device(150_000, 16, 2, 16, 40), 30);

        // Monotonic non-decreasing in `committed` and always in `1..=VERIFY_MAX_SPLITS`.
        for cores in [8, 16, 20, 32, 40, 64, 80] {
            for (kv_heads, group) in [(2, 16), (4, 6), (8, 4)] {
                for rows in [1, 4, 5, 8, 9, 12, 13, 16] {
                    let mut prev = 1u32;
                    for committed in [
                        0, 32, 256, 496, 512, 1024, 2032, 2048, 2080, 4096, 16384, 32768, 65536,
                        150_000, 1_000_000,
                    ] {
                        let s =
                            verify_tree_splits_for_device(committed, rows, kv_heads, group, cores);
                        assert!(
                            (prev..=VERIFY_MAX_SPLITS).contains(&s),
                            "cores={cores} kv_heads={kv_heads} group={group} rows={rows} committed={committed}: {s} not in {prev}..={VERIFY_MAX_SPLITS}"
                        );
                        prev = s;
                    }
                }
            }
        }
    }

    #[test]
    fn verify_tree_m32_wave_splits_aligns_to_four_tgs_per_core_waves() {
        // 40-core M5 Max, Muse-Glimmer `H_kv = 2, G = 16`, `M = 32` (`4` TGs/core = 160 TGs/wave).
        // Solo short contexts <= 16 pages: direct store (`splits == 1`).
        assert_eq!(
            verify_tree_wave_splits_for_device(&[(0, 8)], 0, 2, 40),
            vec![1]
        );
        assert_eq!(
            verify_tree_wave_splits_for_device(&[(496, 16)], 0, 2, 40),
            vec![1]
        );
        // Exact SWA active_pages boundary (`committed=543, rows=1, window=512` -> 16 pages -> s=1).
        assert_eq!(verify_tree_active_pages(543, 1, 512), 16);
        assert_eq!(
            verify_tree_wave_splits_for_device(&[(543, 1)], 512, 2, 40),
            vec![1]
        );
        // Solo 1K (33 pages): fills GPU with 9 splits (0.044 ms, ~1.3x faster than legacy).
        assert_eq!(
            verify_tree_wave_splits_for_device(&[(1024, 8)], 0, 2, 40),
            vec![9]
        );
        assert_eq!(
            verify_tree_wave_splits_for_device(&[(1024, 16)], 0, 2, 40),
            vec![9]
        );
        // Conc=4 at 1K (33 pages): avoids `splits = 5` workspace inflation -> r=8 uses s=2,
        // r=16 uses direct_store s=1 (64 TGs >= 40 cores, zero workspace DRAM).
        assert_eq!(
            verify_tree_wave_splits_for_device(&[(1024, 8); 4], 0, 2, 40),
            vec![2, 2, 2, 2]
        );
        assert_eq!(
            verify_tree_wave_splits_for_device(&[(1024, 16); 4], 0, 2, 40),
            vec![1, 1, 1, 1]
        );
        // SWA 2K (65 pages): solo hits 10-11 splits; conc=4 r=8 hits exact 1-wave s=5 (160 TGs).
        assert_eq!(
            verify_tree_wave_splits_for_device(&[(2048, 8)], 2048, 2, 40),
            vec![11]
        );
        assert_eq!(
            verify_tree_wave_splits_for_device(&[(2048, 16)], 2048, 2, 40),
            vec![10]
        );
        assert_eq!(
            verify_tree_wave_splits_for_device(&[(2048, 8); 4], 2048, 2, 40),
            vec![5, 5, 5, 5]
        );
        assert_eq!(
            verify_tree_wave_splits_for_device(&[(2048, 16); 4], 2048, 2, 40),
            vec![2, 2, 2, 2]
        );
        // Long contexts (64K, 200K): exact full-wave resonance (160 TGs = 1 wave, 320 TGs = 2 waves).
        for committed in [65536u32, 200_000u32] {
            assert_eq!(
                verify_tree_wave_splits_for_device(&[(committed, 8)], 0, 2, 40),
                vec![20]
            );
            assert_eq!(
                verify_tree_wave_splits_for_device(&[(committed, 16)], 0, 2, 40),
                vec![10]
            );
            assert_eq!(
                verify_tree_wave_splits_for_device(&[(committed, 8); 4], 0, 2, 40),
                vec![5, 5, 5, 5]
            );
            assert_eq!(
                verify_tree_wave_splits_for_device(&[(committed, 16); 4], 0, 2, 40),
                vec![5, 5, 5, 5]
            );
        }
        // Mixed wave: 1 long (200K) + 3 short (1K) lanes -> long lane sizes against long_base_tgs
        // (gets full 20 splits = 160 TGs) while short lanes get s=2 (tiny workspace).
        assert_eq!(
            verify_tree_wave_splits_for_device(
                &[(1024, 8), (200_000, 8), (1024, 8), (1024, 8)],
                0,
                2,
                40,
            ),
            vec![2, 20, 2, 2]
        );
        // Invariants across all device core counts & wave shapes: 1..=VERIFY_MAX_SPLITS and no empty splits.
        for cores in [0, 10, 16, 20, 32, 40, 64, 80] {
            for base_tgs in [2, 4, 8, 12, 16, 24, 32, 48, 64, 128] {
                for pages in [1, 8, 16, 17, 33, 40, 41, 65, 66, 256, 2048, 6250] {
                    let s = verify_tree_m32_wave_splits(pages, base_tgs, cores);
                    assert!(
                        (1..=VERIFY_MAX_SPLITS).contains(&s),
                        "cores={cores} base={base_tgs} pages={pages} -> {s}"
                    );
                    let per_split = pages.div_ceil(s).max(1);
                    let written = pages.div_ceil(per_split);
                    assert_eq!(
                        written, s,
                        "empty split produced: cores={cores} base={base_tgs} pages={pages} s={s}"
                    );
                }
            }
        }
    }

    /// Every chunk of every history fits the workspace bound, and its splits
    /// lie between shared and most (Splash `checkPlans`).
    #[test]
    fn every_plan_fits_the_workspace_bound() {
        for rows in 1..=PREFILL_MAX_ROWS {
            let t = tiles(rows);
            let bound = prefill_workspace_slots(rows);
            for history in [0, 4000, 8192, 32768, 131072, 1_000_000] {
                for pps in [32, 64] {
                    let s = prefill_splits(rows, history, pps);
                    assert!(
                        (shared_splits(t)..=most_splits(t)).contains(&s),
                        "({rows}, {history}, {pps}) -> {s}"
                    );
                    assert!(
                        t * s <= bound,
                        "({rows}, {history}, {pps}): {t} x {s} > {bound}"
                    );
                }
            }
        }
        assert_eq!(prefill_workspace_slots(2048), 256);
        assert_eq!(prefill_workspace_slots(547), 256);
        assert_eq!(prefill_workspace_slots(8), 32);
    }

    /// 27B (24 query heads, 4 KV heads, head dim 256): the Splash workspace
    /// bound plus the query staging, the output and the K / V rows.
    #[test]
    fn attention_bytes_is_the_splash_workspace() {
        assert_eq!(
            attention_bytes(2048, 24, 4, 256, Pass::Prefill),
            109_445_120
        );
        assert_eq!(
            attention_bytes(1 << 20, 24, 4, 256, Pass::Prefill),
            109_445_120
        );
        assert_eq!(
            attention_bytes(8, 24, 4, 256, Pass::Verify),
            workspace_bound_floats(Pass::Verify, 24, 256) * 4
                + 32 * 24 * 256 * 2
                + 8 * 24 * 256 * 2
                + 2 * 8 * 4 * 256 * 2
        );
        assert_eq!(
            workspace_floats(2048, 1, 24, 256),
            workspace_bound_floats(Pass::Prefill, 24, 256)
        );
        assert_eq!(inkling2_verify_most_splits(8, 40), 30);
        assert_eq!(inkling2_verify_most_splits(16, 40), 30);
        assert_eq!(inkling2_verify_most_splits(8, 32), 24);
        assert_eq!(inkling2_verify_most_splits(16, 32), 24);
        assert_eq!(inkling2_verify_most_splits(8, 20), 15);
        assert_eq!(inkling2_verify_most_splits(16, 20), 15);
        // SWA / short verify (<= 64 active pages) caps to ~8 pages/split (5 splits = 40 TGs = 1 wave at 33 pages).
        assert_eq!(inkling2_verify_splits(32, 8, 40), 4);
        assert_eq!(inkling2_verify_splits(33, 8, 40), 5);
        assert_eq!(inkling2_verify_splits(33, 16, 40), 5);
        assert_eq!(inkling2_verify_splits(64, 8, 40), 8);
        assert_eq!(inkling2_verify_splits(64, 16, 40), 8);
        // Global verify aligns to whole GPU waves (multiples of 5 on 40-core M5 Max) and saturates
        // at 6 TGs/core (`s30` = 240 TGs) at >= 64K, skipping the `s20` partial-wave cliff on r16.
        assert_eq!(inkling2_verify_splits(256, 8, 40), 20);
        assert_eq!(inkling2_verify_splits(256, 16, 40), 15);
        assert_eq!(inkling2_verify_splits(1313, 8, 40), 20);
        assert_eq!(inkling2_verify_splits(1313, 16, 40), 15);
        assert_eq!(inkling2_verify_splits(1999, 16, 40), 15);
        assert_eq!(inkling2_verify_splits(2000, 8, 40), 30);
        assert_eq!(inkling2_verify_splits(2000, 16, 40), 30);
        assert_eq!(inkling2_verify_splits(3569, 8, 40), 30);
        assert_eq!(inkling2_verify_splits(3569, 16, 40), 30);
        assert_eq!(inkling2_verify_splits(6250, 8, 40), 30);
        assert_eq!(inkling2_verify_splits(6250, 16, 40), 30);
        // Regression guard: on 40-core M5 Max, r16 verify NEVER lands on the s20 partial wave.
        for rows in 9..=16 {
            for pages in 0..=8000 {
                let s = inkling2_verify_splits(pages, rows, 40);
                assert_ne!(
                    s, 20,
                    "40-core r16 verify must avoid s20 partial-wave regression (rows={rows}, pages={pages})"
                );
            }
        }
        // Workspace sizing invariant: splits <= most_splits <= VERIFY_MAX_SPLITS everywhere.
        for cores in [0, 10, 14, 16, 19, 20, 30, 32, 38, 40, 64, 76, 80] {
            for rows in [1, 4, 8, 9, 16] {
                let most = inkling2_verify_most_splits(rows, cores);
                assert!((1..=VERIFY_MAX_SPLITS).contains(&most));
                for pages in [
                    0, 1, 2, 8, 16, 32, 33, 40, 64, 65, 128, 256, 1313, 2000, 3569, 6250,
                ] {
                    let s = inkling2_verify_splits(pages, rows, cores);
                    assert!(
                        (1..=most).contains(&s),
                        "cores={cores} rows={rows} pages={pages}: {s} not in 1..={most}"
                    );
                }
            }
        }
    }

    #[test]
    fn pages_per_split_follows_kernel_calibration() {
        assert_eq!(pages_per_split(17, 10), 32);
        assert_eq!(pages_per_split(17, 0), 32);
        assert_eq!(pages_per_split(16, 10), 64);
        assert_eq!(pages_per_split(15, 8), 64);
        assert_eq!(pages_per_split(16, 16), 32);
        assert_eq!(pages_per_split(15, 0), 32);
        assert_eq!(pages_per_split(13, 8), 64);
        assert_eq!(pages_per_split(14, 10), 64);
        assert_eq!(pages_per_split(14, 38), 32);
    }

    /// The position rule: 256 = 8 pages of 32 tokens on Apple10 and
    /// later (Splash `KernelCalibration.hpp`), never below. A launch is
    /// split at the threshold and takes one kernel per side whatever its rows.
    /// Mutations gt (`>` for `>=`) and rows16 (q8q iff 16 rows or more) → red.
    #[test]
    fn int8_queries_follow_the_row_position() {
        assert_eq!(int8_query_from(17), Some(256));
        assert_eq!(int8_query_from(18), Some(256));
        for gpu_gen in [13, 14, 15, 16] {
            assert_eq!(int8_query_from(gpu_gen), None, "gen {gpu_gen}");
        }
        let t = int8_query_from(17);
        assert_eq!(
            tile_pieces(0, 2048, t),
            vec![(0, 256, false), (256, 1792, true)]
        );
        assert_eq!(tile_pieces(0, 256, t), vec![(0, 256, false)]);
        assert_eq!(tile_pieces(192, 64, t), vec![(192, 64, false)]);
        assert_eq!(tile_pieces(256, 64, t), vec![(256, 64, true)]);
        assert_eq!(tile_pieces(256, 1, t), vec![(256, 1, true)]);
        assert_eq!(
            tile_pieces(224, 64, t),
            vec![(224, 32, false), (256, 32, true)]
        );
        assert_eq!(
            tile_pieces(252, 8, t),
            vec![(252, 4, false), (256, 4, true)]
        );
        assert_eq!(tile_pieces(248, 8, t), vec![(248, 8, false)]);
        assert_eq!(tile_pieces(140_000, 2048, t), vec![(140_000, 2048, true)]);
        assert_eq!(
            tile_pieces(140_000, 2048, None),
            vec![(140_000, 2048, false)]
        );
        assert_eq!(tile_pieces(5, 3, Some(0)), vec![(5, 3, true)]);
    }

    #[test]
    fn cuda_verify_splits_scales_by_active_pages_and_fits_workspace_bound() {
        // Short <= 512 tokens (<= 16 32-tok pages): direct BF16 store (splits == 1).
        assert_eq!(cuda_verify_splits(0, 1), 1);
        assert_eq!(cuda_verify_splits(0, 8), 1);
        assert_eq!(cuda_verify_splits(496, 16), 1);
        assert_eq!(cuda_verify_splits(504, 8), 1);
        // SWA range (17..=65 pages, covering window=2048 + 1..=16 rows): 4..=8 splits.
        assert_eq!(cuda_verify_splits(512, 8), 4);
        assert_eq!(cuda_verify_splits(1024, 8), 5);
        assert_eq!(cuda_verify_splits(2040, 8), 8);
        assert_eq!(cuda_verify_splits(2048, 8), 8);
        assert_eq!(cuda_verify_splits(2048, 16), 8);
        // Long full-attention contexts (> 2048): 12..=32 splits.
        assert_eq!(cuda_verify_splits(2080, 8), 12);
        assert_eq!(cuda_verify_splits(4096, 8), 12);
        assert_eq!(cuda_verify_splits(16384, 8), 12);
        assert_eq!(cuda_verify_splits(32768, 8), 17);
        assert_eq!(cuda_verify_splits(65536, 8), 32);
        assert_eq!(cuda_verify_splits(150_000, 8), 32);
        assert_eq!(cuda_verify_splits(150_000, 16), 32);
        // Monotonic non-decreasing and strictly within 1..=32 <= VERIFY_MAX_SPLITS (128).
        for rows in [1, 4, 8, 12, 16] {
            let mut prev = 1u32;
            for committed in [
                0, 32, 256, 496, 504, 512, 1024, 2032, 2048, 2080, 4096, 16384, 32768, 65536,
                150_000, 1_000_000,
            ] {
                let s = cuda_verify_splits(committed, rows);
                assert!(
                    (prev..=32).contains(&s) && s <= VERIFY_MAX_SPLITS,
                    "rows={rows} committed={committed}: {s} not in {prev}..=32"
                );
                prev = s;
            }
        }
    }

    #[test]
    fn cuda_prefill_max_rows_always_uses_single_split() {
        assert_eq!(max_prefill_rows(false), PREFILL_MAX_ROWS);
        assert_eq!(max_prefill_rows(true), CUDA_PREFILL_MAX_ROWS);
        assert_eq!(CUDA_PREFILL_MAX_ROWS, 4096);
        for rows in (PREFILL_MAX_ROWS + 1)..=CUDA_PREFILL_MAX_ROWS {
            for history in [0, 4096, 32768, 131072, 1_000_000] {
                for pps in [32, 64] {
                    assert_eq!(
                        prefill_splits(rows, history, pps),
                        1,
                        "CUDA rows > 2048 must take splits == 1: ({rows}, {history}, {pps})"
                    );
                }
            }
        }
    }

    #[test]
    fn muse_chunk_pass_plan_balances_passes_within_slc_budget_with_no_empty_passes() {
        // INT8 q8q budget: 3 MiB/KV multi-pass target (384 pages), 4 MiB single-pass limit (512 pages), step=4.
        assert_eq!(muse_chunk_pass_plan(0, 384, 512, 4), (1, 0));
        assert_eq!(muse_chunk_pass_plan(128, 384, 512, 4), (1, 0));
        assert_eq!(muse_chunk_pass_plan(512, 384, 512, 4), (1, 0));
        assert_eq!(muse_chunk_pass_plan(513, 384, 512, 4), (2, 260));
        assert_eq!(muse_chunk_pass_plan(896, 384, 512, 4), (3, 300)); // 28K
        assert_eq!(muse_chunk_pass_plan(1024, 384, 512, 4), (3, 344)); // 32K
        assert_eq!(muse_chunk_pass_plan(1408, 384, 512, 4), (4, 352)); // 44K
        assert_eq!(muse_chunk_pass_plan(1920, 384, 512, 4), (5, 384)); // 60K
        assert_eq!(muse_chunk_pass_plan(2048, 384, 512, 4), (6, 344)); // 64K
        assert_eq!(muse_chunk_pass_plan(4096, 384, 512, 4), (11, 376)); // 128K
        assert_eq!(muse_chunk_pass_plan(4992, 384, 512, 4), (13, 384)); // 156K

        // Invariants across every total_pages in 1..=20000:
        for &(target, single) in &[(384u32, 512u32), (256, 256), (512, 512)] {
            for total in 1..=20_000u32 {
                let (passes, pass_pages) = muse_chunk_pass_plan(total, target, single, 4);
                assert!((1..=255).contains(&passes));
                if passes == 1 {
                    assert_eq!(pass_pages, 0);
                    assert!(total <= single.max(target));
                } else {
                    assert_eq!(pass_pages % 4, 0, "total={total}: pass_pages={pass_pages}");
                    assert!(
                        pass_pages <= target,
                        "total={total}: pass_pages={pass_pages} > target={target}"
                    );
                    assert!(
                        (passes - 1) * pass_pages < total,
                        "empty final pass: total={total} passes={passes} pass_pages={pass_pages}"
                    );
                    let last_pages = total - (passes - 1) * pass_pages;
                    assert!(
                        last_pages <= pass_pages,
                        "oversized final pass: total={total} last={last_pages} pass_pages={pass_pages}"
                    );
                }
            }
        }
    }

    #[test]
    fn muse_chunk_q8_tail_floats_matches_metal_layout() {
        // Muse-Glimmer (2048 rows, H_q=32, H_kv=2, D=128): 2048 parts * 32 rows * (32 + 1) floats = 2,162,688 floats (8.25 MiB).
        assert_eq!(muse_chunk_q8_tail_floats(2048, 32, 2, 128), 2_162_688);
        // Odd rows = 33 -> parts_per_kv = ceil(33 * 16 / 32) = 17, total_parts = 34.
        assert_eq!(muse_chunk_q8_tail_floats(33, 32, 2, 128), 34 * 32 * 33);
        assert_eq!(muse_chunk_q8_tail_floats(0, 32, 2, 128), 0);
    }
}
