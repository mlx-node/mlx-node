use std::borrow::Cow;
use std::ops::Deref;
use std::sync::{Arc, OnceLock, RwLock};

/// PyTorch's centered STFT defaults to `pad_mode="reflect"`. This is the
/// one-dimensional equivalent of its reflection padding (endpoints excluded).
pub fn reflect_index(index: isize, len: usize) -> usize {
    debug_assert!(len > 0);
    if len == 1 {
        return 0;
    }
    let period = (2 * (len - 1)) as isize;
    let folded = index.rem_euclid(period);
    if folded < len as isize {
        folded as usize
    } else {
        (period - folded) as usize
    }
}

fn hertz_to_mel(freq: f32) -> f32 {
    const MIN_LOG_HERTZ: f32 = 1_000.0;
    const MIN_LOG_MEL: f32 = 15.0;
    const LOGSTEP: f32 = 0.068_751_78; // ln(6.4) / 27
    let linear = 3.0 * freq / 200.0;
    if freq >= MIN_LOG_HERTZ {
        MIN_LOG_MEL + (freq / MIN_LOG_HERTZ).ln() / LOGSTEP
    } else {
        linear
    }
}

fn mel_to_hertz(mel: f32) -> f32 {
    const MIN_LOG_HERTZ: f32 = 1_000.0;
    const MIN_LOG_MEL: f32 = 15.0;
    const LOGSTEP: f32 = 0.068_751_78;
    if mel >= MIN_LOG_MEL {
        MIN_LOG_HERTZ * (LOGSTEP * (mel - MIN_LOG_MEL)).exp()
    } else {
        200.0 * mel / 3.0
    }
}

/// Transformers/librosa-style Slaney filter bank, returned frequency-major.
pub fn mel_filter_bank(
    n_freqs: usize,
    n_mels: usize,
    min_frequency: f32,
    max_frequency: f32,
    sample_rate: f32,
) -> Vec<f32> {
    let min_mel = hertz_to_mel(min_frequency);
    let max_mel = hertz_to_mel(max_frequency);
    let mel_points: Vec<f32> = (0..n_mels + 2)
        .map(|i| min_mel + (max_mel - min_mel) * i as f32 / (n_mels + 1) as f32)
        .map(mel_to_hertz)
        .collect();
    let fft_freqs: Vec<f32> = (0..n_freqs)
        .map(|i| i as f32 * sample_rate / (2 * (n_freqs - 1)) as f32)
        .collect();
    let mut filters = vec![0.0f32; n_freqs * n_mels];
    for mel in 0..n_mels {
        let left = mel_points[mel];
        let center = mel_points[mel + 1];
        let right = mel_points[mel + 2];
        let enorm = 2.0 / (right - left);
        for (freq_idx, &freq) in fft_freqs.iter().enumerate() {
            let lower = (freq - left) / (center - left);
            let upper = (right - freq) / (right - center);
            filters[freq_idx * n_mels + mel] = lower.min(upper).max(0.0) * enorm;
        }
    }
    filters
}

/// Streaming/capture inputs commonly arrive at 44.1 or 48 kHz. A windowed-
/// sinc resampler keeps that conversion deterministic and avoids aliasing from
/// a cheap linear interpolation path. The cutoff follows the lower Nyquist
/// rate; 32 taps on either side is a practical audio-quality/perf trade-off.
pub fn resample_mono(input: &[f32], source_rate: u32, target_rate: u32) -> Vec<f32> {
    if input.is_empty() || source_rate == target_rate {
        return input.to_vec();
    }
    resample_mono_inner(input, source_rate, target_rate)
}

/// Zero-copy variant of [`resample_mono`]: borrows `input` without cloning
/// when `input` is empty or already at `target_rate`.
pub fn resample_mono_cow<'a>(
    input: &'a [f32],
    source_rate: u32,
    target_rate: u32,
) -> Cow<'a, [f32]> {
    if input.is_empty() || source_rate == target_rate {
        return Cow::Borrowed(input);
    }
    Cow::Owned(resample_mono_inner(input, source_rate, target_rate))
}

fn resample_mono_inner(input: &[f32], source_rate: u32, target_rate: u32) -> Vec<f32> {
    let resampler = SincResampler::new(input.len(), source_rate, target_rate);
    if resampler.output_len == 0 {
        return Vec::new();
    }
    match rational_phase_steps(source_rate, target_rate) {
        Some((source_step, target_step)) => {
            let table = polyphase_table(source_step, target_step);
            resampler.phase_table(input, &table, normalize)
        }
        None => resampler.per_tap(input, normalize),
    }
}

const RESAMPLE_RADIUS: isize = 32;
const RESAMPLE_TAPS: usize = 2 * RESAMPLE_RADIUS as usize;
const MAX_RESAMPLE_PHASES: u32 = 1024;
const MAX_CACHED_DYNAMIC_TABLES: usize = 16;

fn gcd_u32(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// Reduce `source_rate / target_rate` to lowest terms `(source_step, period)`.
/// Any pair whose reduced period fits within `MAX_RESAMPLE_PHASES` (e.g.
/// 44.1 kHz -> 16 kHz has period 160, 44.1 kHz -> 24 kHz has period 80,
/// 48 kHz -> 16 kHz has period 1) uses a cached rational polyphase table.
/// When `period` is a power of two and `output_len * source_step <= 2^53`,
/// the table also reproduces `per_tap` bit for bit in f64.
fn rational_phase_steps(source_rate: u32, target_rate: u32) -> Option<(u32, u32)> {
    if source_rate == 0 || target_rate == 0 {
        return None;
    }
    let gcd = gcd_u32(source_rate, target_rate);
    let source_step = source_rate / gcd;
    let period = target_rate / gcd;
    (period > 0 && period <= MAX_RESAMPLE_PHASES).then_some((source_step, period))
}

struct PhaseEntry {
    weights: [f64; RESAMPLE_TAPS],
    norm: f64,
    center_offset: usize,
}

struct PolyphaseTable {
    source_step: usize,
    phases: Box<[PhaseEntry]>,
}

impl PolyphaseTable {
    fn new(source_step: u32, target_step: u32) -> Self {
        let cutoff = (f64::from(target_step) / f64::from(source_step)).min(1.0) * 0.94;
        let source_step_u64 = u64::from(source_step);
        let target_step_u64 = u64::from(target_step);
        let target_step_f64 = f64::from(target_step);
        let phases: Vec<PhaseEntry> = (0..target_step)
            .map(|phase| {
                let phase_num = u64::from(phase) * source_step_u64;
                let center_offset = ((phase_num / target_step_u64) as u32) as usize;
                let frac = (phase_num % target_step_u64) as f64 / target_step_f64;
                let mut weights = [0.0f64; RESAMPLE_TAPS];
                let mut norm = 0.0f64;
                for (offset, weight) in weights.iter_mut().enumerate() {
                    let tap = -RESAMPLE_RADIUS + 1 + offset as isize;
                    *weight = tap_weight(cutoff, frac - tap as f64);
                    norm += *weight;
                }
                PhaseEntry {
                    weights,
                    norm,
                    center_offset,
                }
            })
            .collect();
        Self {
            source_step: source_step as usize,
            phases: phases.into_boxed_slice(),
        }
    }
}

enum PolyphaseTableRef {
    Static(&'static PolyphaseTable),
    Shared(Arc<PolyphaseTable>),
}

impl Deref for PolyphaseTableRef {
    type Target = PolyphaseTable;

    fn deref(&self) -> &Self::Target {
        match self {
            Self::Static(table) => table,
            Self::Shared(table) => table,
        }
    }
}

fn static_polyphase_table(source_step: u32, target_step: u32) -> Option<&'static PolyphaseTable> {
    static R_3_1: OnceLock<PolyphaseTable> = OnceLock::new(); // 48k -> 16k, 24k -> 8k
    static R_2_1: OnceLock<PolyphaseTable> = OnceLock::new(); // 48k -> 24k, 32k -> 16k
    static R_3_2: OnceLock<PolyphaseTable> = OnceLock::new(); // 24k -> 16k, 48k -> 32k
    static R_1_2: OnceLock<PolyphaseTable> = OnceLock::new(); // 8k -> 16k, 24k -> 48k
    static R_2_3: OnceLock<PolyphaseTable> = OnceLock::new(); // 16k -> 24k, 32k -> 48k
    static R_441_160: OnceLock<PolyphaseTable> = OnceLock::new(); // 44.1k -> 16k
    static R_147_80: OnceLock<PolyphaseTable> = OnceLock::new(); // 44.1k -> 24k
    static R_147_160: OnceLock<PolyphaseTable> = OnceLock::new(); // 44.1k -> 48k, 22.05k -> 24k
    static R_160_147: OnceLock<PolyphaseTable> = OnceLock::new(); // 48k -> 44.1k, 24k -> 22.05k

    let slot = match (source_step, target_step) {
        (3, 1) => &R_3_1,
        (2, 1) => &R_2_1,
        (3, 2) => &R_3_2,
        (1, 2) => &R_1_2,
        (2, 3) => &R_2_3,
        (441, 160) => &R_441_160,
        (147, 80) => &R_147_80,
        (147, 160) => &R_147_160,
        (160, 147) => &R_160_147,
        _ => return None,
    };
    Some(slot.get_or_init(|| PolyphaseTable::new(source_step, target_step)))
}

type DynamicTableCache = RwLock<Vec<((u32, u32), Arc<PolyphaseTable>)>>;

fn polyphase_table(source_step: u32, target_step: u32) -> PolyphaseTableRef {
    if let Some(table) = static_polyphase_table(source_step, target_step) {
        return PolyphaseTableRef::Static(table);
    }

    static DYNAMIC_CACHE: OnceLock<DynamicTableCache> = OnceLock::new();
    let cache = DYNAMIC_CACHE.get_or_init(|| RwLock::new(Vec::new()));
    let key = (source_step, target_step);

    {
        let guard = cache.read().unwrap_or_else(|e| e.into_inner());
        if let Some((_, table)) = guard.iter().find(|(k, _)| *k == key) {
            return PolyphaseTableRef::Shared(Arc::clone(table));
        }
    }

    let table = Arc::new(PolyphaseTable::new(source_step, target_step));
    {
        let mut guard = cache.write().unwrap_or_else(|e| e.into_inner());
        if let Some((_, existing)) = guard.iter().find(|(k, _)| *k == key) {
            return PolyphaseTableRef::Shared(Arc::clone(existing));
        }
        if guard.len() >= MAX_CACHED_DYNAMIC_TABLES {
            guard.remove(0);
        }
        guard.push((key, Arc::clone(&table)));
    }
    PolyphaseTableRef::Shared(table)
}

fn normalize(sum: f64, norm: f64) -> f32 {
    if norm.abs() > 1e-12 {
        (sum / norm) as f32
    } else {
        0.0
    }
}

fn tap_weight(cutoff: f64, distance: f64) -> f64 {
    let x = std::f64::consts::PI * distance * cutoff;
    let sinc = if x.abs() < 1e-12 { 1.0 } else { x.sin() / x };
    let window_pos = distance / RESAMPLE_RADIUS as f64;
    let window = if window_pos.abs() <= 1.0 {
        0.5 + 0.5 * (std::f64::consts::PI * window_pos).cos()
    } else {
        0.0
    };
    cutoff * sinc * window
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn dot_64_f64_neon(samples: &[f32; RESAMPLE_TAPS], weights: &[f64; RESAMPLE_TAPS]) -> f64 {
    use std::arch::aarch64::{
        vaddq_f64, vaddvq_f64, vcvt_f64_f32, vcvt_high_f64_f32, vdupq_n_f64, vfmaq_f64,
        vget_low_f32, vld1q_f32, vld1q_f64,
    };
    const _: () = assert!(RESAMPLE_TAPS.is_multiple_of(8));
    // SAFETY: `samples` and `weights` are fixed-size arrays of `RESAMPLE_TAPS`
    // (64, a multiple of 8). Every iteration loads `i..i+8` (two 4-lane f32
    // vectors and four 2-lane f64 vectors), staying strictly in bounds. NEON is
    // mandatory on all `aarch64` targets.
    unsafe {
        let s_ptr = samples.as_ptr();
        let w_ptr = weights.as_ptr();
        let mut acc0 = vdupq_n_f64(0.0);
        let mut acc1 = vdupq_n_f64(0.0);
        let mut acc2 = vdupq_n_f64(0.0);
        let mut acc3 = vdupq_n_f64(0.0);

        let mut i = 0;
        while i < RESAMPLE_TAPS {
            let s0123 = vld1q_f32(s_ptr.add(i));
            let s4567 = vld1q_f32(s_ptr.add(i + 4));

            acc0 = vfmaq_f64(
                acc0,
                vcvt_f64_f32(vget_low_f32(s0123)),
                vld1q_f64(w_ptr.add(i)),
            );
            acc1 = vfmaq_f64(acc1, vcvt_high_f64_f32(s0123), vld1q_f64(w_ptr.add(i + 2)));
            acc2 = vfmaq_f64(
                acc2,
                vcvt_f64_f32(vget_low_f32(s4567)),
                vld1q_f64(w_ptr.add(i + 4)),
            );
            acc3 = vfmaq_f64(acc3, vcvt_high_f64_f32(s4567), vld1q_f64(w_ptr.add(i + 6)));

            i += 8;
        }

        let sum01 = vaddq_f64(acc0, acc1);
        let sum23 = vaddq_f64(acc2, acc3);
        vaddvq_f64(vaddq_f64(sum01, sum23))
    }
}

#[cfg(any(not(target_arch = "aarch64"), test))]
#[inline]
fn dot_64_f64_fallback(samples: &[f32; RESAMPLE_TAPS], weights: &[f64; RESAMPLE_TAPS]) -> f64 {
    const _: () = assert!(RESAMPLE_TAPS.is_multiple_of(4));
    let mut acc0 = 0.0f64;
    let mut acc1 = 0.0f64;
    let mut acc2 = 0.0f64;
    let mut acc3 = 0.0f64;
    for (s, w) in samples
        .as_chunks::<4>()
        .0
        .iter()
        .zip(weights.as_chunks::<4>().0)
    {
        acc0 += f64::from(s[0]) * w[0];
        acc1 += f64::from(s[1]) * w[1];
        acc2 += f64::from(s[2]) * w[2];
        acc3 += f64::from(s[3]) * w[3];
    }
    (acc0 + acc1) + (acc2 + acc3)
}

#[inline]
fn dot_64_f64(samples: &[f32; RESAMPLE_TAPS], weights: &[f64; RESAMPLE_TAPS]) -> f64 {
    #[cfg(target_arch = "aarch64")]
    {
        dot_64_f64_neon(samples, weights)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        dot_64_f64_fallback(samples, weights)
    }
}

struct SincResampler {
    output_len: usize,
    ratio: f64,
    cutoff: f64,
}

impl SincResampler {
    fn new(input_len: usize, source_rate: u32, target_rate: u32) -> Self {
        Self {
            output_len: ((input_len as u128 * target_rate as u128) / source_rate as u128) as usize,
            ratio: source_rate as f64 / target_rate as f64,
            cutoff: (target_rate as f64 / source_rate as f64).min(1.0) * 0.94,
        }
    }

    fn per_tap<T>(&self, input: &[f32], finish: impl Fn(f64, f64) -> T) -> Vec<T> {
        (0..self.output_len)
            .map(|out_idx| self.sample_at(input, out_idx as f64 * self.ratio, &finish))
            .collect()
    }

    /// Evaluate every output sample using exact rational phase stepping
    /// (`out_idx * source_step / period`) against precomputed tap weights.
    /// Interior outputs reuse each phase's precomputed norm; boundary outputs
    /// slice the valid sub-range of the same weight row and accumulate its
    /// clipped norm in ascending tap order.
    fn phase_table<T>(
        &self,
        input: &[f32],
        table: &PolyphaseTable,
        finish: impl Fn(f64, f64) -> T,
    ) -> Vec<T> {
        let period = table.phases.len();
        if self.output_len == 0 || period == 0 {
            return Vec::new();
        }
        let source_step = table.source_step;
        let input_len = input.len();
        let max_first = input_len.checked_sub(RESAMPLE_TAPS);
        let mut block_base: usize = 0;
        let mut phase: usize = 0;

        (0..self.output_len)
            .map(|_| {
                if phase == period {
                    phase = 0;
                    block_base += source_step;
                }
                let entry = &table.phases[phase];
                phase += 1;
                let center = block_base + entry.center_offset;
                let first = center as isize - RESAMPLE_RADIUS + 1;
                if first >= 0
                    && let Some(limit) = max_first
                {
                    let start = first as usize;
                    if start <= limit
                        && let Ok(window) =
                            <&[f32; RESAMPLE_TAPS]>::try_from(&input[start..start + RESAMPLE_TAPS])
                    {
                        let sum = dot_64_f64(window, &entry.weights);
                        return finish(sum, entry.norm);
                    }
                }
                let start_tap = (-first).clamp(0, RESAMPLE_TAPS as isize) as usize;
                let end_tap =
                    (input_len as isize - first).clamp(0, RESAMPLE_TAPS as isize) as usize;
                let start_sample = (first + start_tap as isize) as usize;
                let count = end_tap.saturating_sub(start_tap);
                let (sum, norm) = input[start_sample..start_sample + count]
                    .iter()
                    .zip(&entry.weights[start_tap..start_tap + count])
                    .fold((0.0f64, 0.0f64), |(sum, norm), (&sample, &weight)| {
                        (sum + sample as f64 * weight, norm + weight)
                    });
                finish(sum, norm)
            })
            .collect()
    }

    fn sample_at<T>(&self, input: &[f32], source_pos: f64, finish: impl Fn(f64, f64) -> T) -> T {
        let center = source_pos.floor() as isize;
        let mut sum = 0.0f64;
        let mut norm = 0.0f64;
        for tap in -RESAMPLE_RADIUS + 1..=RESAMPLE_RADIUS {
            let sample_idx = center + tap;
            if sample_idx < 0 || sample_idx >= input.len() as isize {
                continue;
            }
            let weight = tap_weight(self.cutoff, source_pos - sample_idx as f64);
            sum += input[sample_idx as usize] as f64 * weight;
            norm += weight;
        }
        finish(sum, norm)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn noise(len: usize, seed: u64) -> Vec<f32> {
        let mut state = seed | 1;
        (0..len)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 40) as f32 / (1u64 << 23) as f32 - 1.0
            })
            .collect()
    }

    fn assert_same<T: PartialEq + std::fmt::Debug>(got: &[T], want: &[T], case: &str) {
        assert_eq!(got.len(), want.len(), "{case}: length");
        if let Some(index) = got.iter().zip(want).position(|(g, w)| g != w) {
            panic!(
                "{case}, output {index}: {:?} != {:?}",
                got[index], want[index]
            );
        }
    }

    fn bits(values: &[f32]) -> Vec<u32> {
        values.iter().map(|value| value.to_bits()).collect()
    }

    // Power-of-2 periods keep exact f64 positions: `resample_mono` reproduces
    // `per_tap` bit for bit in f32, `norm` matches bit for bit in f64, and the
    // 4-way SIMD f64 dot product matches sequential `per_tap` sum within 1e-14.
    #[test]
    fn phase_table_matches_per_tap_bytes_for_power_of_two_periods() {
        let raw = |sum: f64, norm: f64| (sum, norm.to_bits());
        for (source_rate, target_rate) in [
            (8_000, 16_000),
            (16_000, 16_000),
            (24_000, 16_000),
            (32_000, 16_000),
            (48_000, 16_000),
            (48_000, 24_000),
            (16_000, 32_000),
        ] {
            for len in [0, 1, 31, 63, 64, 65, 1_000, 48_007] {
                let case = format!("{source_rate} -> {target_rate} Hz, {len} samples");
                let input = noise(len, u64::from(source_rate) * 100_003 + len as u64);
                let output = resample_mono(&input, source_rate, target_rate);
                if len == 0 || source_rate == target_rate {
                    assert_same(&bits(&output), &bits(&input), &case);
                    continue;
                }
                let resampler = SincResampler::new(len, source_rate, target_rate);
                assert_same(
                    &bits(&output),
                    &bits(&resampler.per_tap(&input, normalize)),
                    &case,
                );
                let (source_step, target_step) =
                    rational_phase_steps(source_rate, target_rate).unwrap();
                assert!(target_step.is_power_of_two(), "{case}");
                let table = polyphase_table(source_step, target_step);
                let got_raw = resampler.phase_table(&input, &table, raw);
                let want_raw = resampler.per_tap(&input, raw);
                assert_eq!(got_raw.len(), want_raw.len(), "{case}: raw length");
                for (index, ((g_sum, g_norm), (w_sum, w_norm))) in
                    got_raw.iter().zip(&want_raw).enumerate()
                {
                    assert_eq!(g_norm, w_norm, "{case}, output {index}: norm bits");
                    assert!(
                        (g_sum - w_sum).abs() < 1e-14,
                        "{case}, output {index}: sum diff {:e}",
                        (g_sum - w_sum).abs()
                    );
                }
            }
        }
    }

    #[test]
    fn rational_polyphase_44100_matches_per_tap_within_tolerance() {
        for (source_rate, target_rate, expected_period) in [
            (44_100, 16_000, 160),
            (44_100, 24_000, 80),
            (16_000, 24_000, 3),
            (22_050, 16_000, 320),
            (16_000, 44_100, 441),
            (48_000, 44_100, 147),
            (44_100, 48_000, 160),
        ] {
            let (source_step, period) = rational_phase_steps(source_rate, target_rate).unwrap();
            assert_eq!(period, expected_period, "{source_rate} -> {target_rate}");
            let table = polyphase_table(source_step, period);
            assert_eq!(table.phases.len(), expected_period as usize);

            // Include edge lengths around exact integer crossings (e.g. 441, 444, 473)
            // plus streaming chunk lengths (~2 seconds at 44.1 kHz).
            for len in [
                0, 1, 31, 63, 64, 65, 148, 441, 444, 473, 1_000, 48_007, 88_200,
            ] {
                let case = format!("{source_rate} -> {target_rate} Hz, {len} samples");
                let input = noise(len, u64::from(source_rate) * 100_003 + len as u64);
                let got = resample_mono(&input, source_rate, target_rate);
                if len == 0 {
                    assert!(got.is_empty(), "{case}");
                    continue;
                }
                let resampler = SincResampler::new(len, source_rate, target_rate);
                let want = resampler.per_tap(&input, normalize);
                assert_eq!(got.len(), want.len(), "{case}: length");
                let max_diff = got
                    .iter()
                    .zip(&want)
                    .map(|(g, w)| (*g - *w).abs())
                    .fold(0.0f32, f32::max);
                assert!(max_diff < 1e-6, "{case}: max abs diff {max_diff:e} >= 1e-6");
            }
        }
    }

    #[test]
    fn rational_polyphase_44100_preserves_constant_signal() {
        for (source_rate, target_rate) in [(44_100, 16_000), (44_100, 24_000)] {
            let source = vec![0.25f32; 44_100];
            let output = resample_mono(&source, source_rate, target_rate);
            assert_eq!(output.len(), target_rate as usize);
            let max_err = output
                .iter()
                .map(|value| (*value - 0.25).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_err < 1e-6,
                "{source_rate} -> {target_rate}: constant signal max error {max_err:e}"
            );
        }
    }

    #[test]
    fn huge_period_falls_back_to_per_tap() {
        assert_eq!(rational_phase_steps(44_101, 16_000), None);
        assert_eq!(rational_phase_steps(0, 16_000), None);
        assert_eq!(rational_phase_steps(16_000, 0), None);

        let input = noise(500, 42);
        let got = resample_mono(&input, 44_101, 16_000);
        let resampler = SincResampler::new(input.len(), 44_101, 16_000);
        let want = resampler.per_tap(&input, normalize);
        assert_same(&bits(&got), &bits(&want), "44101 -> 16000 fallback");
    }

    #[test]
    fn resample_mono_cow_avoids_copy_when_noop() {
        let input = noise(1_024, 99);

        let same_rate = resample_mono_cow(&input, 16_000, 16_000);
        assert!(matches!(same_rate, Cow::Borrowed(_)));
        assert_eq!(same_rate.as_ptr(), input.as_ptr());

        let empty = resample_mono_cow(&[], 44_100, 16_000);
        assert!(matches!(empty, Cow::Borrowed(_)));
        assert!(empty.is_empty());

        let resampled = resample_mono_cow(&input, 44_100, 16_000);
        assert!(matches!(resampled, Cow::Owned(_)));
        assert_same(
            &bits(&resampled),
            &bits(&resample_mono(&input, 44_100, 16_000)),
            "cow vs owned 44100 -> 16000",
        );
    }

    #[test]
    fn polyphase_table_cache_is_bounded_and_reused() {
        // Static common ratios return the exact same cached &'static table.
        let (s1, t1) = rational_phase_steps(44_100, 16_000).unwrap();
        let a = polyphase_table(s1, t1);
        let b = polyphase_table(s1, t1);
        assert!(matches!(a, PolyphaseTableRef::Static(_)));
        assert!(std::ptr::eq(&*a, &*b));

        // Dynamic cache reuses the same Arc on repeated lookups and stays
        // bounded when filled past MAX_CACHED_DYNAMIC_TABLES.
        let (s2, t2) = rational_phase_steps(22_050, 16_000).unwrap();
        let d1 = polyphase_table(s2, t2);
        let d2 = polyphase_table(s2, t2);
        assert!(matches!(d1, PolyphaseTableRef::Shared(_)));
        assert!(std::ptr::eq(&*d1, &*d2));

        for offset in 1..=(MAX_CACHED_DYNAMIC_TABLES as u32 + 4) {
            let source_rate = 10_000 + offset;
            let target_rate = 1_000;
            let steps = rational_phase_steps(source_rate, target_rate);
            assert!(steps.is_some());
            let input = noise(300, u64::from(source_rate));
            let got = resample_mono(&input, source_rate, target_rate);
            let resampler = SincResampler::new(input.len(), source_rate, target_rate);
            let want = resampler.per_tap(&input, normalize);
            let max_diff = got
                .iter()
                .zip(&want)
                .map(|(g, w)| (*g - *w).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-6,
                "source={source_rate}: max_diff={max_diff:e}"
            );
        }
    }

    #[test]
    fn dot_64_f64_simd_matches_reference() {
        let (source_step, period) = rational_phase_steps(44_100, 16_000).unwrap();
        let table = polyphase_table(source_step, period);
        let input = noise(RESAMPLE_TAPS + table.phases.len(), 7_777);

        for (phase, entry) in table.phases.iter().enumerate() {
            let window: &[f32; RESAMPLE_TAPS] =
                input[phase..phase + RESAMPLE_TAPS].try_into().unwrap();
            let sequential = window
                .iter()
                .zip(&entry.weights)
                .fold(0.0f64, |sum, (&s, &w)| sum + f64::from(s) * w);
            let simd = dot_64_f64(window, &entry.weights);
            let fallback = dot_64_f64_fallback(window, &entry.weights);

            assert!(
                (simd - sequential).abs() < 1e-14,
                "phase {phase}: simd diff {:e}",
                (simd - sequential).abs()
            );
            assert!(
                (fallback - sequential).abs() < 1e-14,
                "phase {phase}: fallback diff {:e}",
                (fallback - sequential).abs()
            );
            assert_eq!(
                normalize(simd, entry.norm).to_bits(),
                normalize(sequential, entry.norm).to_bits(),
                "phase {phase}: simd f32 bits differ from sequential"
            );
            assert_eq!(
                normalize(fallback, entry.norm).to_bits(),
                normalize(sequential, entry.norm).to_bits(),
                "phase {phase}: fallback f32 bits differ from sequential"
            );
        }
    }
}
