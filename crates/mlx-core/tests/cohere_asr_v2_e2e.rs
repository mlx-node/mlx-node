use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use mlx_core::models::cohere_asr_v2::{CohereAsrV2SyncHarness, CohereAsrV2TranscribeOptions};
use serde::Deserialize;

#[derive(Debug, Deserialize)]
struct SamplesFile {
    samples: Vec<SampleEntry>,
}

#[derive(Debug, Deserialize)]
struct SampleEntry {
    sample_id: String,
    language: String,
    audio: String,
    outputs: HashMap<String, ModeOutput>,
}

#[derive(Debug, Deserialize)]
struct ModeOutput {
    transcript: String,
    words: Vec<(String, f64, f64)>,
}

fn workspace_model_dir(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(".cache/models")
        .join(name)
}

fn char_edit_distance(a: &str, b: &str) -> usize {
    let av: Vec<char> = a.chars().collect();
    let bv: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=bv.len()).collect();
    let mut curr = vec![0usize; bv.len() + 1];
    for (i, &ca) in av.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &cb) in bv.iter().enumerate() {
            let cost = usize::from(ca != cb);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[bv.len()]
}

fn run_golden_suite(model_name: &str, max_samples: Option<usize>) {
    let model_dir = workspace_model_dir(model_name);
    if !model_dir.join("model.safetensors").is_file() {
        eprintln!(
            "Skipping {model_name}: not downloaded at {}",
            model_dir.display()
        );
        return;
    }
    let samples_path = model_dir.join("tests/samples.json");
    let samples_file: SamplesFile =
        serde_json::from_str(&fs::read_to_string(&samples_path).unwrap()).unwrap();

    let t_load = Instant::now();
    let mut model = CohereAsrV2SyncHarness::load(&model_dir).unwrap();
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    println!(
        "\n=== [{model_name}] Loaded in {load_ms:.1} ms (variant={}, word_ts={}) ===",
        model.metadata().variant,
        model.metadata().word_timestamps
    );

    let limit = max_samples.unwrap_or(samples_file.samples.len());
    let mut total_audio_s = 0.0_f64;
    let mut total_infer_s = 0.0_f64;
    let mut exact_matches = 0usize;
    let mut total_cases = 0usize;
    let mut total_cer_num = 0usize;
    let mut total_cer_den = 0usize;
    let mut matched_word_cases = 0usize;
    let mut alignment_errors = 0usize;
    let mut ts_diffs_ms = Vec::new();

    for sample in samples_file.samples.iter().take(limit) {
        let wav_path = model_dir.join("tests").join(&sample.audio);
        let wav_bytes = fs::read(&wav_path).unwrap();
        let (pcm, sr) = mlx_audio::wav::decode_wav_mono_f32(&wav_bytes).unwrap();

        for mode_name in ["verbatim", "clean"] {
            let Some(expected) = sample.outputs.get(mode_name) else {
                continue;
            };
            let opts = CohereAsrV2TranscribeOptions {
                sample_rate: Some(sr),
                language: Some(sample.language.clone()),
                mode: Some(mode_name.to_owned()),
                punctuation: Some(true),
                timestamps: Some("word".to_owned()),
                max_tokens: Some(512),
                dither: Some(1e-5),
            };
            let res = model.transcribe(&pcm, &opts).unwrap();
            total_cases += 1;
            total_audio_s += res.audio_seconds;
            total_infer_s += res.total_ms / 1000.0;

            let is_exact = res.text.trim() == expected.transcript.trim();
            if is_exact {
                exact_matches += 1;
            }
            let dist = char_edit_distance(res.text.trim(), expected.transcript.trim());
            total_cer_num += dist;
            total_cer_den += expected.transcript.trim().chars().count().max(1);

            if res.alignment_error.is_some() {
                alignment_errors += 1;
            }
            if !expected.words.is_empty() {
                let words = res.words.as_ref().unwrap_or_else(|| {
                    panic!(
                        "[{}] missing words for {} ({}/{mode_name})",
                        model_name, sample.sample_id, sample.language
                    )
                });
                assert!(
                    !words.is_empty(),
                    "[{}] empty words for {} ({}/{mode_name})",
                    model_name,
                    sample.sample_id,
                    sample.language
                );
                let is_cjk = matches!(sample.language.as_str(), "ja" | "zh");
                if words.len() == expected.words.len() {
                    matched_word_cases += 1;
                    for (got, exp) in words.iter().zip(expected.words.iter()) {
                        ts_diffs_ms.push((got.start - exp.1).abs() * 1000.0);
                        ts_diffs_ms.push((got.end - exp.2).abs() * 1000.0);
                    }
                } else if is_cjk && words.len() > expected.words.len() {
                    // Older `samples.json` dropped OOV CJK byte-fallback chars (e.g. "飞", "磁")
                    // that current Transformers and our aligner recover and time. Verify every
                    // golden word appears in exact order and measure timestamp parity on them.
                    let mut gi = 0usize;
                    let mut all_found = true;
                    let mut local_diffs = Vec::with_capacity(expected.words.len() * 2);
                    for exp in &expected.words {
                        while gi < words.len() && words[gi].word != exp.0 {
                            gi += 1;
                        }
                        if gi < words.len() {
                            local_diffs.push((words[gi].start - exp.1).abs() * 1000.0);
                            local_diffs.push((words[gi].end - exp.2).abs() * 1000.0);
                            gi += 1;
                        } else {
                            all_found = false;
                            break;
                        }
                    }
                    if all_found {
                        matched_word_cases += 1;
                        ts_diffs_ms.extend(local_diffs);
                    }
                }
                // Verify timestamps are monotonic for every case.
                for pair in words.windows(2) {
                    assert!(
                        pair[0].start <= pair[0].end + 1e-6 && pair[0].end <= pair[1].start + 1e-6,
                        "[{}] non-monotonic word timestamps in {} ({}/{mode_name}): {:?} -> {:?}",
                        model_name,
                        sample.sample_id,
                        sample.language,
                        pair[0],
                        pair[1]
                    );
                }
            }
            if !is_exact {
                println!(
                    "  [DIFF] {} ({}/{mode_name}): CER={:.2}%\n    got: {}\n    exp: {}",
                    sample.sample_id,
                    sample.language,
                    100.0 * dist as f64 / expected.transcript.chars().count().max(1) as f64,
                    res.text,
                    expected.transcript
                );
            }
        }
    }

    let rtf = total_audio_s / total_infer_s.max(1e-9);
    let mean_cer = 100.0 * total_cer_num as f64 / total_cer_den.max(1) as f64;
    let mean_ts_ms = if ts_diffs_ms.is_empty() {
        0.0
    } else {
        ts_diffs_ms.iter().sum::<f64>() / ts_diffs_ms.len() as f64
    };
    let peak_gb = mlx_core::array::get_peak_memory() as f64 / (1024.0 * 1024.0 * 1024.0);
    println!(
        "=== [{model_name}] Results: {exact_matches}/{total_cases} exact | CER={mean_cer:.3}% | Words matched={matched_word_cases}/{total_cases} (align_err={alignment_errors}) | Word TS mean diff={mean_ts_ms:.2} ms | Speed={rtf:.1}x RT ({total_audio_s:.1}s in {total_infer_s:.2}s) | Peak GPU={peak_gb:.2} GB ==="
    );
    assert_eq!(
        alignment_errors, 0,
        "[{model_name}] unexpected alignment errors: {alignment_errors}"
    );
    assert!(
        matched_word_cases >= 50,
        "[{model_name}] matched word cases {matched_word_cases}/{total_cases} below 50"
    );
    assert!(
        mean_cer < 2.0,
        "[{model_name}] mean CER {mean_cer:.3}% exceeded 2.0% threshold!"
    );
    assert!(
        mean_ts_ms < 25.0,
        "[{model_name}] mean word timestamp diff {mean_ts_ms:.2} ms exceeded 25 ms!"
    );
}

#[test]
fn test_cohere_transcribe_2_0_nano_golden_suite() {
    run_golden_suite("cohere-transcribe-2.0-nano", None);
}

#[test]
fn test_cohere_transcribe_2_0_full_golden_suite() {
    run_golden_suite("cohere-transcribe-2.0", None);
}

#[test]
#[ignore]
fn bench_cohere_transcribe_2_0_profile() {
    let models = ["cohere-transcribe-2.0", "cohere-transcribe-2.0-nano"];
    let trace_only = std::env::var("COHERE_TRACE_ONE").is_ok();
    for model_name in models {
        let model_dir = workspace_model_dir(model_name);
        if !model_dir.join("model.safetensors").is_file() {
            continue;
        }
        let samples_path = model_dir.join("tests/samples.json");
        let samples_file: SamplesFile =
            serde_json::from_str(&fs::read_to_string(&samples_path).unwrap()).unwrap();
        let mut model = CohereAsrV2SyncHarness::load(&model_dir).unwrap();

        let pick_ids = ["fr_fr-1765__row_000184", "it_it-1842__row_000443"];
        for target_id in pick_ids {
            let sample = samples_file
                .samples
                .iter()
                .find(|s| s.sample_id == target_id)
                .unwrap();
            let wav_bytes = fs::read(model_dir.join("tests").join(&sample.audio)).unwrap();
            let (pcm, sr) = mlx_audio::wav::decode_wav_mono_f32(&wav_bytes).unwrap();

            for ts_mode in ["none", "word"] {
                let opts = CohereAsrV2TranscribeOptions {
                    sample_rate: Some(sr),
                    language: Some(sample.language.clone()),
                    mode: Some("verbatim".to_owned()),
                    punctuation: Some(true),
                    timestamps: Some(ts_mode.to_owned()),
                    max_tokens: Some(512),
                    dither: Some(1e-5),
                };
                // Warmup
                let _ = model.transcribe(&pcm, &opts).unwrap();
                if trace_only {
                    if model_name == "cohere-transcribe-2.0"
                        && target_id == "fr_fr-1765__row_000184"
                    {
                        eprintln!("=== TRACE START: {model_name} {target_id} ts={ts_mode} ===");
                        let res = model.transcribe(&pcm, &opts).unwrap();
                        eprintln!(
                            "=== TRACE END: total={:.2}ms prefill={:.2}ms decode={:.2}ms toks={} ===",
                            res.total_ms,
                            res.prefill_ms,
                            res.decode_ms,
                            res.token_ids.len()
                        );
                    }
                    continue;
                }
                let iters = 5usize;
                let mut f_ms = 0.0;
                let mut p_ms = 0.0;
                let mut d_ms = 0.0;
                let mut t_ms = 0.0;
                let mut toks = 0usize;
                let mut audio_s = 0.0;
                for _ in 0..iters {
                    let res = model.transcribe(&pcm, &opts).unwrap();
                    f_ms += res.feature_ms;
                    p_ms += res.prefill_ms;
                    d_ms += res.decode_ms;
                    t_ms += res.total_ms;
                    toks = res.token_ids.len();
                    audio_s = res.audio_seconds;
                }
                let n = iters as f64;
                f_ms /= n;
                p_ms /= n;
                d_ms /= n;
                t_ms /= n;
                let rest_ms = (t_ms - f_ms - p_ms - d_ms).max(0.0);
                let tok_s = if d_ms > 0.0 {
                    (toks.saturating_sub(1)) as f64 / (d_ms / 1000.0)
                } else {
                    0.0
                };
                let rtf = audio_s / (t_ms / 1000.0);
                println!(
                    "[{model_name}] {target_id} ({audio_s:.2}s) ts={ts_mode:4} | total={t_ms:6.2}ms ({rtf:5.1}x RT) | fe={f_ms:4.2}ms prefill={p_ms:6.2}ms decode={d_ms:6.2}ms ({toks:3} tok, {tok_s:6.1} tok/s) post={rest_ms:5.2}ms"
                );
            }
        }
    }
}
