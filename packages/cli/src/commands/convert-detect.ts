/**
 * Ordered auto-detection table mapping a checkpoint's config.json to the
 * converter model_type. Row order is load-bearing and is NOT the runtime
 * loader's probe order: a raw model_type row that precedes an
 * architecture-probe row wins even when the probe would also match (e.g.
 * model_type 'gemma4_text' with a Gemma4Unified architecture resolves
 * 'gemma4', never 'gemma4_unified'). The convert-detect parity test pins the
 * overlaps and gates every native convertible model_type against this table.
 */
import { rerankerFamilies } from '@mlx-node/rerank/catalog';

export interface ConvertDetectRow {
  /** Matches when config.model_type is exactly one of these raw strings. */
  readonly rawModelTypes?: readonly string[];
  /** Matches when config.architectures (an array or string) contains this class name. */
  readonly architecture?: string;
  /** Converter model_type to emit; defaults to the matched raw model_type. */
  readonly out?: string;
  /** Optional exclusion guard (e.g. Harrier checkpoints that reuse model_type 'qwen3'). */
  readonly exclude?: (config: {
    readonly raw: string | undefined;
    readonly architectures: ReadonlySet<string>;
  }) => boolean;
}

export const CONVERT_DETECT: readonly ConvertDetectRow[] = [
  ...rerankerFamilies.map(({ family, architecture }) => ({
    architecture,
    rawModelTypes: family === 'jina_reranker' ? [family] : [],
    out: family,
  })),
  // The Nemotron architecture is authoritative (native parser + runtime
  // registry probe): it is checked BEFORE every model_type row so a
  // stale-but-recognized model_type (e.g. qwen3_5) cannot route a Nemotron
  // checkpoint to another family's sanitizer.
  { architecture: 'NemotronHForCausalLM', out: 'nemotron_h' },
  // Same authoritative-architecture guard as Nemotron: K2's recipe runs a
  // load-bearing FP8 block dequant, so a checkpoint with a missing or
  // foreign model_type must not fall through to the generic pass (which
  // would copy the F8_E4M3 tensors raw and emit an unloadable model).
  { architecture: 'K2HorizonForCausalLM', out: 'k2_horizon' },
  // Same authoritative-architecture guard: Qwen3-MoE's recipe runs load-bearing
  // FP8 dequantization and expert stacking (`switch_mlp.*`), so a checkpoint
  // carrying `Qwen3MoeForCausalLM` must never route to dense `qwen3` or the
  // generic pass.
  { architecture: 'Qwen3MoeForCausalLM', out: 'qwen3_moe' },
  { rawModelTypes: ['paddleocr_vl'], out: 'paddleocr-vl' },
  // Qianfan-OCR checkpoints use InternVL's historical raw model_type.
  // The runtime registry maps exactly both strings to QianfanOCRModel;
  // canonicalize them to the converter recipe name so the native
  // dense-only quantization guard cannot be bypassed when -m is omitted.
  { rawModelTypes: ['internvl_chat', 'qianfan-ocr'], out: 'qianfan-ocr' },
  { rawModelTypes: ['qwen3_asr'] },
  { rawModelTypes: ['cohere_asr_v2'] },
  { rawModelTypes: ['qwen3_tts'] },
  { rawModelTypes: ['fish_qwen3_omni'] },
  {
    rawModelTypes: ['fish_atd'],
    architecture: 'FishAtdForConditionalGeneration',
    out: 'fish_atd',
  },
  {
    rawModelTypes: ['fish_omni'],
    architecture: 'FishOmniModel',
    out: 'fish_omni',
  },
  { rawModelTypes: ['qwen3_5_moe', 'qwen3_5'] },
  { rawModelTypes: ['gemma4', 'gemma4_text'], out: 'gemma4' },
  // 'gemma4_unified' must reach the native side as that EXACT string: the E2B
  // prequantized-importer gate keys on exactly "gemma4", so collapsing it
  // misroutes a QAT unified checkpoint into that importer (which then
  // hard-errors in validate_e2b_qat_schedule).
  //
  // The architecture-only shape (`Gemma4UnifiedForConditionalGeneration`, no
  // `model_type`) maps here too, or it leaves modelType undefined, skips
  // `Gemma4Recipe::sanitize` and produces unloadable output. It maps to
  // 'gemma4_unified', not 'gemma4', so the E2B gate still cannot match it.
  {
    rawModelTypes: ['gemma4_unified'],
    architecture: 'Gemma4UnifiedForConditionalGeneration',
    out: 'gemma4_unified',
  },
  { rawModelTypes: ['lfm2_moe', 'lfm2'] },
  { rawModelTypes: ['openai_privacy_filter'], out: 'privacy-filter' },
  {
    rawModelTypes: ['muse_glimmer', 'muse_glimmer_text'],
    architecture: 'MuseGlimmerForConditionalGeneration',
    out: 'muse_glimmer',
  },
  // The architecture row is FIRST in this table (the architecture is
  // authoritative); these rows cover checkpoints that declare the plain
  // model_type.
  { rawModelTypes: ['nemotron_h'] },
  { rawModelTypes: ['k2_horizon'] },
  { rawModelTypes: ['qwen3_moe'] },
  // Harrier embedding checkpoints publish `model_type: "qwen3"` with
  // `architectures: ["Qwen3Model"]` (no `Qwen3ForCausalLM`). Exclude them so
  // they stay on the generic path where the native dense-only guard rejects
  // quantization instead of routing into the causal `Qwen3Recipe`.
  {
    rawModelTypes: ['qwen3'],
    exclude: ({ architectures }) => architectures.has('Qwen3Model') && !architectures.has('Qwen3ForCausalLM'),
  },
];

/**
 * Resolve the converter model_type for a parsed config.json, or `undefined`
 * when no row matches — an unrecognized model_type (or dense-only Harrier)
 * deliberately converts via the generic family-less pass, so this must never
 * throw.
 */
export function detectConvertModelType(config: unknown): string | undefined {
  const cfg = config as { model_type?: unknown; architectures?: unknown } | null | undefined;
  const raw = typeof cfg?.model_type === 'string' ? cfg.model_type : undefined;
  const normalizedArchitectures = new Set<string>(
    Array.isArray(cfg?.architectures)
      ? cfg.architectures.filter((arch): arch is string => typeof arch === 'string')
      : typeof cfg?.architectures === 'string'
        ? [cfg.architectures]
        : [],
  );
  for (const row of CONVERT_DETECT) {
    const byRaw = raw !== undefined && row.rawModelTypes?.includes(raw) === true;
    const byArch = row.architecture !== undefined && normalizedArchitectures.has(row.architecture);
    if ((byRaw || byArch) && row.exclude?.({ raw, architectures: normalizedArchitectures }) !== true) {
      return row.out ?? raw;
    }
  }
  return undefined;
}
