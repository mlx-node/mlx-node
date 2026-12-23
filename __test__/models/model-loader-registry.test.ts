import { existsSync } from 'node:fs';
import { mkdir, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import {
  CHAT_FAMILY_IDS,
  detectModelType,
  FishOmniModel,
  Gemma4Model,
  HyV4FlashModel,
  Inkling2Model,
  loadModel,
  loadSession,
  matchFamily,
  MuseGlimmerModel,
  NemoChonkModel,
  NON_GENERATIVE_FAMILY_IDS,
  Qwen35Model,
  Qwen3MoeModel,
  reasoningEffortsFor,
  supportsAutomaticDFlash2,
  type ModelType,
} from '@mlx-node/lm';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vite-plus/test';

const RAW_MODEL_TYPE_ALIASES = {
  clef: ['clef'],
  clairic: ['clairic'],
  harrier: ['harrier'],
  jina_reranker: ['jina_reranker'],
  xlm_roberta_reranker: [],
  gemma4: ['gemma4', 'gemma4_text', 'gemma4_unified'],
  muse_glimmer: ['muse_glimmer', 'muse_glimmer_text'],
  qwen3: ['qwen3'],
  qwen3_moe: ['qwen3_moe'],
  qwen3_5: ['qwen3_5'],
  qwen3_5_moe: ['qwen3_5_moe'],
  qwen4_exp: ['qwen4_exp', 'qwen4_exp_text', 'qwen4_moe', 'qwen4_moe_text'],
  deepseek_v41: ['deepseek_v41'],
  hy_v4_flash: ['hy_v4_flash'],
  inkling2: ['inkling2', 'inkling2_loop', 'inkling2_text', 'inkling2_loop_text'],
  nemochonk: ['nemochonk', 'mistral5', 'mistral_large5'],
  lfm2: ['lfm2'],
  lfm2_moe: ['lfm2_moe'],
  nemotron_h: ['nemotron_h'],
  k2_horizon: ['k2_horizon'],
  fish_omni: ['fish_omni'],
  internvl_chat: ['internvl_chat'],
  'qianfan-ocr': ['qianfan-ocr'],
} as const satisfies Record<ModelType, readonly string[]>;

const UNIFIED_GEMMA_ARCHITECTURE = 'Gemma4UnifiedForConditionalGeneration';

const UNIFIED_GEMMA_COMPATIBILITY_CASES = [
  ['missing model_type', { architectures: [UNIFIED_GEMMA_ARCHITECTURE] }],
  ['null model_type', { model_type: null, architectures: [UNIFIED_GEMMA_ARCHITECTURE] }],
  ['explicit qwen3', { model_type: 'qwen3', architectures: [UNIFIED_GEMMA_ARCHITECTURE] }],
  ['other supported type', { model_type: 'lfm2', architectures: [UNIFIED_GEMMA_ARCHITECTURE] }],
  ['unknown type', { model_type: 'llama', architectures: [UNIFIED_GEMMA_ARCHITECTURE] }],
  ['non-string type', { model_type: 42, architectures: [UNIFIED_GEMMA_ARCHITECTURE] }],
  ['exact string architecture', { architectures: UNIFIED_GEMMA_ARCHITECTURE }],
  ['competing Harrier probe', { model_type: 'qwen3', architectures: ['Qwen3Model', UNIFIED_GEMMA_ARCHITECTURE] }],
] as const satisfies readonly (readonly [string, Readonly<Record<string, unknown>>])[];

describe('declarative model loader registry', () => {
  let tempDir: string;

  beforeEach(async () => {
    tempDir = join(tmpdir(), `model-loader-registry-${Date.now()}`);
    await mkdir(tempDir, { recursive: true });
  });

  afterEach(async () => {
    vi.restoreAllMocks();
    await rm(tempDir, { recursive: true, force: true });
  });

  const writeConfig = async (config: Record<string, unknown>): Promise<void> => {
    await writeFile(join(tempDir, 'config.json'), JSON.stringify(config));
  };

  it('keeps raw model_type aliases unique and detects aliases for every public ModelType', async () => {
    const entries = Object.entries(RAW_MODEL_TYPE_ALIASES) as [ModelType, readonly string[]][];
    const aliases = entries.flatMap(([, rawModelTypes]) => rawModelTypes);
    expect(new Set(aliases).size).toBe(aliases.length);

    for (const [expectedModelType, rawModelTypes] of entries) {
      for (const rawModelType of rawModelTypes) {
        await writeConfig({ model_type: rawModelType });
        await expect(detectModelType(tempDir)).resolves.toBe(expectedModelType);
      }
    }
  });

  it.each(UNIFIED_GEMMA_COMPATIBILITY_CASES)(
    'gives the unified Gemma architecture precedence for %s',
    async (_label, config) => {
      await writeConfig({ ...config });
      await expect(detectModelType(tempDir)).resolves.toBe('gemma4');
    },
  );

  it('gives the Harrier architecture probe precedence over the qwen3 alias', async () => {
    await writeConfig({ model_type: 'qwen3', architectures: ['Qwen3Model'] });
    await expect(detectModelType(tempDir)).resolves.toBe('harrier');

    await writeConfig({ model_type: 'qwen3', architectures: ['Qwen3Model', 'Qwen3ForCausalLM'] });
    await expect(detectModelType(tempDir)).resolves.toBe('qwen3');

    await writeConfig({ architectures: 'Qwen3Model' });
    await expect(detectModelType(tempDir)).resolves.toBe('harrier');
  });

  it('detects Muse-Glimmer from its authoritative architecture', async () => {
    await writeConfig({ model_type: 'unknown', architectures: ['MuseGlimmerForConditionalGeneration'] });
    await expect(detectModelType(tempDir)).resolves.toBe('muse_glimmer');
  });

  it('detects Qwen3-MoE from model_type and its Qwen3MoeForCausalLM architecture and loads through its wrapper', async () => {
    await writeConfig({ architectures: ['Qwen3MoeForCausalLM'] });
    await expect(detectModelType(tempDir)).resolves.toBe('qwen3_moe');

    await writeConfig({ model_type: null, architectures: ['Qwen3MoeForCausalLM'] });
    await expect(detectModelType(tempDir)).resolves.toBe('qwen3_moe');

    await writeConfig({ model_type: 'qwen3_moe', architectures: ['Qwen3MoeForCausalLM'] });
    const loadedModel = { model: 'qwen3_moe' };
    const loadSpy = vi.spyOn(Qwen3MoeModel, 'load').mockResolvedValue(loadedModel as never);

    await expect(loadModel(tempDir)).resolves.toBe(loadedModel);
    expect(loadSpy).toHaveBeenCalledWith(tempDir);
  });

  it('fails closed for an unknown model_type', async () => {
    await writeConfig({ model_type: 'llama' });
    await expect(detectModelType(tempDir)).rejects.toThrow(`Unsupported model_type "llama" in ${tempDir}/config.json`);
  });

  it('uses the declarative qwen3 default when model_type and a recognized architecture are absent', async () => {
    await writeConfig({});
    await expect(detectModelType(tempDir)).resolves.toBe('qwen3');

    await writeConfig({ model_type: null });
    await expect(detectModelType(tempDir)).resolves.toBe('qwen3');

    await writeConfig({ architectures: ['LlamaForCausalLM'] });
    await expect(detectModelType(tempDir)).resolves.toBe('qwen3');

    await writeConfig({ architectures: `not-${UNIFIED_GEMMA_ARCHITECTURE}` });
    await expect(detectModelType(tempDir)).resolves.toBe('qwen3');

    await writeConfig({ architectures: 'not-Qwen3Model' });
    await expect(detectModelType(tempDir)).resolves.toBe('qwen3');
  });

  it('applies Harrier architecture refinement to missing and null model_type defaults', async () => {
    await writeConfig({ architectures: ['Qwen3Model'] });
    await expect(detectModelType(tempDir)).resolves.toBe('harrier');

    await writeConfig({ model_type: null, architectures: ['Qwen3Model'] });
    await expect(detectModelType(tempDir)).resolves.toBe('harrier');
  });

  it('fails closed for an explicit non-string model_type without the authoritative Gemma architecture', async () => {
    await writeConfig({ model_type: 42, architectures: ['Qwen3Model'] });
    await expect(detectModelType(tempDir)).rejects.toThrow(`Unsupported model_type "42" in ${tempDir}/config.json`);
  });

  it.each([
    ['null root', 'null'],
    ['numeric root', '42'],
  ] as const)('fails closed when the config.json root is not an object (%s)', async (_label, rawJson) => {
    await writeFile(join(tempDir, 'config.json'), rawJson);
    await expect(detectModelType(tempDir)).rejects.toThrow(
      `Malformed config.json in ${tempDir}: root must be a JSON object`,
    );
  });

  it.each([
    ['numeric architectures', { architectures: 42 }],
    ['object architectures', { architectures: {} }],
  ] as const satisfies readonly (readonly [string, Readonly<Record<string, unknown>>])[])(
    'fails closed for %s instead of coercing to the qwen3 default',
    async (_label, config) => {
      await writeConfig({ ...config });
      await expect(detectModelType(tempDir)).rejects.toThrow(
        `Malformed config.json in ${tempDir}: "architectures" must be an array or a string`,
      );
    },
  );

  it('keeps the blessed null architectures leniency after malformed-config validation', async () => {
    await writeConfig({ model_type: 'lfm2', architectures: null });
    await expect(detectModelType(tempDir)).resolves.toBe('lfm2');
  });

  it.each(['internvl_chat', 'qianfan-ocr'] as const)(
    'preserves the %s loadSession rejection before loading native weights',
    async (modelType) => {
      await writeConfig({ model_type: modelType });
      await expect(loadSession(tempDir)).rejects.toThrow(
        'loadSession: Qianfan-OCR / InternVL session support lives in @mlx-node/vlm. Import QianfanOCRModel from @mlx-node/vlm and construct ChatSession(model) directly.',
      );
    },
  );

  it('preserves the Harrier loadSession rejection before loading native weights', async () => {
    await writeConfig({ model_type: 'harrier' });
    await expect(loadSession(tempDir)).rejects.toThrow(
      'loadSession: embedding models (Harrier) cannot be wrapped in a ChatSession',
    );
  });

  it.each([{ model_type: 'jina_reranker' }, { model_type: 'qwen3', architectures: ['JinaForRanking'] }])(
    'rejects rerank sessions before loading native weights: %j',
    async (config) => {
      // This directory intentionally has no weights or tokenizer. Reaching the
      // native loader would fail with a different error.
      await writeConfig(config);
      await expect(loadSession(tempDir)).rejects.toThrow(
        'loadSession: rerank models cannot be wrapped in a ChatSession; use loadReranker from @mlx-node/rerank.',
      );
    },
  );

  it('rejects draftModelPath for families without external draft support', async () => {
    await writeConfig({ model_type: 'qwen3' });
    await expect(loadModel(tempDir, { draftModelPath: '/tmp/draft' })).rejects.toThrow(
      `draftModelPath (speculative-decoding draft) is only supported by gemma4, muse_glimmer, qwen3_5, qwen3_5_moe, qwen4_exp, hy_v4_flash and inkling2 models; ${tempDir} has model_type "qwen3"`,
    );
  });

  it('forwards draftModelPath through the Gemma family descriptor', async () => {
    await writeConfig({ model_type: 'gemma4_text' });
    const loadedModel = { model: 'gemma4' };
    const loadSpy = vi.spyOn(Gemma4Model, 'load').mockResolvedValue(loadedModel as never);

    await expect(loadModel(tempDir, { draftModelPath: '/tmp/draft' })).resolves.toBe(loadedModel);
    expect(loadSpy).toHaveBeenCalledOnce();
    expect(loadSpy).toHaveBeenCalledWith(tempDir, { draftModelPath: '/tmp/draft' });
  });

  it('forwards draftModelPath through the dense Qwen3.5 family descriptor', async () => {
    await writeConfig({ model_type: 'qwen3_5' });
    const loadedModel = { model: 'qwen3_5' };
    const loadSpy = vi.spyOn(Qwen35Model, 'load').mockResolvedValue(loadedModel as never);

    await expect(loadModel(tempDir, { draftModelPath: '/tmp/dflash2' })).resolves.toBe(loadedModel);
    expect(loadSpy).toHaveBeenCalledOnce();
    expect(loadSpy).toHaveBeenCalledWith(tempDir, { draftModelPath: '/tmp/dflash2' });
  });

  it('auto-loads a Qwen draft unless discovery is disabled or an explicit path wins', async () => {
    await writeConfig({ model_type: 'qwen3_5' });
    const draft = join(tempDir, 'draft');
    await mkdir(draft);
    await writeFile(join(draft, 'config.json'), JSON.stringify({ architectures: ['DFlash2DraftModel'] }));
    await writeFile(join(draft, 'model.safetensors'), 'weights');
    const loadSpy = vi.spyOn(Qwen35Model, 'load').mockResolvedValue({} as never);
    await loadModel(tempDir);
    expect(loadSpy).toHaveBeenLastCalledWith(tempDir, { draftModelPath: draft });
    await loadSession(tempDir);
    expect(loadSpy).toHaveBeenLastCalledWith(tempDir, { draftModelPath: draft });
    await loadModel(tempDir, { autoLoadDraft: false });
    expect(loadSpy).toHaveBeenLastCalledWith(tempDir, null);
    await loadModel(tempDir, { draftModelPath: '/explicit/draft', autoLoadDraft: false });
    expect(loadSpy).toHaveBeenLastCalledWith(tempDir, { draftModelPath: '/explicit/draft' });
  });

  it('loads Muse-Glimmer through its streaming wrapper', async () => {
    await writeConfig({ model_type: 'muse_glimmer' });
    const loadedModel = { model: 'muse_glimmer' };
    const loadSpy = vi.spyOn(MuseGlimmerModel, 'load').mockResolvedValue(loadedModel as never);

    await expect(loadModel(tempDir)).resolves.toBe(loadedModel);
    expect(loadSpy).toHaveBeenCalledWith(
      tempDir,
      supportsAutomaticDFlash2('muse_glimmer') ? null : { autoLoadDraft: false },
    );
  });

  it('routes auto-discovered Muse-Glimmer companions through autoDraftModelPath while keeping explicit draftModelPath strict', async () => {
    const store = join(tempDir, 'muse-store');
    const targetDir = join(store, 'Muse-Glimmer-1.5-30B-INT4');
    const siblingDraft = join(store, 'Muse-Glimmer-1.5-30B-INT4-assistant');
    await mkdir(targetDir, { recursive: true });
    await mkdir(siblingDraft, { recursive: true });
    await writeFile(join(targetDir, 'config.json'), JSON.stringify({ model_type: 'muse_glimmer' }));
    await writeFile(join(siblingDraft, 'config.json'), JSON.stringify({ architectures: ['DFlash2DraftModel'] }));
    await writeFile(join(siblingDraft, 'model.safetensors'), 'weights');

    const loadSpy = vi.spyOn(MuseGlimmerModel, 'load').mockResolvedValue({} as never);
    const autoSupported = supportsAutomaticDFlash2('muse_glimmer');

    // Sibling -assistant companion goes through soft `autoDraftModelPath`, never strict `draftModelPath`.
    await loadModel(targetDir);
    expect(loadSpy).toHaveBeenLastCalledWith(
      targetDir,
      autoSupported ? { autoDraftModelPath: siblingDraft } : { autoLoadDraft: false },
    );
    await loadSession(targetDir);
    expect(loadSpy).toHaveBeenLastCalledWith(
      targetDir,
      autoSupported ? { autoDraftModelPath: siblingDraft } : { autoLoadDraft: false },
    );

    // Colocated `draft/` takes precedence over sibling, still via soft `autoDraftModelPath`.
    const colocatedDraft = join(targetDir, 'draft');
    await mkdir(colocatedDraft);
    await writeFile(join(colocatedDraft, 'config.json'), JSON.stringify({ architectures: ['DFlash2DraftModel'] }));
    await writeFile(join(colocatedDraft, 'model.safetensors'), 'weights');
    await loadModel(targetDir);
    expect(loadSpy).toHaveBeenLastCalledWith(
      targetDir,
      autoSupported ? { autoDraftModelPath: colocatedDraft } : { autoLoadDraft: false },
    );

    // Opting out disables auto-discovery and passes `autoLoadDraft: false`.
    await loadModel(targetDir, { autoLoadDraft: false });
    expect(loadSpy).toHaveBeenLastCalledWith(targetDir, { autoLoadDraft: false });

    // Caller-supplied `autoDraftModelPath` stays soft and is not promoted to `draftModelPath`.
    await loadModel(targetDir, { autoDraftModelPath: '/custom/auto-draft' });
    expect(loadSpy).toHaveBeenLastCalledWith(
      targetDir,
      autoSupported
        ? { autoDraftModelPath: '/custom/auto-draft' }
        : { autoDraftModelPath: '/custom/auto-draft', autoLoadDraft: false },
    );

    // Explicit caller `draftModelPath` stays strict in `draftModelPath` even with `autoLoadDraft: false`.
    await loadModel(targetDir, { draftModelPath: '/explicit/draft', autoLoadDraft: false });
    expect(loadSpy).toHaveBeenLastCalledWith(targetDir, {
      draftModelPath: '/explicit/draft',
      autoLoadDraft: false,
    });
  });

  it('forwards draftModelPath and load options through the Hy4-flash family descriptor', async () => {
    await writeConfig({ model_type: 'hy_v4_flash' });
    const loadedModel = { model: 'hy_v4_flash' };
    const loadSpy = vi.spyOn(HyV4FlashModel, 'load').mockResolvedValue(loadedModel as never);

    await expect(
      loadModel(tempDir, { draftModelPath: '/tmp/hy4-flash-dfly2-b6', maxContextTokens: 131_072, cacheDisk: 'auto' }),
    ).resolves.toBe(loadedModel);
    expect(loadSpy).toHaveBeenCalledOnce();
    expect(loadSpy).toHaveBeenCalledWith(tempDir, {
      draftModelPath: '/tmp/hy4-flash-dfly2-b6',
      maxContextTokens: 131_072,
      cacheDisk: 'auto',
    });
  });

  it('forwards draftModelPath and load options through the Inkling2 family descriptor', async () => {
    await writeConfig({ model_type: 'inkling2_loop' });
    const loadedModel = { model: 'inkling2' };
    const loadSpy = vi.spyOn(Inkling2Model, 'load').mockResolvedValue(loadedModel as never);

    await expect(
      loadModel(tempDir, { draftModelPath: '/tmp/dspark.gguf', kvFormat: 'int8', cacheDisk: 'auto' }),
    ).resolves.toBe(loadedModel);
    expect(loadSpy).toHaveBeenCalledOnce();
    expect(loadSpy).toHaveBeenCalledWith(tempDir, {
      draftModelPath: '/tmp/dspark.gguf',
      kvFormat: 'int8',
      cacheDisk: 'auto',
    });
  });

  it.each([
    [
      'missing model_type + Inkling2LoopForConditionalGeneration',
      { architectures: ['Inkling2LoopForConditionalGeneration'] },
    ],
    ['missing model_type + Inkling2ForConditionalGeneration', { architectures: ['Inkling2ForConditionalGeneration'] }],
    ['missing model_type + Inkling2LoopForCausalLM', { architectures: ['Inkling2LoopForCausalLM'] }],
    ['missing model_type + Inkling2ForCausalLM', { architectures: ['Inkling2ForCausalLM'] }],
    [
      'null model_type + text_config.model_type inkling2_loop_text',
      { model_type: null, text_config: { model_type: 'inkling2_loop_text' } },
    ],
    ['missing model_type + text_config.model_type inkling2_text', { text_config: { model_type: 'inkling2_text' } }],
    [
      'wrapper inkling2_vl + architectures',
      { model_type: 'inkling2_vl', architectures: ['Inkling2LoopForConditionalGeneration'] },
    ],
    [
      'wrapper inkling2_vl + text_config.model_type',
      { model_type: 'inkling2_vl', text_config: { model_type: 'inkling2_loop_text' } },
    ],
  ] as const)('detects Inkling2 via architecture probe and text_config (%s)', async (_label, config) => {
    await writeConfig({ ...config });
    await expect(detectModelType(tempDir)).resolves.toBe('inkling2');
  });

  it('keeps fail-closed rejection for explicit non-inkling model_type even with inkling text_config', async () => {
    await writeConfig({ model_type: 'llama', text_config: { model_type: 'inkling2_loop_text' } });
    await expect(detectModelType(tempDir)).rejects.toThrow(`Unsupported model_type "llama" in ${tempDir}/config.json`);

    await writeConfig({ model_type: 42, text_config: { model_type: 'inkling2_loop_text' } });
    await expect(detectModelType(tempDir)).rejects.toThrow(`Unsupported model_type "42" in ${tempDir}/config.json`);
  });

  it('defines valid reasoningEfforts for every chat family and omits them for non-generative or unknown families', () => {
    const allowedValues = new Set(['none', 'low', 'medium', 'high', 'xhigh', 'max']);

    for (const familyId of CHAT_FAMILY_IDS) {
      const efforts = reasoningEffortsFor(familyId);
      expect(efforts, familyId).toBeDefined();
      expect(efforts!.length, familyId).toBeGreaterThanOrEqual(2);
      const values = efforts!.map((option) => option.value);
      expect(new Set(values).size, familyId).toBe(values.length);
      for (const option of efforts!) {
        expect(allowedValues.has(option.value), `${familyId}:${option.value}`).toBe(true);
        expect(option.label.length, `${familyId}:${option.value}`).toBeGreaterThan(0);
      }
      const defaults = efforts!.filter((option) => option.default === true);
      expect(defaults, `${familyId} must mark exactly one default effort`).toHaveLength(1);
    }

    for (const familyId of NON_GENERATIVE_FAMILY_IDS) {
      expect(reasoningEffortsFor(familyId), familyId).toBeUndefined();
    }
    expect(reasoningEffortsFor('unknown_family')).toBeUndefined();
    expect(reasoningEffortsFor('')).toBeUndefined();

    // Qwen3.5/3.6 defaults to binary [Off, High]; only Qwen3.8 templates unlock 5-level efforts.
    expect(reasoningEffortsFor('qwen3_5')).toEqual([
      { value: 'none', label: 'Off' },
      { value: 'high', label: 'High', default: true },
    ]);
    expect(
      reasoningEffortsFor('qwen3_5', {
        chatTemplate: '{%- if enable_thinking is false -%}<think>\n\n</think>{%- endif -%}',
      }),
    ).toEqual([
      { value: 'none', label: 'Off' },
      { value: 'high', label: 'High', default: true },
    ]);
    expect(
      reasoningEffortsFor('qwen3_5', {
        chatTemplate: "{%- set resolved_reasoning_effort = reasoning_effort|default('xhigh') -%}",
      }),
    ).toEqual([
      { value: 'none', label: 'Off' },
      { value: 'low', label: 'Low' },
      { value: 'medium', label: 'Medium' },
      { value: 'high', label: 'High', default: true },
      { value: 'xhigh', label: 'X-High' },
    ]);

    // Qwen4-35B-A3B under qwen4_exp advertises 4-level efforts (High default);
    // Qwen3.8-Flash-Next keeps 5-level efforts (X-High default).
    expect(reasoningEffortsFor('qwen4_exp')).toEqual([
      { value: 'none', label: 'Off' },
      { value: 'low', label: 'Low' },
      { value: 'medium', label: 'Medium' },
      { value: 'high', label: 'High' },
      { value: 'xhigh', label: 'X-High', default: true },
    ]);
    expect(
      reasoningEffortsFor('qwen4_exp', {
        chatTemplate: "{%- if reasoning_effort not in ('xhigh', 'high', 'low', 'off') -%}{%- endif -%}",
      }),
    ).toEqual([
      { value: 'none', label: 'Off' },
      { value: 'low', label: 'Low' },
      { value: 'high', label: 'High', default: true },
      { value: 'xhigh', label: 'X-High' },
    ]);
  });

  it('detects Qwen4MoeForConditionalGeneration and Qwen4MoeForCausalLM architectures as qwen4_exp', async () => {
    for (const arch of ['Qwen4MoeForConditionalGeneration', 'Qwen4MoeForCausalLM']) {
      await writeConfig({ architectures: [arch] });
      await expect(detectModelType(tempDir)).resolves.toBe('qwen4_exp');
    }
  });

  it('detects FishOmniModel Thinker checkpoints and loads through FishOmniModel wrapper', async () => {
    await writeConfig({ architectures: ['FishOmniModel'] });
    await expect(detectModelType(tempDir)).resolves.toBe('fish_omni');

    await writeConfig({ model_type: null, architectures: ['FishOmniModel'] });
    await expect(detectModelType(tempDir)).resolves.toBe('fish_omni');

    await writeConfig({ model_type: 'fish_omni', audio_decoder_config: null, architectures: ['FishOmniModel'] });
    await expect(detectModelType(tempDir)).resolves.toBe('fish_omni');

    const loadedModel = { model: 'fish_omni' };
    const loadSpy = vi.spyOn(FishOmniModel, 'load').mockResolvedValue(loadedModel as never);
    await expect(loadModel(tempDir)).resolves.toBe(loadedModel);
    expect(loadSpy).toHaveBeenCalledWith(tempDir);
  });

  it('rejects Drama 3 fish_omni checkpoints that define a non-null audio_decoder_config', async () => {
    await writeConfig({
      model_type: 'fish_omni',
      architectures: ['FishOmniModel'],
      audio_decoder_config: {},
    });
    await expect(detectModelType(tempDir)).rejects.toThrow(
      `Unsupported model_type "fish_omni" in ${tempDir}/config.json`,
    );

    await writeConfig({
      model_type: 'fish_omni',
      audio_decoder_config: { hidden_size: 1024 },
    });
    await expect(detectModelType(tempDir)).rejects.toThrow(
      `Unsupported model_type "fish_omni" in ${tempDir}/config.json`,
    );
  });

  it('detects NemoChonk via architectures and raw Mistral params.json (without config.json) and forwards load options', async () => {
    for (const arch of ['MistralLarge5ForCausalLM', 'MistralLarge5ForConditionalGeneration']) {
      await writeConfig({ architectures: [arch] });
      await expect(detectModelType(tempDir)).resolves.toBe('nemochonk');
    }

    const paramsOnlyDir = join(tempDir, 'nemochonk-params-only');
    await mkdir(paramsOnlyDir, { recursive: true });
    const mistralParams = {
      dim: 3072,
      n_layers: 72,
      head_dim: 256,
      hidden_dim: 12288,
      n_heads: 16,
      n_kv_heads: 1,
      vocab_size: 262144,
      max_position_embeddings: 1048576,
      hybrid_layer_pattern: 'M-M*E',
      gdp: { n_qk_heads: 24, n_v_heads: 24, qk_head_dim: 128, v_head_dim: 64 },
      vision_encoder: { hidden_size: 2048, patch_size: 14, spatial_merge_size: 2, max_image_size: 1540 },
    };
    await writeFile(join(paramsOnlyDir, 'params.json'), JSON.stringify(mistralParams));
    await writeFile(join(paramsOnlyDir, 'tekken.json'), '{}');

    expect(matchFamily(paramsOnlyDir, mistralParams)).toBe('nemochonk');
    await expect(detectModelType(paramsOnlyDir)).resolves.toBe('nemochonk');

    const loadedModel = { model: 'nemochonk' };
    const loadSpy = vi.spyOn(NemoChonkModel, 'load').mockResolvedValue(loadedModel as never);
    await expect(
      loadModel(paramsOnlyDir, {
        kvFormat: 'int8',
        maxMemoryBytes: 64_000_000_000,
        maxContextTokens: 262_144,
        cacheDisk: 'auto',
        cacheDir: '/tmp/nemochonk-cache',
      }),
    ).resolves.toBe(loadedModel);
    expect(loadSpy).toHaveBeenCalledWith(paramsOnlyDir, {
      kvFormat: 'int8',
      maxMemoryBytes: 64_000_000_000,
      maxContextTokens: 262_144,
      cacheDisk: 'auto',
      cacheDir: '/tmp/nemochonk-cache',
    });

    await expect(loadModel(paramsOnlyDir, { draftModelPath: '/tmp/draft' })).rejects.toThrow(
      `draftModelPath (speculative-decoding draft) is only supported by gemma4, muse_glimmer, qwen3_5, qwen3_5_moe, qwen4_exp, hy_v4_flash and inkling2 models; ${paramsOnlyDir} has model_type "nemochonk"`,
    );

    const nonNemochonkParamsDir = join(tempDir, 'generic-params-only');
    await mkdir(nonNemochonkParamsDir, { recursive: true });
    await writeFile(join(nonNemochonkParamsDir, 'params.json'), JSON.stringify({ dim: 4096, n_layers: 32 }));
    await expect(detectModelType(nonNemochonkParamsDir)).rejects.toThrow(
      `Unsupported model_type "<missing>" in ${nonNemochonkParamsDir}/config.json`,
    );

    const localCheckpoint = '/Volumes/P4510/.cache/models/mistralai-nemochonk-nano-95b-a7b-preview';
    if (existsSync(join(localCheckpoint, 'params.json'))) {
      await expect(detectModelType(localCheckpoint)).resolves.toBe('nemochonk');
    }
  });
});
