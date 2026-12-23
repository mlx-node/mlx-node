/**
 * Native half of the family registry: one loader binding per
 * `MODEL_FAMILY_DATA` row, plus `detectModelType` (filesystem + GGUF).
 */

import {
  DeepseekV41Model as NativeDeepseekV41Model,
  FishOmniModel as NativeFishOmniModel,
  Gemma4Model as NativeGemma4Model,
  getRuntimeCapabilities,
  ggufArchitecture,
  HarrierModel,
  HyV4FlashModel as NativeHyV4FlashModel,
  Inkling2Model as NativeInkling2Model,
  JinaRerankerModel,
  XlmRobertaRerankerModel,
  K2HorizonModel as NativeK2HorizonModel,
  Lfm2Model as NativeLfm2Model,
  MuseGlimmerModel as NativeMuseGlimmerModel,
  NemoChonkModel as NativeNemoChonkModel,
  NemotronHModel as NativeNemotronHModel,
  QianfanOCRModel,
  Qwen3Model as NativeQwen3Model,
  Qwen3MoeModel as NativeQwen3MoeModel,
  Qwen35Model as NativeQwen35Model,
  Qwen35MoeModel as NativeQwen35MoeModel,
  Qwen4ExpModel as NativeQwen4ExpModel,
  type HyV4FlashLoadOptions,
  type Inkling2LoadOptions,
  type MuseGlimmerLoadOptions,
  type Qwen4ExpLoadOptions,
} from '@mlx-node/core';

import { ChatSession, type SessionCapableModel } from '../chat-session.js';
import { ClairicModel } from '../clairic.js';
import { ClefModel } from '../clef.js';
import { findDFlash2Draft } from '../draft-companion.js';
import {
  familyDataFor,
  filterFamilyLoadOptions,
  validateFamilyLoadOptions,
  type FamilyLoadOptions,
  type LoadModelOptions,
  type ModelType,
  type TrainableFamilyId,
} from '../family-data.js';
import { detectModelType as detectLocalModelType } from '../model-detection.js';
import {
  DeepseekV41Model,
  FishOmniModel,
  Gemma4Model,
  HyV4FlashModel,
  Inkling2Model,
  K2HorizonModel,
  Lfm2Model,
  MuseGlimmerModel,
  NemoChonkModel,
  NemotronHModel,
  Qwen3Model,
  Qwen3MoeModel,
  Qwen35Model,
  Qwen35MoeModel,
  Qwen4ExpModel,
} from '../stream.js';

export type { LoadModelOptions } from '../family-data.js';

/** Capability-gated native load options for `modelType`, or `null` when none is set. */
function nativeLoadOptions<Id extends ModelType>(
  modelType: Id,
  options: LoadModelOptions | undefined,
): FamilyLoadOptions<Id> | null {
  const filtered = filterFamilyLoadOptions(modelType, options);
  return Object.keys(filtered).length === 0 ? null : filtered;
}

type NativeModelClass = abstract new (...args: never[]) => object;

interface LoaderBinding {
  readonly load: (modelPath: string, options?: LoadModelOptions) => Promise<unknown>;
  /**
   * Native `@mlx-node/core` class behind this family. The public
   * `LoadableModel` / `TrainableModel` unions derive from these classes —
   * NOT from the streaming-wrapper types the loaders return — so native
   * instances stay assignable and trainers can pass them directly to the
   * Rust engine factory methods without type conflicts. Loaded wrapper
   * instances are runtime subclasses of their native class, so
   * `instanceof` narrowing against these classes still works on
   * `loadModel` results.
   */
  readonly nativeModelClass: NativeModelClass;
}

/**
 * Native half of the family registry: one loader + native class per
 * `MODEL_FAMILY_DATA` row (the native-free half in `../family-data.ts`).
 * `satisfies Record<ModelType, LoaderBinding>` makes the zip exhaustive both
 * ways — a data row without a binding, or a binding without a row, fails to
 * compile.
 */
function narrowNonFp8KvFormat<T extends { kvFormat?: 'fp8' | 'int8' | 'bf16' }>(
  family: string,
  opts: T | null,
): (Omit<T, 'kvFormat'> & { kvFormat?: 'int8' | 'bf16' }) | null {
  if (opts == null) return null;
  if (opts.kvFormat === 'fp8') {
    throw new Error(`${family} does not support kvFormat="fp8"; expected "int8" or "bf16"`);
  }
  return opts as Omit<T, 'kvFormat'> & { kvFormat?: 'int8' | 'bf16' };
}

const LOADER_BINDINGS = {
  xlm_roberta_reranker: {
    load: (path: string) => XlmRobertaRerankerModel.load(path),
    nativeModelClass: XlmRobertaRerankerModel,
  },
  jina_reranker: { load: (path: string) => JinaRerankerModel.load(path), nativeModelClass: JinaRerankerModel },
  clef: { load: (path: string) => ClefModel.load(path), nativeModelClass: ClefModel },
  clairic: { load: (path: string) => ClairicModel.load(path), nativeModelClass: ClairicModel },
  gemma4: {
    load: (modelPath: string, options?: LoadModelOptions) =>
      Gemma4Model.load(modelPath, nativeLoadOptions('gemma4', options)),
    nativeModelClass: NativeGemma4Model,
  },
  muse_glimmer: {
    load: (modelPath: string, options?: LoadModelOptions) => {
      const base = narrowNonFp8KvFormat('muse_glimmer', filterFamilyLoadOptions('muse_glimmer', options)) ?? {};
      const filtered: MuseGlimmerLoadOptions = {
        ...base,
        ...(options?.autoDraftModelPath !== undefined ? { autoDraftModelPath: options.autoDraftModelPath } : {}),
        ...(options?.autoLoadDraft !== undefined ? { autoLoadDraft: options.autoLoadDraft } : {}),
      };
      return MuseGlimmerModel.load(modelPath, Object.keys(filtered).length === 0 ? null : filtered);
    },
    nativeModelClass: NativeMuseGlimmerModel,
  },
  harrier: {
    load: (modelPath: string) => HarrierModel.load(modelPath),
    nativeModelClass: HarrierModel,
  },
  qwen3: {
    load: (modelPath: string) => Qwen3Model.load(modelPath),
    nativeModelClass: NativeQwen3Model,
  },
  qwen3_moe: {
    load: (modelPath: string) => Qwen3MoeModel.load(modelPath),
    nativeModelClass: NativeQwen3MoeModel,
  },
  qwen3_5: {
    load: (modelPath: string, options?: LoadModelOptions) =>
      Qwen35Model.load(modelPath, narrowNonFp8KvFormat('qwen3_5', nativeLoadOptions('qwen3_5', options))),
    nativeModelClass: NativeQwen35Model,
  },
  qwen3_5_moe: {
    load: (modelPath: string, options?: LoadModelOptions) =>
      Qwen35MoeModel.load(modelPath, narrowNonFp8KvFormat('qwen3_5_moe', nativeLoadOptions('qwen3_5_moe', options))),
    nativeModelClass: NativeQwen35MoeModel,
  },
  qwen4_exp: {
    load: (modelPath: string, options?: LoadModelOptions) => {
      const base = narrowNonFp8KvFormat('qwen4_exp', filterFamilyLoadOptions('qwen4_exp', options)) ?? {};
      const filtered: Qwen4ExpLoadOptions = {
        ...base,
        ...(options?.autoDraftModelPath !== undefined ? { autoDraftModelPath: options.autoDraftModelPath } : {}),
        ...(options?.autoLoadDraft !== undefined ? { autoLoadDraft: options.autoLoadDraft } : {}),
      };
      return Qwen4ExpModel.load(modelPath, Object.keys(filtered).length === 0 ? null : filtered);
    },
    nativeModelClass: NativeQwen4ExpModel,
  },
  deepseek_v41: {
    load: (modelPath: string) => DeepseekV41Model.load(modelPath),
    nativeModelClass: NativeDeepseekV41Model,
  },
  hy_v4_flash: {
    load: (modelPath: string, options?: LoadModelOptions) => {
      const filtered: HyV4FlashLoadOptions = {
        ...filterFamilyLoadOptions('hy_v4_flash', options),
        ...(options?.autoDraftModelPath !== undefined ? { autoDraftModelPath: options.autoDraftModelPath } : {}),
        ...(options?.autoLoadDraft !== undefined ? { autoLoadDraft: options.autoLoadDraft } : {}),
      };
      return HyV4FlashModel.load(modelPath, Object.keys(filtered).length === 0 ? null : filtered);
    },
    nativeModelClass: NativeHyV4FlashModel,
  },
  inkling2: {
    load: (modelPath: string, options?: LoadModelOptions) => {
      const base = narrowNonFp8KvFormat('inkling2', filterFamilyLoadOptions('inkling2', options)) ?? {};
      const filtered: Inkling2LoadOptions = {
        ...base,
        ...(options?.autoDraftModelPath !== undefined ? { autoDraftModelPath: options.autoDraftModelPath } : {}),
        ...(options?.autoLoadDraft !== undefined ? { autoLoadDraft: options.autoLoadDraft } : {}),
      };
      return Inkling2Model.load(modelPath, Object.keys(filtered).length === 0 ? null : filtered);
    },
    nativeModelClass: NativeInkling2Model,
  },
  nemochonk: {
    load: (modelPath: string, options?: LoadModelOptions) =>
      NemoChonkModel.load(modelPath, nativeLoadOptions('nemochonk', options)),
    nativeModelClass: NativeNemoChonkModel,
  },
  lfm2: {
    load: (modelPath: string) => Lfm2Model.load(modelPath),
    nativeModelClass: NativeLfm2Model,
  },
  lfm2_moe: {
    load: (modelPath: string) => Lfm2Model.load(modelPath),
    nativeModelClass: NativeLfm2Model,
  },
  nemotron_h: {
    load: (modelPath: string) => NemotronHModel.load(modelPath),
    nativeModelClass: NativeNemotronHModel,
  },
  k2_horizon: {
    load: (modelPath: string) => K2HorizonModel.load(modelPath),
    nativeModelClass: NativeK2HorizonModel,
  },
  fish_omni: {
    load: (modelPath: string) => FishOmniModel.load(modelPath),
    nativeModelClass: NativeFishOmniModel,
  },
  internvl_chat: {
    load: (modelPath: string) => QianfanOCRModel.load(modelPath),
    nativeModelClass: QianfanOCRModel,
  },
  'qianfan-ocr': {
    load: (modelPath: string) => QianfanOCRModel.load(modelPath),
    nativeModelClass: QianfanOCRModel,
  },
} as const satisfies Record<ModelType, LoaderBinding>;

type LoaderBindings = typeof LOADER_BINDINGS;

/**
 * Union of the native `@mlx-node/core` model classes across every registered
 * family — the public contract of {@link loadModel}. At runtime the chat
 * families resolve to streaming-wrapper subclasses of these classes
 * (AsyncGenerator `chatStream*` overrides), but the public type names the
 * native classes so downstream code can pass instances directly to Rust
 * engine factory methods without type conflicts.
 */
export type LoadableModel = InstanceType<LoaderBindings[ModelType]['nativeModelClass']>;

/**
 * Union accepted by trainer APIs: registered wrapper results plus their native
 * FFI instances. Both sides derive from the same trainable family ids.
 */
export type TrainableModel =
  | Awaited<ReturnType<LoaderBindings[TrainableFamilyId]['load']>>
  | InstanceType<LoaderBindings[TrainableFamilyId]['nativeModelClass']>;

function requireFamilyData(modelType: ModelType) {
  const family = familyDataFor(modelType);
  if (family === undefined) {
    throw new Error(`Internal error: missing model family descriptor for "${modelType}"`);
  }
  return family;
}

/**
 * Whether automatic draft companion discovery is supported for `modelType` on
 * the active native backend (Metal supports dense, MoE, Inkling2,
 * Qwen3.8-Flash-Next, Hy4-flash DFly2-B6, and Muse-Glimmer; CUDA supports
 * dense Qwen3.5/Qwen3.8, Inkling2, Qwen3.8-Flash-Next, Hy4-flash DFly2-B6,
 * and Muse-Glimmer; CPU disables auto-draft).
 */
export function supportsAutomaticDFlash2(modelType: ModelType): boolean {
  const caps = getRuntimeCapabilities();
  if (modelType === 'qwen3_5') return caps.supportsDenseDflash2;
  if (modelType === 'qwen3_5_moe') return caps.supportsMoeDflash2;
  if (modelType === 'inkling2') return caps.backend === 'metal' || caps.backend === 'cuda';
  if (modelType === 'hy_v4_flash') return caps.backend === 'metal' || caps.backend === 'cuda';
  if (modelType === 'qwen4_exp') return caps.backend === 'metal' || caps.backend === 'cuda';
  if (modelType === 'muse_glimmer') return caps.backend === 'metal' || caps.backend === 'cuda';
  return caps.backend === 'metal';
}

/**
 * Dispatch a load through the registry, validating draft-capable families.
 * `draftModelPath` reaches gemma4, muse_glimmer, qwen3_5, qwen3_5_moe,
 * qwen4_exp, hy_v4_flash, and inkling2; every other family rejects it loudly
 * instead of silently ignoring speculative-decode intent.
 */
function dispatchLoad(
  modelType: ModelType,
  modelPath: string,
  options: LoadModelOptions | undefined,
): Promise<unknown> {
  validateFamilyLoadOptions(modelType, modelPath, options);
  const binding: LoaderBinding = LOADER_BINDINGS[modelType];
  // Inkling2 (`draft/`, `inkling-2-mini-dflash2/`, bundled DSpark), Hy4-flash
  // (`draft/`, `hy4-flash-dfly2-b6/`), and Qwen3.8-Flash-Next (`qwen4_exp`:
  // `draft/`, `qwen3.8-flash-next-dflash2/`) discover colocated/sibling
  // companions natively with soft fallback on incompatible drafts or residency
  // limits; forwarding an automatic local pick as `draftModelPath` would elevate
  // it to an explicit draft whose failure aborts startup. Instead honor explicit
  // `draftModelPath` directly and propagate `autoLoadDraft: false` when opted
  // out or unsupported on the active backend.
  if (modelType === 'inkling2' || modelType === 'hy_v4_flash' || modelType === 'qwen4_exp') {
    if (options?.draftModelPath !== undefined) {
      return binding.load(modelPath, options);
    }
    const disableAuto = options?.autoLoadDraft === false || !supportsAutomaticDFlash2(modelType);
    return binding.load(modelPath, disableAuto ? { ...options, autoLoadDraft: false } : options);
  }
  // Muse-Glimmer supports variant-matched `-assistant` companions and colocated
  // `draft/` directories with soft fallback to AR inside native `load`. Keep
  // explicit `draftModelPath` strict, propagate `autoLoadDraft: false` when
  // opted out or unsupported on the active backend, and route auto-discovered
  // companions through `autoDraftModelPath` so corrupt/incompatible or OOM
  // companions never crash model startup.
  if (modelType === 'muse_glimmer') {
    if (options?.draftModelPath !== undefined) {
      return binding.load(modelPath, options);
    }
    const disableAuto = options?.autoLoadDraft === false || !supportsAutomaticDFlash2(modelType);
    if (disableAuto) {
      return binding.load(modelPath, { ...options, autoLoadDraft: false });
    }
    const autoDraftModelPath = options?.autoDraftModelPath ?? findDFlash2Draft(modelPath, modelType);
    return binding.load(modelPath, autoDraftModelPath === undefined ? options : { ...options, autoDraftModelPath });
  }
  // Automatic DFlash2 verification follows the active backend's native capabilities.
  // Explicit drafts always retain native validation.
  const automaticDraft =
    options?.autoLoadDraft === false || !supportsAutomaticDFlash2(modelType)
      ? undefined
      : findDFlash2Draft(modelPath, modelType);
  const draftModelPath = options?.draftModelPath ?? automaticDraft;
  return binding.load(modelPath, draftModelPath === undefined ? options : { ...options, draftModelPath });
}

/**
 * Load a model from disk, auto-detecting architecture from config.json.
 *
 * Supports both language models (Qwen3, Qwen3.5) and vision-language models
 * (Qianfan-OCR / InternVL). Use `instanceof` to narrow the returned type.
 *
 * `options.draftModelPath` attaches an external draft checkpoint for
 * speculative decoding — gemma4, qwen3_5, qwen3_5_moe, qwen4_exp,
 * hy_v4_flash, and inkling2; every other family rejects it.
 * Without the option, Gemma4 loads `<modelPath>/draft/` automatically when
 * that embedded checkpoint is present.
 * Qwen also discovers `draft/` or a shared `qwen3.8-27b-dflash2` directory
 * beside a Qwen3.8-27B target, or `qwen3.6-35b-a3b-dflash2` beside a
 * Qwen3.6-35B-A3B target. Inkling2, Hy4-flash, and Qwen3.8-Flash-Next
 * (`qwen4_exp`) discover colocated `draft/` or their shared companion
 * (`inkling-2-mini-dflash2` / `hy4-flash-dfly2-b6` /
 * `qwen3.8-flash-next-dflash2`) natively with soft fallback. Set
 * `autoLoadDraft: false` to disable discovery.
 */
export async function loadModel(modelPath: string, options?: LoadModelOptions): Promise<LoadableModel> {
  const modelType = await detectModelType(modelPath);
  return dispatchLoad(modelType, modelPath, options) as Promise<LoadableModel>;
}

/**
 * Load a model and wrap it in a {@link ChatSession} for multi-turn chat.
 *
 * Convenience around `loadModel()` + `new ChatSession(model)` for the
 * common case where a caller just wants an ergonomic session handle.
 *
 * Rejects models that cannot be driven by a `ChatSession`:
 *   - Embedding models (`HarrierModel`) have no chat surface.
 *   - Rerank models use `loadReranker` from `@mlx-node/rerank`.
 *   - The native `QianfanOCRModel` exposes callback-based streaming
 *     methods that do not structurally satisfy `SessionCapableModel`'s
 *     `AsyncGenerator` overloads. The VLM AsyncGenerator wrapper lives
 *     in `@mlx-node/vlm` (importing it here would create a circular
 *     package dependency), so callers who want a Qianfan-OCR session
 *     must import `QianfanOCRModel` from `@mlx-node/vlm` and construct
 *     `new ChatSession(model)` directly.
 *
 * `options.draftModelPath` attaches an external draft checkpoint for
 * speculative decoding — gemma4, qwen3_5, qwen3_5_moe, qwen4_exp,
 * hy_v4_flash, and inkling2; every other family rejects it.
 * Without the option, Gemma4 loads `<modelPath>/draft/` automatically when
 * that embedded checkpoint is present.
 * Qwen, Inkling2, and Hy4-flash use the same companion discovery as
 * `loadModel()` unless `autoLoadDraft: false` is passed.
 * The resulting session auto-enables the speculative path when the model
 * reports `hasMtpWeights()` AND does not opt out of the auto-default; pass
 * `enableMtp: false` per call to suppress it, or `enableMtp: true` to force
 * it on a family that opts out. NemotronH opts out (`mtpAutoEnabled()`
 * returns false) because forcing MTP moves the turn into the exclusive lane
 * and out of continuous batching; see `ChatSession.mtpAutoDefaultAllowed`.
 */
export async function loadSession(
  modelPath: string,
  options?: LoadModelOptions,
): Promise<ChatSession<SessionCapableModel>> {
  const modelType = await detectModelType(modelPath);
  const kind = requireFamilyData(modelType).kind;
  if (kind === 'embedding') {
    throw new Error('loadSession: embedding models (Harrier) cannot be wrapped in a ChatSession');
  }
  if (kind === 'rerank') {
    throw new Error(
      'loadSession: rerank models cannot be wrapped in a ChatSession; use loadReranker from @mlx-node/rerank.',
    );
  }
  if (kind === 'vlm') {
    throw new Error(
      'loadSession: Qianfan-OCR / InternVL session support lives in @mlx-node/vlm. Import QianfanOCRModel from @mlx-node/vlm and construct ChatSession(model) directly.',
    );
  }
  const m = await dispatchLoad(modelType, modelPath, options);
  return new ChatSession(m as unknown as SessionCapableModel);
}

export async function detectModelType(modelPath: string): Promise<ModelType> {
  return detectLocalModelType(modelPath, ggufArchitecture);
}
