/// <reference types="node" />

import { existsSync } from 'node:fs';
import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises';
import { homedir, tmpdir } from 'node:os';
import { join } from 'node:path';

import {
  DeepseekV41Model,
  detectModelType,
  HyV4FlashModel,
  Inkling2Model,
  loadModel,
  MuseGlimmerModel,
  Qwen3Model,
  Qwen3MoeModel,
  Qwen35Model,
  Qwen35MoeModel,
  Qwen4ExpModel,
  supportsAutomaticDFlash2,
} from '@mlx-node/lm';
import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

const cleanups: Array<() => Promise<void>> = [];

afterEach(async () => {
  vi.restoreAllMocks();
  while (cleanups.length > 0) await cleanups.pop()!();
});

function u32(value: number): Buffer {
  const buffer = Buffer.alloc(4);
  buffer.writeUInt32LE(value);
  return buffer;
}

function u64(value: number): Buffer {
  const buffer = Buffer.alloc(8);
  buffer.writeBigUInt64LE(BigInt(value));
  return buffer;
}

function ggufString(value: string): Buffer {
  const bytes = Buffer.from(value, 'utf8');
  return Buffer.concat([u64(bytes.length), bytes]);
}

function minimalGguf(architecture: string): Buffer {
  return Buffer.concat([
    Buffer.from('GGUF'),
    u32(3), // GGUF version
    u64(0), // tensor count
    u64(1), // metadata count
    ggufString('general.architecture'),
    u32(8), // GGUF_TYPE_STRING
    ggufString(architecture),
  ]);
}

async function writeStandaloneGguf(architecture: string): Promise<{ root: string; modelPath: string }> {
  const root = await mkdtemp(join(tmpdir(), 'mlx-model-loader-gguf-'));
  cleanups.push(() => rm(root, { recursive: true, force: true }));
  const modelPath = join(root, 'model.gguf');
  await writeFile(modelPath, minimalGguf(architecture));
  return { root, modelPath };
}

describe('standalone GGUF model detection', () => {
  it('passes an explicit Qwen4 auxiliary checkpoint to the native loader', async () => {
    const { modelPath } = await writeStandaloneGguf('qwen4exp');
    const expected = {} as Qwen4ExpModel;
    const loader = vi.spyOn(Qwen4ExpModel, 'load').mockResolvedValue(expected);
    expect(await loadModel(modelPath, { auxiliaryModelPath: '/matching/hf', autoLoadDraft: false })).toBe(expected);
    expect(loader).toHaveBeenCalledWith(modelPath, { auxiliaryModelPath: '/matching/hf', autoLoadDraft: false });
  });

  // Mutation: drop `draftModelPath` from `qwen4ExpLoadOptions` → red.
  // Mutation: drop `acceptsDraftModel` from the qwen4_exp row → red (rejected).
  it('passes a Flash Next draft to the native loader; automatic loads delegate softly to native discovery', async () => {
    const { modelPath } = await writeStandaloneGguf('qwen4exp');
    const loader = vi.spyOn(Qwen4ExpModel, 'load').mockResolvedValue({} as Qwen4ExpModel);
    const autoSupported = supportsAutomaticDFlash2('qwen4_exp');
    await loadModel(modelPath, { draftModelPath: '/flash-next-draft' });
    expect(loader).toHaveBeenLastCalledWith(modelPath, { draftModelPath: '/flash-next-draft' });
    await loadModel(modelPath);
    expect(loader).toHaveBeenLastCalledWith(modelPath, autoSupported ? null : { autoLoadDraft: false });
  });

  it('keeps Flash Next DFlash2 auto-discovery soft, honors autoLoadDraft:false, and forwards autoDraftModelPath', async () => {
    const { root, modelPath } = await writeStandaloneGguf('qwen4exp');
    const draft = join(root, 'draft');
    await mkdir(draft);
    await writeFile(
      join(draft, 'config.json'),
      JSON.stringify({ architectures: ['DFlash2DraftModel'], hidden_size: 2560, num_target_layers: 48 }),
    );
    await writeFile(join(draft, 'model.safetensors'), 'weights');
    const loader = vi.spyOn(Qwen4ExpModel, 'load').mockResolvedValue({} as Qwen4ExpModel);
    const autoSupported = supportsAutomaticDFlash2('qwen4_exp');
    // Automatic load never elevates local `draft/` into strict `draftModelPath`.
    await loadModel(modelPath);
    expect(loader, 'soft native discovery').toHaveBeenLastCalledWith(
      modelPath,
      autoSupported ? null : { autoLoadDraft: false },
    );
    await loadModel(modelPath, { draftModelPath: draft });
    expect(loader, 'explicit option attaches strictly').toHaveBeenLastCalledWith(modelPath, {
      draftModelPath: draft,
    });
    const externalDraft = join(root, 'external-qwen3.8-flash-next-dflash2');
    await loadModel(modelPath, { autoDraftModelPath: externalDraft });
    expect(loader).toHaveBeenLastCalledWith(
      modelPath,
      autoSupported
        ? { autoDraftModelPath: externalDraft }
        : { autoDraftModelPath: externalDraft, autoLoadDraft: false },
    );
    await loadModel(modelPath, { draftModelPath: draft, autoDraftModelPath: externalDraft });
    expect(loader).toHaveBeenLastCalledWith(modelPath, {
      draftModelPath: draft,
      autoDraftModelPath: externalDraft,
    });
    await loadModel(modelPath, { autoLoadDraft: false });
    expect(loader).toHaveBeenLastCalledWith(modelPath, { autoLoadDraft: false });
  });

  it('keeps two-level split Flash Next GGUF auto-discovery soft and forwards host autoDraftModelPath', async () => {
    const store = await mkdtemp(join(tmpdir(), 'mlx-flash-next-two-level-'));
    cleanups.push(() => rm(store, { recursive: true, force: true }));
    const quantDir = join(store, 'qwen3.8-flash-next-gguf', 'UD-Q4_K_XL');
    await mkdir(quantDir, { recursive: true });
    const ggufPath = join(quantDir, 'Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf');
    await writeFile(ggufPath, minimalGguf('qwen4exp'));
    const companionDir = join(store, 'qwen3.8-flash-next-dflash2');
    await mkdir(companionDir, { recursive: true });
    await writeFile(
      join(companionDir, 'config.json'),
      JSON.stringify({ architectures: ['DFlash2DraftModel'], hidden_size: 2560, num_target_layers: 48 }),
    );
    await writeFile(join(companionDir, 'model.safetensors'), 'weights');

    const loader = vi.spyOn(Qwen4ExpModel, 'load').mockResolvedValue({} as Qwen4ExpModel);
    const autoSupported = supportsAutomaticDFlash2('qwen4_exp');
    await loadModel(ggufPath);
    expect(loader).toHaveBeenLastCalledWith(ggufPath, autoSupported ? null : { autoLoadDraft: false });

    await loadModel(ggufPath, { autoDraftModelPath: companionDir });
    expect(loader).toHaveBeenLastCalledWith(
      ggufPath,
      autoSupported ? { autoDraftModelPath: companionDir } : { autoDraftModelPath: companionDir, autoLoadDraft: false },
    );

    await loadModel(ggufPath, { autoLoadDraft: false });
    expect(loader).toHaveBeenLastCalledWith(ggufPath, { autoLoadDraft: false });
  });

  it('rejects Qwen4 auxiliary options for other model families', async () => {
    const { modelPath } = await writeStandaloneGguf('qwen35');
    await expect(loadModel(modelPath, { auxiliaryModelPath: '/matching/hf' })).rejects.toThrow(
      'only supported by qwen4_exp',
    );
  });

  it('passes kvFormat to the dense Qwen3.5 loader alongside the draft path', async () => {
    const { modelPath } = await writeStandaloneGguf('qwen35');
    const loaded = {} as Qwen35Model;
    const loadSpy = vi.spyOn(Qwen35Model, 'load').mockResolvedValue(loaded);
    await expect(loadModel(modelPath, { kvFormat: 'int8', autoLoadDraft: false })).resolves.toBe(loaded);
    expect(loadSpy).toHaveBeenLastCalledWith(modelPath, { draftModelPath: undefined, kvFormat: 'int8' });
    await loadModel(modelPath, { kvFormat: 'bf16', draftModelPath: '/draft' });
    expect(loadSpy).toHaveBeenLastCalledWith(modelPath, { draftModelPath: '/draft', kvFormat: 'bf16' });
  });

  // Mutation: drop `activations` from `qwen35LoadOptions` → red.
  it('passes activations to the dense Qwen3.5 loader; rejects it for gemma4', async () => {
    const { modelPath } = await writeStandaloneGguf('qwen35');
    const loadSpy = vi.spyOn(Qwen35Model, 'load').mockResolvedValue({} as Qwen35Model);
    await loadModel(modelPath, { activations: 'auto', autoLoadDraft: false });
    expect(loadSpy).toHaveBeenLastCalledWith(modelPath, expect.objectContaining({ activations: 'auto' }));
    const gemma = await writeStandaloneGguf('gemma4');
    await expect(loadModel(gemma.modelPath, { activations: 'auto' })).rejects.toThrow(
      'only supported by muse_glimmer, qwen3_5, qwen3_5_moe and inkling2',
    );
  });

  // Mutation: drop `kvFormat` from `qwen4ExpLoadOptions` → red.
  it('passes kvFormat to the Flash Next loader; rejects it for gemma4', async () => {
    const flashNext = await writeStandaloneGguf('qwen4exp');
    const loadSpy = vi.spyOn(Qwen4ExpModel, 'load').mockResolvedValue({} as Qwen4ExpModel);
    const autoSupported = supportsAutomaticDFlash2('qwen4_exp');
    await loadModel(flashNext.modelPath, { kvFormat: 'int8' });
    expect(loadSpy).toHaveBeenLastCalledWith(
      flashNext.modelPath,
      autoSupported ? { kvFormat: 'int8' } : { kvFormat: 'int8', autoLoadDraft: false },
    );
    const gemma = await writeStandaloneGguf('gemma4');
    await expect(loadModel(gemma.modelPath, { kvFormat: 'int8' })).rejects.toThrow(
      'only supported by muse_glimmer, qwen3_5, qwen3_5_moe, qwen4_exp, inkling2 and nemochonk',
    );
  });

  // Mutation: drop `maxMemoryBytes` from `qwen35LoadOptions` → red. Mutation:
  // drop `maxMemoryBytes` from `qwen4ExpLoadOptions` → red. Mutation: drop the
  // `acceptsMaxMemory` check → red (deepseek_v41 accepts it).
  it('passes maxMemoryBytes to the Qwen3.5 and Flash Next loaders and rejects it elsewhere', async () => {
    const dense = await writeStandaloneGguf('qwen35');
    const denseSpy = vi.spyOn(Qwen35Model, 'load').mockResolvedValue({} as Qwen35Model);
    await loadModel(dense.modelPath, { maxMemoryBytes: 30_064_771_072, autoLoadDraft: false });
    expect(denseSpy).toHaveBeenLastCalledWith(dense.modelPath, { maxMemoryBytes: 30_064_771_072 });
    const moe = await writeStandaloneGguf('qwen35moe');
    const moeSpy = vi.spyOn(Qwen35MoeModel, 'load').mockResolvedValue({} as Qwen35MoeModel);
    await loadModel(moe.modelPath, { maxMemoryBytes: 1_024, autoLoadDraft: false });
    expect(moeSpy).toHaveBeenLastCalledWith(moe.modelPath, { maxMemoryBytes: 1_024 });
    const flashNext = await writeStandaloneGguf('qwen4exp');
    const flashNextSpy = vi.spyOn(Qwen4ExpModel, 'load').mockResolvedValue({} as Qwen4ExpModel);
    const autoSupported = supportsAutomaticDFlash2('qwen4_exp');
    await loadModel(flashNext.modelPath, { maxMemoryBytes: 2_048, autoLoadDraft: false });
    expect(flashNextSpy).toHaveBeenLastCalledWith(flashNext.modelPath, {
      maxMemoryBytes: 2_048,
      autoLoadDraft: false,
    });
    await loadModel(flashNext.modelPath, { auxiliaryModelPath: '/matching/hf', maxMemoryBytes: 4_096 });
    expect(flashNextSpy).toHaveBeenLastCalledWith(
      flashNext.modelPath,
      autoSupported
        ? { auxiliaryModelPath: '/matching/hf', maxMemoryBytes: 4_096 }
        : { auxiliaryModelPath: '/matching/hf', maxMemoryBytes: 4_096, autoLoadDraft: false },
    );
    const other = await writeStandaloneGguf('deepseek41');
    await expect(loadModel(other.modelPath, { maxMemoryBytes: 1_024 })).rejects.toThrow(
      'maxMemoryBytes (Metal memory budget) is only supported by muse_glimmer, qwen3_5, qwen3_5_moe, qwen4_exp, hy_v4_flash, inkling2 and nemochonk',
    );
  });

  // Mutation: drop `maxContextTokens` from `qwen35LoadOptions`' null test → red
  // (a lone count never reaches the loader). Mutation: drop the
  // `acceptsMaxContext` check → red (deepseek_v41 accepts it).
  it('passes maxContextTokens to the Qwen3.5 and Flash Next loaders and rejects it elsewhere', async () => {
    const dense = await writeStandaloneGguf('qwen35');
    const denseSpy = vi.spyOn(Qwen35Model, 'load').mockResolvedValue({} as Qwen35Model);
    await loadModel(dense.modelPath, { maxContextTokens: 102_400, autoLoadDraft: false });
    expect(denseSpy).toHaveBeenLastCalledWith(dense.modelPath, { maxContextTokens: 102_400 });
    const moe = await writeStandaloneGguf('qwen35moe');
    const moeSpy = vi.spyOn(Qwen35MoeModel, 'load').mockResolvedValue({} as Qwen35MoeModel);
    await loadModel(moe.modelPath, { maxContextTokens: 409_600, autoLoadDraft: false });
    expect(moeSpy).toHaveBeenLastCalledWith(moe.modelPath, { maxContextTokens: 409_600 });
    const flashNext = await writeStandaloneGguf('qwen4exp');
    const flashNextSpy = vi.spyOn(Qwen4ExpModel, 'load').mockResolvedValue({} as Qwen4ExpModel);
    await loadModel(flashNext.modelPath, { maxContextTokens: 102_400, autoLoadDraft: false });
    expect(flashNextSpy).toHaveBeenLastCalledWith(flashNext.modelPath, {
      maxContextTokens: 102_400,
      autoLoadDraft: false,
    });
    const other = await writeStandaloneGguf('deepseek41');
    await expect(loadModel(other.modelPath, { maxContextTokens: 102_400 })).rejects.toThrow(
      'maxContextTokens (context token limit) is only supported by muse_glimmer, qwen3_5, qwen3_5_moe, qwen4_exp, hy_v4_flash, inkling2 and nemochonk',
    );
  });

  // Mutation: leave `cacheDisk` / `cacheDir` out of `qwen4ExpLoadOptions`' null
  // test → red (a lone option never reaches the loader).
  it('passes cacheDisk and cacheDir alone to the Flash Next loader and rejects them for gemma4', async () => {
    const flashNext = await writeStandaloneGguf('qwen4exp');
    const loadSpy = vi.spyOn(Qwen4ExpModel, 'load').mockResolvedValue({} as Qwen4ExpModel);
    await loadModel(flashNext.modelPath, { cacheDisk: '0', autoLoadDraft: false });
    expect(loadSpy).toHaveBeenLastCalledWith(flashNext.modelPath, { cacheDisk: '0', autoLoadDraft: false });
    await loadModel(flashNext.modelPath, { cacheDir: '/var/cache/mlx', autoLoadDraft: false });
    expect(loadSpy).toHaveBeenLastCalledWith(flashNext.modelPath, {
      cacheDir: '/var/cache/mlx',
      autoLoadDraft: false,
    });
    await loadModel(flashNext.modelPath, {
      cacheDir: '/var/cache/mlx',
      autoDraftModelPath: '/tmp/cached-qwen4-draft',
      autoLoadDraft: false,
    });
    expect(loadSpy).toHaveBeenLastCalledWith(flashNext.modelPath, {
      cacheDir: '/var/cache/mlx',
      autoDraftModelPath: '/tmp/cached-qwen4-draft',
      autoLoadDraft: false,
    });
    const gemma = await writeStandaloneGguf('gemma4');
    await expect(loadModel(gemma.modelPath, { cacheDisk: '0' })).rejects.toThrow(
      'cacheDisk and cacheDir (the SSD state tier) are only supported by muse_glimmer, qwen3_5, qwen3_5_moe, qwen4_exp, hy_v4_flash, inkling2 and nemochonk',
    );
  });

  it('passes a MoE companion and cache precision to the native loader', async () => {
    const { modelPath } = await writeStandaloneGguf('qwen35moe');
    const loaded = {} as Qwen35MoeModel;
    const loadSpy = vi.spyOn(Qwen35MoeModel, 'load').mockResolvedValue(loaded);
    await expect(loadModel(modelPath, { draftModelPath: '/moe-draft', kvFormat: 'int8' })).resolves.toBe(loaded);
    expect(loadSpy).toHaveBeenLastCalledWith(modelPath, { draftModelPath: '/moe-draft', kvFormat: 'int8' });
    await loadModel(modelPath, { autoLoadDraft: false });
    expect(loadSpy).toHaveBeenLastCalledWith(modelPath, null);
  });

  it('detects DeepSeek-V4.1 GGUF and loads it by path alone', async () => {
    const { modelPath } = await writeStandaloneGguf('deepseek41');
    expect(await detectModelType(modelPath)).toBe('deepseek_v41');
    const loaded = {} as DeepseekV41Model;
    const loadSpy = vi.spyOn(DeepseekV41Model, 'load').mockResolvedValue(loaded);
    await expect(loadModel(modelPath)).resolves.toBe(loaded);
    expect(loadSpy).toHaveBeenLastCalledWith(modelPath);
    await expect(loadModel(modelPath, { draftModelPath: '/draft' })).rejects.toThrow('only supported by gemma4');
  });

  // Mutation: drop `maxContextTokens` from `hyV4FlashLoadOptions` → red.
  // Mutation: drop `acceptsMaxContext` from the hy_v4_flash row → red.
  it('detects Hy4-flash GGUF and passes it maxContextTokens alone', async () => {
    const { modelPath } = await writeStandaloneGguf('hy_v4_flash');
    expect(await detectModelType(modelPath)).toBe('hy_v4_flash');
    const loaded = {} as HyV4FlashModel;
    const loadSpy = vi.spyOn(HyV4FlashModel, 'load').mockResolvedValue(loaded);
    const autoSupported = supportsAutomaticDFlash2('hy_v4_flash');
    await expect(loadModel(modelPath)).resolves.toBe(loaded);
    expect(loadSpy).toHaveBeenLastCalledWith(modelPath, autoSupported ? null : { autoLoadDraft: false });
    await loadModel(modelPath, { maxContextTokens: 131_072 });
    expect(loadSpy).toHaveBeenLastCalledWith(
      modelPath,
      autoSupported ? { maxContextTokens: 131_072 } : { maxContextTokens: 131_072, autoLoadDraft: false },
    );
  });

  // Mutation: leave any of the three out of `hyV4FlashLoadOptions` (its null
  // test or its object) → red. Mutation: drop `acceptsMaxMemory` or
  // `acceptsCacheDisk` from the hy_v4_flash row → red (the load is refused).
  it.each([
    [{ maxMemoryBytes: 30_064_771_072 }],
    [{ cacheDisk: '0' }],
    [{ cacheDir: '/var/cache/mlx' }],
    [{ maxMemoryBytes: 1_024, maxContextTokens: 131_072, cacheDisk: 'auto', cacheDir: '/var/cache/mlx' }],
  ])('passes %j to the Hy4-flash loader', async (options) => {
    const { modelPath } = await writeStandaloneGguf('hy_v4_flash');
    const loadSpy = vi.spyOn(HyV4FlashModel, 'load').mockResolvedValue({} as HyV4FlashModel);
    await loadModel(modelPath, options);
    expect(loadSpy).toHaveBeenLastCalledWith(
      modelPath,
      supportsAutomaticDFlash2('hy_v4_flash') ? options : { ...options, autoLoadDraft: false },
    );
  });

  it('keeps Hy4-flash DFly2 auto-discovery soft, honors autoLoadDraft:false, and forwards explicit draftModelPath', async () => {
    const root = await mkdtemp(join(tmpdir(), 'mlx-model-loader-hy4-dfly2-'));
    cleanups.push(() => rm(root, { recursive: true, force: true }));
    const modelDir = join(root, 'hy4-flash-gguf');
    await mkdir(modelDir);
    const modelPath = join(modelDir, 'Hy4-flash-Q4_K_M-00001-of-00002.gguf');
    await writeFile(modelPath, minimalGguf('hy_v4_flash'));

    // Sibling DFly2 companion exists on disk: automatic load must delegate to Rust
    // (soft fallback) rather than elevating it to strict `draftModelPath`.
    const siblingDraft = join(root, 'hy4-flash-dfly2-b6');
    await mkdir(siblingDraft);
    await writeFile(
      join(siblingDraft, 'config.json'),
      JSON.stringify({ model_type: 'hy4_angelspec_draft', architectures: ['HY4DFlyDraftModel'] }),
    );
    await writeFile(join(siblingDraft, 'model.safetensors'), 'dfly2-weights');

    const loaded = {} as HyV4FlashModel;
    const loadSpy = vi.spyOn(HyV4FlashModel, 'load').mockResolvedValue(loaded);
    const autoSupported = supportsAutomaticDFlash2('hy_v4_flash');

    await expect(loadModel(modelPath)).resolves.toBe(loaded);
    expect(loadSpy).toHaveBeenLastCalledWith(modelPath, autoSupported ? null : { autoLoadDraft: false });

    // Explicit `draftModelPath` is forwarded verbatim for strict native validation.
    await loadModel(modelPath, { draftModelPath: siblingDraft });
    expect(loadSpy).toHaveBeenLastCalledWith(modelPath, { draftModelPath: siblingDraft });

    // `autoDraftModelPath` flows through to HyV4FlashModel.load without becoming explicit `draftModelPath`.
    const externalDfly2 = join(root, 'external-hy4-flash-dfly2-b6');
    await loadModel(modelPath, { autoDraftModelPath: externalDfly2 });
    expect(loadSpy).toHaveBeenLastCalledWith(
      modelPath,
      autoSupported
        ? { autoDraftModelPath: externalDfly2 }
        : { autoDraftModelPath: externalDfly2, autoLoadDraft: false },
    );

    // Explicit `draftModelPath` stays distinct from `autoDraftModelPath` when both are supplied.
    await loadModel(modelPath, { draftModelPath: siblingDraft, autoDraftModelPath: externalDfly2 });
    expect(loadSpy).toHaveBeenLastCalledWith(modelPath, {
      draftModelPath: siblingDraft,
      autoDraftModelPath: externalDfly2,
    });

    // `autoLoadDraft: false` propagates alongside Hy4-flash memory/context/cache options.
    await loadModel(modelPath, {
      autoLoadDraft: false,
      maxMemoryBytes: 64_000_000_000,
      maxContextTokens: 131_072,
      cacheDisk: '16G',
      cacheDir: '/tmp/hy4-cache',
    });
    expect(loadSpy).toHaveBeenLastCalledWith(modelPath, {
      autoLoadDraft: false,
      maxMemoryBytes: 64_000_000_000,
      maxContextTokens: 131_072,
      cacheDisk: '16G',
      cacheDir: '/tmp/hy4-cache',
    });
  });

  it.each([
    [{ kvFormat: 'int8' as const }, 'kvFormat (K/V cache format) is only supported by'],
    [{ decodeShare: 0.5 }, 'decodeShare (decode time owed per unit of prefill time) is only supported by'],
    [{ auxiliaryModelPath: '/matching/hf' }, 'auxiliaryModelPath is only supported by qwen4_exp'],
  ])('rejects %j for Hy4-flash before the native load', async (options, message) => {
    const { modelPath } = await writeStandaloneGguf('hy_v4_flash');
    const loadSpy = vi.spyOn(HyV4FlashModel, 'load').mockResolvedValue({} as HyV4FlashModel);
    await expect(loadModel(modelPath, options)).rejects.toThrow(message);
    expect(loadSpy).not.toHaveBeenCalled();
  });

  it('detects Qwen3.8-Flash-Next as its own architecture', async () => {
    const { modelPath } = await writeStandaloneGguf('qwen4exp');
    expect(await detectModelType(modelPath)).toBe('qwen4_exp');
  });

  it('loads a standalone Qwen target without attaching a companion above its directory', async () => {
    const root = await mkdtemp(join(tmpdir(), 'mlx-standalone-companion-'));
    cleanups.push(() => rm(root, { recursive: true, force: true }));
    const store = join(root, 'models');
    await mkdir(store);
    const modelPath = join(store, 'Qwen3.8-27B-UD-Q4_K_XL.gguf');
    await writeFile(modelPath, minimalGguf('qwen35'));
    const writeDraft = async (parent: string): Promise<string> => {
      const draft = join(parent, 'qwen3.8-27b-dflash2');
      await mkdir(draft);
      await writeFile(join(draft, 'config.json'), JSON.stringify({ architectures: ['DFlash2DraftModel'] }));
      await writeFile(join(draft, 'model.safetensors'), 'draft weights');
      return draft;
    };
    await writeDraft(root);
    const loaded = {} as Qwen35Model;
    const loadSpy = vi.spyOn(Qwen35Model, 'load').mockResolvedValue(loaded);
    await expect(loadModel(modelPath)).resolves.toBe(loaded);
    expect(loadSpy).toHaveBeenLastCalledWith(modelPath, null);

    const inside = await writeDraft(store);
    await loadModel(modelPath);
    expect(loadSpy).toHaveBeenLastCalledWith(
      modelPath,
      supportsAutomaticDFlash2('qwen3_5') ? { draftModelPath: inside } : null,
    );
    await rm(inside, { recursive: true });
    await loadModel(modelPath);
    expect(loadSpy).toHaveBeenLastCalledWith(modelPath, null);
  });

  it('maps the qwen35 header to qwen3_5 without config.json', async () => {
    const { modelPath } = await writeStandaloneGguf('qwen35');
    await expect(detectModelType(modelPath)).resolves.toBe('qwen3_5');
  });

  it('maps the dense qwen3 header to qwen3 and loads it by path alone', async () => {
    const { modelPath } = await writeStandaloneGguf('qwen3');
    await expect(detectModelType(modelPath)).resolves.toBe('qwen3');
    const loaded = {} as Qwen3Model;
    const loadSpy = vi.spyOn(Qwen3Model, 'load').mockResolvedValue(loaded);
    await expect(loadModel(modelPath)).resolves.toBe(loaded);
    expect(loadSpy).toHaveBeenCalledWith(modelPath);
    await expect(loadModel(modelPath, { draftModelPath: '/draft' })).rejects.toThrow('only supported by gemma4');
  });

  it('rejects legacy Qwen3.5 hybrid and MoE GGUFs tagged general.architecture = "qwen3" instead of routing to dense qwen3', async () => {
    const buildQwen3Gguf = (
      extraU32: ReadonlyArray<readonly [string, number]>,
      tensors: ReadonlyArray<string> = [],
    ): Buffer => {
      const kvEntries = [
        Buffer.concat([ggufString('general.architecture'), u32(8), ggufString('qwen3')]),
        ...extraU32.map(([key, value]) => Buffer.concat([ggufString(key), u32(4), u32(value)])),
      ];
      const tensorEntries = tensors.map((name, index) =>
        Buffer.concat([ggufString(name), u32(2), u64(8), u64(8), u32(0), u64(index * 256)]),
      );
      return Buffer.concat([
        Buffer.from('GGUF'),
        u32(3),
        u64(tensors.length),
        u64(kvEntries.length),
        ...kvEntries,
        ...tensorEntries,
      ]);
    };

    const root = await mkdtemp(join(tmpdir(), 'mlx-model-loader-qwen3-legacy-'));
    cleanups.push(() => rm(root, { recursive: true, force: true }));

    const densePath = join(root, 'dense.gguf');
    await writeFile(
      densePath,
      buildQwen3Gguf([['qwen3.block_count', 1]], ['blk.0.attn_q.weight', 'blk.0.ffn_gate.weight']),
    );
    await expect(detectModelType(densePath)).resolves.toBe('qwen3');

    const loadSpy = vi.spyOn(Qwen3Model, 'load');
    const nonDenseCases: ReadonlyArray<readonly [string, Buffer]> = [
      ['hybrid-interval.gguf', buildQwen3Gguf([['qwen3.full_attention_interval', 4]])],
      ['hybrid-ssm.gguf', buildQwen3Gguf([['qwen3.ssm.state_size', 128]])],
      ['moe-expert-count.gguf', buildQwen3Gguf([['qwen3.expert_count', 128]])],
      [
        'hybrid-tensors.gguf',
        buildQwen3Gguf(
          [['qwen3.block_count', 2]],
          ['blk.0.attn_q.weight', 'blk.1.attn_qkv.weight', 'blk.1.attn_gate.weight', 'blk.1.ssm_out.weight'],
        ),
      ],
      ['moe-tensors.gguf', buildQwen3Gguf([['qwen3.block_count', 1]], ['blk.0.ffn_gate_exps.weight'])],
    ];
    for (const [fileName, bytes] of nonDenseCases) {
      const filePath = join(root, fileName);
      await writeFile(filePath, bytes);
      await expect(detectModelType(filePath), fileName).rejects.toThrow('Unsupported non-dense GGUF');
      await expect(loadModel(filePath), fileName).rejects.toThrow('Unsupported non-dense GGUF');
    }

    // Split 2-shard legacy hybrid/MoE qwen3: shard 1 is clean dense, shard 2
    // omits general.architecture and carries the non-dense descriptors.
    const buildRawGguf = (
      extraU32: ReadonlyArray<readonly [string, number]>,
      tensors: ReadonlyArray<string>,
    ): Buffer => {
      const kvEntries = extraU32.map(([key, value]) => Buffer.concat([ggufString(key), u32(4), u32(value)]));
      const tensorEntries = tensors.map((name, index) =>
        Buffer.concat([ggufString(name), u32(2), u64(8), u64(8), u32(0), u64(index * 256)]),
      );
      return Buffer.concat([
        Buffer.from('GGUF'),
        u32(3),
        u64(tensors.length),
        u64(kvEntries.length),
        ...kvEntries,
        ...tensorEntries,
      ]);
    };

    const splitDense1 = join(root, 'Qwen3-Split-Dense-00001-of-00002.gguf');
    const splitDense2 = join(root, 'Qwen3-Split-Dense-00002-of-00002.gguf');
    await writeFile(
      splitDense1,
      buildQwen3Gguf(
        [
          ['qwen3.block_count', 2],
          ['split.no', 0],
          ['split.count', 2],
        ],
        ['blk.0.attn_q.weight', 'blk.0.ffn_gate.weight'],
      ),
    );
    await writeFile(
      splitDense2,
      buildRawGguf(
        [
          ['split.no', 1],
          ['split.count', 2],
        ],
        ['blk.1.attn_q.weight', 'blk.1.ffn_gate.weight'],
      ),
    );
    await expect(detectModelType(splitDense1)).resolves.toBe('qwen3');

    const splitHybrid1 = join(root, 'Qwen3-Split-Hybrid-00001-of-00002.gguf');
    const splitHybrid2 = join(root, 'Qwen3-Split-Hybrid-00002-of-00002.gguf');
    await writeFile(
      splitHybrid1,
      buildQwen3Gguf(
        [
          ['qwen3.block_count', 2],
          ['split.no', 0],
          ['split.count', 2],
        ],
        ['blk.0.attn_q.weight', 'blk.0.ffn_gate.weight'],
      ),
    );
    await writeFile(
      splitHybrid2,
      buildRawGguf(
        [
          ['split.no', 1],
          ['split.count', 2],
        ],
        ['blk.1.ssm_a', 'blk.1.attn_qkv.weight'],
      ),
    );
    await expect(detectModelType(splitHybrid1)).rejects.toThrow('Unsupported non-dense GGUF');
    await expect(loadModel(splitHybrid1)).rejects.toThrow('Unsupported non-dense GGUF');

    const splitShape1 = join(root, 'Qwen3-Split-Shape-00001-of-00002.gguf');
    const splitShape2 = join(root, 'Qwen3-Split-Shape-00002-of-00002.gguf');
    await writeFile(
      splitShape1,
      buildQwen3Gguf(
        [
          ['qwen3.block_count', 2],
          ['split.no', 0],
          ['split.count', 2],
        ],
        ['blk.0.attn_q.weight'],
      ),
    );
    await writeFile(
      splitShape2,
      buildRawGguf(
        [
          ['split.no', 1],
          ['split.count', 2],
        ],
        ['linear_attn.in_proj_qkv.weight', 'linear_attn.in_proj_z.weight', 'linear_attn.out_proj.weight'],
      ),
    );
    await expect(detectModelType(splitShape1)).rejects.toThrow('Unsupported non-dense GGUF');
    await expect(loadModel(splitShape1)).rejects.toThrow('Unsupported non-dense GGUF');
    expect(loadSpy).not.toHaveBeenCalled();
  });

  it('maps the sparse qwen3moe header to qwen3_moe and loads it by path alone', async () => {
    const { modelPath } = await writeStandaloneGguf('qwen3moe');
    await expect(detectModelType(modelPath)).resolves.toBe('qwen3_moe');
    const loaded = {} as Qwen3MoeModel;
    const loadSpy = vi.spyOn(Qwen3MoeModel, 'load').mockResolvedValue(loaded);
    await expect(loadModel(modelPath)).resolves.toBe(loaded);
    expect(loadSpy).toHaveBeenCalledWith(modelPath);
    await expect(loadModel(modelPath, { draftModelPath: '/draft' })).rejects.toThrow('only supported by gemma4');
  });

  it('maps the sparse qwen35moe header to qwen3_5_moe and passes the file to its loader', async () => {
    const { modelPath } = await writeStandaloneGguf('qwen35moe');
    await expect(detectModelType(modelPath)).resolves.toBe('qwen3_5_moe');
    const loaded = {} as Qwen35MoeModel;
    const loadSpy = vi.spyOn(Qwen35MoeModel, 'load').mockResolvedValue(loaded);
    await expect(loadModel(modelPath)).resolves.toBe(loaded);
    expect(loadSpy).toHaveBeenCalledWith(modelPath, null);
  });

  it('recognizes a Gemma4 GGUF file without guessing from its filename', async () => {
    const { modelPath } = await writeStandaloneGguf('gemma4');
    await expect(detectModelType(modelPath)).resolves.toBe('gemma4');
  });

  it('detects Muse from its GGUF header and forwards MuseGlimmerLoadOptions and soft auto-discovered -assistant companions', async () => {
    const { modelPath } = await writeStandaloneGguf('muse-glimmer');
    await expect(detectModelType(modelPath)).resolves.toBe('muse_glimmer');
    const loaded = {} as MuseGlimmerModel;
    const loadSpy = vi.spyOn(MuseGlimmerModel, 'load').mockResolvedValue(loaded);
    const autoSupported = supportsAutomaticDFlash2('muse_glimmer');
    await expect(loadModel(modelPath)).resolves.toBe(loaded);
    expect(loadSpy).toHaveBeenCalledWith(modelPath, autoSupported ? null : { autoLoadDraft: false });

    await expect(
      loadModel(modelPath, {
        draftModelPath: '/tmp/muse-assistant',
        kvFormat: 'int8',
        maxMemoryBytes: 32_000_000_000,
        maxContextTokens: 131_072,
        decodeShare: 0.5,
        activations: 'auto',
        cacheDisk: 'auto',
        cacheDir: '/tmp/muse-cache',
      }),
    ).resolves.toBe(loaded);
    expect(loadSpy).toHaveBeenLastCalledWith(modelPath, {
      draftModelPath: '/tmp/muse-assistant',
      kvFormat: 'int8',
      maxMemoryBytes: 32_000_000_000,
      maxContextTokens: 131_072,
      decodeShare: 0.5,
      activations: 'auto',
      cacheDisk: 'auto',
      cacheDir: '/tmp/muse-cache',
    });

    // Auto-discovers sibling Muse-Glimmer-1.5-30B-INT4-assistant via soft `autoDraftModelPath` unless opted out.
    const store = await mkdtemp(join(tmpdir(), 'mlx-muse15-loader-'));
    cleanups.push(() => rm(store, { recursive: true, force: true }));
    const targetDir = join(store, 'Muse-Glimmer-1.5-30B-INT4');
    const draftDir = join(store, 'Muse-Glimmer-1.5-30B-INT4-assistant');
    await mkdir(targetDir, { recursive: true });
    await mkdir(draftDir, { recursive: true });
    await writeFile(join(targetDir, 'config.json'), JSON.stringify({ model_type: 'muse_glimmer' }), 'utf8');
    await writeFile(join(draftDir, 'config.json'), JSON.stringify({ architectures: ['DFlash2DraftModel'] }), 'utf8');
    await writeFile(join(draftDir, 'model.safetensors'), 'weights', 'utf8');

    await loadModel(targetDir);
    expect(loadSpy).toHaveBeenLastCalledWith(
      targetDir,
      autoSupported ? { autoDraftModelPath: draftDir } : { autoLoadDraft: false },
    );
    await loadModel(targetDir, { autoLoadDraft: false });
    expect(loadSpy).toHaveBeenLastCalledWith(targetDir, { autoLoadDraft: false });
    await loadModel(targetDir, { draftModelPath: draftDir });
    expect(loadSpy).toHaveBeenLastCalledWith(targetDir, { draftModelPath: draftDir });
  });

  it('keeps an existing sibling config.json authoritative', async () => {
    const { root, modelPath } = await writeStandaloneGguf('qwen35');
    await writeFile(join(root, 'config.json'), JSON.stringify({ model_type: 'qwen3' }), 'utf8');
    await expect(detectModelType(modelPath)).resolves.toBe('qwen3');
  });

  it('rejects an unsupported standalone architecture instead of guessing a family', async () => {
    const { modelPath } = await writeStandaloneGguf('llama');
    await expect(detectModelType(modelPath)).rejects.toThrow('Unsupported GGUF architecture "llama"');
  });

  it.each(['inkling2', 'inkling2_loop'] as const)(
    'detects %s GGUF, keeps auto-discovery soft, honors autoLoadDraft:false, and forwards explicit draftModelPath',
    async (arch) => {
      const { root, modelPath } = await writeStandaloneGguf(arch);
      await expect(detectModelType(modelPath)).resolves.toBe('inkling2');

      const dsparkPath = join(root, 'dspark-Inkling-2-Mini-Q8_0.gguf');
      await writeFile(
        dsparkPath,
        Buffer.concat([
          Buffer.from('GGUF'),
          u32(3),
          u64(0),
          u64(4),
          ggufString('general.architecture'),
          u32(8),
          ggufString('dflash'),
          ggufString('dflash.dspark.markov_rank'),
          u32(4),
          u32(256),
          ggufString('tokenizer.ggml.pre'),
          u32(8),
          ggufString('inkling2'),
          ggufString('dflash.target_layers'),
          u32(9),
          u32(4),
          u64(4),
          u32(5),
          u32(23),
          u32(41),
          u32(48),
        ]),
      );

      const loaded = {} as Inkling2Model;
      const loadSpy = vi.spyOn(Inkling2Model, 'load').mockResolvedValue(loaded);
      // Automatic mode delegates DSpark discovery to Rust (soft fallback on bad drafts)
      // instead of elevating the candidate to an explicit `draftModelPath`.
      await expect(loadModel(modelPath)).resolves.toBe(loaded);
      expect(loadSpy).toHaveBeenLastCalledWith(
        modelPath,
        supportsAutomaticDFlash2('inkling2') ? null : { autoLoadDraft: false },
      );

      // Explicit `draftModelPath` is forwarded verbatim for strict native validation.
      await loadModel(modelPath, { draftModelPath: dsparkPath });
      expect(loadSpy).toHaveBeenLastCalledWith(modelPath, { draftModelPath: dsparkPath });

      // `autoDraftModelPath` flows through to Inkling2Model.load without becoming explicit `draftModelPath`.
      const externalDflash2 = join(root, 'external-inkling-2-mini-dflash2');
      await loadModel(modelPath, { autoDraftModelPath: externalDflash2 });
      expect(loadSpy).toHaveBeenLastCalledWith(
        modelPath,
        supportsAutomaticDFlash2('inkling2')
          ? { autoDraftModelPath: externalDflash2 }
          : { autoDraftModelPath: externalDflash2, autoLoadDraft: false },
      );

      // Explicit `draftModelPath` stays distinct from `autoDraftModelPath` when both are supplied.
      await loadModel(modelPath, { draftModelPath: dsparkPath, autoDraftModelPath: externalDflash2 });
      expect(loadSpy).toHaveBeenLastCalledWith(modelPath, {
        draftModelPath: dsparkPath,
        autoDraftModelPath: externalDflash2,
      });

      // `autoLoadDraft: false` propagates to Rust so native discovery stays disabled.
      await loadModel(modelPath, {
        autoLoadDraft: false,
        kvFormat: 'bf16',
        maxMemoryBytes: 32_000_000_000,
        maxContextTokens: 131_072,
        decodeShare: 0.5,
        activations: 'auto',
        cacheDisk: '16G',
        cacheDir: '/tmp/inkling-cache',
      });
      expect(loadSpy).toHaveBeenLastCalledWith(modelPath, {
        autoLoadDraft: false,
        kvFormat: 'bf16',
        maxMemoryBytes: 32_000_000_000,
        maxContextTokens: 131_072,
        decodeShare: 0.5,
        activations: 'auto',
        cacheDisk: '16G',
        cacheDir: '/tmp/inkling-cache',
      });
    },
  );

  it('detects ~/.mlx-node/models/inkling-2-mini-gguf as inkling2 and delegates auto-draft cleanly', async () => {
    const modelDir = join(homedir(), '.mlx-node', 'models', 'inkling-2-mini-gguf');
    const modelPath = join(modelDir, 'Inkling-2-Mini-UD-Q4_K_XL.gguf');
    const expectedDraft = join(modelDir, 'dspark-Inkling-2-Mini-Q8_0.gguf');
    if (!existsSync(modelPath) || !existsSync(expectedDraft)) return;

    await expect(detectModelType(modelPath)).resolves.toBe('inkling2');
    const loadSpy = vi.spyOn(Inkling2Model, 'load').mockResolvedValue({} as Inkling2Model);
    await loadModel(modelPath);
    expect(loadSpy).toHaveBeenLastCalledWith(
      modelPath,
      supportsAutomaticDFlash2('inkling2') ? null : { autoLoadDraft: false },
    );
  });
});
