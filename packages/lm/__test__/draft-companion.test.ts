import { existsSync, mkdirSync, mkdtempSync, realpathSync, rmSync, symlinkSync, writeFileSync } from 'node:fs';
import { homedir, tmpdir } from 'node:os';
import { join } from 'node:path';

import { afterEach, beforeEach, describe, expect, it } from 'vite-plus/test';

import {
  draftCompanionForModel,
  findDFlash2Draft,
  findExternalHy4Dfly2Draft,
  findExternalInkling2DFlash2Draft,
  findExternalQwen4DFlash2Draft,
  findHy4Dfly2Draft,
  findInkling2DSparkDraft,
  HY4_FLASH_DFLY2_B6,
  INKLING2_DFLASH2,
  isDFlash2Companion,
  isDFlash2DraftDirectory,
  isDraftCompanion,
  isDraftOnlyConfig,
  isDraftOnlyDirectory,
  isHy4Dfly2Companion,
  isHy4Dfly2DraftDirectory,
  isInkling2DSparkGguf,
  isInkling2MtpSafetensors,
  MUSE_GLIMMER_15_ASSISTANT,
  MUSE_GLIMMER_15_INT4_ASSISTANT,
  MUSE_GLIMMER_15_NVFP4_ASSISTANT,
  QWEN38_FLASH_NEXT_DFLASH2,
  QWEN4_35B_DFLASH2,
} from '../src/draft-companion.js';

describe('DFlash2 companion discovery', () => {
  let root: string;
  let target: string;
  let draft: string;
  beforeEach(() => {
    root = mkdtempSync(join(tmpdir(), 'mlx-draft-discovery-'));
    target = join(root, 'qwen3.8-27b-mxfp4-mlx');
    draft = join(root, 'Qwen3.8-27B-DFlash2');
    mkdirSync(target);
    writeFileSync(join(target, 'config.json'), JSON.stringify({ model_type: 'qwen3_5' }));
  });
  afterEach(() => rmSync(root, { recursive: true, force: true }));

  function writeDraft(path = draft, config: Record<string, unknown> = {}): void {
    mkdirSync(path, { recursive: true });
    writeFileSync(join(path, 'config.json'), JSON.stringify({ architectures: ['DFlash2DraftModel'], ...config }));
    writeFileSync(join(path, 'model.safetensors'), 'weights');
  }

  it('pairs a separately downloaded companion with safetensors and GGUF variants', () => {
    writeDraft();
    expect(findDFlash2Draft(target, 'qwen3_5')).toBe(draft);
    expect(findDFlash2Draft(join(target, 'Qwen3.8-27B-UD-Q4_K_XL.gguf'), 'qwen3_5')).toBe(draft);
    expect(findDFlash2Draft(join(root, 'Qwen3.8-27B-UD-Q3_K_XL.gguf'), 'qwen3_5')).toBe(draft);
  });

  it('keeps explicit embedded drafts ahead of the shared recommendation', () => {
    writeDraft();
    const embedded = join(target, 'draft');
    writeDraft(embedded);
    expect(findDFlash2Draft(target, 'qwen3_5')).toBe(embedded);
  });

  it('does not search above a standalone GGUF directory for a shared companion', () => {
    writeDraft();
    const store = join(root, 'models');
    mkdirSync(store);
    const gguf = join(store, 'Qwen3.8-27B-UD-Q4_K_XL.gguf');
    expect(findDFlash2Draft(gguf, 'qwen3_5')).toBeUndefined();
    const inside = join(store, 'qwen3.8-27b-dflash2');
    writeDraft(inside);
    expect(findDFlash2Draft(gguf, 'qwen3_5')).toBe(inside);
  });

  it('keeps a supplied model-store root authoritative for repository GGUFs', () => {
    writeDraft();
    const gguf = join(target, 'Qwen3.8-27B-UD-Q4_K_XL.gguf');
    expect(findDFlash2Draft(gguf, 'qwen3_5', target)).toBeUndefined();
    expect(findDFlash2Draft(gguf, 'qwen3_5', root)).toBe(draft);
  });

  it('never attaches the Qwen3.8 companion to a different model or family', () => {
    writeDraft();
    for (const name of ['qwen3.5-27b', 'qwen3.8-35b', 'qwen3.8-27bigger', 'other-model']) {
      expect(findDFlash2Draft(join(root, name), 'qwen3_5')).toBeUndefined();
    }
    expect(findDFlash2Draft(target, 'qwen3_5_moe')).toBeUndefined();
  });

  it('pairs the 35B MoE companion without borrowing the dense companion', () => {
    writeDraft();
    const moe = join(root, 'Qwen3.6-35B-A3B-Q4_K_M.gguf');
    expect(findDFlash2Draft(moe, 'qwen3_5_moe')).toBeUndefined();
    const moeDraft = join(root, 'Qwen3.6-35B-A3B-DFlash2');
    writeDraft(moeDraft);
    expect(findDFlash2Draft(moe, 'qwen3_5_moe')).toBe(moeDraft);
    expect(findDFlash2Draft(moe, 'qwen3_5')).toBeUndefined();
    expect(findDFlash2Draft(join(root, 'Ornith-1.5-35B-Q4_K_M.gguf'), 'qwen3_5_moe')).toBeUndefined();
  });

  it('does not borrow an embedded dense draft in a mixed standalone GGUF store', () => {
    const store = join(root, 'models');
    mkdirSync(store);
    const dense = join(store, 'Qwen3.8-27B-UD-Q4_K_XL.gguf');
    const moe = join(store, 'Qwen3.6-35B-A3B-Q4_K_M.gguf');
    writeFileSync(dense, 'dense');
    writeFileSync(moe, 'moe');
    const embedded = join(store, 'draft');
    writeDraft(embedded, { model_type: 'qwen3', hidden_size: 5120, num_target_layers: 64 });
    const moeDraft = join(store, 'Qwen3.6-35B-A3B-DFlash2');
    writeDraft(moeDraft, { model_type: 'qwen3', hidden_size: 2048, num_target_layers: 40 });

    expect(findDFlash2Draft(dense, 'qwen3_5')).toBe(embedded);
    expect(findDFlash2Draft(moe, 'qwen3_5_moe')).toBe(moeDraft);
    rmSync(moeDraft, { recursive: true });
    expect(findDFlash2Draft(moe, 'qwen3_5_moe')).toBeUndefined();
    writeDraft(embedded);
    expect(findDFlash2Draft(moe, 'qwen3_5_moe')).toBeUndefined();

    writeDraft(embedded, { model_type: 'qwen3', hidden_size: 2048, num_target_layers: 40, is_causal: true });
    expect(findDFlash2Draft(moe, 'qwen3_5_moe')).toBeUndefined();

    writeDraft(embedded, { model_type: 'qwen3', hidden_size: 2048, num_target_layers: 40 });
    expect(findDFlash2Draft(moe, 'qwen3_5_moe')).toBe(embedded);
  });

  it('allows a renamed MoE or Flash Next target to opt in with an embedded draft', () => {
    const renamed = join(root, 'ornith');
    mkdirSync(renamed);
    const embedded = join(renamed, 'draft');
    writeDraft(embedded);
    expect(findDFlash2Draft(renamed, 'qwen3_5_moe')).toBe(embedded);
    expect(findDFlash2Draft(renamed, 'qwen4_exp')).toBe(embedded);
    expect(findDFlash2Draft(renamed, 'qwen3')).toBeUndefined();
  });

  it('pairs a companion living behind a directory symlink', () => {
    // A Dirent reports the link itself — `isDirectory()` is false for a symlink —
    // so a store entry that merely LINKS the companion dir (e.g. a shared HF
    // checkout linked into the models dir) must still be found.
    const external = mkdtempSync(join(tmpdir(), 'mlx-draft-external-'));
    try {
      writeDraft(external);
      symlinkSync(external, join(root, 'Qwen3.8-27B-DFlash2'));
      expect(findDFlash2Draft(target, 'qwen3_5')).toBe(join(root, 'Qwen3.8-27B-DFlash2'));
    } finally {
      rmSync(external, { recursive: true, force: true });
    }
  });

  it('ignores a dangling or non-directory symlink at the companion slug', () => {
    // A broken link admits nothing, and a link to a FILE at the slug name is
    // not a companion directory.
    symlinkSync(join(root, 'no-such-target'), join(root, 'qwen3.8-27b-dflash2'));
    expect(findDFlash2Draft(target, 'qwen3_5')).toBeUndefined();
    writeFileSync(join(root, 'loose-file'), 'x');
    rmSync(join(root, 'qwen3.8-27b-dflash2'));
    symlinkSync(join(root, 'loose-file'), join(root, 'qwen3.8-27b-dflash2'));
    expect(findDFlash2Draft(target, 'qwen3_5')).toBeUndefined();
  });

  it('finds the embedded draft beside a symlinked GGUF target', () => {
    // Discovery records the lexical link path; the companion lives beside the
    // real target, so modelDir must derive from the resolved path.
    const external = mkdtempSync(join(tmpdir(), 'mlx-draft-external-'));
    try {
      const realGguf = join(external, 'weights.gguf');
      writeFileSync(realGguf, 'weights');
      const embedded = join(external, 'draft');
      writeDraft(embedded);
      const link = join(root, 'Qwen3.8-27B-UD-Q4_K_XL.gguf');
      symlinkSync(realGguf, link);
      // The draft is found through the target's directory, so the returned
      // path is the target side's canonical spelling.
      expect(findDFlash2Draft(link, 'qwen3_5')).toBe(realpathSync(embedded));
    } finally {
      rmSync(external, { recursive: true, force: true });
    }
  });

  it('searches beside a symlinked model directory even with an explicit models dir', () => {
    // Production callers pass modelsDir — the symlink's store — while the
    // real checkpoint dir can live outside it. The companion beside the real
    // target is found through dirname(resolvedDir), which the explicit
    // modelsDir must not suppress.
    const external = mkdtempSync(join(tmpdir(), 'mlx-draft-external-dir-'));
    try {
      const realTarget = join(external, 'real-model');
      mkdirSync(realTarget);
      writeFileSync(join(realTarget, 'config.json'), JSON.stringify({ model_type: 'qwen3_5' }));
      writeDraft(join(external, 'Qwen3.8-27B-DFlash2'));
      const link = join(root, 'qwen3.8-27b-link');
      symlinkSync(realTarget, link);
      expect(findDFlash2Draft(link, 'qwen3_5', root)).toBe(join(realpathSync(external), 'Qwen3.8-27B-DFlash2'));
    } finally {
      rmSync(external, { recursive: true, force: true });
    }
  });

  it('searches the resolved repo parent for a symlinked GGUF even with an explicit models dir', () => {
    // The GGUF symlink lives in the store, its target in an external
    // repository directory (config.json sibling), and the shared companion
    // sits beside that repository. An explicit modelsDir names the store —
    // it must not suppress the resolved repo parent, matching the directory
    // target behavior above.
    const external = mkdtempSync(join(tmpdir(), 'mlx-draft-external-repo-'));
    try {
      const repo = join(external, 'qwen-repo');
      mkdirSync(repo);
      writeFileSync(join(repo, 'config.json'), JSON.stringify({ model_type: 'qwen3_5' }));
      const realGguf = join(repo, 'weights.gguf');
      writeFileSync(realGguf, 'weights');
      writeDraft(join(external, 'Qwen3.8-27B-DFlash2'));
      const link = join(root, 'Qwen3.8-27B-UD-Q4_K_XL.gguf');
      symlinkSync(realGguf, link);
      expect(findDFlash2Draft(link, 'qwen3_5', root)).toBe(join(realpathSync(external), 'Qwen3.8-27B-DFlash2'));
    } finally {
      rmSync(external, { recursive: true, force: true });
    }
  });

  it('ignores incomplete, empty, and wrong-architecture companion weights', () => {
    writeDraft();
    rmSync(join(draft, 'model.safetensors'));
    expect(isDFlash2DraftDirectory(draft)).toBe(true);
    expect(findDFlash2Draft(target, 'qwen3_5')).toBeUndefined();
    writeFileSync(join(draft, 'model.safetensors'), '');
    expect(findDFlash2Draft(target, 'qwen3_5')).toBeUndefined();
    writeDraft();
    writeFileSync(join(draft, 'config.json'), JSON.stringify({ architectures: ['Qwen3ForCausalLM'] }));
    expect(findDFlash2Draft(target, 'qwen3_5')).toBeUndefined();
  });
});

type GgufTestValue =
  | { kind: 'string'; value: string }
  | { kind: 'u32'; value: number }
  | { kind: 'u32Array'; value: readonly number[] };

function ggufKv(entries: ReadonlyArray<readonly [string, GgufTestValue]>): Buffer {
  const u32 = (v: number): Buffer => {
    const b = Buffer.alloc(4);
    b.writeUInt32LE(v);
    return b;
  };
  const u64 = (v: number): Buffer => {
    const b = Buffer.alloc(8);
    b.writeBigUInt64LE(BigInt(v));
    return b;
  };
  const str = (text: string): Buffer => {
    const bytes = Buffer.from(text, 'utf8');
    return Buffer.concat([u64(bytes.length), bytes]);
  };
  return Buffer.concat([
    Buffer.from('GGUF'),
    u32(3),
    u64(0),
    u64(entries.length),
    ...entries.flatMap(([key, entry]) => {
      if (entry.kind === 'string') return [str(key), u32(8), str(entry.value)];
      if (entry.kind === 'u32') return [str(key), u32(4), u32(entry.value)];
      return [str(key), u32(9), u32(4), u64(entry.value.length), ...entry.value.map(u32)];
    }),
  ]);
}

function ggufStringKv(entries: ReadonlyArray<readonly [string, string]>): Buffer {
  return ggufKv(entries.map(([k, v]) => [k, { kind: 'string', value: v }] as const));
}

function validInkling2DSparkHeader(): Buffer {
  return ggufKv([
    ['general.architecture', { kind: 'string', value: 'dflash' }],
    ['dflash.dspark.markov_rank', { kind: 'u32', value: 256 }],
    ['tokenizer.ggml.pre', { kind: 'string', value: 'inkling2' }],
    ['dflash.target_layers', { kind: 'u32Array', value: [5, 23, 41, 48] }],
  ]);
}

describe('Inkling2 DSpark GGUF companion discovery', () => {
  let root: string;
  beforeEach(() => {
    root = mkdtempSync(join(tmpdir(), 'mlx-inkling2-dspark-'));
  });
  afterEach(() => rmSync(root, { recursive: true, force: true }));

  it('discovers a colocated dspark-*.gguf carrying authoritative Inkling2 DSpark metadata', () => {
    const targetGguf = join(root, 'Inkling-2-Mini-UD-Q4_K_XL.gguf');
    const dsparkGguf = join(root, 'dspark-Inkling-2-Mini-Q8_0.gguf');
    writeFileSync(targetGguf, ggufStringKv([['general.architecture', 'inkling2']]));
    writeFileSync(dsparkGguf, validInkling2DSparkHeader());

    expect(isInkling2DSparkGguf(dsparkGguf)).toBe(true);
    expect(findInkling2DSparkDraft(targetGguf)).toBe(dsparkGguf);
    expect(findInkling2DSparkDraft(root)).toBe(dsparkGguf);
    expect(findDFlash2Draft(targetGguf, 'inkling2')).toBe(dsparkGguf);
  });

  it('rejects non-dflash, missing-DSpark-metadata, wrong-pretokenizer, or corrupt GGUFs', () => {
    const targetGguf = join(root, 'Inkling-2-Mini-UD-Q4_K_XL.gguf');
    writeFileSync(targetGguf, ggufStringKv([['general.architecture', 'inkling2']]));

    const wrongArch = join(root, 'dspark-a-wrong-arch.gguf');
    writeFileSync(
      wrongArch,
      ggufKv([
        ['general.architecture', { kind: 'string', value: 'llama' }],
        ['dflash.dspark.markov_rank', { kind: 'u32', value: 256 }],
        ['tokenizer.ggml.pre', { kind: 'string', value: 'inkling2' }],
        ['dflash.target_layers', { kind: 'u32Array', value: [5, 23, 41, 48] }],
      ]),
    );
    // Name-only match without authoritative DSpark keys must NOT pass (would fail native load).
    const nameOnlyDflash = join(root, 'dspark-b-name-only.gguf');
    writeFileSync(
      nameOnlyDflash,
      ggufStringKv([
        ['general.architecture', 'dflash'],
        ['general.name', 'Inkling-2-Mini'],
      ]),
    );
    const missingTargetLayers = join(root, 'dspark-c-no-layers.gguf');
    writeFileSync(
      missingTargetLayers,
      ggufKv([
        ['general.architecture', { kind: 'string', value: 'dflash' }],
        ['dflash.dspark.markov_rank', { kind: 'u32', value: 256 }],
        ['tokenizer.ggml.pre', { kind: 'string', value: 'inkling2' }],
      ]),
    );
    const wrongPre = join(root, 'dspark-d-gemma4.gguf');
    writeFileSync(
      wrongPre,
      ggufKv([
        ['general.architecture', { kind: 'string', value: 'dflash' }],
        ['dflash.dspark.markov_rank', { kind: 'u32', value: 256 }],
        ['tokenizer.ggml.pre', { kind: 'string', value: 'gemma4' }],
        ['dflash.target_layers', { kind: 'u32Array', value: [5, 23, 41, 48] }],
      ]),
    );
    const corrupt = join(root, 'dspark-e-corrupt.gguf');
    writeFileSync(corrupt, 'not-a-gguf');

    expect(isInkling2DSparkGguf(wrongArch)).toBe(false);
    expect(isInkling2DSparkGguf(nameOnlyDflash)).toBe(false);
    expect(isInkling2DSparkGguf(missingTargetLayers)).toBe(false);
    expect(isInkling2DSparkGguf(wrongPre)).toBe(false);
    expect(isInkling2DSparkGguf(corrupt)).toBe(false);
    expect(findInkling2DSparkDraft(targetGguf)).toBeUndefined();
  });

  it('discovers dspark-Inkling-2-Mini-Q8_0.gguf beside a symlinked GGUF', () => {
    const external = mkdtempSync(join(tmpdir(), 'mlx-inkling2-external-'));
    try {
      const realTarget = join(external, 'Inkling-2-Mini-UD-Q4_K_XL.gguf');
      const realDraft = join(external, 'dspark-Inkling-2-Mini-Q8_0.gguf');
      writeFileSync(realTarget, ggufStringKv([['general.architecture', 'inkling2']]));
      writeFileSync(realDraft, validInkling2DSparkHeader());
      const link = join(root, 'Inkling-2-Mini-UD-Q4_K_XL.gguf');
      symlinkSync(realTarget, link);
      expect(findDFlash2Draft(link, 'inkling2')).toBe(realpathSync(realDraft));
    } finally {
      rmSync(external, { recursive: true, force: true });
    }
  });

  it('discovers the real on-disk dspark-Inkling-2-Mini-Q8_0.gguf when present', () => {
    const modelsRoot = join(homedir(), '.mlx-node', 'models');
    const modelDir = join(modelsRoot, 'inkling-2-mini-gguf');
    const targetGguf = join(modelDir, 'Inkling-2-Mini-UD-Q4_K_XL.gguf');
    const expectedDraft = join(modelDir, 'dspark-Inkling-2-Mini-Q8_0.gguf');
    if (!existsSync(targetGguf) || !existsSync(expectedDraft)) return;
    expect(isInkling2DSparkGguf(expectedDraft)).toBe(true);
    expect(findInkling2DSparkDraft(modelDir)).toBe(expectedDraft);
    const siblingDflash2 = join(modelsRoot, 'inkling-2-mini-dflash2');
    const expectsSiblingDflash2 = existsSync(join(modelDir, 'config.json')) && isDFlash2Companion(siblingDflash2);
    expect(findDFlash2Draft(targetGguf, 'inkling2')).toBe(expectsSiblingDflash2 ? siblingDflash2 : expectedDraft);
    if (isDFlash2Companion(siblingDflash2)) {
      expect(findDFlash2Draft(targetGguf, 'inkling2', modelsRoot)).toBe(siblingDflash2);
    }
  });

  it('discovers a colocated mtp.safetensors paired with config.json mtp_config', () => {
    const mtpPath = join(root, 'mtp.safetensors');
    writeFileSync(mtpPath, 'safetensors-bytes');
    writeFileSync(
      join(root, 'config.json'),
      JSON.stringify({
        model_type: 'inkling2_loop',
        mtp_config: {
          num_hidden_layers: 3,
          block_size: 8,
          markov_rank: 256,
          target_layer_ids: [5, 23, 41, 48],
        },
      }),
    );

    expect(isInkling2MtpSafetensors(mtpPath)).toBe(true);
    expect(findInkling2DSparkDraft(root)).toBe(mtpPath);
    expect(findDFlash2Draft(root, 'inkling2')).toBe(mtpPath);
  });

  it('rejects mtp.safetensors without valid sibling mtp_config', () => {
    const mtpPath = join(root, 'mtp.safetensors');
    writeFileSync(mtpPath, 'safetensors-bytes');
    expect(isInkling2MtpSafetensors(mtpPath)).toBe(false);
    expect(findInkling2DSparkDraft(root)).toBeUndefined();

    writeFileSync(join(root, 'config.json'), JSON.stringify({ model_type: 'inkling2_loop' }));
    expect(isInkling2MtpSafetensors(mtpPath)).toBe(false);
    expect(findInkling2DSparkDraft(root)).toBeUndefined();

    writeFileSync(join(root, 'config.json'), JSON.stringify({ mtp_config: { markov_rank: 0, target_layer_ids: [] } }));
    expect(isInkling2MtpSafetensors(mtpPath)).toBe(false);
  });

  it('discovers the real on-disk mtp.safetensors in inkling-2-mini when present', () => {
    const modelsRoot = join(homedir(), '.mlx-node', 'models');
    const modelDir = join(modelsRoot, 'inkling-2-mini');
    const expectedDraft = join(modelDir, 'mtp.safetensors');
    if (!existsSync(expectedDraft)) return;
    expect(isInkling2MtpSafetensors(expectedDraft)).toBe(true);
    expect(findInkling2DSparkDraft(modelDir)).toBe(expectedDraft);
    const siblingDflash2 = join(modelsRoot, 'inkling-2-mini-dflash2');
    expect(findDFlash2Draft(modelDir, 'inkling2')).toBe(
      isDFlash2Companion(siblingDflash2) ? siblingDflash2 : expectedDraft,
    );
  });
});

describe('Inkling-2-Mini DFlash2 companion discovery and precedence', () => {
  let root: string;
  let modelsStore: string;
  let targetDir: string;
  let siblingDflash2: string;

  beforeEach(() => {
    root = mkdtempSync(join(tmpdir(), 'mlx-inkling2-dflash2-'));
    modelsStore = join(root, 'models');
    targetDir = join(modelsStore, 'inkling-2-mini');
    siblingDflash2 = join(modelsStore, 'inkling-2-mini-dflash2');
    mkdirSync(targetDir, { recursive: true });
    writeFileSync(
      join(targetDir, 'config.json'),
      JSON.stringify({
        model_type: 'inkling2_loop',
        mtp_config: {
          num_hidden_layers: 3,
          block_size: 8,
          markov_rank: 256,
          target_layer_ids: [5, 23, 41, 48],
        },
      }),
    );
  });

  afterEach(() => rmSync(root, { recursive: true, force: true }));

  function writeInkling2DFlash2(path: string, overrides: Record<string, unknown> = {}): void {
    mkdirSync(path, { recursive: true });
    writeFileSync(
      join(path, 'config.json'),
      JSON.stringify({
        architectures: ['DFlash2DraftModel'],
        hidden_size: 2304,
        num_target_layers: 48,
        ...overrides,
      }),
    );
    writeFileSync(join(path, 'model.safetensors'), 'dflash2-weights');
  }

  it('exposes INKLING2_DFLASH2 metadata and pairs Inkling-2-Mini targets via draftCompanionForModel', () => {
    expect(INKLING2_DFLASH2).toEqual({
      label: 'Inkling-2-Mini DFlash2',
      hfRepo: 'incoai/Inkling-2-Mini-DFlash2',
      sizeGb: 1.0,
    });

    expect(draftCompanionForModel(targetDir, 'inkling2')).toBe(INKLING2_DFLASH2);
    expect(
      draftCompanionForModel(join(modelsStore, 'inkling-2-mini-gguf', 'Inkling-2-Mini-UD-Q4_K_M.gguf'), 'inkling2'),
    ).toBe(INKLING2_DFLASH2);
    expect(draftCompanionForModel(join(modelsStore, 'inkling2-mini-bf16'), 'inkling2')).toBe(INKLING2_DFLASH2);

    // Must never pair non-Inkling-2-Mini targets or wrong families.
    expect(draftCompanionForModel(targetDir, 'qwen3_5')).toBeUndefined();
    expect(draftCompanionForModel(targetDir, 'qwen3_5_moe')).toBeUndefined();
    expect(draftCompanionForModel(join(modelsStore, 'inkling-2-large'), 'inkling2')).toBeUndefined();
    expect(draftCompanionForModel(join(modelsStore, 'other-model'), 'inkling2')).toBeUndefined();
  });

  it('enforces <modelDir>/draft/ > <modelsDir>/inkling-2-mini-dflash2/ > bundled DSpark precedence', () => {
    const mtpPath = join(targetDir, 'mtp.safetensors');
    writeFileSync(mtpPath, 'mtp-weights');

    // 3. Only bundled DSpark present -> falls back to mtp.safetensors.
    expect(findDFlash2Draft(targetDir, 'inkling2')).toBe(mtpPath);
    expect(findDFlash2Draft(targetDir, 'inkling2', modelsStore)).toBe(mtpPath);

    // 2. Shared companion <modelsDir>/inkling-2-mini-dflash2/ overrides bundled DSpark.
    writeInkling2DFlash2(siblingDflash2);
    expect(findDFlash2Draft(targetDir, 'inkling2')).toBe(siblingDflash2);
    expect(findDFlash2Draft(targetDir, 'inkling2', modelsStore)).toBe(siblingDflash2);

    // 1. Explicit colocated <modelDir>/draft/ overrides shared companion AND bundled DSpark.
    const embeddedDraft = join(targetDir, 'draft');
    writeInkling2DFlash2(embeddedDraft);
    expect(findDFlash2Draft(targetDir, 'inkling2')).toBe(embeddedDraft);
    expect(findDFlash2Draft(targetDir, 'inkling2', modelsStore)).toBe(embeddedDraft);
  });

  it('applies the same precedence for Inkling-2-Mini GGUFs and guards standalone-store draft/ geometry', () => {
    const ggufDir = join(modelsStore, 'inkling-2-mini-gguf');
    mkdirSync(ggufDir, { recursive: true });
    const targetGguf = join(ggufDir, 'Inkling-2-Mini-UD-Q4_K_M.gguf');
    const dsparkGguf = join(ggufDir, 'dspark-Inkling-2-Mini-Q8_0.gguf');
    writeFileSync(targetGguf, ggufStringKv([['general.architecture', 'inkling2']]));
    writeFileSync(dsparkGguf, validInkling2DSparkHeader());

    // Bundled DSpark GGUF when no DFlash2 companion exists.
    expect(findDFlash2Draft(targetGguf, 'inkling2', modelsStore)).toBe(dsparkGguf);

    // Shared sibling companion in modelsStore beats bundled DSpark GGUF.
    writeInkling2DFlash2(siblingDflash2);
    expect(findDFlash2Draft(targetGguf, 'inkling2', modelsStore)).toBe(siblingDflash2);

    // Wrong-geometry `draft/` inside a standalone GGUF dir (no config.json) must NOT hijack Inkling2.
    const embeddedDraft = join(ggufDir, 'draft');
    writeInkling2DFlash2(embeddedDraft, { hidden_size: 5120, num_target_layers: 64 });
    expect(findDFlash2Draft(targetGguf, 'inkling2', modelsStore)).toBe(siblingDflash2);

    // Inkling-2-Mini geometry `draft/` inside the GGUF dir wins over shared companion.
    writeInkling2DFlash2(embeddedDraft, { hidden_size: 2304, num_target_layers: 48 });
    expect(findDFlash2Draft(targetGguf, 'inkling2', modelsStore)).toBe(embeddedDraft);
  });

  it('returns external DFlash2 path from findExternalInkling2DFlash2Draft only when outside native roots', () => {
    const mtpPath = join(targetDir, 'mtp.safetensors');
    writeFileSync(mtpPath, 'mtp-weights');

    // Without modelsDir, native discovery owns everything.
    expect(findExternalInkling2DFlash2Draft(targetDir)).toBeUndefined();

    // When only bundled DSpark exists, external helper returns undefined.
    const externalStore = join(root, 'external-models');
    mkdirSync(externalStore, { recursive: true });
    expect(findExternalInkling2DFlash2Draft(targetDir, externalStore)).toBeUndefined();

    // Companion in a separate external modelsDir is returned even when bundled DSpark exists.
    const externalDflash2 = join(externalStore, 'Inkling-2-Mini-DFlash2');
    writeInkling2DFlash2(externalDflash2);
    expect(findExternalInkling2DFlash2Draft(targetDir, externalStore)).toBe(externalDflash2);

    // Companion in dirname(modelDir) is already discovered natively -> returns undefined.
    writeInkling2DFlash2(siblingDflash2);
    expect(findExternalInkling2DFlash2Draft(targetDir, modelsStore)).toBeUndefined();

    // Explicit colocated <modelDir>/draft/ is already discovered natively -> returns undefined.
    writeInkling2DFlash2(join(targetDir, 'draft'));
    expect(findExternalInkling2DFlash2Draft(targetDir, externalStore)).toBeUndefined();
  });

  it('discovers the real on-disk inkling-2-mini-dflash2 companion when present', () => {
    const modelsRoot = join(homedir(), '.mlx-node', 'models');
    const realDflash2 = join(modelsRoot, 'inkling-2-mini-dflash2');
    const realTargetDir = join(modelsRoot, 'inkling-2-mini');
    if (!isDFlash2Companion(realDflash2) || !existsSync(realTargetDir)) return;
    expect(findDFlash2Draft(realTargetDir, 'inkling2', modelsRoot)).toBe(realDflash2);
  });
});

describe('Hy4-flash DFly2-B6 companion discovery and precedence', () => {
  let root: string;
  let modelsStore: string;
  let targetDir: string;
  let targetGguf: string;
  let siblingDfly2: string;

  beforeEach(() => {
    root = mkdtempSync(join(tmpdir(), 'mlx-hy4-dfly2-'));
    modelsStore = join(root, 'models');
    targetDir = join(modelsStore, 'hy4-flash-gguf');
    targetGguf = join(targetDir, 'Hy4-flash-Q4_K_M-00001-of-00002.gguf');
    siblingDfly2 = join(modelsStore, 'hy4-flash-dfly2-b6');
    mkdirSync(targetDir, { recursive: true });
    writeFileSync(targetGguf, ggufStringKv([['general.architecture', 'hy_v4_flash']]));
  });

  afterEach(() => rmSync(root, { recursive: true, force: true }));

  function writeHy4Dfly2(path: string, config: Record<string, unknown> = {}): void {
    mkdirSync(path, { recursive: true });
    writeFileSync(
      join(path, 'config.json'),
      JSON.stringify({
        model_type: 'hy4_angelspec_draft',
        architectures: ['HY4DFlyDraftModel'],
        block_size: 6,
        ...config,
      }),
    );
    writeFileSync(join(path, 'model.safetensors'), 'dfly2-weights');
  }

  function writeDFlash2(path: string): void {
    mkdirSync(path, { recursive: true });
    writeFileSync(join(path, 'config.json'), JSON.stringify({ architectures: ['DFlash2DraftModel'] }));
    writeFileSync(join(path, 'model.safetensors'), 'dflash2-weights');
  }

  it('exposes HY4_FLASH_DFLY2_B6 metadata and matches Hy4-flash targets via draftCompanionForModel', () => {
    expect(HY4_FLASH_DFLY2_B6).toEqual({
      label: 'Hy4-flash DFly2-B6',
      hfRepo: 'AngelSlim/Hy4-flash-DFly2-B6',
      sizeGb: 6.24,
    });

    expect(draftCompanionForModel(targetDir, 'hy_v4_flash')).toBe(HY4_FLASH_DFLY2_B6);
    expect(draftCompanionForModel(targetGguf, 'hy_v4_flash')).toBe(HY4_FLASH_DFLY2_B6);
    expect(draftCompanionForModel(join(modelsStore, 'Hy4.0-flash-Q4_K_M.gguf'), 'hy_v4_flash')).toBe(
      HY4_FLASH_DFLY2_B6,
    );
    expect(draftCompanionForModel(join(modelsStore, 'hy4_0-flash-gguf'), 'hy_v4_flash')).toBe(HY4_FLASH_DFLY2_B6);
    expect(
      draftCompanionForModel(join(modelsStore, 'hy4_0-flash-gguf', 'Hy4.0-flash-Q4_K_M.gguf'), 'hy_v4_flash'),
    ).toBe(HY4_FLASH_DFLY2_B6);
    expect(draftCompanionForModel(join(modelsStore, 'hy_v4.0-flash'), 'hy_v4_flash')).toBe(HY4_FLASH_DFLY2_B6);
    expect(draftCompanionForModel(join(modelsStore, 'hy_v4_flash'), 'hy_v4_flash')).toBe(HY4_FLASH_DFLY2_B6);
    expect(draftCompanionForModel(join(modelsStore, 'hyv4-flash-q4_k_m'), 'hy_v4_flash')).toBe(HY4_FLASH_DFLY2_B6);
    expect(draftCompanionForModel(join(modelsStore, 'hy4flash-gguf'), 'hy_v4_flash')).toBe(HY4_FLASH_DFLY2_B6);

    // Hy4.1+ uses its own inline MTP head and must NOT auto-pair with the Hy4.0 DFly2-B6 companion.
    expect(draftCompanionForModel(join(modelsStore, 'hy4.1-flash-gguf'), 'hy_v4_flash')).toBeUndefined();
    expect(draftCompanionForModel(join(modelsStore, 'hy4_1-flash-gguf'), 'hy_v4_flash')).toBeUndefined();
    expect(draftCompanionForModel(join(modelsStore, 'hy4.01-flash-gguf'), 'hy_v4_flash')).toBeUndefined();
    expect(
      draftCompanionForModel(
        join(modelsStore, 'hy4.1-flash-gguf-spark-4bit-fast', 'Hy4.1-flash-SPARK-4Bit-Fast.gguf'),
        'hy_v4_flash',
      ),
    ).toBeUndefined();
    expect(
      draftCompanionForModel(join(modelsStore, 'Hy4.1-flash-Q4_K_M-00001-of-00002.gguf'), 'hy_v4_flash'),
    ).toBeUndefined();
    // Checkpoint filename takes precedence over a legacy parent directory name.
    expect(draftCompanionForModel(join(targetDir, 'Hy4.1-flash-SPARK-4Bit-Fast.gguf'), 'hy_v4_flash')).toBeUndefined();
    expect(draftCompanionForModel(join(targetDir, 'model.gguf'), 'hy_v4_flash')).toBe(HY4_FLASH_DFLY2_B6);

    // Must never pair non-Hy4-flash names or wrong families.
    expect(draftCompanionForModel(targetDir, 'qwen3_5')).toBeUndefined();
    expect(draftCompanionForModel(targetDir, 'inkling2')).toBeUndefined();
    expect(draftCompanionForModel(join(modelsStore, 'hy4-large'), 'hy_v4_flash')).toBeUndefined();
    expect(draftCompanionForModel(join(modelsStore, 'hy4.1-large'), 'hy_v4_flash')).toBeUndefined();
    expect(draftCompanionForModel(join(modelsStore, 'hy3-flash'), 'hy_v4_flash')).toBeUndefined();
    expect(draftCompanionForModel(join(modelsStore, 'hy4-flash2'), 'hy_v4_flash')).toBeUndefined();
    expect(draftCompanionForModel(join(modelsStore, 'hy4.1-flash2'), 'hy_v4_flash')).toBeUndefined();
    expect(draftCompanionForModel(join(modelsStore, 'hy4.-flash'), 'hy_v4_flash')).toBeUndefined();
    expect(draftCompanionForModel(join(modelsStore, 'other-model'), 'hy_v4_flash')).toBeUndefined();
  });

  it('classifies draft-only configs/directories and enforces cross-family isDraftCompanion isolation', () => {
    expect(isDraftOnlyConfig({ architectures: ['DFlash2DraftModel'] })).toBe(true);
    expect(isDraftOnlyConfig({ architectures: ['HY4DFlyDraftModel'] })).toBe(true);
    expect(isDraftOnlyConfig({ model_type: 'hy4_angelspec_draft' })).toBe(true);
    expect(isDraftOnlyConfig({ model_type: 'hy_v4_flash' })).toBe(false);
    expect(isDraftOnlyConfig({ model_type: 'qwen3_5' })).toBe(false);
    expect(isDraftOnlyConfig(null)).toBe(false);
    expect(isDraftOnlyConfig([])).toBe(false);

    writeHy4Dfly2(siblingDfly2);
    const dflashDir = join(modelsStore, 'qwen3.8-27b-dflash2');
    writeDFlash2(dflashDir);
    const modelTypeOnlyDfly = join(modelsStore, 'hy4-model-type-only');
    mkdirSync(modelTypeOnlyDfly, { recursive: true });
    writeFileSync(join(modelTypeOnlyDfly, 'config.json'), JSON.stringify({ model_type: 'hy4_angelspec_draft' }));
    writeFileSync(join(modelTypeOnlyDfly, 'model.safetensors'), 'dfly2-weights');

    expect(isDraftOnlyDirectory(siblingDfly2)).toBe(true);
    expect(isDraftOnlyDirectory(modelTypeOnlyDfly)).toBe(true);
    expect(isDraftOnlyDirectory(dflashDir)).toBe(true);
    expect(isDraftOnlyDirectory(targetDir)).toBe(false);
    expect(isDraftOnlyDirectory(join(modelsStore, 'does-not-exist'))).toBe(false);

    expect(isHy4Dfly2DraftDirectory(siblingDfly2)).toBe(true);
    expect(isHy4Dfly2DraftDirectory(modelTypeOnlyDfly)).toBe(true);
    expect(isHy4Dfly2DraftDirectory(dflashDir)).toBe(false);

    expect(isHy4Dfly2Companion(siblingDfly2)).toBe(true);
    expect(isHy4Dfly2Companion(modelTypeOnlyDfly)).toBe(true);
    expect(isHy4Dfly2Companion(dflashDir)).toBe(false);

    // Cross-family isolation on isDraftCompanion.
    expect(isDraftCompanion(siblingDfly2, 'hy_v4_flash')).toBe(true);
    expect(isDraftCompanion(siblingDfly2, 'qwen3_5')).toBe(false);
    expect(isDraftCompanion(siblingDfly2, 'qwen3_5_moe')).toBe(false);
    expect(isDraftCompanion(siblingDfly2, 'inkling2')).toBe(false);
    expect(isDraftCompanion(siblingDfly2, 'qwen3')).toBe(false);
    expect(isDraftCompanion(siblingDfly2)).toBe(true);

    expect(isDraftCompanion(dflashDir, 'hy_v4_flash')).toBe(false);
    expect(isDraftCompanion(dflashDir, 'qwen3_5')).toBe(true);
    expect(isDraftCompanion(dflashDir, 'qwen3_5_moe')).toBe(true);
    expect(isDraftCompanion(dflashDir, 'inkling2')).toBe(true);
    expect(isDraftCompanion(dflashDir)).toBe(true);

    // Incomplete or empty weights fail companion completeness while staying draft-only directories.
    rmSync(join(siblingDfly2, 'model.safetensors'));
    expect(isHy4Dfly2DraftDirectory(siblingDfly2)).toBe(true);
    expect(isHy4Dfly2Companion(siblingDfly2)).toBe(false);
    expect(isDraftCompanion(siblingDfly2, 'hy_v4_flash')).toBe(false);
    writeFileSync(join(siblingDfly2, 'model.safetensors'), '');
    expect(isHy4Dfly2Companion(siblingDfly2)).toBe(false);
  });

  it('enforces <modelDir>/draft/ > sibling hy4-flash-dfly2-b6/ precedence and delegates via findDFlash2Draft', () => {
    // Nothing present yet.
    expect(findHy4Dfly2Draft(targetGguf)).toBeUndefined();
    expect(findDFlash2Draft(targetGguf, 'hy_v4_flash')).toBeUndefined();

    // Case-insensitive sibling directory (configless Hy4 GGUF directory).
    const mixedCaseSibling = join(modelsStore, 'Hy4-Flash-DFly2-B6');
    writeHy4Dfly2(mixedCaseSibling);
    expect(findHy4Dfly2Draft(targetGguf)).toBe(mixedCaseSibling);
    expect(findDFlash2Draft(targetGguf, 'hy_v4_flash')).toBe(mixedCaseSibling);
    expect(findHy4Dfly2Draft(targetGguf, modelsStore)).toBe(mixedCaseSibling);

    // A DFlash2DraftModel directory named `draft/` must NOT hijack Hy4-flash.
    const wrongEmbedded = join(targetDir, 'draft');
    writeDFlash2(wrongEmbedded);
    expect(findHy4Dfly2Draft(targetGguf)).toBe(mixedCaseSibling);

    // Colocated HY4DFlyDraftModel `draft/` overrides sibling companion.
    writeHy4Dfly2(wrongEmbedded);
    expect(findHy4Dfly2Draft(targetGguf)).toBe(wrongEmbedded);
    expect(findDFlash2Draft(targetGguf, 'hy_v4_flash', modelsStore)).toBe(wrongEmbedded);
  });

  it('discovers a configless symlinked GGUF layout and symlinked companion directories', () => {
    const external = mkdtempSync(join(tmpdir(), 'mlx-hy4-external-'));
    try {
      // Mirrors `/Users/brooklyn/models/hy4-flash-gguf` (configless) +
      // `/Users/brooklyn/models/hy4-flash-dfly2-b6` linked into `~/.mlx-node/models/hy4-flash-gguf`.
      const realModelDir = join(external, 'hy4-flash-gguf');
      mkdirSync(realModelDir);
      const realGguf = join(realModelDir, 'Hy4-flash-Q4_K_M-00001-of-00002.gguf');
      writeFileSync(realGguf, ggufStringKv([['general.architecture', 'hy_v4_flash']]));
      const realDfly2 = join(external, 'hy4-flash-dfly2-b6');
      writeHy4Dfly2(realDfly2);

      const store = join(root, 'linked-store');
      mkdirSync(store);
      const linkedModelDir = join(store, 'hy4-flash-gguf');
      symlinkSync(realModelDir, linkedModelDir);
      const linkedGguf = join(linkedModelDir, 'Hy4-flash-Q4_K_M-00001-of-00002.gguf');

      expect(findHy4Dfly2Draft(linkedGguf)).toBe(realpathSync(realDfly2));
      expect(findHy4Dfly2Draft(linkedGguf, store)).toBe(realpathSync(realDfly2));
      // Native Rust already searches dirname(resolvedDir), so findExternalHy4Dfly2Draft returns undefined.
      expect(findExternalHy4Dfly2Draft(linkedGguf, store)).toBeUndefined();

      // Companion linked into store via symlink is also followed (while dangling links are ignored).
      const otherStore = join(root, 'symlink-companion-store');
      mkdirSync(otherStore);
      symlinkSync(join(otherStore, 'missing-target'), join(otherStore, 'hy4-flash-dfly2-b6'));
      expect(findHy4Dfly2Draft(targetGguf, otherStore)).toBeUndefined();
      rmSync(join(otherStore, 'hy4-flash-dfly2-b6'));
      symlinkSync(realDfly2, join(otherStore, 'hy4-flash-dfly2-b6'));
      expect(findHy4Dfly2Draft(targetGguf, otherStore)).toBe(join(otherStore, 'hy4-flash-dfly2-b6'));
    } finally {
      rmSync(external, { recursive: true, force: true });
    }
  });

  it('returns external DFly2 path from findExternalHy4Dfly2Draft only when outside native roots', () => {
    // Without modelsDir, native discovery owns everything.
    expect(findExternalHy4Dfly2Draft(targetGguf)).toBeUndefined();

    // Variant-folder layout (`<modelsDir>/hy4-flash-gguf/Q4_K_M/Hy4-flash-Q4_K_M-00001-of-00002.gguf`):
    // `<modelsDir>/hy4-flash-dfly2-b6` is outside `dirname(modelDir)`, so external helper returns it.
    const variantDir = join(targetDir, 'Q4_K_M');
    mkdirSync(variantDir, { recursive: true });
    const variantGguf = join(variantDir, 'Hy4-flash-Q4_K_M-00001-of-00002.gguf');
    writeFileSync(variantGguf, ggufStringKv([['general.architecture', 'hy_v4_flash']]));

    writeHy4Dfly2(siblingDfly2);
    expect(findExternalHy4Dfly2Draft(variantGguf, modelsStore)).toBe(siblingDfly2);

    // Direct repo GGUF (`<modelsDir>/hy4-flash-gguf/Hy4-flash-Q4_K_M-00001-of-00002.gguf`):
    // companion in `dirname(modelDir)` is discovered natively -> returns undefined.
    expect(findExternalHy4Dfly2Draft(targetGguf, modelsStore)).toBeUndefined();

    // Colocated `<variantDir>/draft/` MUST NOT hide the external shared companion in `modelsDir`:
    // native Rust tries colocated `draft/` first and soft-falls back to `autoDraftModelPath`
    // if colocated validation fails (e.g. valid config label + non-empty invalid/corrupt weights).
    const colocatedDraft = join(variantDir, 'draft');
    writeHy4Dfly2(colocatedDraft);
    writeFileSync(join(colocatedDraft, 'model.safetensors'), 'corrupt-not-a-valid-safetensors-header');
    expect(findExternalHy4Dfly2Draft(variantGguf, modelsStore)).toBe(siblingDfly2);
    // `findHy4Dfly2Draft` preserves colocated `<modelDir>/draft/` > `modelsDir` > sibling precedence.
    expect(findHy4Dfly2Draft(variantGguf, modelsStore)).toBe(colocatedDraft);
  });

  it('does not auto-pair sibling hy4-flash-dfly2-b6 with Hy4.1-flash, while explicit colocated draft/ still works', () => {
    const hy41Dir = join(modelsStore, 'hy4.1-flash-gguf');
    const hy41SparkDir = join(modelsStore, 'hy4.1-flash-gguf-spark-4bit-fast');
    mkdirSync(hy41Dir, { recursive: true });
    mkdirSync(hy41SparkDir, { recursive: true });
    const hy41Q4 = join(hy41Dir, 'Hy4.1-flash-Q4_K_M-00001-of-00002.gguf');
    const hy41Spark = join(hy41SparkDir, 'Hy4.1-flash-SPARK-4Bit-Fast.gguf');
    writeFileSync(hy41Q4, ggufStringKv([['general.architecture', 'hy_v4_flash']]));
    writeFileSync(hy41Spark, ggufStringKv([['general.architecture', 'hy_v4_flash']]));

    writeHy4Dfly2(siblingDfly2);
    expect(findHy4Dfly2Draft(hy41Dir)).toBeUndefined();
    expect(findHy4Dfly2Draft(hy41Dir, modelsStore)).toBeUndefined();
    expect(findHy4Dfly2Draft(hy41Q4)).toBeUndefined();
    expect(findHy4Dfly2Draft(hy41Q4, modelsStore)).toBeUndefined();
    expect(findHy4Dfly2Draft(hy41Spark)).toBeUndefined();
    expect(findHy4Dfly2Draft(hy41Spark, modelsStore)).toBeUndefined();
    expect(findDFlash2Draft(hy41Spark, 'hy_v4_flash', modelsStore)).toBeUndefined();
    expect(findExternalHy4Dfly2Draft(hy41Spark, modelsStore)).toBeUndefined();

    // Explicit Hy4.0 / hy4_0 spellings pair with legacy `hy4-flash-dfly2-b6/`.
    const hy40ExplicitDir = join(modelsStore, 'hy4_0-flash-gguf');
    mkdirSync(hy40ExplicitDir, { recursive: true });
    const hy40ExplicitGguf = join(hy40ExplicitDir, 'Hy4.0-flash-Q4_K_M.gguf');
    writeFileSync(hy40ExplicitGguf, ggufStringKv([['general.architecture', 'hy_v4_flash']]));
    const hy40Standalone = join(modelsStore, 'Hy4.0-flash-Q4_K_M.gguf');
    writeFileSync(hy40Standalone, ggufStringKv([['general.architecture', 'hy_v4_flash']]));
    expect(findHy4Dfly2Draft(hy40ExplicitDir)).toBe(siblingDfly2);
    expect(findHy4Dfly2Draft(hy40ExplicitDir, modelsStore)).toBe(siblingDfly2);
    expect(findHy4Dfly2Draft(hy40ExplicitGguf)).toBe(siblingDfly2);
    expect(findHy4Dfly2Draft(hy40ExplicitGguf, modelsStore)).toBe(siblingDfly2);
    expect(findDFlash2Draft(hy40ExplicitGguf, 'hy_v4_flash', modelsStore)).toBe(siblingDfly2);
    expect(findHy4Dfly2Draft(hy40Standalone)).toBe(siblingDfly2);
    expect(findHy4Dfly2Draft(hy40Standalone, modelsStore)).toBe(siblingDfly2);

    // Hy4.1 checkpoint placed inside a legacy `hy4-flash-gguf/` directory must NOT pair with legacy `hy4-flash-dfly2-b6/`.
    const hy41InLegacyDir = join(targetDir, 'Hy4.1-flash-SPARK-4Bit-Fast.gguf');
    writeFileSync(hy41InLegacyDir, ggufStringKv([['general.architecture', 'hy_v4_flash']]));
    expect(findHy4Dfly2Draft(hy41InLegacyDir)).toBeUndefined();
    expect(findHy4Dfly2Draft(hy41InLegacyDir, modelsStore)).toBeUndefined();
    expect(findDFlash2Draft(hy41InLegacyDir, 'hy_v4_flash', modelsStore)).toBeUndefined();
    expect(findExternalHy4Dfly2Draft(hy41InLegacyDir, modelsStore)).toBeUndefined();

    // Unversioned filename inside `hy4-flash-gguf/` still falls back to the directory name.
    const genericInLegacyDir = join(targetDir, 'model.gguf');
    writeFileSync(genericInLegacyDir, ggufStringKv([['general.architecture', 'hy_v4_flash']]));
    expect(findHy4Dfly2Draft(genericInLegacyDir)).toBe(siblingDfly2);
    expect(findHy4Dfly2Draft(genericInLegacyDir, modelsStore)).toBe(siblingDfly2);

    // Explicitly placed colocated `<modelDir>/draft/` still works.
    const colocated = join(hy41Dir, 'draft');
    writeHy4Dfly2(colocated);
    expect(findHy4Dfly2Draft(hy41Dir)).toBe(colocated);
    expect(findHy4Dfly2Draft(hy41Q4)).toBe(colocated);
    expect(findDFlash2Draft(hy41Q4, 'hy_v4_flash', modelsStore)).toBe(colocated);
  });
});

describe('Qwen3.8-Flash-Next (qwen4_exp) DFlash2 companion discovery', () => {
  let root: string;
  let modelsStore: string;
  let repoDir: string;
  let quantDir: string;
  let shardGguf: string;
  let siblingDflash2: string;

  beforeEach(() => {
    root = mkdtempSync(join(tmpdir(), 'mlx-qwen4-dflash2-'));
    modelsStore = join(root, 'models');
    repoDir = join(modelsStore, 'qwen3.8-flash-next-gguf');
    quantDir = join(repoDir, 'UD-Q4_K_XL');
    shardGguf = join(quantDir, 'Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf');
    siblingDflash2 = join(modelsStore, 'qwen3.8-flash-next-dflash2');
    mkdirSync(quantDir, { recursive: true });
    writeFileSync(shardGguf, ggufStringKv([['general.architecture', 'qwen4exp']]));
  });

  afterEach(() => rmSync(root, { recursive: true, force: true }));

  function writeFlashNextDFlash2(path: string, overrides: Record<string, unknown> = {}): void {
    mkdirSync(path, { recursive: true });
    writeFileSync(
      join(path, 'config.json'),
      JSON.stringify({
        architectures: ['DFlash2DraftModel'],
        hidden_size: 2560,
        num_target_layers: 48,
        dflash_config: {
          block_size: 8,
          target_layer_ids: [1, 12, 23, 34, 45],
          mask_token_id: 248070,
          conv_kernel_size: 2,
          conv_group_size: 16,
          selector_rank: 256,
          selector_top_k: 16,
        },
        ...overrides,
      }),
    );
    writeFileSync(join(path, 'model.safetensors'), 'dflash2-weights');
  }

  it('exposes QWEN38_FLASH_NEXT_DFLASH2 metadata and pairs released Flash Next names', () => {
    expect(QWEN38_FLASH_NEXT_DFLASH2).toEqual({
      label: 'Qwen3.8-Flash-Next DFlash2',
      hfRepo: 'incoai/Qwen3.8-Flash-Next-DFlash2',
      sizeGb: 1.21,
    });

    expect(draftCompanionForModel(shardGguf, 'qwen4_exp')).toBe(QWEN38_FLASH_NEXT_DFLASH2);
    expect(draftCompanionForModel(join(quantDir, 'weights.gguf'), 'qwen4_exp')).toBe(QWEN38_FLASH_NEXT_DFLASH2);
    expect(draftCompanionForModel(join(quantDir, 'weights-00001-of-00004.gguf'), 'qwen4_exp')).toBe(
      QWEN38_FLASH_NEXT_DFLASH2,
    );
    expect(draftCompanionForModel(repoDir, 'qwen4_exp')).toBe(QWEN38_FLASH_NEXT_DFLASH2);
    expect(draftCompanionForModel(join(modelsStore, 'qwen3.8-flash-next'), 'qwen4_exp')).toBe(
      QWEN38_FLASH_NEXT_DFLASH2,
    );

    // Must not pair wrong families or unrelated names.
    expect(draftCompanionForModel(shardGguf, 'qwen3_5')).toBeUndefined();
    expect(draftCompanionForModel(shardGguf, 'qwen3_5_moe')).toBeUndefined();
    expect(draftCompanionForModel(shardGguf, 'hy_v4_flash')).toBeUndefined();
    expect(draftCompanionForModel(join(modelsStore, 'custom-qwen4'), 'qwen4_exp')).toBeUndefined();
    expect(draftCompanionForModel(join(modelsStore, 'other-model'), 'qwen4_exp')).toBeUndefined();

    writeFlashNextDFlash2(siblingDflash2);
    expect(isDraftCompanion(siblingDflash2, 'qwen4_exp')).toBe(true);
    expect(isDraftCompanion(siblingDflash2, 'hy_v4_flash')).toBe(false);
  });

  it('discovers configless quant-subfolder GGUF layout and enforces embedded > repo draft > sibling precedence', () => {
    expect(findDFlash2Draft(shardGguf, 'qwen4_exp')).toBeUndefined();
    expect(findDFlash2Draft(shardGguf, 'qwen4_exp', modelsStore)).toBeUndefined();

    // 3. Sibling <modelsStore>/qwen3.8-flash-next-dflash2/ beside the repo root.
    writeFlashNextDFlash2(siblingDflash2);
    expect(findDFlash2Draft(shardGguf, 'qwen4_exp')).toBe(siblingDflash2);
    expect(findDFlash2Draft(shardGguf, 'qwen4_exp', modelsStore)).toBe(siblingDflash2);
    // Explicit modelsDir stays authoritative for two-level repo GGUFs.
    expect(findDFlash2Draft(shardGguf, 'qwen4_exp', quantDir)).toBeUndefined();

    // 2. <repoDir>/draft/ overrides sibling companion (guarded by 2560x48 geometry when configless).
    const repoDraft = join(repoDir, 'draft');
    writeFlashNextDFlash2(repoDraft, { hidden_size: 2304, num_target_layers: 48 }); // Inkling2 mismatch
    expect(findDFlash2Draft(shardGguf, 'qwen4_exp')).toBe(siblingDflash2);
    writeFlashNextDFlash2(repoDraft, { hidden_size: 2560, num_target_layers: 48 });
    expect(findDFlash2Draft(shardGguf, 'qwen4_exp')).toBe(repoDraft);
    expect(findDFlash2Draft(shardGguf, 'qwen4_exp', modelsStore)).toBe(repoDraft);

    // 1. <quantDir>/draft/ overrides <repoDir>/draft/ and sibling companion.
    const quantDraft = join(quantDir, 'draft');
    writeFlashNextDFlash2(quantDraft, { hidden_size: 5120, num_target_layers: 64 }); // 27B mismatch
    expect(findDFlash2Draft(shardGguf, 'qwen4_exp')).toBe(repoDraft);
    writeFlashNextDFlash2(quantDraft, { hidden_size: 2560, num_target_layers: 48 });
    expect(findDFlash2Draft(shardGguf, 'qwen4_exp')).toBe(quantDraft);
    expect(findDFlash2Draft(shardGguf, 'qwen4_exp', modelsStore)).toBe(quantDraft);
  });

  it('handles symlinked repo dir, self-symlink loop guard, and companion on either lexical or canonical side', () => {
    const external = mkdtempSync(join(tmpdir(), 'mlx-qwen4-external-'));
    try {
      const realRepo = join(external, 'qwen3.8-flash-next-gguf');
      const realQuant = join(realRepo, 'UD-Q4_K_XL');
      mkdirSync(realQuant, { recursive: true });
      const realShard = join(realQuant, 'Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf');
      writeFileSync(realShard, ggufStringKv([['general.architecture', 'qwen4exp']]));
      // Self-symlink inside the repo dir (mirrors real on-disk layout) must never loop.
      symlinkSync(realRepo, join(realRepo, 'qwen3.8-flash-next-gguf'));

      const linkedStore = join(root, 'linked-store');
      mkdirSync(linkedStore);
      const linkedRepo = join(linkedStore, 'qwen3.8-flash-next-gguf');
      symlinkSync(realRepo, linkedRepo);
      const linkedShard = join(linkedRepo, 'UD-Q4_K_XL', 'Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf');

      // Companion beside the canonical repo (e.g. /Volumes/... or ~/models/).
      const canonicalDraft = join(external, 'qwen3.8-flash-next-dflash2');
      writeFlashNextDFlash2(canonicalDraft);
      expect(findDFlash2Draft(linkedShard, 'qwen4_exp')).toBe(realpathSync(canonicalDraft));
      expect(findDFlash2Draft(linkedShard, 'qwen4_exp', linkedStore)).toBe(realpathSync(canonicalDraft));

      // Companion beside the lexical store symlink takes precedence over canonical side.
      const lexicalDraft = join(linkedStore, 'qwen3.8-flash-next-dflash2');
      writeFlashNextDFlash2(lexicalDraft);
      expect(findDFlash2Draft(linkedShard, 'qwen4_exp')).toBe(lexicalDraft);
      expect(findDFlash2Draft(linkedShard, 'qwen4_exp', linkedStore)).toBe(lexicalDraft);
    } finally {
      rmSync(external, { recursive: true, force: true });
    }
  });

  it('never wanders above a bare flat store for standalone GGUFs and guards flat-store draft/ geometry', () => {
    const parentCompanion = join(root, 'qwen3.8-flash-next-dflash2');
    writeFlashNextDFlash2(parentCompanion);
    const flatStore = join(root, 'flat-models');
    mkdirSync(flatStore);
    const standalone = join(flatStore, 'Qwen3.8-Flash-Next-UD-Q4_K_XL.gguf');
    writeFileSync(standalone, ggufStringKv([['general.architecture', 'qwen4exp']]));

    // Companion above flatStore must NOT be picked up.
    expect(findDFlash2Draft(standalone, 'qwen4_exp')).toBeUndefined();

    // Wrong-geometry draft/ inside flatStore must NOT hijack Flash Next.
    const flatDraft = join(flatStore, 'draft');
    writeFlashNextDFlash2(flatDraft, { hidden_size: 5120, num_target_layers: 64 });
    expect(findDFlash2Draft(standalone, 'qwen4_exp')).toBeUndefined();
    writeFlashNextDFlash2(flatDraft, { hidden_size: 2304, num_target_layers: 48 });
    expect(findDFlash2Draft(standalone, 'qwen4_exp')).toBeUndefined();

    // 2560x48 draft/ inside flatStore IS admitted.
    writeFlashNextDFlash2(flatDraft, { hidden_size: 2560, num_target_layers: 48 });
    expect(findDFlash2Draft(standalone, 'qwen4_exp')).toBe(flatDraft);

    // Companion inside flatStore IS admitted once draft/ is removed.
    rmSync(flatDraft, { recursive: true });
    const insideCompanion = join(flatStore, 'qwen3.8-flash-next-dflash2');
    writeFlashNextDFlash2(insideCompanion);
    expect(findDFlash2Draft(standalone, 'qwen4_exp')).toBe(insideCompanion);
  });

  it('returns external DFlash2 path from findExternalQwen4DFlash2Draft when modelsDir lies outside native roots', () => {
    expect(findExternalQwen4DFlash2Draft(shardGguf)).toBeUndefined();
    writeFlashNextDFlash2(siblingDflash2);

    // Quant subfolder layout: modelsStore is dirname(dirname(modelDir)), outside dirname(modelDir) -> returned.
    expect(findExternalQwen4DFlash2Draft(shardGguf, modelsStore)).toBe(siblingDflash2);

    // Direct repo GGUF or directory: modelsStore == dirname(modelDir) -> native root handles it -> undefined.
    const directGguf = join(repoDir, 'Qwen3.8-Flash-Next-UD-Q4_K_XL.gguf');
    writeFileSync(directGguf, ggufStringKv([['general.architecture', 'qwen4exp']]));
    expect(findExternalQwen4DFlash2Draft(directGguf, modelsStore)).toBeUndefined();
    expect(findExternalQwen4DFlash2Draft(repoDir, modelsStore)).toBeUndefined();

    // Separate external modelsDir returns the external companion even for a direct repo layout.
    const externalStore = join(root, 'external-store');
    const externalCompanion = join(externalStore, 'qwen3.8-flash-next-dflash2');
    writeFlashNextDFlash2(externalCompanion);
    expect(findExternalQwen4DFlash2Draft(directGguf, externalStore)).toBe(externalCompanion);
  });

  it('resolves nested dflash_config.num_target_layers and rejects conflicts for Flash-Next external discovery and isDraftCompanion', () => {
    // Nested `dflash_config.num_target_layers: 48` with top-level omitted/null is valid.
    writeFlashNextDFlash2(siblingDflash2, {
      num_target_layers: null,
      dflash_config: { num_target_layers: 48 },
    });
    expect(isDraftCompanion(siblingDflash2, 'qwen4_exp', QWEN38_FLASH_NEXT_DFLASH2.hfRepo)).toBe(true);
    expect(findExternalQwen4DFlash2Draft(shardGguf, modelsStore)).toBe(siblingDflash2);
    expect(findDFlash2Draft(shardGguf, 'qwen4_exp', modelsStore)).toBe(siblingDflash2);

    // Matching top-level and nested values (48 == 48) is valid.
    writeFlashNextDFlash2(siblingDflash2, {
      num_target_layers: 48,
      dflash_config: { num_target_layers: 48 },
    });
    expect(isDraftCompanion(siblingDflash2, 'qwen4_exp', QWEN38_FLASH_NEXT_DFLASH2.hfRepo)).toBe(true);
    expect(findExternalQwen4DFlash2Draft(shardGguf, modelsStore)).toBe(siblingDflash2);

    // Conflicting top-level vs nested `num_target_layers` (48 vs 40, or 40 vs 48) is rejected.
    writeFlashNextDFlash2(siblingDflash2, {
      num_target_layers: 48,
      dflash_config: { num_target_layers: 40 },
    });
    expect(isDraftCompanion(siblingDflash2, 'qwen4_exp', QWEN38_FLASH_NEXT_DFLASH2.hfRepo)).toBe(false);
    expect(findExternalQwen4DFlash2Draft(shardGguf, modelsStore)).toBeUndefined();
    expect(findDFlash2Draft(shardGguf, 'qwen4_exp', modelsStore)).toBeUndefined();

    writeFlashNextDFlash2(siblingDflash2, {
      num_target_layers: 40,
      dflash_config: { num_target_layers: 48 },
    });
    expect(isDraftCompanion(siblingDflash2, 'qwen4_exp', QWEN38_FLASH_NEXT_DFLASH2.hfRepo)).toBe(false);
    expect(findExternalQwen4DFlash2Draft(shardGguf, modelsStore)).toBeUndefined();

    // Nested-only wrong layer count (40 instead of 48) is rejected.
    writeFlashNextDFlash2(siblingDflash2, {
      num_target_layers: null,
      dflash_config: { num_target_layers: 40 },
    });
    expect(isDraftCompanion(siblingDflash2, 'qwen4_exp', QWEN38_FLASH_NEXT_DFLASH2.hfRepo)).toBe(false);
    expect(findExternalQwen4DFlash2Draft(shardGguf, modelsStore)).toBeUndefined();
  });

  it('rejects a Flash-Next draft with matching hidden_size and weights but missing or non-object dflash_config', () => {
    for (const badConfig of [undefined, null, [], 'invalid']) {
      writeFlashNextDFlash2(siblingDflash2, { dflash_config: badConfig });
      expect(isDraftCompanion(siblingDflash2, 'qwen4_exp', QWEN38_FLASH_NEXT_DFLASH2.hfRepo)).toBe(false);
      expect(isDraftCompanion(siblingDflash2, 'qwen4_exp')).toBe(false);
      expect(findExternalQwen4DFlash2Draft(shardGguf, modelsStore)).toBeUndefined();
      expect(findDFlash2Draft(shardGguf, 'qwen4_exp', modelsStore)).toBeUndefined();
    }
  });

  it('discovers the real on-disk qwen3.8-flash-next-dflash2 companion when present', () => {
    const modelsRoot = join(homedir(), '.mlx-node', 'models');
    const realShard = join(
      modelsRoot,
      'qwen3.8-flash-next-gguf',
      'UD-Q4_K_XL',
      'Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf',
    );
    const realDraft = join(modelsRoot, 'qwen3.8-flash-next-dflash2');
    if (!existsSync(realShard) || !isDFlash2Companion(realDraft)) return;
    expect(findDFlash2Draft(realShard, 'qwen4_exp')).toBe(realDraft);
    expect(findDFlash2Draft(realShard, 'qwen4_exp', modelsRoot)).toBe(realDraft);
  });
});

describe('Qwen4-35B-A3B (qwen4_exp) DFlash2 companion discovery', () => {
  let root: string;
  let modelsStore: string;
  let repoDir: string;
  let quantDir: string;
  let shardGguf: string;
  let siblingDflash2: string;

  beforeEach(() => {
    root = mkdtempSync(join(tmpdir(), 'mlx-qwen4-35b-dflash2-'));
    modelsStore = join(root, 'models');
    repoDir = join(modelsStore, 'qwen4-35b-a3b-gguf');
    quantDir = join(repoDir, 'UD-Q4_K_XL');
    shardGguf = join(quantDir, 'Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf');
    siblingDflash2 = join(modelsStore, 'qwen4-35b-a3b-dflash2');
    mkdirSync(quantDir, { recursive: true });
    writeFileSync(shardGguf, ggufStringKv([['general.architecture', 'qwen4exp']]));
  });

  afterEach(() => rmSync(root, { recursive: true, force: true }));

  function writeQwen435BDFlash2(path: string, overrides: Record<string, unknown> = {}): void {
    mkdirSync(path, { recursive: true });
    writeFileSync(
      join(path, 'config.json'),
      JSON.stringify({
        architectures: ['DFlash2DraftModel'],
        model_type: 'qwen3',
        hidden_size: 2048,
        num_target_layers: null,
        is_causal: true,
        dflash_config: {
          block_size: 8,
          target_layer_ids: [19, 23, 27, 31, 35],
          num_target_layers: null,
          mask_token_id: 248077,
          conv_kernel_size: 2,
          conv_group_size: 16,
          selector_rank: 256,
          selector_top_k: 16,
        },
        ...overrides,
      }),
    );
    writeFileSync(join(path, 'model.safetensors'), 'dflash2-weights');
  }

  function writeFlashNextDFlash2(path: string): void {
    mkdirSync(path, { recursive: true });
    writeFileSync(
      join(path, 'config.json'),
      JSON.stringify({
        architectures: ['DFlash2DraftModel'],
        model_type: 'qwen3',
        hidden_size: 2560,
        num_target_layers: 48,
        is_causal: false,
        dflash_config: {
          block_size: 8,
          target_layer_ids: [1, 12, 23, 34, 45],
          mask_token_id: 248070,
          conv_kernel_size: 2,
          conv_group_size: 16,
          selector_rank: 256,
          selector_top_k: 16,
        },
      }),
    );
    writeFileSync(join(path, 'model.safetensors'), 'dflash2-weights');
  }

  it('exposes QWEN4_35B_DFLASH2 metadata and pairs released Qwen4-35B-A3B names without cross-pairing', () => {
    expect(QWEN4_35B_DFLASH2).toEqual({
      label: 'Qwen4-35B-A3B DFlash2',
      hfRepo: 'RadixArk/Qwen4-35B-A3B-Dflash2',
      sizeGb: 0.79,
    });

    expect(draftCompanionForModel(shardGguf, 'qwen4_exp')).toBe(QWEN4_35B_DFLASH2);
    expect(draftCompanionForModel(join(quantDir, 'weights.gguf'), 'qwen4_exp')).toBe(QWEN4_35B_DFLASH2);
    expect(draftCompanionForModel(repoDir, 'qwen4_exp')).toBe(QWEN4_35B_DFLASH2);
    expect(draftCompanionForModel(join(modelsStore, 'qwen4-35b-a3b'), 'qwen4_exp')).toBe(QWEN4_35B_DFLASH2);
    expect(draftCompanionForModel(join(modelsStore, 'qwen4-35b-a3b-hf'), 'qwen4_exp')).toBe(QWEN4_35B_DFLASH2);
    expect(draftCompanionForModel(join(modelsStore, 'Qwen4_35B_A3B.gguf'), 'qwen4_exp')).toBe(QWEN4_35B_DFLASH2);

    // Must not pair wrong families, Flash-Next, or unrelated names.
    expect(draftCompanionForModel(shardGguf, 'qwen3_5')).toBeUndefined();
    expect(draftCompanionForModel(shardGguf, 'qwen3_5_moe')).toBeUndefined();
    expect(draftCompanionForModel(shardGguf, 'hy_v4_flash')).toBeUndefined();
    expect(draftCompanionForModel(shardGguf, 'inkling2')).toBeUndefined();
    expect(draftCompanionForModel(join(modelsStore, 'qwen4-35b'), 'qwen4_exp')).toBeUndefined();
    expect(draftCompanionForModel(join(modelsStore, 'qwen4-35b-a3b2'), 'qwen4_exp')).toBeUndefined();
    expect(draftCompanionForModel(join(modelsStore, 'qwen3.6-35b-a3b-gguf'), 'qwen4_exp')).toBeUndefined();
    expect(draftCompanionForModel(join(modelsStore, 'qwen3.8-flash-next-gguf'), 'qwen4_exp')).toBe(
      QWEN38_FLASH_NEXT_DFLASH2,
    );

    writeQwen435BDFlash2(siblingDflash2);
    expect(isDraftCompanion(siblingDflash2, 'qwen4_exp')).toBe(true);
    expect(isDraftCompanion(siblingDflash2, 'hy_v4_flash')).toBe(false);
  });

  it('discovers quant-subfolder GGUF layout (with or without repo config.json) and enforces embedded > repo draft > sibling precedence', () => {
    // Sibling Flash-Next and Qwen3.6-35B drafts must NEVER cross-pair with Qwen4-35B-A3B.
    writeFlashNextDFlash2(join(modelsStore, 'qwen3.8-flash-next-dflash2'));
    writeQwen435BDFlash2(join(modelsStore, 'qwen3.6-35b-a3b-dflash2'), {
      num_target_layers: 40,
      is_causal: false,
    });
    expect(findDFlash2Draft(shardGguf, 'qwen4_exp')).toBeUndefined();
    expect(findDFlash2Draft(shardGguf, 'qwen4_exp', modelsStore)).toBeUndefined();

    // 3. Sibling <modelsStore>/qwen4-35b-a3b-dflash2/ beside the repo root.
    writeQwen435BDFlash2(siblingDflash2);
    expect(findDFlash2Draft(shardGguf, 'qwen4_exp')).toBe(siblingDflash2);
    expect(findDFlash2Draft(shardGguf, 'qwen4_exp', modelsStore)).toBe(siblingDflash2);

    // Also works when repoDir carries downloaded HF sidecar config.json (as installed by the catalog).
    writeFileSync(join(repoDir, 'config.json'), JSON.stringify({ model_type: 'qwen4_exp' }));
    expect(findDFlash2Draft(shardGguf, 'qwen4_exp')).toBe(siblingDflash2);
    expect(findDFlash2Draft(shardGguf, 'qwen4_exp', modelsStore)).toBe(siblingDflash2);
    rmSync(join(repoDir, 'config.json'));

    // 2. <repoDir>/draft/ overrides sibling companion (guarded by causal 2048x(null|40) geometry when configless).
    const repoDraft = join(repoDir, 'draft');
    // Rejects Qwen3.6-35B-A3B-DFlash2 (`is_causal: false`), Flash-Next (`2560x48`), and wrong layer counts.
    writeQwen435BDFlash2(repoDraft, { num_target_layers: 40, is_causal: false });
    expect(findDFlash2Draft(shardGguf, 'qwen4_exp')).toBe(siblingDflash2);
    writeFlashNextDFlash2(repoDraft);
    expect(findDFlash2Draft(shardGguf, 'qwen4_exp')).toBe(siblingDflash2);
    writeQwen435BDFlash2(repoDraft, { num_target_layers: 48, is_causal: true });
    expect(findDFlash2Draft(shardGguf, 'qwen4_exp')).toBe(siblingDflash2);
    writeQwen435BDFlash2(repoDraft, { dflash_config: { num_target_layers: 48 } });
    expect(findDFlash2Draft(shardGguf, 'qwen4_exp')).toBe(siblingDflash2);
    writeQwen435BDFlash2(repoDraft, { dflash_config: null });
    expect(findDFlash2Draft(shardGguf, 'qwen4_exp')).toBe(siblingDflash2);
    // Accepts both `num_target_layers: null` (RadixArk) and explicit `num_target_layers: 40` with `is_causal: true`.
    writeQwen435BDFlash2(repoDraft, { num_target_layers: 40, is_causal: true });
    expect(findDFlash2Draft(shardGguf, 'qwen4_exp')).toBe(repoDraft);
    writeQwen435BDFlash2(repoDraft);
    expect(findDFlash2Draft(shardGguf, 'qwen4_exp')).toBe(repoDraft);

    // 1. <quantDir>/draft/ overrides <repoDir>/draft/ and sibling companion.
    const quantDraft = join(quantDir, 'draft');
    writeQwen435BDFlash2(quantDraft, { num_target_layers: 40, is_causal: false });
    expect(findDFlash2Draft(shardGguf, 'qwen4_exp')).toBe(repoDraft);
    writeQwen435BDFlash2(quantDraft);
    expect(findDFlash2Draft(shardGguf, 'qwen4_exp')).toBe(quantDraft);
  });

  it('prevents cross-pairing in a shared flat store between Qwen4-35B-A3B, Qwen3.8-Flash-Next, and Qwen3.6-35B-A3B', () => {
    const parentCompanion = join(root, 'qwen4-35b-a3b-dflash2');
    writeQwen435BDFlash2(parentCompanion);
    const flatStore = join(root, 'flat-models');
    mkdirSync(flatStore);
    const qwen4Standalone = join(flatStore, 'Qwen4-35B-A3B-UD-Q4_K_XL.gguf');
    const flashStandalone = join(flatStore, 'Qwen3.8-Flash-Next-UD-Q4_K_XL.gguf');
    const qwen36Standalone = join(flatStore, 'Qwen3.6-35B-A3B-Q4_K_M.gguf');
    writeFileSync(qwen4Standalone, ggufStringKv([['general.architecture', 'qwen4exp']]));
    writeFileSync(flashStandalone, ggufStringKv([['general.architecture', 'qwen4exp']]));
    writeFileSync(qwen36Standalone, ggufStringKv([['general.architecture', 'qwen35moe']]));

    // Companion above flatStore must NOT be picked up.
    expect(findDFlash2Draft(qwen4Standalone, 'qwen4_exp')).toBeUndefined();

    const flatDraft = join(flatStore, 'draft');
    // 1. Qwen3.6-35B-A3B draft (`2048x40, is_causal: false`) matches ONLY qwen3_5_moe.
    writeQwen435BDFlash2(flatDraft, { num_target_layers: 40, is_causal: false });
    expect(findDFlash2Draft(qwen4Standalone, 'qwen4_exp')).toBeUndefined();
    expect(findDFlash2Draft(flashStandalone, 'qwen4_exp')).toBeUndefined();
    expect(findDFlash2Draft(qwen36Standalone, 'qwen3_5_moe')).toBe(flatDraft);

    // 2. Qwen3.8-Flash-Next draft (`2560x48, is_causal: false`) matches ONLY Flash-Next.
    writeFlashNextDFlash2(flatDraft);
    expect(findDFlash2Draft(qwen4Standalone, 'qwen4_exp')).toBeUndefined();
    expect(findDFlash2Draft(qwen36Standalone, 'qwen3_5_moe')).toBeUndefined();
    expect(findDFlash2Draft(flashStandalone, 'qwen4_exp')).toBe(flatDraft);

    // 3. Qwen4-35B-A3B draft (`2048, null, is_causal: true`) matches ONLY Qwen4-35B-A3B.
    writeQwen435BDFlash2(flatDraft);
    expect(findDFlash2Draft(qwen4Standalone, 'qwen4_exp')).toBe(flatDraft);
    expect(findDFlash2Draft(flashStandalone, 'qwen4_exp')).toBeUndefined();
    expect(findDFlash2Draft(qwen36Standalone, 'qwen3_5_moe')).toBeUndefined();

    // Even with explicit `num_target_layers: 40`, causal Qwen4-35B-A3B draft still matches ONLY Qwen4-35B-A3B.
    writeQwen435BDFlash2(flatDraft, { num_target_layers: 40, is_causal: true });
    expect(findDFlash2Draft(qwen4Standalone, 'qwen4_exp')).toBe(flatDraft);
    expect(findDFlash2Draft(flashStandalone, 'qwen4_exp')).toBeUndefined();
    expect(findDFlash2Draft(qwen36Standalone, 'qwen3_5_moe')).toBeUndefined();

    // Companion inside flatStore IS admitted once draft/ is removed, and does not attach to Flash-Next.
    rmSync(flatDraft, { recursive: true });
    const insideCompanion = join(flatStore, 'qwen4-35b-a3b-dflash2');
    writeQwen435BDFlash2(insideCompanion);
    expect(findDFlash2Draft(qwen4Standalone, 'qwen4_exp')).toBe(insideCompanion);
    expect(findDFlash2Draft(flashStandalone, 'qwen4_exp')).toBeUndefined();
  });

  it('handles symlinked repo dir, self-symlink loop guard, and companion on either lexical or canonical side', () => {
    const external = mkdtempSync(join(tmpdir(), 'mlx-qwen4-35b-external-'));
    try {
      const realRepo = join(external, 'qwen4-35b-a3b-gguf');
      const realQuant = join(realRepo, 'UD-Q4_K_XL');
      mkdirSync(realQuant, { recursive: true });
      const realShard = join(realQuant, 'Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf');
      writeFileSync(realShard, ggufStringKv([['general.architecture', 'qwen4exp']]));
      symlinkSync(realRepo, join(realRepo, 'qwen4-35b-a3b-gguf'));

      const linkedStore = join(root, 'linked-store');
      mkdirSync(linkedStore);
      const linkedRepo = join(linkedStore, 'qwen4-35b-a3b-gguf');
      symlinkSync(realRepo, linkedRepo);
      const linkedShard = join(linkedRepo, 'UD-Q4_K_XL', 'Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf');

      const canonicalDraft = join(external, 'Qwen4-35B-A3B-Dflash2');
      writeQwen435BDFlash2(canonicalDraft);
      expect(findDFlash2Draft(linkedShard, 'qwen4_exp')).toBe(realpathSync(canonicalDraft));
      expect(findDFlash2Draft(linkedShard, 'qwen4_exp', linkedStore)).toBe(realpathSync(canonicalDraft));

      const lexicalDraft = join(linkedStore, 'qwen4-35b-a3b-dflash2');
      writeQwen435BDFlash2(lexicalDraft);
      expect(findDFlash2Draft(linkedShard, 'qwen4_exp')).toBe(lexicalDraft);
      expect(findDFlash2Draft(linkedShard, 'qwen4_exp', linkedStore)).toBe(lexicalDraft);
    } finally {
      rmSync(external, { recursive: true, force: true });
    }
  });

  it('returns external DFlash2 path from findExternalQwen4DFlash2Draft for Qwen4-35B-A3B when modelsDir lies outside native roots', () => {
    expect(findExternalQwen4DFlash2Draft(shardGguf)).toBeUndefined();
    writeQwen435BDFlash2(siblingDflash2);

    // Quant subfolder layout: modelsStore is dirname(dirname(modelDir)), outside dirname(modelDir) -> returned.
    expect(findExternalQwen4DFlash2Draft(shardGguf, modelsStore)).toBe(siblingDflash2);

    // Direct repo GGUF or directory: modelsStore == dirname(modelDir) -> native root handles it -> undefined.
    const directGguf = join(repoDir, 'Qwen4-35B-A3B-UD-Q4_K_XL.gguf');
    writeFileSync(directGguf, ggufStringKv([['general.architecture', 'qwen4exp']]));
    expect(findExternalQwen4DFlash2Draft(directGguf, modelsStore)).toBeUndefined();
    expect(findExternalQwen4DFlash2Draft(repoDir, modelsStore)).toBeUndefined();

    // Separate external modelsDir returns the external companion even for a direct repo layout.
    const externalStore = join(root, 'external-store');
    const externalCompanion = join(externalStore, 'qwen4-35b-a3b-dflash2');
    writeQwen435BDFlash2(externalCompanion);
    expect(findExternalQwen4DFlash2Draft(directGguf, externalStore)).toBe(externalCompanion);
  });

  it('rejects an incompatible Flash-Next 2560-wide embedded draft inside Qwen4-35B-A3B directory and configured repo targets', () => {
    const repoDraft = join(repoDir, 'draft');
    writeFlashNextDFlash2(repoDraft);

    // 1. Directory target (as queried by catalogWithState) with absent RadixArk sibling -> undefined.
    expect(findDFlash2Draft(repoDir, 'qwen4_exp')).toBeUndefined();
    expect(findDFlash2Draft(repoDir, 'qwen4_exp', modelsStore)).toBeUndefined();

    // 2. Configured repo directory (`config.json` beside `draft/`) -> still rejects 2560-wide draft for both dir and GGUF targets.
    writeFileSync(join(repoDir, 'config.json'), JSON.stringify({ model_type: 'qwen4_moe' }));
    expect(findDFlash2Draft(repoDir, 'qwen4_exp')).toBeUndefined();
    expect(findDFlash2Draft(repoDir, 'qwen4_exp', modelsStore)).toBeUndefined();
    expect(findDFlash2Draft(shardGguf, 'qwen4_exp')).toBeUndefined();
    expect(findDFlash2Draft(shardGguf, 'qwen4_exp', modelsStore)).toBeUndefined();

    // 3. HF directory target `qwen4-35b-a3b/` with incompatible 2560-wide `draft/` -> undefined.
    const hfDir = join(modelsStore, 'qwen4-35b-a3b');
    mkdirSync(hfDir, { recursive: true });
    writeFileSync(join(hfDir, 'config.json'), JSON.stringify({ model_type: 'qwen4_moe' }));
    writeFlashNextDFlash2(join(hfDir, 'draft'));
    expect(findDFlash2Draft(hfDir, 'qwen4_exp')).toBeUndefined();
    expect(findDFlash2Draft(hfDir, 'qwen4_exp', modelsStore)).toBeUndefined();

    // 4. Misnamed 2560-wide draft at canonical `qwen4-35b-a3b-dflash2/` is also rejected.
    writeFlashNextDFlash2(siblingDflash2);
    expect(isDraftCompanion(siblingDflash2, 'qwen4_exp', QWEN4_35B_DFLASH2.hfRepo)).toBe(false);
    expect(findDFlash2Draft(repoDir, 'qwen4_exp', modelsStore)).toBeUndefined();
    expect(findDFlash2Draft(shardGguf, 'qwen4_exp', modelsStore)).toBeUndefined();
    expect(findExternalQwen4DFlash2Draft(shardGguf, modelsStore)).toBeUndefined();

    // 5. Once the real RadixArk sibling is installed, it is discovered despite the incompatible embedded `draft/`.
    writeQwen435BDFlash2(siblingDflash2);
    expect(isDraftCompanion(siblingDflash2, 'qwen4_exp', QWEN4_35B_DFLASH2.hfRepo)).toBe(true);
    expect(findDFlash2Draft(repoDir, 'qwen4_exp', modelsStore)).toBe(siblingDflash2);
    expect(findDFlash2Draft(shardGguf, 'qwen4_exp', modelsStore)).toBe(siblingDflash2);
    expect(findDFlash2Draft(hfDir, 'qwen4_exp', modelsStore)).toBe(siblingDflash2);
    expect(findExternalQwen4DFlash2Draft(shardGguf, modelsStore)).toBe(siblingDflash2);
  });

  it('resolves nested dflash_config.num_target_layers and rejects conflicts for Qwen4-35B-A3B external discovery and isDraftCompanion', () => {
    // Nested `dflash_config.num_target_layers: 40` with top-level null is valid.
    writeQwen435BDFlash2(siblingDflash2, {
      num_target_layers: null,
      dflash_config: { num_target_layers: 40 },
    });
    expect(isDraftCompanion(siblingDflash2, 'qwen4_exp', QWEN4_35B_DFLASH2.hfRepo)).toBe(true);
    expect(findExternalQwen4DFlash2Draft(shardGguf, modelsStore)).toBe(siblingDflash2);

    // Matching top-level and nested values (40 == 40) is valid.
    writeQwen435BDFlash2(siblingDflash2, {
      num_target_layers: 40,
      dflash_config: { num_target_layers: 40 },
    });
    expect(isDraftCompanion(siblingDflash2, 'qwen4_exp', QWEN4_35B_DFLASH2.hfRepo)).toBe(true);
    expect(findExternalQwen4DFlash2Draft(shardGguf, modelsStore)).toBe(siblingDflash2);

    // Conflicting top-level vs nested `num_target_layers` (40 vs 48, or 48 vs 40) is rejected.
    writeQwen435BDFlash2(siblingDflash2, {
      num_target_layers: 40,
      dflash_config: { num_target_layers: 48 },
    });
    expect(isDraftCompanion(siblingDflash2, 'qwen4_exp', QWEN4_35B_DFLASH2.hfRepo)).toBe(false);
    expect(findExternalQwen4DFlash2Draft(shardGguf, modelsStore)).toBeUndefined();
    expect(findDFlash2Draft(shardGguf, 'qwen4_exp', modelsStore)).toBeUndefined();

    writeQwen435BDFlash2(siblingDflash2, {
      num_target_layers: 48,
      dflash_config: { num_target_layers: 40 },
    });
    expect(isDraftCompanion(siblingDflash2, 'qwen4_exp', QWEN4_35B_DFLASH2.hfRepo)).toBe(false);
    expect(findExternalQwen4DFlash2Draft(shardGguf, modelsStore)).toBeUndefined();
  });

  it('rejects a Qwen4-35B-A3B draft with matching hidden_size and weights but missing or non-object dflash_config', () => {
    for (const badConfig of [undefined, null, [], 'invalid']) {
      writeQwen435BDFlash2(siblingDflash2, { dflash_config: badConfig });
      expect(isDraftCompanion(siblingDflash2, 'qwen4_exp', QWEN4_35B_DFLASH2.hfRepo)).toBe(false);
      expect(isDraftCompanion(siblingDflash2, 'qwen4_exp')).toBe(false);
      expect(findExternalQwen4DFlash2Draft(shardGguf, modelsStore)).toBeUndefined();
      expect(findDFlash2Draft(shardGguf, 'qwen4_exp', modelsStore)).toBeUndefined();
    }
  });

  it('pairs qwen4-35b-a3b-nvfp4 directory checkpoints with qwen4-35b-a3b-dflash2 and enforces target geometry', () => {
    const nvfp4Dir = join(modelsStore, 'qwen4-35b-a3b-nvfp4');
    mkdirSync(nvfp4Dir, { recursive: true });
    writeFileSync(
      join(nvfp4Dir, 'config.json'),
      JSON.stringify({
        model_type: 'qwen4_moe',
        quantization_config: { quant_method: 'modelopt', quant_algo: 'MIXED_PRECISION' },
      }),
    );

    expect(draftCompanionForModel(nvfp4Dir, 'qwen4_exp')).toBe(QWEN4_35B_DFLASH2);
    expect(findDFlash2Draft(nvfp4Dir, 'qwen4_exp')).toBeUndefined();
    expect(findDFlash2Draft(nvfp4Dir, 'qwen4_exp', modelsStore)).toBeUndefined();

    // Incompatible 2560-wide Flash-Next draft inside `qwen4-35b-a3b-nvfp4/draft/` is rejected.
    writeFlashNextDFlash2(join(nvfp4Dir, 'draft'));
    expect(findDFlash2Draft(nvfp4Dir, 'qwen4_exp')).toBeUndefined();
    expect(findDFlash2Draft(nvfp4Dir, 'qwen4_exp', modelsStore)).toBeUndefined();

    // Sibling `qwen4-35b-a3b-dflash2` is discovered for both lexical and modelsDir lookups.
    writeQwen435BDFlash2(siblingDflash2);
    expect(findDFlash2Draft(nvfp4Dir, 'qwen4_exp')).toBe(siblingDflash2);
    expect(findDFlash2Draft(nvfp4Dir, 'qwen4_exp', modelsStore)).toBe(siblingDflash2);
    // Sibling inside dirname(modelDir) is handled by native lookup -> external helper returns undefined.
    expect(findExternalQwen4DFlash2Draft(nvfp4Dir, modelsStore)).toBeUndefined();

    // External modelsDir outside dirname(modelDir) is returned by `findExternalQwen4DFlash2Draft`.
    const externalStore = join(root, 'external-nvfp4-store');
    const externalCompanion = join(externalStore, 'qwen4-35b-a3b-dflash2');
    writeQwen435BDFlash2(externalCompanion);
    expect(findExternalQwen4DFlash2Draft(nvfp4Dir, externalStore)).toBe(externalCompanion);

    // A valid colocated 2048-wide `draft/` takes precedence over the shared sibling.
    const embedded = join(nvfp4Dir, 'draft');
    writeQwen435BDFlash2(embedded);
    expect(findDFlash2Draft(nvfp4Dir, 'qwen4_exp')).toBe(embedded);
    expect(findDFlash2Draft(nvfp4Dir, 'qwen4_exp', modelsStore)).toBe(embedded);
  });

  it('discovers the real on-disk qwen4-35b-a3b-dflash2 companion when present', () => {
    const modelsRoot = join(homedir(), '.mlx-node', 'models');
    const realShard = join(
      modelsRoot,
      'qwen4-35b-a3b-gguf',
      'UD-Q4_K_XL',
      'Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf',
    );
    const realDraft = join(modelsRoot, 'qwen4-35b-a3b-dflash2');
    if (!existsSync(realShard) || !isDFlash2Companion(realDraft)) return;
    expect(findDFlash2Draft(realShard, 'qwen4_exp')).toBe(realDraft);
    expect(findDFlash2Draft(realShard, 'qwen4_exp', modelsRoot)).toBe(realDraft);
  });
});

describe('Muse-Glimmer 1.5 -assistant companion discovery and sharded DFlash2 support', () => {
  let root: string;
  let modelsStore: string;

  beforeEach(() => {
    root = mkdtempSync(join(tmpdir(), 'mlx-muse15-draft-'));
    modelsStore = join(root, 'models');
    mkdirSync(modelsStore, { recursive: true });
  });

  afterEach(() => rmSync(root, { recursive: true, force: true }));

  function writeShardedDFlash2(
    path: string,
    shards: Record<string, string> = {
      'model-00001-of-00002.safetensors': 's1',
      'model-00002-of-00002.safetensors': 's2',
    },
  ): void {
    mkdirSync(path, { recursive: true });
    writeFileSync(join(path, 'config.json'), JSON.stringify({ architectures: ['DFlash2DraftModel'] }));
    const weightMap: Record<string, string> = {};
    let idx = 0;
    for (const [fileName, contents] of Object.entries(shards)) {
      weightMap[`layers.${idx++}.weight`] = fileName;
      writeFileSync(join(path, fileName), contents);
    }
    writeFileSync(join(path, 'model.safetensors.index.json'), JSON.stringify({ weight_map: weightMap }));
  }

  it('accepts sharded model.safetensors.index.json companions in isDFlash2Companion and rejects incomplete or unsafe indices', () => {
    const sharded = join(modelsStore, 'sharded-draft');
    writeShardedDFlash2(sharded);
    expect(isDFlash2Companion(sharded)).toBe(true);
    expect(isDraftCompanion(sharded, 'muse_glimmer')).toBe(true);
    expect(isDraftCompanion(sharded, 'qwen3_5')).toBe(true);

    // Removing one referenced shard marks it incomplete.
    rmSync(join(sharded, 'model-00002-of-00002.safetensors'));
    expect(isDFlash2Companion(sharded)).toBe(false);

    // Empty shard fails completeness.
    writeFileSync(join(sharded, 'model-00002-of-00002.safetensors'), '');
    expect(isDFlash2Companion(sharded)).toBe(false);

    // Path traversal in weight_map is rejected even if target file exists.
    const escapeFile = join(modelsStore, 'outside.safetensors');
    writeFileSync(escapeFile, 'secret');
    writeFileSync(
      join(sharded, 'model.safetensors.index.json'),
      JSON.stringify({ weight_map: { w: '../outside.safetensors' } }),
    );
    expect(isDFlash2Companion(sharded)).toBe(false);

    // Corrupt index JSON is rejected.
    writeFileSync(join(sharded, 'model.safetensors.index.json'), '{bad json');
    expect(isDFlash2Companion(sharded)).toBe(false);
  });

  it('pairs Muse-Glimmer-1.5-30B, -INT4, and -NVFP4 with their matched -assistant companions and draft/ subdir', () => {
    const baseTarget = join(modelsStore, 'Muse-Glimmer-1.5-30B');
    const int4Target = join(modelsStore, 'Muse-Glimmer-1.5-30B-INT4');
    const nvfp4Target = join(modelsStore, 'Muse-Glimmer-1.5-30B-NVFP4');
    const v1Target = join(modelsStore, 'Muse-Glimmer-30B');
    const int4Gguf = join(modelsStore, 'muse-glimmer-1.5-30b-gguf', 'Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf');
    for (const dir of [baseTarget, int4Target, nvfp4Target, v1Target, join(modelsStore, 'muse-glimmer-1.5-30b-gguf')]) {
      mkdirSync(dir, { recursive: true });
      writeFileSync(join(dir, 'config.json'), JSON.stringify({ model_type: 'muse_glimmer' }));
    }

    expect(MUSE_GLIMMER_15_ASSISTANT).toEqual({
      label: 'Muse-Glimmer-1.5-30B Assistant',
      hfRepo: 'meta-models/Muse-Glimmer-1.5-30B-assistant',
      sizeGb: 5.16,
    });
    expect(MUSE_GLIMMER_15_INT4_ASSISTANT).toEqual({
      label: 'Muse-Glimmer-1.5-30B INT4 Assistant',
      hfRepo: 'meta-models/Muse-Glimmer-1.5-30B-INT4-assistant',
      sizeGb: 1.63,
    });
    expect(MUSE_GLIMMER_15_NVFP4_ASSISTANT).toEqual({
      label: 'Muse-Glimmer-1.5-30B NVFP4 Assistant',
      hfRepo: 'meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant',
      sizeGb: 1.74,
    });

    expect(draftCompanionForModel(baseTarget, 'muse_glimmer')).toBe(MUSE_GLIMMER_15_ASSISTANT);
    expect(draftCompanionForModel(int4Target, 'muse_glimmer')).toBe(MUSE_GLIMMER_15_INT4_ASSISTANT);
    expect(draftCompanionForModel(nvfp4Target, 'muse_glimmer')).toBe(MUSE_GLIMMER_15_NVFP4_ASSISTANT);
    expect(draftCompanionForModel(int4Gguf, 'muse_glimmer')).toBe(MUSE_GLIMMER_15_INT4_ASSISTANT);
    // Muse-Glimmer 1.0, wrong family, and -assistant directories themselves never pair.
    expect(draftCompanionForModel(v1Target, 'muse_glimmer')).toBeUndefined();
    expect(draftCompanionForModel(baseTarget, 'qwen3_5')).toBeUndefined();
    expect(draftCompanionForModel(join(modelsStore, 'Muse-Glimmer-1.5-30B-assistant'), 'muse_glimmer')).toBeUndefined();

    const baseDraft = join(modelsStore, 'Muse-Glimmer-1.5-30B-assistant');
    const int4Draft = join(modelsStore, 'Muse-Glimmer-1.5-30B-INT4-assistant');
    const nvfp4Draft = join(modelsStore, 'Muse-Glimmer-1.5-30B-NVFP4-assistant');
    writeShardedDFlash2(baseDraft);
    writeShardedDFlash2(int4Draft);
    writeShardedDFlash2(nvfp4Draft);

    expect(findDFlash2Draft(baseTarget, 'muse_glimmer', modelsStore)).toBe(baseDraft);
    expect(findDFlash2Draft(int4Target, 'muse_glimmer', modelsStore)).toBe(int4Draft);
    expect(findDFlash2Draft(nvfp4Target, 'muse_glimmer', modelsStore)).toBe(nvfp4Draft);
    expect(findDFlash2Draft(int4Gguf, 'muse_glimmer', modelsStore)).toBe(int4Draft);
    expect(findDFlash2Draft(v1Target, 'muse_glimmer', modelsStore)).toBeUndefined();

    // Colocated <modelDir>/draft/ overrides sibling -assistant companion.
    const embedded = join(baseTarget, 'draft');
    writeShardedDFlash2(embedded);
    expect(findDFlash2Draft(baseTarget, 'muse_glimmer', modelsStore)).toBe(embedded);
  });
});
