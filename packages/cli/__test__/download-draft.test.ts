import { mkdirSync, mkdtempSync, rmSync, symlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { describe, expect, it } from 'vite-plus/test';

import {
  findGgufDraftConflicts,
  findPostDownloadGgufDraftConflicts,
  globSetLacksDraft,
  listExistingGgufDrafts,
  planGgufDrafts,
} from '../src/commands/download-model-helpers.js';

/** Build a minimal valid GGUF v3 header declaring `general.architecture` (0 tensors). */
function makeMinimalGgufHeader(architecture: string): Buffer {
  const key = Buffer.from('general.architecture', 'utf8');
  const val = Buffer.from(architecture, 'utf8');
  const buf = Buffer.alloc(4 + 4 + 8 + 8 + 8 + key.length + 4 + 8 + val.length);
  let off = 0;
  buf.write('GGUF', off, 'ascii');
  off += 4;
  buf.writeUInt32LE(3, off);
  off += 4;
  buf.writeBigUInt64LE(0n, off); // tensor_count
  off += 8;
  buf.writeBigUInt64LE(1n, off); // kv_count
  off += 8;
  buf.writeBigUInt64LE(BigInt(key.length), off);
  off += 8;
  key.copy(buf, off);
  off += key.length;
  buf.writeUInt32LE(8, off); // GGUF_TYPE_STRING
  off += 4;
  buf.writeBigUInt64LE(BigInt(val.length), off);
  off += 8;
  val.copy(buf, off);
  return buf;
}

function ggufU32(value: number): Buffer {
  const b = Buffer.alloc(4);
  b.writeUInt32LE(value);
  return b;
}

function ggufF32(value: number): Buffer {
  const b = Buffer.alloc(4);
  b.writeFloatLE(value);
  return b;
}

function ggufU64(value: number | bigint): Buffer {
  const b = Buffer.alloc(8);
  b.writeBigUInt64LE(BigInt(value));
  return b;
}

function ggufStr(value: string): Buffer {
  const bytes = Buffer.from(value, 'utf8');
  return Buffer.concat([ggufU64(bytes.length), bytes]);
}

function ggufKv(key: string, type: number, value: Buffer): Buffer {
  return Buffer.concat([ggufStr(key), ggufU32(type), value]);
}

function ggufU32Array(values: readonly number[]): Buffer {
  return Buffer.concat([ggufU32(4), ggufU64(values.length), ...values.map(ggufU32)]);
}

function tensorPayloadBytes(dimsGgml: readonly number[], dtype: number): number {
  const elements = dimsGgml.reduce((a, b) => a * b, 1);
  if (dtype === 0) return elements * 4; // F32
  if (dtype === 1 || dtype === 30) return elements * 2; // F16 / BF16
  if (dtype === 8) return (elements / 32) * 34; // Q8_0
  if (dtype === 40) return (elements / 64) * 36; // NVFP4
  throw new Error(`Unsupported test dtype ${dtype}`);
}

interface ValidMuseDFlashGgufOptions {
  readonly numHiddenLayers?: number;
  readonly blockSize?: number;
  readonly hiddenSize?: number;
  readonly intermediateSize?: number;
  readonly numAttentionHeads?: number;
  readonly numKeyValueHeads?: number;
  readonly headDim?: number;
  readonly slidingWindow?: number;
  readonly maxPositionEmbeddings?: number;
  readonly rmsNormEps?: number;
  readonly ropeTheta?: number;
  /** 1-based target layer indices (as stored in GGUF `dflash.target_layers`). */
  readonly targetLayers?: readonly number[];
  readonly maskTokenId?: number;
  readonly weightDtype?: number;
  readonly dflash2?: {
    readonly convKernelSize?: number;
    readonly convGroupSize?: number;
    readonly selectorRank?: number;
    readonly selectorTopK?: number;
    readonly vocabSize?: number;
  };
  readonly omitMetaKeys?: readonly string[];
  readonly extraMeta?: readonly Buffer[];
  readonly extraTensors?: ReadonlyArray<{
    readonly name: string;
    readonly mlxShape: readonly number[];
    readonly dtype?: number;
  }>;
  readonly omitTensors?: readonly string[];
}

/**
 * Build a minimal valid Muse-Glimmer DFlash (or DFlash2) GGUF v3 binary containing full
 * required metadata, tensor descriptors, and zero-padded payload bytes that pass every
 * check in `isValidMuseDFlashGgufSync` / native `preflight_muse_dflash_gguf_parsed`.
 */
function makeValidMuseDFlashGguf(opts: ValidMuseDFlashGgufOptions = {}): Buffer {
  const numHiddenLayers = opts.numHiddenLayers ?? 1;
  const blockSize = opts.blockSize ?? 2;
  const hiddenSize = opts.hiddenSize ?? 64;
  const intermediateSize = opts.intermediateSize ?? 128;
  const numAttentionHeads = opts.numAttentionHeads ?? 2;
  const numKeyValueHeads = opts.numKeyValueHeads ?? 1;
  const headDim = opts.headDim ?? 64;
  const slidingWindow = opts.slidingWindow ?? 128;
  const maxPositionEmbeddings = opts.maxPositionEmbeddings ?? 256;
  const rmsNormEps = opts.rmsNormEps ?? 1e-5;
  const ropeTheta = opts.ropeTheta ?? 10000;
  const targetLayers = opts.targetLayers ?? [1];
  const maskTokenId = opts.maskTokenId ?? 1;
  const weightDtype = opts.weightDtype ?? 0; // F32
  const omitMeta = new Set(opts.omitMetaKeys ?? []);
  const omitTensors = new Set(opts.omitTensors ?? []);

  const kvs: Array<readonly [string, Buffer]> = [
    ['general.architecture', ggufKv('general.architecture', 8, ggufStr('dflash'))],
    ['dflash.block_count', ggufKv('dflash.block_count', 4, ggufU32(numHiddenLayers))],
    ['dflash.block_size', ggufKv('dflash.block_size', 4, ggufU32(blockSize))],
    ['dflash.embedding_length', ggufKv('dflash.embedding_length', 4, ggufU32(hiddenSize))],
    ['dflash.feed_forward_length', ggufKv('dflash.feed_forward_length', 4, ggufU32(intermediateSize))],
    ['dflash.attention.head_count', ggufKv('dflash.attention.head_count', 4, ggufU32(numAttentionHeads))],
    ['dflash.attention.head_count_kv', ggufKv('dflash.attention.head_count_kv', 4, ggufU32(numKeyValueHeads))],
    ['dflash.attention.key_length', ggufKv('dflash.attention.key_length', 4, ggufU32(headDim))],
    ['dflash.attention.sliding_window', ggufKv('dflash.attention.sliding_window', 4, ggufU32(slidingWindow))],
    ['dflash.context_length', ggufKv('dflash.context_length', 4, ggufU32(maxPositionEmbeddings))],
    [
      'dflash.attention.layer_norm_rms_epsilon',
      ggufKv('dflash.attention.layer_norm_rms_epsilon', 6, ggufF32(rmsNormEps)),
    ],
    ['dflash.rope.freq_base', ggufKv('dflash.rope.freq_base', 6, ggufF32(ropeTheta))],
    ['dflash.target_layers', ggufKv('dflash.target_layers', 9, ggufU32Array(targetLayers))],
    ['tokenizer.ggml.mask_token_id', ggufKv('tokenizer.ggml.mask_token_id', 4, ggufU32(maskTokenId))],
    ['dflash.attention.causal', ggufKv('dflash.attention.causal', 7, Buffer.from([0]))],
  ];

  const queryWidth = numAttentionHeads * headDim;
  const kvWidth = numKeyValueHeads * headDim;
  const contextWidth = hiddenSize * targetLayers.length;

  const tensors: Array<{ name: string; mlxShape: readonly number[]; dtype: number }> = [
    { name: 'fc.weight', mlxShape: [hiddenSize, contextWidth], dtype: weightDtype },
    { name: 'enc.output_norm.weight', mlxShape: [hiddenSize], dtype: 0 },
    { name: 'output_norm.weight', mlxShape: [hiddenSize], dtype: 0 },
  ];
  for (let i = 0; i < numHiddenLayers; i++) {
    const b = `blk.${i}`;
    tensors.push(
      { name: `${b}.attn_norm.weight`, mlxShape: [hiddenSize], dtype: 0 },
      { name: `${b}.ffn_norm.weight`, mlxShape: [hiddenSize], dtype: 0 },
      { name: `${b}.attn_q_norm.weight`, mlxShape: [headDim], dtype: 0 },
      { name: `${b}.attn_k_norm.weight`, mlxShape: [headDim], dtype: 0 },
      { name: `${b}.attn_q.weight`, mlxShape: [queryWidth, hiddenSize], dtype: weightDtype },
      { name: `${b}.attn_k.weight`, mlxShape: [kvWidth, hiddenSize], dtype: weightDtype },
      { name: `${b}.attn_v.weight`, mlxShape: [kvWidth, hiddenSize], dtype: weightDtype },
      { name: `${b}.attn_output.weight`, mlxShape: [hiddenSize, queryWidth], dtype: weightDtype },
      { name: `${b}.ffn_gate.weight`, mlxShape: [intermediateSize, hiddenSize], dtype: weightDtype },
      { name: `${b}.ffn_up.weight`, mlxShape: [intermediateSize, hiddenSize], dtype: weightDtype },
      { name: `${b}.ffn_down.weight`, mlxShape: [hiddenSize, intermediateSize], dtype: weightDtype },
    );
  }

  if (opts.dflash2 !== undefined) {
    const convKernelSize = opts.dflash2.convKernelSize ?? 4;
    const convGroupSize = opts.dflash2.convGroupSize ?? 16;
    const selectorRank = opts.dflash2.selectorRank ?? 64;
    const selectorTopK = opts.dflash2.selectorTopK ?? 16;
    const vocabSize = opts.dflash2.vocabSize ?? 64;
    kvs.push(
      ['dflash.conv_kernel_size', ggufKv('dflash.conv_kernel_size', 4, ggufU32(convKernelSize))],
      ['dflash.conv_group_size', ggufKv('dflash.conv_group_size', 4, ggufU32(convGroupSize))],
      ['dflash.selector_rank', ggufKv('dflash.selector_rank', 4, ggufU32(selectorRank))],
      ['dflash.selector_top_k', ggufKv('dflash.selector_top_k', 4, ggufU32(selectorTopK))],
    );
    const convProjWidth = 2 * convKernelSize * (hiddenSize / convGroupSize);
    for (let i = 0; i < numHiddenLayers; i++) {
      const b = `blk.${i}`;
      tensors.push(
        { name: `${b}.attn_conv_base`, mlxShape: [2, convKernelSize, hiddenSize], dtype: 0 },
        { name: `${b}.attn_conv_proj.weight`, mlxShape: [convProjWidth, hiddenSize], dtype: weightDtype },
        { name: `${b}.ffn_conv_base`, mlxShape: [2, convKernelSize, hiddenSize], dtype: 0 },
        { name: `${b}.ffn_conv_proj.weight`, mlxShape: [convProjWidth, hiddenSize], dtype: weightDtype },
      );
    }
    tensors.push(
      { name: 'selector_hidden.weight', mlxShape: [selectorRank, hiddenSize], dtype: weightDtype },
      { name: 'selector_predecessor.weight', mlxShape: [vocabSize, selectorRank], dtype: weightDtype },
      { name: 'selector_successor.weight', mlxShape: [vocabSize, selectorRank], dtype: weightDtype },
    );
  }

  const finalKvs = [...kvs.filter(([k]) => !omitMeta.has(k)).map(([, buf]) => buf), ...(opts.extraMeta ?? [])];
  const finalTensors = [
    ...tensors.filter((t) => !omitTensors.has(t.name)),
    ...(opts.extraTensors ?? []).map((t) => ({ name: t.name, mlxShape: t.mlxShape, dtype: t.dtype ?? 0 })),
  ];

  const alignment = 32;
  let dataOffset = 0;
  const descriptors = finalTensors.map((t) => {
    const dimsGgml = [...t.mlxShape].reverse();
    const descriptor = Buffer.concat([
      ggufStr(t.name),
      ggufU32(dimsGgml.length),
      ...dimsGgml.map((d) => ggufU64(d)),
      ggufU32(t.dtype),
      ggufU64(dataOffset),
    ]);
    const byteSize = tensorPayloadBytes(dimsGgml, t.dtype);
    dataOffset += Math.ceil(byteSize / alignment) * alignment;
    return descriptor;
  });

  const head = Buffer.concat([
    Buffer.from('GGUF', 'ascii'),
    ggufU32(3),
    ggufU64(finalTensors.length),
    ggufU64(finalKvs.length),
    ...finalKvs,
    ...descriptors,
  ]);
  const alignedHead = Math.ceil(head.length / alignment) * alignment;
  return Buffer.concat([head, Buffer.alloc(alignedHead - head.length + dataOffset)]);
}

describe('planGgufDrafts — muse-glimmer', () => {
  const unslothRepo = [
    'README.md',
    'Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf',
    'Muse-Glimmer-1.5-30B-NVFP4.gguf',
    'Muse-Glimmer-1.5-30B-Q4_K_M.gguf',
    'dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf',
    'dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf',
    'dflash/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf',
    'dflash/dflash-Muse-Glimmer-1.5-30B-BF16.gguf',
  ];

  const expectedDefaultDraft =
    process.platform === 'darwin'
      ? 'dflash/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf'
      : 'dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf';

  it('adds the platform-preferred draft by default over root Q4_K_M and sibling drafts', () => {
    const target = ['Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf'];
    expect(planGgufDrafts([target], ['muse-glimmer'], unslothRepo, target)).toEqual({
      add: [{ path: expectedDefaultDraft, weight: target[0] }],
      without: [],
      conflicts: [],
    });
  });

  it('does not add a second draft when the selection already includes one (e.g. -g "*NVFP4*" or explicit Q8_0)', () => {
    const nvfp4Target = ['Muse-Glimmer-1.5-30B-NVFP4.gguf'];
    expect(
      planGgufDrafts([nvfp4Target], ['muse-glimmer'], unslothRepo, [
        ...nvfp4Target,
        'dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf',
      ]),
    ).toEqual({ add: [], without: [], conflicts: [] });

    const xlTarget = ['Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf'];
    expect(
      planGgufDrafts([xlTarget], ['muse-glimmer'], unslothRepo, [
        ...xlTarget,
        'dflash/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf',
      ]),
    ).toEqual({ add: [], without: [], conflicts: [] });
  });

  it('deduplicates a shared draft across multiple selected targets and handles subfolder targets', () => {
    const t1 = ['Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf'];
    const t2 = ['Muse-Glimmer-1.5-30B-NVFP4.gguf'];
    expect(planGgufDrafts([t1, t2], ['muse-glimmer', 'muse-glimmer'], unslothRepo, [...t1, ...t2])).toEqual({
      add: [{ path: expectedDefaultDraft, weight: t1[0] }],
      without: [],
      conflicts: [],
    });

    const subTarget = ['sub/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf'];
    const subRepo = [
      ...subTarget,
      'sub/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf',
      'sub/dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf',
    ];
    expect(planGgufDrafts([subTarget], ['muse-glimmer'], subRepo, subTarget)).toEqual({
      add: [{ path: 'sub/dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf', weight: subTarget[0] }],
      without: [],
      conflicts: [],
    });
  });

  it('reports conflicts when the selection contains tied best-tier drafts and fails closed on tied repo drafts', () => {
    const target = ['Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf'];
    const tiedRepo = [
      ...target,
      'dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf',
      'dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf',
    ];
    expect(planGgufDrafts([target], ['muse-glimmer'], tiedRepo, tiedRepo)).toEqual({
      add: [],
      without: [],
      conflicts: [
        {
          weight: target[0],
          tied: ['dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf', 'dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf'],
        },
      ],
    });
    expect(planGgufDrafts([target], ['muse-glimmer'], tiedRepo, target)).toEqual({
      add: [],
      without: [
        {
          weight: target[0],
          tied: ['dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf', 'dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf'],
        },
      ],
      conflicts: [],
    });
  });

  it('ignores non-muse-glimmer architectures', () => {
    const target = ['Qwen3.5-9B-UD-Q4_K_XL.gguf'];
    expect(
      planGgufDrafts([target], ['qwen35'], [...target, 'dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf'], target),
    ).toEqual({ add: [], without: [], conflicts: [] });
  });
});

describe('globSetLacksDraft', () => {
  it('detects when a locally downloaded Muse-Glimmer weight is missing its NVFP4 draft companion', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'mlx-download-draft-'));
    try {
      const weight = 'Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf';
      writeFileSync(join(dir, weight), makeMinimalGgufHeader('muse-glimmer'));
      const remotePaths = [
        weight,
        'dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf',
        'dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf',
      ];
      expect(await globSetLacksDraft(dir, [weight], remotePaths, ['*UD-Q4_K_XL*'])).toBe(true);

      mkdirSync(join(dir, 'dflash'), { recursive: true });
      writeFileSync(join(dir, 'dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf'), makeValidMuseDFlashGguf());
      expect(await globSetLacksDraft(dir, [weight], remotePaths, ['*UD-Q4_K_XL*'])).toBe(false);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});

describe('post-download DFlash draft conflict check across runs', () => {
  it('flags a two-run glob conflict when an earlier NVFP4 draft survives alongside a newly selected NVFP4 draft', () => {
    const dir = mkdtempSync(join(tmpdir(), 'mlx-download-draft-two-run-'));
    try {
      const weight = 'Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf';
      const firstDraft = 'dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf';
      const secondDraft = 'dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf';
      const repoPaths = [weight, firstDraft, secondDraft];

      // Run 1: ordinary glob run downloads target + root NVFP4 draft.
      const run1Selected = [weight, firstDraft];
      expect(planGgufDrafts([[weight]], ['muse-glimmer'], repoPaths, run1Selected).conflicts).toEqual([]);
      writeFileSync(join(dir, weight), makeMinimalGgufHeader('muse-glimmer'));
      writeFileSync(join(dir, firstDraft), makeValidMuseDFlashGguf());

      // Run 2: ordinary glob run selects target + dflash/ NVFP4 draft (no pruning).
      const run2Selected = [weight, secondDraft];
      // Single-run plan sees no conflict in run2Selected alone...
      expect(planGgufDrafts([[weight]], ['muse-glimmer'], repoPaths, run2Selected).conflicts).toEqual([]);
      // ...but combining with surviving on-disk drafts detects the same-tier tie before copying.
      const existingDrafts = listExistingGgufDrafts(dir, [[weight]]);
      expect(existingDrafts).toEqual([firstDraft]);
      expect(findGgufDraftConflicts([[weight]], ['muse-glimmer'], [...run2Selected, ...existingDrafts])).toEqual([
        {
          weight,
          tied: [firstDraft, secondDraft],
        },
      ]);

      // If Run 2 prunes the earlier draft (e.g. --complete), no conflict remains.
      const pruned = new Set([firstDraft]);
      const survivingAfterPrune = existingDrafts.filter((path) => !pruned.has(path));
      expect(findGgufDraftConflicts([[weight]], ['muse-glimmer'], [...run2Selected, ...survivingAfterPrune])).toEqual(
        [],
      );
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it('catches auto-planned draft conflicts against a surviving draft while allowing identical or lower-tier drafts', () => {
    const dir = mkdtempSync(join(tmpdir(), 'mlx-download-draft-surviving-'));
    try {
      const weight = 'sub/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf';
      const existingLower = 'sub/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf';
      const existingNvfp4 = 'sub/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf';
      const repoNvfp4 = 'sub/dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf';
      const repoPaths = [weight, repoNvfp4];

      mkdirSync(join(dir, 'sub'), { recursive: true });
      writeFileSync(join(dir, weight), makeMinimalGgufHeader('muse-glimmer'));
      writeFileSync(join(dir, existingLower), makeValidMuseDFlashGguf());

      // Surviving lower-tier Q4_K_M does not conflict with newly added NVFP4.
      const plan = planGgufDrafts([[weight]], ['muse-glimmer'], repoPaths, [weight]);
      expect(plan.add).toEqual([{ path: repoNvfp4, weight }]);
      const afterAdd = [weight, ...plan.add.map(({ path }) => path)];
      expect(
        findGgufDraftConflicts([[weight]], ['muse-glimmer'], [...afterAdd, ...listExistingGgufDrafts(dir, [[weight]])]),
      ).toEqual([]);

      // Adding a same-tier root NVFP4 draft on disk causes a tie with auto-added sub/dflash/ NVFP4.
      writeFileSync(join(dir, existingNvfp4), makeValidMuseDFlashGguf());
      expect(
        findGgufDraftConflicts([[weight]], ['muse-glimmer'], [...afterAdd, ...listExistingGgufDrafts(dir, [[weight]])]),
      ).toEqual([
        {
          weight,
          tied: [existingNvfp4, repoNvfp4],
        },
      ]);

      // Selecting the exact same NVFP4 draft already on disk is never a conflict.
      expect(findGgufDraftConflicts([[weight]], ['muse-glimmer'], [weight, existingNvfp4, existingNvfp4])).toEqual([]);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it('detects ambiguity on a draft-only glob selecting a second same-tier NVFP4 draft beside an installed target', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'mlx-download-draft-only-glob-'));
    try {
      const weight = 'Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf';
      const firstDraft = 'dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf';
      const secondDraft = 'dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf';
      const lowerDraft = 'dflash/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf';
      const remotePaths = [weight, firstDraft, secondDraft, lowerDraft];

      writeFileSync(join(dir, weight), makeMinimalGgufHeader('muse-glimmer'));
      writeFileSync(join(dir, firstDraft), makeValidMuseDFlashGguf());

      // Draft-only selection (`selectedTargets: []`): selecting a second same-tier NVFP4 draft in `dflash/`
      // must discover the installed `muse-glimmer` target from disk and report the tie before copying.
      expect(
        await findPostDownloadGgufDraftConflicts({
          outputDir: dir,
          selectedTargets: [],
          selectedArchitectures: [],
          plannedPaths: [secondDraft],
        }),
      ).toEqual([
        {
          weight,
          tied: [firstDraft, secondDraft],
        },
      ]);

      // Legacy short-circuit check (`globSetLacksDraft`) must also refuse to short-circuit on a conflicting draft-only glob.
      expect(await globSetLacksDraft(dir, [weight, firstDraft], remotePaths, ['*dflash*NVFP4*'])).toBe(true);
      expect(await globSetLacksDraft(dir, [weight, firstDraft], remotePaths, ['dflash/*NVFP4*'])).toBe(true);

      // A lower-tier Q8_0 draft or re-selecting the exact already-installed NVFP4 draft is unambiguous.
      expect(
        await findPostDownloadGgufDraftConflicts({
          outputDir: dir,
          selectedTargets: [],
          selectedArchitectures: [],
          plannedPaths: [lowerDraft],
        }),
      ).toEqual([]);
      expect(
        await findPostDownloadGgufDraftConflicts({
          outputDir: dir,
          selectedTargets: [],
          selectedArchitectures: [],
          plannedPaths: [firstDraft],
        }),
      ).toEqual([]);
      expect(await globSetLacksDraft(dir, [weight, firstDraft], [weight, firstDraft], ['*dflash*NVFP4*'])).toBe(false);

      // Pruning the existing draft (e.g. --complete) or pruning the installed target resolves the conflict.
      expect(
        await findPostDownloadGgufDraftConflicts({
          outputDir: dir,
          selectedTargets: [],
          selectedArchitectures: [],
          plannedPaths: [secondDraft],
          pruneList: [firstDraft],
        }),
      ).toEqual([]);
      expect(
        await findPostDownloadGgufDraftConflicts({
          outputDir: dir,
          selectedTargets: [],
          selectedArchitectures: [],
          plannedPaths: [secondDraft],
          pruneList: [weight],
        }),
      ).toEqual([]);

      // Subfolder layout: `sub/Muse-Glimmer-...` + `sub/dflash-...NVFP4.gguf` vs `sub/dflash/dflash-...NVFP4.gguf`.
      const subWeight = 'sub/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf';
      const subFirstDraft = 'sub/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf';
      const subSecondDraft = 'sub/dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf';
      mkdirSync(join(dir, 'sub'), { recursive: true });
      writeFileSync(join(dir, subWeight), makeMinimalGgufHeader('muse-glimmer'));
      writeFileSync(join(dir, subFirstDraft), makeValidMuseDFlashGguf());
      expect(
        await findPostDownloadGgufDraftConflicts({
          outputDir: dir,
          selectedTargets: [],
          selectedArchitectures: [],
          plannedPaths: [subSecondDraft],
        }),
      ).toEqual([
        {
          weight: subWeight,
          tied: [subFirstDraft, subSecondDraft],
        },
      ]);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it('skips corrupt or non-DFlash local drafts and deduplicates symlink aliases while rejecting valid ties', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'mlx-download-draft-eligibility-'));
    try {
      const weight = 'Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf';
      const rootNvfp4 = 'dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf';
      const nestedNvfp4 = 'dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf';

      writeFileSync(join(dir, weight), makeMinimalGgufHeader('muse-glimmer'));

      // 1. Corrupt/unreadable same-tier root NVFP4 draft alongside a newly selected valid nested NVFP4 draft:
      // must be skipped (matching native discovery), so no false conflict is raised.
      writeFileSync(join(dir, rootNvfp4), Buffer.from('not-a-valid-gguf'));
      expect(listExistingGgufDrafts(dir, [[weight]])).toEqual([]);
      expect(
        await findPostDownloadGgufDraftConflicts({
          outputDir: dir,
          selectedTargets: [[weight]],
          selectedArchitectures: ['muse-glimmer'],
          plannedPaths: [weight, nestedNvfp4],
        }),
      ).toEqual([]);

      // Truncated GGUF magic/version header is also skipped.
      writeFileSync(join(dir, rootNvfp4), Buffer.from('GGUF\x03\x00'));
      expect(listExistingGgufDrafts(dir, [[weight]])).toEqual([]);
      expect(
        await findPostDownloadGgufDraftConflicts({
          outputDir: dir,
          selectedTargets: [[weight]],
          selectedArchitectures: ['muse-glimmer'],
          plannedPaths: [weight, nestedNvfp4],
        }),
      ).toEqual([]);

      // Valid GGUF header with a non-DFlash architecture (e.g. muse-glimmer) is also skipped.
      writeFileSync(join(dir, rootNvfp4), makeMinimalGgufHeader('muse-glimmer'));
      expect(listExistingGgufDrafts(dir, [[weight]])).toEqual([]);
      expect(
        await findPostDownloadGgufDraftConflicts({
          outputDir: dir,
          selectedTargets: [[weight]],
          selectedArchitectures: ['muse-glimmer'],
          plannedPaths: [weight, nestedNvfp4],
        }),
      ).toEqual([]);

      // 2. Valid same-tier root NVFP4 draft (full valid Muse DFlash GGUF) alongside a newly selected nested NVFP4 draft:
      // must still be rejected as ambiguous.
      writeFileSync(join(dir, rootNvfp4), makeValidMuseDFlashGguf());
      expect(listExistingGgufDrafts(dir, [[weight]])).toEqual([rootNvfp4]);
      expect(
        await findPostDownloadGgufDraftConflicts({
          outputDir: dir,
          selectedTargets: [[weight]],
          selectedArchitectures: ['muse-glimmer'],
          plannedPaths: [weight, nestedNvfp4],
        }),
      ).toEqual([
        {
          weight,
          tied: [rootNvfp4, nestedNvfp4],
        },
      ]);

      // 3. Symlink alias pointing to the same canonical valid NVFP4 draft must deduplicate to one draft.
      mkdirSync(join(dir, 'dflash'), { recursive: true });
      let symlinkCreated = false;
      try {
        symlinkSync(join(dir, rootNvfp4), join(dir, nestedNvfp4));
        symlinkCreated = true;
      } catch {
        // Windows without Developer Mode / SeCreateSymbolicLinkPrivilege may refuse file symlinks.
      }
      if (symlinkCreated) {
        expect(listExistingGgufDrafts(dir, [[weight]])).toEqual([rootNvfp4]);
        expect(
          await findPostDownloadGgufDraftConflicts({
            outputDir: dir,
            selectedTargets: [[weight]],
            selectedArchitectures: ['muse-glimmer'],
            plannedPaths: [weight, nestedNvfp4],
          }),
        ).toEqual([]);
      }
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it('ignores local dflash-*.gguf with header-only, missing KVs, extra tensors, or split metadata', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'mlx-download-draft-malformed-'));
    try {
      const weight = 'Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf';
      const rootNvfp4 = 'dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf';
      const nestedNvfp4 = 'dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf';
      writeFileSync(join(dir, weight), makeMinimalGgufHeader('muse-glimmer'));

      const malformedCases: ReadonlyArray<readonly [string, Buffer]> = [
        ['header-only zero tensors', makeMinimalGgufHeader('dflash')],
        ['missing required dflash.block_size KV', makeValidMuseDFlashGguf({ omitMetaKeys: ['dflash.block_size'] })],
        ['missing required fc.weight tensor', makeValidMuseDFlashGguf({ omitTensors: ['fc.weight'] })],
        [
          'unexpected extra tensor',
          makeValidMuseDFlashGguf({ extraTensors: [{ name: 'extra.weight', mlxShape: [64], dtype: 0 }] }),
        ],
        [
          'split draft (split.count = 2)',
          makeValidMuseDFlashGguf({ extraMeta: [ggufKv('split.count', 4, ggufU32(2))] }),
        ],
      ];

      for (const [label, bytes] of malformedCases) {
        writeFileSync(join(dir, rootNvfp4), bytes);
        expect(listExistingGgufDrafts(dir, [[weight]]), label).toEqual([]);
        expect(
          await findPostDownloadGgufDraftConflicts({
            outputDir: dir,
            selectedTargets: [[weight]],
            selectedArchitectures: ['muse-glimmer'],
            plannedPaths: [weight, nestedNvfp4],
          }),
          label,
        ).toEqual([]);
      }
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it('ignores target-incompatible local drafts against <dir>/config.json or targetGeometry while flagging compatible ties', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'mlx-download-draft-target-geom-'));
    try {
      const weight = 'Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf';
      const rootNvfp4 = 'dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf';
      const nestedNvfp4 = 'dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf';
      writeFileSync(join(dir, weight), makeMinimalGgufHeader('muse-glimmer'));

      const targetGeometry = { hiddenSize: 64, numHiddenLayers: 4, vocabSize: 64 };
      const incompatibleCases: ReadonlyArray<readonly [string, Buffer]> = [
        ['hidden_size mismatch', makeValidMuseDFlashGguf({ hiddenSize: 128 })],
        ['target_layers references final target layer', makeValidMuseDFlashGguf({ targetLayers: [4] })],
        ['mask_token_id >= vocab_size', makeValidMuseDFlashGguf({ maskTokenId: 64 })],
        ['DFlash2 selector vocab mismatch', makeValidMuseDFlashGguf({ dflash2: { vocabSize: 128 } })],
      ];

      // 1. Via explicit passed targetGeometry (no local config.json yet, e.g. fresh --assets-repo install).
      for (const [label, bytes] of incompatibleCases) {
        writeFileSync(join(dir, rootNvfp4), bytes);
        expect(listExistingGgufDrafts(dir, [[weight]], { targetGeometry }), label).toEqual([]);
        expect(
          await findPostDownloadGgufDraftConflicts({
            outputDir: dir,
            selectedTargets: [[weight]],
            selectedArchitectures: ['muse-glimmer'],
            plannedPaths: [weight, nestedNvfp4],
            targetGeometry,
          }),
          label,
        ).toEqual([]);
      }

      // 2. Via local <outputDir>/config.json (preferred over fallback targetGeometry).
      writeFileSync(
        join(dir, 'config.json'),
        JSON.stringify({
          model_type: 'muse_glimmer',
          text_config: {
            hidden_size: targetGeometry.hiddenSize,
            num_hidden_layers: targetGeometry.numHiddenLayers,
            vocab_size: targetGeometry.vocabSize,
          },
        }),
      );
      for (const [label, bytes] of incompatibleCases) {
        writeFileSync(join(dir, rootNvfp4), bytes);
        expect(listExistingGgufDrafts(dir, [[weight]]), `config.json: ${label}`).toEqual([]);
        expect(
          await findPostDownloadGgufDraftConflicts({
            outputDir: dir,
            selectedTargets: [[weight]],
            selectedArchitectures: ['muse-glimmer'],
            plannedPaths: [weight, nestedNvfp4],
          }),
          `config.json: ${label}`,
        ).toEqual([]);
      }

      // 3. Compatible valid DFlash2 draft matching <outputDir>/config.json still triggers same-tier conflict.
      writeFileSync(
        join(dir, rootNvfp4),
        makeValidMuseDFlashGguf({
          hiddenSize: 64,
          targetLayers: [1, 3],
          maskTokenId: 1,
          weightDtype: 40, // NVFP4
          dflash2: { convKernelSize: 4, convGroupSize: 16, selectorRank: 64, selectorTopK: 16, vocabSize: 64 },
        }),
      );
      expect(listExistingGgufDrafts(dir, [[weight]])).toEqual([rootNvfp4]);
      expect(
        await findPostDownloadGgufDraftConflicts({
          outputDir: dir,
          selectedTargets: [[weight]],
          selectedArchitectures: ['muse-glimmer'],
          plannedPaths: [weight, nestedNvfp4],
        }),
      ).toEqual([
        {
          weight,
          tied: [rootNvfp4, nestedNvfp4],
        },
      ]);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});
