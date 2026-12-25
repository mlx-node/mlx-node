import { execFileSync } from 'node:child_process';
import { closeSync, ftruncateSync, mkdtempSync, openSync, rmSync, writeFileSync, writeSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { ggufArchitecture } from '@mlx-node/core';
import { afterEach, beforeEach, describe, expect, it } from 'vite-plus/test';

import {
  isValidMuseDFlashGgufSync,
  parseMuseTargetGeometryFromConfig,
  readGgufArchitecture,
  readGgufArchitectureSync,
  readGgufDiscoveryMetadata,
  readGgufDiscoveryMetadataSync,
  readGgufHeader,
  readGgufSourceArchitecture,
} from '../src/gguf-metadata.js';
import { detectModelType } from '../src/model-detection.js';

function u32(value: number): Buffer {
  const result = Buffer.alloc(4);
  result.writeUInt32LE(value);
  return result;
}
function u64(value: number | bigint): Buffer {
  const result = Buffer.alloc(8);
  result.writeBigUInt64LE(BigInt(value));
  return result;
}
function str(value: string): Buffer {
  const text = Buffer.from(value);
  return Buffer.concat([u64(text.length), text]);
}
function entry(key: string, type: number, value: Buffer): Buffer {
  return Buffer.concat([str(key), u32(type), value]);
}
function header(entries: Buffer[]): Buffer {
  return Buffer.concat([Buffer.from('GGUF'), u32(3), u64(0), u64(entries.length), ...entries]);
}
const architecture = (value = 'qwen35') => entry('general.architecture', 8, str(value));
let root: string;
let path: string;
beforeEach(() => {
  root = mkdtempSync(join(tmpdir(), 'gguf-metadata-'));
  path = join(root, 'model.gguf');
});
afterEach(() => rmSync(root, { recursive: true, force: true }));

describe('native-free GGUF metadata', () => {
  it.each([
    [0, 1],
    [1, 1],
    [2, 2],
    [3, 2],
    [4, 4],
    [5, 4],
    [6, 4],
    [7, 1],
    [10, 8],
    [11, 8],
    [12, 8],
  ])('matches native detection past scalar and array type %i', async (type, size) => {
    writeFileSync(
      path,
      header([
        entry('scalar', type, Buffer.alloc(size)),
        entry('array', 9, Buffer.concat([u32(type), u64(3), Buffer.alloc(size * 3)])),
        architecture(),
      ]),
    );
    await expect(readGgufArchitecture(path)).resolves.toBe('qwen35');
    await expect(readGgufArchitecture(path)).resolves.toBe(ggufArchitecture(path));
    expect(readGgufArchitectureSync(path)).toBe('qwen35');
  });

  it('skips tokenizer strings across buffer boundaries', async () => {
    writeFileSync(
      path,
      header([
        entry(
          'tokenizer.ggml.tokens',
          9,
          Buffer.concat([u32(8), u64(3), str('x'.repeat(130_000)), str('中文'), str('')]),
        ),
        architecture('muse-glimmer'),
        entry('trailing-metadata', 8, str('more')),
      ]),
    );
    await expect(readGgufArchitecture(path)).resolves.toBe('muse-glimmer');
    await expect(readGgufArchitecture(path)).resolves.toBe(ggufArchitecture(path));
    expect(readGgufArchitectureSync(path)).toBe('muse-glimmer');
  });

  // Splash `GgufFile::parse`: a key holds one value.
  it('refuses a repeated metadata key like the native parser', async () => {
    writeFileSync(path, header([architecture('gemma4'), architecture('muse-glimmer')]));
    await expect(readGgufArchitecture(path)).rejects.toThrow('duplicate GGUF metadata key: general.architecture');
    expect(() => ggufArchitecture(path)).toThrow('duplicate GGUF metadata key: general.architecture');
    expect(() => readGgufArchitectureSync(path)).toThrow('duplicate GGUF metadata key: general.architecture');
  });

  const bytes = (data: Buffer) => (file: string) => writeFileSync(file, data);
  const manyKeys = Array.from({ length: 16384 }, (_, i) => entry(`key.${i}`, 0, Buffer.alloc(1)));
  const manyTensors = header([architecture()]);
  manyTensors.writeBigUInt64LE(16385n, 8);
  /** A sparse file whose one key is 200 MiB long: under the string limit, over the header limit. */
  const longKey = (file: string): void => {
    const fd = openSync(file, 'w');
    try {
      writeSync(fd, Buffer.concat([Buffer.from('GGUF'), u32(3), u64(0), u64(1), u64(200 * 1024 * 1024)]));
      ftruncateSync(fd, 210 * 1024 * 1024);
    } finally {
      closeSync(fd);
    }
  };
  it.each<[string, (file: string) => void, string]>([
    ['bad magic', bytes(Buffer.from('oops')), 'Not a GGUF file'],
    ['old version', bytes(Buffer.concat([Buffer.from('GGUF'), u32(2), u64(0), u64(0)])), 'Unsupported GGUF version'],
    ['missing architecture', bytes(header([])), 'non-empty general.architecture'],
    ['empty architecture', bytes(header([architecture('')])), 'non-empty general.architecture'],
    [
      'wrong architecture type',
      bytes(header([entry('general.architecture', 4, u32(3))])),
      'non-empty general.architecture',
    ],
    ['truncated header', bytes(header([architecture()]).subarray(0, 18)), 'Truncated or oversized GGUF metadata'],
    ['truncated string', bytes(header([architecture()]).subarray(0, -1)), 'Truncated or oversized GGUF metadata'],
    [
      'truncated scalar array',
      bytes(header([entry('array', 9, Buffer.concat([u32(4), u64(3), u32(1)]))])),
      'Truncated or oversized GGUF metadata',
    ],
    [
      'truncated string array',
      bytes(header([entry('array', 9, Buffer.concat([u32(8), u64(2), str('only-one')]))])),
      'Truncated or oversized GGUF metadata',
    ],
    ['invalid metadata type', bytes(header([entry('bad', 99, Buffer.alloc(0))])), 'Unsupported GGUF metadata type'],
    [
      'invalid array type',
      bytes(header([entry('bad', 9, Buffer.concat([u32(99), u64(0)]))])),
      'Unsupported GGUF array element type',
    ],
    ['oversized string', bytes(header([entry('bad', 8, u64(2n ** 63n))])), 'Oversized GGUF metadata length'],
    [
      'oversized array',
      bytes(header([entry('bad', 9, Buffer.concat([u32(4), u64(2n ** 63n)]))])),
      'Oversized GGUF metadata length',
    ],
    // The header limits of `readGgufHeader` and the native parser: 16384 keys, 16384 tensors, 128 MiB.
    [
      'more keys than the limit',
      bytes(header([...manyKeys, architecture()])),
      'implausible GGUF header counts: 0 tensors, 16385 keys',
    ],
    ['more tensors than the limit', bytes(manyTensors), 'implausible GGUF header counts: 16385 tensors, 1 keys'],
    ['a key past the header byte limit', longKey, `GGUF header exceeds ${128 * 1024 * 1024} bytes`],
  ])('rejects %s without allocation or unbounded reads', async (_name, write, expected) => {
    write(path);
    await expect(readGgufArchitecture(path)).rejects.toThrow(expected);
    expect(() => readGgufArchitectureSync(path)).toThrow(expected);
  });

  it('reads a skipped array in discovery without holding it', async () => {
    const ignored = 32 * 1024 * 1024;
    const bytes = header([
      entry('ignored', 9, Buffer.concat([u32(0), u64(ignored), Buffer.alloc(ignored)])),
      architecture(),
      entry('trailing-metadata', 8, str('more')),
    ]);
    let requested = 0;
    const read = async (position: number, length: number) => {
      requested += length;
      return bytes.subarray(position, position + length);
    };
    await expect(readGgufSourceArchitecture(read, bytes.length)).resolves.toBe('qwen35');
    expect(requested).toBeLessThan(1024 * 1024);
  });

  it.skipIf(process.platform === 'win32')('refuses FIFO metadata files without blocking discovery', async () => {
    execFileSync('mkfifo', [path]);
    await expect(readGgufArchitecture(path)).rejects.toThrow('regular file');
    expect(() => readGgufArchitectureSync(path)).toThrow('regular file');
    execFileSync('mkfifo', [join(root, 'config.json')]);
    await expect(detectModelType(root)).rejects.toThrow('Cannot detect model type');
  });

  it('reads clip projector fields and architecture embedding_length regardless of key order', async () => {
    const i32 = (value: number): Buffer => {
      const result = Buffer.alloc(4);
      result.writeInt32LE(value);
      return result;
    };
    const i64 = (value: bigint): Buffer => {
      const result = Buffer.alloc(8);
      result.writeBigInt64LE(value);
      return result;
    };
    // Projector metadata: clip.projector_type, clip.has_vision_encoder, clip.vision.projection_dim.
    // `clip.vision.embedding_length` must not populate `embeddingLength` for architecture `clip`.
    writeFileSync(
      path,
      header([
        architecture('clip'),
        entry('clip.projector_type', 8, str('qwen3vl_merger')),
        entry('clip.has_vision_encoder', 7, Buffer.from([1])),
        entry('clip.vision.projection_dim', 4, u32(2560)),
        entry('clip.vision.embedding_length', 4, u32(1152)),
      ]),
    );
    const expectedClip = {
      architecture: 'clip',
      clipProjectorType: 'qwen3vl_merger',
      hasVisionEncoder: true,
      projectionDim: 2560,
    };
    await expect(readGgufDiscoveryMetadata(path)).resolves.toEqual(expectedClip);
    expect(readGgufDiscoveryMetadataSync(path)).toEqual(expectedClip);

    // Backbone embedding_length appearing BEFORE general.architecture, plus INT32/UINT64/INT64/BOOL(false).
    for (const [type, buf, expected] of [
      [4, u32(2560), 2560],
      [5, i32(2560), 2560],
      [10, u64(2560), 2560],
      [11, i64(2560n), 2560],
    ] as const) {
      writeFileSync(
        path,
        header([
          entry('qwen4exp.embedding_length', type, buf),
          entry('clip.has_vision_encoder', 7, Buffer.from([0])),
          architecture('qwen4exp'),
        ]),
      );
      const expectedBackbone = {
        architecture: 'qwen4exp',
        hasVisionEncoder: false,
        embeddingLength: expected,
      };
      await expect(readGgufDiscoveryMetadata(path)).resolves.toEqual(expectedBackbone);
      expect(readGgufDiscoveryMetadataSync(path)).toEqual(expectedBackbone);
    }

    // Hy4-flash projector + backbone fields: clip.projector_type="hy_v4_flash",
    // clip.has_vision_encoder=true, clip.vision.projection_dim, hy_v4_flash.embedding_length.
    writeFileSync(
      path,
      header([
        architecture('clip'),
        entry('clip.projector_type', 8, str('hy_v4_flash')),
        entry('clip.has_vision_encoder', 7, Buffer.from([1])),
        entry('clip.vision.projection_dim', 4, u32(4096)),
      ]),
    );
    const expectedHy4Clip = {
      architecture: 'clip',
      clipProjectorType: 'hy_v4_flash',
      hasVisionEncoder: true,
      projectionDim: 4096,
    };
    await expect(readGgufDiscoveryMetadata(path)).resolves.toEqual(expectedHy4Clip);
    expect(readGgufDiscoveryMetadataSync(path)).toEqual(expectedHy4Clip);

    writeFileSync(path, header([entry('hy_v4_flash.embedding_length', 4, u32(4096)), architecture('hy_v4_flash')]));
    const expectedHy4Backbone = {
      architecture: 'hy_v4_flash',
      embeddingLength: 4096,
    };
    await expect(readGgufDiscoveryMetadata(path)).resolves.toEqual(expectedHy4Backbone);
    expect(readGgufDiscoveryMetadataSync(path)).toEqual(expectedHy4Backbone);

    // Backbone `${architecture}.context_length` appearing BEFORE general.architecture across integer types,
    // ignoring unrelated architecture prefixes and non-positive values.
    for (const [type, buf, expected] of [
      [4, u32(1_048_576), 1_048_576],
      [5, i32(1_048_576), 1_048_576],
      [10, u64(1_048_576), 1_048_576],
      [11, i64(1_048_576n), 1_048_576],
    ] as const) {
      writeFileSync(
        path,
        header([
          entry('qwen4exp.context_length', type, buf),
          entry('other.context_length', 4, u32(4096)),
          architecture('qwen4exp'),
        ]),
      );
      const expectedCtx = {
        architecture: 'qwen4exp',
        contextLength: expected,
      };
      await expect(readGgufDiscoveryMetadata(path)).resolves.toEqual(expectedCtx);
      expect(readGgufDiscoveryMetadataSync(path)).toEqual(expectedCtx);
    }

    for (const [type, buf] of [
      [4, u32(0)],
      [5, i32(-1)],
    ] as const) {
      writeFileSync(path, header([entry('qwen4exp.context_length', type, buf), architecture('qwen4exp')]));
      await expect(readGgufDiscoveryMetadata(path)).resolves.toEqual({ architecture: 'qwen4exp' });
      expect(readGgufDiscoveryMetadataSync(path)).toEqual({ architecture: 'qwen4exp' });
    }
  });

  it('classifies plain dense qwen3 vs legacy Qwen3.5 hybrid and MoE headers consistently in async and sync readers', async () => {
    // Plain dense Qwen3 with dense tensors stays dense (isQwen3NonDense omitted).
    writeFileSync(
      path,
      tinyGguf(
        [architecture('qwen3'), entry('qwen3.block_count', 4, u32(1))],
        [
          ['blk.0.attn_q.weight', [8, 8]],
          ['blk.0.ffn_gate.weight', [8, 8]],
        ],
      ).bytes,
    );
    await expect(readGgufDiscoveryMetadata(path)).resolves.toEqual({ architecture: 'qwen3' });
    expect(readGgufDiscoveryMetadataSync(path)).toEqual({ architecture: 'qwen3' });

    // Metadata markers (even appearing BEFORE general.architecture) mark non-dense qwen3.
    for (const marker of [
      entry('qwen3.full_attention_interval', 4, u32(4)),
      entry('qwen3.ssm.state_size', 4, u32(128)),
      entry('qwen3.ssm.conv_kernel', 4, u32(4)),
      entry('qwen3.expert_count', 4, u32(128)),
    ]) {
      writeFileSync(path, header([marker, architecture('qwen3')]));
      await expect(readGgufDiscoveryMetadata(path)).resolves.toEqual({ architecture: 'qwen3', isQwen3NonDense: true });
      expect(readGgufDiscoveryMetadataSync(path)).toEqual({ architecture: 'qwen3', isQwen3NonDense: true });
    }

    // Tensor-only hybrid / MoE markers (plain metadata) also mark non-dense qwen3.
    for (const tensorName of [
      'blk.0.ssm_out.weight',
      'blk.0.attn_qkv.weight',
      'blk.0.attn_gate.weight',
      'blk.0.ffn_gate_exps.weight',
      'blk.0.ffn_gate_inp.weight',
      'model.layers.1.linear_attn.in_proj_qkv.weight',
    ]) {
      writeFileSync(
        path,
        tinyGguf(
          [architecture('qwen3'), entry('qwen3.block_count', 4, u32(1))],
          [
            ['blk.0.attn_q.weight', [8, 8]],
            [tensorName, [8, 8]],
          ],
        ).bytes,
      );
      await expect(readGgufDiscoveryMetadata(path), tensorName).resolves.toEqual({
        architecture: 'qwen3',
        isQwen3NonDense: true,
      });
      expect(readGgufDiscoveryMetadataSync(path), tensorName).toEqual({
        architecture: 'qwen3',
        isQwen3NonDense: true,
      });
    }
  });

  it('classifies split qwen3 GGUF sets across all shard headers, including later shards without general.architecture', async () => {
    const u16 = (value: number): Buffer => {
      const result = Buffer.alloc(2);
      result.writeUInt16LE(value);
      return result;
    };
    const splitDir = mkdtempSync(join(root, 'split-qwen3-'));
    const denseShard1 = join(splitDir, 'Qwen3-Dense-Q4_K_M-00001-of-00002.gguf');
    const denseShard2 = join(splitDir, 'Qwen3-Dense-Q4_K_M-00002-of-00002.gguf');
    writeFileSync(
      denseShard1,
      tinyGguf(
        [
          architecture('qwen3'),
          entry('qwen3.block_count', 4, u32(2)),
          entry('split.no', 2, u16(0)),
          entry('split.count', 2, u16(2)),
        ],
        [
          ['blk.0.attn_q.weight', [8, 8]],
          ['blk.0.ffn_gate.weight', [8, 8]],
        ],
      ).bytes,
    );
    // Later llama.cpp split shards omit general.architecture.
    writeFileSync(
      denseShard2,
      tinyGguf(
        [entry('split.no', 2, u16(1)), entry('split.count', 2, u16(2))],
        [
          ['blk.1.attn_q.weight', [8, 8]],
          ['blk.1.ffn_gate.weight', [8, 8]],
        ],
      ).bytes,
    );
    await expect(readGgufDiscoveryMetadata(denseShard1)).resolves.toEqual({ architecture: 'qwen3' });
    expect(readGgufDiscoveryMetadataSync(denseShard1)).toEqual({ architecture: 'qwen3' });

    // Missing sibling shard (incomplete split set) does not crash discovery.
    const incompleteShard1 = join(splitDir, 'Qwen3-Incomplete-Q4_K_M-00001-of-00002.gguf');
    writeFileSync(
      incompleteShard1,
      tinyGguf(
        [architecture('qwen3'), entry('split.no', 2, u16(0)), entry('split.count', 2, u16(2))],
        [['blk.0.attn_q.weight', [8, 8]]],
      ).bytes,
    );
    await expect(readGgufDiscoveryMetadata(incompleteShard1)).resolves.toEqual({ architecture: 'qwen3' });
    expect(readGgufDiscoveryMetadataSync(incompleteShard1)).toEqual({ architecture: 'qwen3' });

    // Hybrid/MoE tensor descriptors on shard 2 (without general.architecture) mark non-dense in async & sync.
    const shard2Cases: ReadonlyArray<readonly [string, Buffer[], Buffer[], [string, number[]][]]> = [
      [
        'ssm-tensor',
        [entry('split.no', 2, u16(0)), entry('split.count', 2, u16(2))],
        [entry('split.no', 2, u16(1)), entry('split.count', 2, u16(2))],
        [['blk.1.ssm_a', [8]]],
      ],
      [
        'ssm-tensor-implicit-split-no',
        [entry('split.count', 2, u16(2))],
        [entry('split.no', 2, u16(1)), entry('split.count', 2, u16(2))],
        [['blk.1.ssm_a', [8]]],
      ],
      [
        'moe-tensor',
        [entry('split.no', 2, u16(0)), entry('split.count', 2, u16(2))],
        [entry('split.no', 2, u16(1)), entry('split.count', 2, u16(2))],
        [['blk.1.ffn_gate_exps.weight', [8, 8]]],
      ],
      [
        'hybrid-shape-across-shards',
        [entry('split.no', 2, u16(0)), entry('split.count', 2, u16(2))],
        [entry('split.no', 2, u16(1)), entry('split.count', 2, u16(2))],
        [
          ['linear_attn.in_proj_qkv.weight', [8, 8]],
          ['linear_attn.in_proj_z.weight', [8, 8]],
          ['linear_attn.out_proj.weight', [8, 8]],
        ],
      ],
    ];
    for (const [label, shard1SplitKv, shard2Kv, shard2Tensors] of shard2Cases) {
      const caseDir = mkdtempSync(join(splitDir, `${label}-`));
      const shard1 = join(caseDir, `Legacy-Qwen3-${label}-00001-of-00002.gguf`);
      const shard2 = join(caseDir, `Legacy-Qwen3-${label}-00002-of-00002.GGUF`);
      writeFileSync(
        shard1,
        tinyGguf(
          [architecture('qwen3'), entry('qwen3.block_count', 4, u32(2)), ...shard1SplitKv],
          [
            ['blk.0.attn_q.weight', [8, 8]],
            ['blk.0.ffn_gate.weight', [8, 8]],
          ],
        ).bytes,
      );
      writeFileSync(shard2, tinyGguf(shard2Kv, shard2Tensors).bytes);
      await expect(readGgufDiscoveryMetadata(shard1), label).resolves.toEqual({
        architecture: 'qwen3',
        isQwen3NonDense: true,
      });
      expect(readGgufDiscoveryMetadataSync(shard1), label).toEqual({
        architecture: 'qwen3',
        isQwen3NonDense: true,
      });
    }
  });

  it('ignores sibling KV metadata on split dense qwen3 shards, matching native merge_split_headers', async () => {
    const u16 = (value: number): Buffer => {
      const result = Buffer.alloc(2);
      result.writeUInt16LE(value);
      return result;
    };
    const splitDir = mkdtempSync(join(root, 'split-qwen3-stale-kv-'));
    const shard1 = join(splitDir, 'Qwen3-Dense-StaleKv-00001-of-00002.gguf');
    const shard2 = join(splitDir, 'Qwen3-Dense-StaleKv-00002-of-00002.gguf');
    writeFileSync(
      shard1,
      tinyGguf(
        [
          architecture('qwen3'),
          entry('qwen3.block_count', 4, u32(2)),
          entry('split.no', 2, u16(0)),
          entry('split.count', 2, u16(2)),
        ],
        [
          ['blk.0.attn_q.weight', [8, 8]],
          ['blk.0.ffn_gate.weight', [8, 8]],
        ],
      ).bytes,
    );
    // Native `merge_split_headers` keeps only part 1's metadata and merges only
    // tensors from parts 2..N, so stale KV keys on shard 2 must not reject a dense model.
    writeFileSync(
      shard2,
      tinyGguf(
        [
          entry('split.no', 2, u16(1)),
          entry('split.count', 2, u16(2)),
          entry('qwen3.full_attention_interval', 4, u32(4)),
          entry('qwen3.ssm.state_size', 4, u32(128)),
          entry('qwen3.expert_count', 4, u32(128)),
        ],
        [
          ['blk.1.attn_q.weight', [8, 8]],
          ['blk.1.ffn_gate.weight', [8, 8]],
        ],
      ).bytes,
    );
    await expect(readGgufDiscoveryMetadata(shard1)).resolves.toEqual({ architecture: 'qwen3' });
    expect(readGgufDiscoveryMetadataSync(shard1)).toEqual({ architecture: 'qwen3' });
  });

  it('never scans sibling shards when split.count <= 1, absent, invalid, non-first, or mismatched with filename', async () => {
    const u16 = (value: number): Buffer => {
      const result = Buffer.alloc(2);
      result.writeUInt16LE(value);
      return result;
    };
    const i32 = (value: number): Buffer => {
      const result = Buffer.alloc(4);
      result.writeInt32LE(value);
      return result;
    };
    const hybridShard2 = tinyGguf(
      [entry('split.no', 2, u16(1)), entry('split.count', 2, u16(2))],
      [['blk.1.ssm_a', [8]]],
    ).bytes;

    // Single/merged files named `*-00001-of-00002.gguf` (split.count 0, 1, absent, bool, negative,
    // or non-zero split.no) must match native `resolve_main_parts` and never read shard 2.
    const sameNameCases: ReadonlyArray<readonly [string, Buffer[]]> = [
      ['merged-split-count-0', [entry('split.count', 2, u16(0))]],
      ['single-split-count-1', [entry('split.count', 2, u16(1))]],
      ['absent-split-count', []],
      ['bool-true-split-count', [entry('split.count', 7, Buffer.from([1]))]],
      ['negative-i32-split-count', [entry('split.count', 5, i32(-1))]],
      ['non-zero-split-no', [entry('split.count', 2, u16(2)), entry('split.no', 2, u16(1))]],
      ['bool-true-split-no', [entry('split.count', 2, u16(2)), entry('split.no', 7, Buffer.from([1]))]],
      ['negative-i32-split-no', [entry('split.count', 2, u16(2)), entry('split.no', 5, i32(-1))]],
    ];
    for (const [label, extraKv] of sameNameCases) {
      const caseDir = mkdtempSync(join(root, `no-split-${label}-`));
      const part1 = join(caseDir, 'model-00001-of-00002.gguf');
      const part2 = join(caseDir, 'model-00002-of-00002.gguf');
      writeFileSync(
        part1,
        tinyGguf(
          [architecture('qwen3'), entry('qwen3.block_count', 4, u32(1)), ...extraKv],
          [
            ['blk.0.attn_q.weight', [8, 8]],
            ['blk.0.ffn_gate.weight', [8, 8]],
          ],
        ).bytes,
      );
      writeFileSync(part2, hybridShard2);
      await expect(readGgufDiscoveryMetadata(part1), label).resolves.toEqual({ architecture: 'qwen3' });
      expect(readGgufDiscoveryMetadataSync(part1), label).toEqual({ architecture: 'qwen3' });
    }

    // Mismatched filenames (`split.count: 2` does not match `-00001-of-00002.gguf`) must not scan siblings.
    const filenameMismatchCases: ReadonlyArray<readonly [string, string, string[]]> = [
      ['plain-name', 'model.gguf', ['model-00001-of-00002.gguf', 'model-00002-of-00002.gguf']],
      ['wrong-total', 'model-00001-of-00003.gguf', ['model-00002-of-00003.gguf', 'model-00002-of-00002.gguf']],
      ['uppercase-of', 'model-00001-OF-00002.gguf', ['model-00002-OF-00002.gguf', 'model-00002-of-00002.gguf']],
      ['second-part-name', 'model-00002-of-00002.gguf', ['model-00001-of-00002.gguf']],
    ];
    for (const [label, fileName, siblingNames] of filenameMismatchCases) {
      const caseDir = mkdtempSync(join(root, `mismatch-${label}-`));
      const target = join(caseDir, fileName);
      writeFileSync(
        target,
        tinyGguf(
          [
            architecture('qwen3'),
            entry('qwen3.block_count', 4, u32(1)),
            entry('split.no', 2, u16(0)),
            entry('split.count', 2, u16(2)),
          ],
          [['blk.0.attn_q.weight', [8, 8]]],
        ).bytes,
      );
      for (const siblingName of siblingNames) writeFileSync(join(caseDir, siblingName), hybridShard2);
      await expect(readGgufDiscoveryMetadata(target), label).resolves.toEqual({ architecture: 'qwen3' });
      expect(readGgufDiscoveryMetadataSync(target), label).toEqual({ architecture: 'qwen3' });
    }
  });
});

/** A GGUF of `entries` and F32 `tensors`, and the length of its header. */
function tinyGguf(entries: Buffer[], tensors: [string, number[]][]): { bytes: Buffer; headerLength: number } {
  let offset = 0;
  const table = tensors.map(([name, dims]) => {
    const descriptor = Buffer.concat([str(name), u32(dims.length), ...dims.map((d) => u64(d)), u32(0), u64(offset)]);
    offset += Math.ceil((dims.reduce((a, b) => a * b, 1) * 4) / 32) * 32;
    return descriptor;
  });
  const head = Buffer.concat([
    Buffer.from('GGUF'),
    u32(3),
    u64(tensors.length),
    u64(entries.length),
    ...entries,
    ...table,
  ]);
  const padded = Math.ceil(head.length / 32) * 32;
  return { bytes: Buffer.concat([head, Buffer.alloc(padded - head.length + offset)]), headerLength: head.length };
}

describe('readGgufHeader', () => {
  const source =
    (bytes: Uint8Array, reads: [number, number][] = []) =>
    async (position: number, length: number) => {
      reads.push([position, length]);
      return bytes.slice(position, position + length);
    };

  it('returns the header through the tensor table, across read edges', async () => {
    const tokens = Array.from({ length: 248_000 }, (_, i) => `t${i}`);
    const file = tinyGguf(
      [
        entry('general.architecture', 8, str('qwen35')),
        entry('tokenizer.ggml.tokens', 9, Buffer.concat([u32(8), u64(tokens.length), ...tokens.map(str)])),
        entry('qwen35.block_count', 4, u32(2)),
      ],
      [
        ['a.weight', [8]],
        ['b.weight', [4, 4]],
      ],
    );
    const reads: [number, number][] = [];
    const header = await readGgufHeader(source(file.bytes, reads), file.bytes.length, 1000);
    expect(header.length).toBe(file.headerLength);
    expect(Buffer.from(header).equals(Buffer.from(file.bytes.subarray(0, file.headerLength)))).toBe(true);
    expect(reads.length).toBeGreaterThan(2);
    expect(reads.every(([position], i) => i === 0 || position === reads[i - 1][0] + reads[i - 1][1])).toBe(true);
  });

  it('refuses more than 16384 tensors', async () => {
    const bytes = tinyGguf([entry('general.architecture', 8, str('llama'))], [['a.weight', [8]]]).bytes;
    bytes.writeBigUInt64LE(16385n, 8);
    await expect(readGgufHeader(source(bytes), bytes.length)).rejects.toThrow(/implausible GGUF header counts/);
  });
});

describe('Muse-Glimmer DFlash / DFlash2 pure-JS validation', () => {
  function f32(value: number): Buffer {
    const result = Buffer.alloc(4);
    result.writeFloatLE(value);
    return result;
  }

  function buildMuseDFlash(
    opts: {
      dflash2?: boolean;
      weightDtype?: number;
      extraMeta?: Buffer[];
      omitMeta?: string[];
      extraTensors?: Array<{ name: string; ggmlDims: number[]; dtype: number }>;
      omitTensors?: string[];
      truncateTail?: number;
      targetLayers?: number[];
      hiddenSize?: number;
      maskTokenId?: number;
      vocabSize?: number;
    } = {},
  ): Buffer {
    const hidden = opts.hiddenSize ?? 64;
    const intermediate = 128;
    const heads = 2;
    const kvHeads = 1;
    const headDim = 64;
    const targetLayers = opts.targetLayers ?? [1, 3];
    const maskTokenId = opts.maskTokenId ?? 2;
    const weightDtype = opts.weightDtype ?? 0;
    const vocabSize = opts.vocabSize ?? 64;
    const omitMeta = new Set(opts.omitMeta ?? []);
    const omitTensors = new Set(opts.omitTensors ?? []);

    const kvList: Array<[string, Buffer]> = [
      ['general.architecture', entry('general.architecture', 8, str('dflash'))],
      ['dflash.block_count', entry('dflash.block_count', 4, u32(1))],
      ['dflash.block_size', entry('dflash.block_size', 4, u32(2))],
      ['dflash.embedding_length', entry('dflash.embedding_length', 4, u32(hidden))],
      ['dflash.feed_forward_length', entry('dflash.feed_forward_length', 4, u32(intermediate))],
      ['dflash.attention.head_count', entry('dflash.attention.head_count', 4, u32(heads))],
      ['dflash.attention.head_count_kv', entry('dflash.attention.head_count_kv', 4, u32(kvHeads))],
      ['dflash.attention.key_length', entry('dflash.attention.key_length', 4, u32(headDim))],
      ['dflash.attention.sliding_window', entry('dflash.attention.sliding_window', 4, u32(128))],
      ['dflash.context_length', entry('dflash.context_length', 4, u32(256))],
      ['dflash.attention.layer_norm_rms_epsilon', entry('dflash.attention.layer_norm_rms_epsilon', 6, f32(1e-5))],
      ['dflash.rope.freq_base', entry('dflash.rope.freq_base', 6, f32(10000))],
      [
        'dflash.target_layers',
        entry('dflash.target_layers', 9, Buffer.concat([u32(4), u64(targetLayers.length), ...targetLayers.map(u32)])),
      ],
      ['tokenizer.ggml.mask_token_id', entry('tokenizer.ggml.mask_token_id', 4, u32(maskTokenId))],
    ];

    const tensors: Array<{ name: string; ggmlDims: number[]; dtype: number }> = [
      { name: 'fc.weight', ggmlDims: [hidden * targetLayers.length, hidden], dtype: weightDtype },
      { name: 'enc.output_norm.weight', ggmlDims: [hidden], dtype: 0 },
      { name: 'output_norm.weight', ggmlDims: [hidden], dtype: 0 },
      { name: 'blk.0.attn_norm.weight', ggmlDims: [hidden], dtype: 0 },
      { name: 'blk.0.ffn_norm.weight', ggmlDims: [hidden], dtype: 0 },
      { name: 'blk.0.attn_q_norm.weight', ggmlDims: [headDim], dtype: 0 },
      { name: 'blk.0.attn_k_norm.weight', ggmlDims: [headDim], dtype: 0 },
      { name: 'blk.0.attn_q.weight', ggmlDims: [hidden, heads * headDim], dtype: weightDtype },
      { name: 'blk.0.attn_k.weight', ggmlDims: [hidden, kvHeads * headDim], dtype: weightDtype },
      { name: 'blk.0.attn_v.weight', ggmlDims: [hidden, kvHeads * headDim], dtype: weightDtype },
      { name: 'blk.0.attn_output.weight', ggmlDims: [heads * headDim, hidden], dtype: weightDtype },
      { name: 'blk.0.ffn_gate.weight', ggmlDims: [hidden, intermediate], dtype: weightDtype },
      { name: 'blk.0.ffn_up.weight', ggmlDims: [hidden, intermediate], dtype: weightDtype },
      { name: 'blk.0.ffn_down.weight', ggmlDims: [intermediate, hidden], dtype: weightDtype },
    ];

    if (opts.dflash2) {
      const k = 4;
      const g = 16;
      const rank = 64;
      const topK = 16;
      const convProjWidth = 2 * k * (hidden / g);
      kvList.push(
        ['dflash.conv_kernel_size', entry('dflash.conv_kernel_size', 4, u32(k))],
        ['dflash.conv_group_size', entry('dflash.conv_group_size', 4, u32(g))],
        ['dflash.selector_rank', entry('dflash.selector_rank', 4, u32(rank))],
        ['dflash.selector_top_k', entry('dflash.selector_top_k', 4, u32(topK))],
      );
      tensors.push(
        { name: 'blk.0.attn_conv_base', ggmlDims: [hidden, k, 2], dtype: 0 },
        { name: 'blk.0.attn_conv_proj.weight', ggmlDims: [hidden, convProjWidth], dtype: weightDtype },
        { name: 'blk.0.ffn_conv_base', ggmlDims: [hidden, k, 2], dtype: 0 },
        { name: 'blk.0.ffn_conv_proj.weight', ggmlDims: [hidden, convProjWidth], dtype: weightDtype },
        { name: 'selector_hidden.weight', ggmlDims: [hidden, rank], dtype: weightDtype },
        { name: 'selector_predecessor.weight', ggmlDims: [rank, vocabSize], dtype: weightDtype },
        { name: 'selector_successor.weight', ggmlDims: [rank, vocabSize], dtype: weightDtype },
      );
    }

    const entries = [...kvList.filter(([k]) => !omitMeta.has(k)).map(([, b]) => b), ...(opts.extraMeta ?? [])];
    const finalTensors = [...tensors.filter((t) => !omitTensors.has(t.name)), ...(opts.extraTensors ?? [])];
    const byteSizeFor = (dims: number[], dtype: number): number => {
      const elems = dims.reduce((a, b) => a * b, 1);
      if (dtype === 0) return elems * 4;
      if (dtype === 1 || dtype === 30) return elems * 2;
      if (dtype === 8) return (elems / 32) * 34;
      if (dtype === 40) return (elems / 64) * 36;
      return elems * 4;
    };

    let offset = 0;
    const table = finalTensors.map((t) => {
      const desc = Buffer.concat([
        str(t.name),
        u32(t.ggmlDims.length),
        ...t.ggmlDims.map((d) => u64(d)),
        u32(t.dtype),
        u64(offset),
      ]);
      offset += Math.ceil(byteSizeFor(t.ggmlDims, t.dtype) / 32) * 32;
      return desc;
    });
    const head = Buffer.concat([
      Buffer.from('GGUF'),
      u32(3),
      u64(finalTensors.length),
      u64(entries.length),
      ...entries,
      ...table,
    ]);
    const padded = Math.ceil(head.length / 32) * 32;
    const full = Buffer.concat([head, Buffer.alloc(padded - head.length + offset)]);
    return opts.truncateTail ? full.subarray(0, full.length - opts.truncateTail) : full;
  }

  it('parses target geometry from text_config and flat fallback while rejecting invalid values', () => {
    expect(
      parseMuseTargetGeometryFromConfig({
        text_config: { hidden_size: 4096, num_hidden_layers: 52, vocab_size: 202048 },
      }),
    ).toEqual({ hiddenSize: 4096, numHiddenLayers: 52, vocabSize: 202048 });
    expect(parseMuseTargetGeometryFromConfig({ hidden_size: 64, num_hidden_layers: 4, vocab_size: 64 })).toEqual({
      hiddenSize: 64,
      numHiddenLayers: 4,
      vocabSize: 64,
    });
    expect(
      parseMuseTargetGeometryFromConfig({ text_config: null, hidden_size: 64, num_hidden_layers: 4, vocab_size: 64 }),
    ).toBeNull();
    expect(
      parseMuseTargetGeometryFromConfig({ text_config: { hidden_size: 0, num_hidden_layers: 4, vocab_size: 64 } }),
    ).toBeNull();
    expect(
      parseMuseTargetGeometryFromConfig({ text_config: { hidden_size: 64.5, num_hidden_layers: 4, vocab_size: 64 } }),
    ).toBeNull();
    expect(parseMuseTargetGeometryFromConfig(null)).toBeNull();
  });

  it('accepts valid DFlash-1 and DFlash-2 NVFP4 GGUFs (with scalar scales) and rejects invalid variants', () => {
    const target = { hiddenSize: 64, numHiddenLayers: 4, vocabSize: 64 };

    // Valid DFlash-1
    writeFileSync(path, buildMuseDFlash());
    expect(isValidMuseDFlashGgufSync(path)).toBe(true);
    expect(isValidMuseDFlashGgufSync(path, target)).toBe(true);

    // Valid DFlash-2 NVFP4 with scalar .scale / .input_scale on linear projections + selector_hidden
    writeFileSync(
      path,
      buildMuseDFlash({
        dflash2: true,
        weightDtype: 40,
        extraTensors: [
          { name: 'fc.scale', ggmlDims: [1], dtype: 0 },
          { name: 'fc.input_scale', ggmlDims: [1, 1], dtype: 1 },
          { name: 'blk.0.attn_q.scale', ggmlDims: [1], dtype: 30 },
          { name: 'selector_hidden.scale', ggmlDims: [1], dtype: 0 },
        ],
      }),
    );
    expect(isValidMuseDFlashGgufSync(path)).toBe(true);
    expect(isValidMuseDFlashGgufSync(path, target)).toBe(true);

    // Reject scaled selector codebooks (matches validate_muse_dflash2_rejects_scaled_selector_codebooks)
    for (const badSidecar of [
      'selector_predecessor.scale',
      'selector_predecessor.input_scale',
      'selector_successor.scale',
      'selector_successor.input_scale',
    ]) {
      writeFileSync(
        path,
        buildMuseDFlash({
          dflash2: true,
          weightDtype: 40,
          extraTensors: [{ name: badSidecar, ggmlDims: [1], dtype: 0 }],
        }),
      );
      expect(isValidMuseDFlashGgufSync(path, target), badSidecar).toBe(false);
    }

    // Reject non-scalar NVFP4 scale, non-float scale, stray scale on non-NVFP4 weight, and scale on norm
    writeFileSync(
      path,
      buildMuseDFlash({ weightDtype: 40, extraTensors: [{ name: 'fc.scale', ggmlDims: [4], dtype: 0 }] }),
    );
    expect(isValidMuseDFlashGgufSync(path)).toBe(false);
    writeFileSync(
      path,
      buildMuseDFlash({ weightDtype: 40, extraTensors: [{ name: 'fc.scale', ggmlDims: [32], dtype: 8 }] }),
    );
    expect(isValidMuseDFlashGgufSync(path)).toBe(false);
    writeFileSync(
      path,
      buildMuseDFlash({ weightDtype: 0, extraTensors: [{ name: 'fc.scale', ggmlDims: [1], dtype: 0 }] }),
    );
    expect(isValidMuseDFlashGgufSync(path)).toBe(false);
    writeFileSync(
      path,
      buildMuseDFlash({ weightDtype: 40, extraTensors: [{ name: 'output_norm.scale', ggmlDims: [1], dtype: 0 }] }),
    );
    expect(isValidMuseDFlashGgufSync(path)).toBe(false);

    // Reject causal = true, split.count = 2, split.tensors.count mismatch, truncated payload, Q8_K dtype, Inkling2 DSpark
    writeFileSync(path, buildMuseDFlash({ extraMeta: [entry('dflash.attention.causal', 7, Buffer.from([1]))] }));
    expect(isValidMuseDFlashGgufSync(path)).toBe(false);
    writeFileSync(path, buildMuseDFlash({ extraMeta: [entry('split.count', 4, u32(2))] }));
    expect(isValidMuseDFlashGgufSync(path)).toBe(false);
    writeFileSync(path, buildMuseDFlash({ extraMeta: [entry('split.tensors.count', 4, u32(99))] }));
    expect(isValidMuseDFlashGgufSync(path)).toBe(false);
    writeFileSync(path, buildMuseDFlash({ truncateTail: 1 }));
    expect(isValidMuseDFlashGgufSync(path)).toBe(false);
    writeFileSync(path, buildMuseDFlash({ weightDtype: 15 })); // Q8_K
    expect(isValidMuseDFlashGgufSync(path)).toBe(false);
    writeFileSync(
      path,
      buildMuseDFlash({
        extraMeta: [entry('dflash.dspark.markov_rank', 4, u32(4)), entry('tokenizer.ggml.pre', 8, str('inkling2'))],
      }),
    );
    expect(isValidMuseDFlashGgufSync(path)).toBe(false);

    // Reject partial DFlash2 metadata (e.g. one DFlash2 key without the rest)
    writeFileSync(path, buildMuseDFlash({ extraMeta: [entry('dflash.conv_kernel_size', 4, u32(4))] }));
    expect(isValidMuseDFlashGgufSync(path)).toBe(false);

    // Target geometry mismatches
    writeFileSync(path, buildMuseDFlash({ hiddenSize: 64, targetLayers: [1, 3], maskTokenId: 2 }));
    expect(isValidMuseDFlashGgufSync(path, { hiddenSize: 128, numHiddenLayers: 4, vocabSize: 64 })).toBe(false);
    expect(isValidMuseDFlashGgufSync(path, { hiddenSize: 64, numHiddenLayers: 3, vocabSize: 64 })).toBe(false);
    expect(isValidMuseDFlashGgufSync(path, { hiddenSize: 64, numHiddenLayers: 4, vocabSize: 2 })).toBe(false);
  });
});
