import { existsSync, mkdirSync, mkdtempSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';

import { afterEach, beforeEach, describe, expect, it, vi } from 'vite-plus/test';

const state = vi.hoisted(() => ({
  blobs: {} as Record<string, Uint8Array<ArrayBuffer>>,
  checkedDirs: [] as Array<{ files: string[]; siblingEngramFiles: string[]; parentEngramFiles: string[] }>,
  checkError: null as string | null,
}));

vi.mock('@huggingface/hub', () => ({
  downloadFile: async (params: { path: string }) => {
    const bytes = state.blobs[params.path];
    return bytes ? new Blob([bytes]) : undefined;
  },
}));

vi.mock('@mlx-node/core', () => ({
  checkGgufHeaders: (dir: string) => {
    const files = readdirSync(dir).sort();
    const siblingEngramDir = join(dir, 'engram');
    const siblingEngramFiles = existsSync(siblingEngramDir) ? readdirSync(siblingEngramDir).sort() : [];
    const parentEngramDir = join(dirname(dir), 'engram');
    const parentEngramFiles = existsSync(parentEngramDir) ? readdirSync(parentEngramDir).sort() : [];
    state.checkedDirs.push({ files, siblingEngramFiles, parentEngramFiles });
    if (state.checkError !== null) throw new Error(state.checkError);
  },
}));

import { checkGgufTargets } from '../src/commands/download-gguf-check.js';
import { ggufNextSteps } from '../src/commands/download-model-helpers.js';

function makeGguf(architecture?: string): Uint8Array<ArrayBuffer> {
  const chunks: Buffer[] = [];
  const u32 = (value: number) => {
    const buf = Buffer.alloc(4);
    buf.writeUInt32LE(value);
    chunks.push(buf);
  };
  const u64 = (value: number) => {
    const buf = Buffer.alloc(8);
    buf.writeBigUInt64LE(BigInt(value));
    chunks.push(buf);
  };
  const str = (value: string) => {
    const buf = Buffer.from(value);
    u64(buf.length);
    chunks.push(buf);
  };
  chunks.push(Buffer.from('GGUF'));
  u32(3);
  u64(0);
  u64(architecture === undefined ? 0 : 1);
  if (architecture !== undefined) {
    str('general.architecture');
    u32(8);
    str(architecture);
  }
  const header = Buffer.concat(chunks);
  const padded = Math.ceil(header.length / 32) * 32;
  return new Uint8Array(Buffer.concat([header, Buffer.alloc(padded - header.length)]));
}

describe('checkGgufTargets — split with standalone Engram sidecar', () => {
  const REPO = 'unsloth/Qwen4-35B-A3B-GGUF';
  const SHARD1 = 'UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf';
  const ROOT_SHARD1 = 'Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf';
  const ENGRAM_Q8 = 'engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file';
  const ENGRAM_CUSTOM = 'engram/Qwen4-35B-A3B-engram-custom.gguf_file';
  const ENGRAM_BF16 = 'engram/Qwen4-35B-A3B-engram-BF16.gguf_file';
  const SIBLING_ENGRAM = 'UD-Q4_K_XL/engram/Qwen4-35B-A3B-engram-IQ4_NL.gguf_file';
  const SIBLING_ENGRAM_ALT = 'UD-Q4_K_XL/engram/Qwen4-35B-A3B-engram-custom.gguf_file';

  beforeEach(() => {
    state.blobs = {};
    state.checkedDirs = [];
    state.checkError = null;
  });

  it('accepts shard 1 of 2 paired with a parent engram sidecar and stages its header under <scratch>/engram/', async () => {
    state.blobs[SHARD1] = makeGguf('qwen4exp');
    state.blobs[ENGRAM_Q8] = makeGguf();

    const checked = await checkGgufTargets({
      repo: REPO,
      paths: [SHARD1, ENGRAM_Q8, 'mmproj-BF16.gguf'],
    });

    expect(checked.targets).toEqual([[SHARD1, ENGRAM_Q8]]);
    expect(checked.architectures).toEqual(['qwen4exp']);
    expect(checked.headerBytes).toBeGreaterThan(0);
    expect(state.checkedDirs).toEqual([
      {
        files: ['Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf'],
        siblingEngramFiles: [],
        parentEngramFiles: ['Qwen4-35B-A3B-engram-Q8_0.gguf_file'],
      },
    ]);
  });

  it('stages a root split engram under target/engram/ (sibling) and accepts 2-of-3 qwen4exp split prefix + engram', async () => {
    const part1 = 'UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00003.gguf';
    const part2 = 'UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00003.gguf';
    state.blobs[ROOT_SHARD1] = makeGguf('qwen4exp');
    state.blobs[part1] = makeGguf('qwen4exp');
    state.blobs[part2] = makeGguf();
    state.blobs[ENGRAM_Q8] = makeGguf();

    const rootChecked = await checkGgufTargets({ repo: REPO, paths: [ROOT_SHARD1, ENGRAM_Q8] });
    expect(rootChecked.targets).toEqual([[ROOT_SHARD1, ENGRAM_Q8]]);
    expect(state.checkedDirs[0]).toEqual({
      files: ['Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf', 'engram'],
      siblingEngramFiles: ['Qwen4-35B-A3B-engram-Q8_0.gguf_file'],
      parentEngramFiles: [],
    });

    const threePartChecked = await checkGgufTargets({ repo: REPO, paths: [part1, part2, ENGRAM_Q8] });
    expect(threePartChecked.targets).toEqual([[part1, part2, ENGRAM_Q8]]);
    expect(threePartChecked.architectures).toEqual(['qwen4exp']);
    expect(state.checkedDirs[1]).toEqual({
      files: ['Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00003.gguf', 'Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00003.gguf'],
      siblingEngramFiles: [],
      parentEngramFiles: ['Qwen4-35B-A3B-engram-Q8_0.gguf_file'],
    });
  });

  it('stages ALL sibling and parent engram headers into target/engram/ and <scratch>/engram/ so native check sees dtype conflicts', async () => {
    state.blobs[SHARD1] = makeGguf('qwen4exp');
    state.blobs[ENGRAM_Q8] = makeGguf();
    state.blobs[ENGRAM_CUSTOM] = makeGguf();
    state.blobs[ENGRAM_BF16] = makeGguf();
    state.blobs[SIBLING_ENGRAM] = makeGguf();
    state.blobs[SIBLING_ENGRAM_ALT] = makeGguf();

    // Conflicting parent engrams (e.g. Q8_0 + custom both holding Q8_0 tensors) are BOTH staged in <scratch>/engram/.
    const conflictingParent = await checkGgufTargets({
      repo: REPO,
      paths: [SHARD1, ENGRAM_Q8, ENGRAM_CUSTOM],
    });
    expect(conflictingParent.targets).toEqual([[SHARD1, ENGRAM_Q8, ENGRAM_CUSTOM]]);
    expect(state.checkedDirs[0]).toEqual({
      files: ['Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf'],
      siblingEngramFiles: [],
      parentEngramFiles: ['Qwen4-35B-A3B-engram-Q8_0.gguf_file', 'Qwen4-35B-A3B-engram-custom.gguf_file'],
    });

    // Both sibling and parent engrams are staged into their exact runtime directories.
    const both = await checkGgufTargets({
      repo: REPO,
      paths: [SHARD1, SIBLING_ENGRAM, SIBLING_ENGRAM_ALT, ENGRAM_BF16, ENGRAM_Q8],
    });
    expect(both.targets).toEqual([[SHARD1, SIBLING_ENGRAM, SIBLING_ENGRAM_ALT, ENGRAM_BF16, ENGRAM_Q8]]);
    expect(state.checkedDirs[1]).toEqual({
      files: ['Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf', 'engram'],
      siblingEngramFiles: ['Qwen4-35B-A3B-engram-IQ4_NL.gguf_file', 'Qwen4-35B-A3B-engram-custom.gguf_file'],
      parentEngramFiles: ['Qwen4-35B-A3B-engram-BF16.gguf_file', 'Qwen4-35B-A3B-engram-Q8_0.gguf_file'],
    });
  });

  it('rejects non-qwen4exp incomplete splits paired with an engram filename without relying on native checkGgufHeaders', async () => {
    state.blobs[SHARD1] = makeGguf('llama');
    state.blobs[ENGRAM_Q8] = makeGguf();
    // Mock checkGgufHeaders succeeds (returning undefined), matching native `_ => Ok(())` for llama.
    state.checkError = null;

    await expect(checkGgufTargets({ repo: REPO, paths: [SHARD1, ENGRAM_Q8] })).rejects.toThrow(
      /split GGUF Qwen4-35B-A3B-UD-Q4_K_XL: the selection holds parts 1 of 2; select every part/,
    );
    expect(state.checkedDirs).toEqual([]);
  });

  it('rejects non-engram .gguf_file artifacts and non-last missing parts before native check', async () => {
    state.blobs[SHARD1] = makeGguf('qwen4exp');
    state.blobs['engram/imatrix_unsloth.gguf_file'] = makeGguf();

    await expect(checkGgufTargets({ repo: REPO, paths: [SHARD1, 'engram/imatrix_unsloth.gguf_file'] })).rejects.toThrow(
      /parts 1 of 2; select every part/,
    );

    await expect(
      checkGgufTargets({
        repo: REPO,
        paths: ['UD-Q4_K_XL/M-00001-of-00003.gguf', 'UD-Q4_K_XL/M-00003-of-00003.gguf', ENGRAM_Q8],
      }),
    ).rejects.toThrow(/parts 1, 3 of 3; select every part/);

    expect(state.checkedDirs).toEqual([]);
  });

  it('propagates native checkGgufHeaders refusals (e.g. ambiguous engram dtypes)', async () => {
    state.blobs[SHARD1] = makeGguf('qwen4exp');
    state.blobs[ENGRAM_Q8] = makeGguf();
    state.blobs[ENGRAM_CUSTOM] = makeGguf();
    state.checkError = 'Ambiguous Qwen4 engram sidecars at tier Q8_0';

    await expect(checkGgufTargets({ repo: REPO, paths: [SHARD1, ENGRAM_Q8, ENGRAM_CUSTOM] })).rejects.toThrow(
      /Refusing to download .*engram-Q8_0\.gguf_file.*engram-custom\.gguf_file.*Ambiguous Qwen4 engram sidecars.*No weight was fetched/,
    );
  });
});

describe('ggufNextSteps — split with standalone Engram sidecar', () => {
  let dir: string;

  const writeFile = (rel: string, data: Uint8Array | string = makeGguf()): void => {
    const full = join(dir, rel);
    mkdirSync(dirname(full), { recursive: true });
    writeFileSync(full, data);
  };

  beforeEach(() => {
    dir = mkdtempSync(join(tmpdir(), 'mlx-gguf-engram-next-'));
  });

  afterEach(() => {
    rmSync(dir, { recursive: true, force: true });
  });

  it('reports direct loading for qwen4exp shard 1 of 2 paired with engram/*.gguf_file in parent or sibling folder', async () => {
    const shard1 = 'UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf';
    writeFile(shard1, makeGguf('qwen4exp'));
    writeFile('engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file');

    const lines = await ggufNextSteps(dir, [shard1]);
    expect(lines).toEqual([
      'Load directly (no conversion needed):',
      `  ${join(dir, shard1)} (pairs with Qwen4-35B-A3B-engram-Q8_0.gguf_file)`,
    ]);

    // Root split shard 1 + sibling engram/ also resolves to direct load.
    const rootShard1 = 'Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf';
    writeFile(rootShard1, makeGguf('qwen4exp'));
    expect(await ggufNextSteps(dir, [rootShard1])).toEqual([
      'Load directly (no conversion needed):',
      `  ${join(dir, rootShard1)} (pairs with Qwen4-35B-A3B-engram-Q8_0.gguf_file)`,
    ]);

    // If an untracked final shard is still on disk beside shard 1, warn that native loading
    // gives the final shard precedence over the standalone engram sidecar.
    const shard2 = 'UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf';
    writeFile(shard2, makeGguf('qwen4exp'));
    expect(await ggufNextSteps(dir, [shard1])).toEqual([
      'Load directly (no conversion needed):',
      `  ${join(dir, shard1)} (reads Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf beside it; remove Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf to use Qwen4-35B-A3B-engram-Q8_0.gguf_file)`,
    ]);
  });

  it('keeps reporting incomplete split when engram is absent, non-engram, tied, shard 1 is missing, or family is non-split', async () => {
    const shard1 = 'UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf';
    writeFile(shard1, makeGguf('qwen4exp'));

    // Absent engram
    expect(await ggufNextSteps(dir, [shard1])).toEqual([
      'Incomplete split GGUF (select every shard to load or convert it):',
      `  ${join(dir, 'UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL')}: 1 of 2 shards selected`,
    ]);

    // Non-engram .gguf_file (imatrix)
    writeFile('engram/imatrix_unsloth.gguf_file');
    expect((await ggufNextSteps(dir, [shard1]))[0]).toContain('Incomplete split GGUF');

    // Tied engram sidecars
    writeFile('engram/a-engram-Q8_0.gguf_file');
    writeFile('engram/b-engram-q8.gguf_file');
    expect((await ggufNextSteps(dir, [shard1]))[0]).toContain('Incomplete split GGUF');

    // Clear ties, leave one valid engram: non-split family (gemma4) and shard-2-only remain incomplete
    rmSync(join(dir, 'engram'), { recursive: true, force: true });
    writeFile('engram/Qwen4-35B-A3B-engram-Q8_0.gguf_file');
    const shard2Only = 'UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf';
    writeFile(shard2Only, makeGguf());
    expect((await ggufNextSteps(dir, [shard2Only]))[0]).toContain('Incomplete split GGUF');

    const gemma1 = 'UD-Q4_K_XL/gemma-4-31b-it-UD-Q4_K_XL-00001-of-00002.gguf';
    writeFile(gemma1, makeGguf('gemma4'));
    expect((await ggufNextSteps(dir, [gemma1]))[0]).toContain('Incomplete split GGUF');
  });
});
