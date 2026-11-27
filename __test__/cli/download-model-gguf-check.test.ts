import { existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { afterEach, beforeEach, describe, expect, it, vi } from 'vite-plus/test';

import { tinyGgufBytes } from './tiny-gguf.js';

/**
 * Splash `gguf_target` + `model-check`: `mlx download` range-reads the header
 * of every selected target GGUF and checks it before any weight byte is
 * fetched. `downloadFile` is the fake range source; `downloadFileToCacheDir`
 * is the weight fetch that must not happen on a refusal.
 */
const REPO = 'unsloth/Tiny-GGUF';

interface ManifestEntry {
  type: 'file';
  path: string;
  size: number;
}

const hub = vi.hoisted(() => ({
  manifest: [] as ManifestEntry[],
  blobs: {} as Record<string, Uint8Array<ArrayBuffer>>,
  downloaded: [] as string[],
  snapshotDir: '',
  coreImported: false,
  noRevision: false,
}));

vi.mock('@mlx-node/core', async (importActual) => {
  hub.coreImported = true;
  return await importActual();
});

vi.mock('@huggingface/hub', () => ({
  downloadFile: async (params: { path: string }) => {
    const bytes = hub.blobs[params.path];
    return bytes ? new Blob([bytes]) : new Blob(['{}']);
  },
  modelInfo: async () => (hub.noRevision ? {} : { sha: 'a'.repeat(40) }),
  listFiles: async function* () {
    for (const entry of hub.manifest) yield entry;
  },
  downloadFileToCacheDir: async (params: { path: string }) => {
    hub.downloaded.push(params.path);
    const snapshot = join(hub.snapshotDir, params.path.replaceAll('/', '_'));
    const entry = hub.manifest.find((file) => file.path === params.path);
    writeFileSync(snapshot, hub.blobs[params.path] ?? 'x'.repeat(Math.max(1, entry?.size ?? 1)));
    return snapshot;
  },
}));

import { globSetLacksProjector } from '../../packages/cli/src/commands/download-model-helpers.js';
import { checkGgufTargets, planGgufProjectors, run } from '../../packages/cli/src/commands/download-model.js';

function serve(path: string, bytes: Uint8Array<ArrayBuffer>): void {
  hub.blobs[path] = bytes;
  hub.manifest.push({ type: 'file', path, size: bytes.length });
}

describe('download model GGUF header check', () => {
  let outputDir: string;
  let cacheDir: string;

  beforeEach(() => {
    outputDir = mkdtempSync(join(tmpdir(), 'mlx-gguf-check-out-'));
    cacheDir = mkdtempSync(join(tmpdir(), 'mlx-gguf-check-cache-'));
    hub.snapshotDir = mkdtempSync(join(tmpdir(), 'mlx-gguf-check-snap-'));
    hub.manifest = [];
    hub.blobs = {};
    hub.downloaded = [];
    hub.noRevision = false;
  });

  afterEach(() => {
    for (const dir of [outputDir, cacheDir, hub.snapshotDir]) rmSync(dir, { recursive: true, force: true });
  });

  const download = (glob: string) => run(['-m', REPO, '-o', outputDir, '-g', glob, '--cache-dir', cacheDir]);

  // First on purpose: no other case may have loaded the addon yet.
  it('never loads the native addon for a download without a GGUF', async () => {
    serve('model.safetensors', new Uint8Array(64));
    serve('config.json', new TextEncoder().encode('{}'));
    await download('*');
    expect(hub.downloaded).toContain('model.safetensors');
    expect(hub.coreImported).toBe(false);
  });

  it('downloads a target whose header passes', async () => {
    serve('Tiny-UD-Q4_K_XL.gguf', tinyGgufBytes({ arch: 'llama' }));
    await download('*UD-Q4_K_XL*');
    expect(hub.downloaded).toEqual(['Tiny-UD-Q4_K_XL.gguf']);
  });

  it('refuses a lone part of a split GGUF before any weight byte', async () => {
    serve(
      'Tiny-UD-Q4_K_XL.gguf',
      tinyGgufBytes({
        arch: 'qwen35',
        metadata: [
          ['split.no', { u16: 0 }],
          ['split.count', { u16: 3 }],
        ],
      }),
    );
    await expect(download('*UD-Q4_K_XL*')).rejects.toThrow(
      /Refusing to download Tiny-UD-Q4_K_XL\.gguf: .*split GGUF of 3 parts/,
    );
    expect(hub.downloaded).toEqual([]);
    expect(readdirSync(outputDir).filter((name) => name.endsWith('.gguf'))).toEqual([]);
  });

  it('refuses a selection that misses a part of a split GGUF', async () => {
    for (const k of [1, 3]) {
      serve(
        `Tiny-UD-Q4_K_XL-0000${k}-of-00003.gguf`,
        tinyGgufBytes({ arch: 'llama', tensors: [[`t${k}.weight`, [8]]] }),
      );
    }
    await expect(download('*UD-Q4_K_XL*')).rejects.toThrow(/parts 1, 3 of 3; select every part/);
    expect(hub.downloaded).toEqual([]);
    expect(existsSync(join(outputDir, 'Tiny-UD-Q4_K_XL-00001-of-00003.gguf'))).toBe(false);
  });

  it('returns the header architecture of each target', async () => {
    serve('Tiny-UD-Q4_K_M.gguf', tinyGgufBytes({ arch: 'inkling2' }));
    serve('sub/Other-Q8_0.gguf', tinyGgufBytes({ arch: 'llama' }));
    const checked = await checkGgufTargets({ repo: REPO, paths: ['Tiny-UD-Q4_K_M.gguf', 'sub/Other-Q8_0.gguf'] });
    expect(checked.targets).toEqual([['Tiny-UD-Q4_K_M.gguf'], ['sub/Other-Q8_0.gguf']]);
    expect(checked.architectures).toEqual(['inkling2', 'llama']);
  });

  it('downloads the vision projector the loader pairs beside a selected weight, and lists it in the marker', async () => {
    serve('Tiny-UD-Q4_K_M.gguf', tinyGgufBytes({ arch: 'inkling2' }));
    serve('Tiny-UD-Q4_K_XL.gguf', tinyGgufBytes({ arch: 'inkling2' }));
    serve('mmproj-BF16.gguf', tinyGgufBytes({ arch: 'clip' }));
    serve('mmproj-F16.gguf', tinyGgufBytes({ arch: 'clip' }));
    await download('*Q4_K_M*');
    expect([...hub.downloaded].sort()).toEqual(['Tiny-UD-Q4_K_M.gguf', 'mmproj-BF16.gguf']);
    expect(
      readdirSync(outputDir)
        .filter((name) => name.endsWith('.gguf'))
        .sort(),
    ).toEqual(['Tiny-UD-Q4_K_M.gguf', 'mmproj-BF16.gguf']);
    const marker = JSON.parse(readFileSync(join(outputDir, '.mlx-download-complete.json'), 'utf8')) as {
      files: string[];
    };
    expect(marker.files).toContain('mmproj-BF16.gguf');
  });

  it('downloads the parent-folder vision projector for a qwen4exp split set in UD-Q4_K_XL/', async () => {
    for (const k of [1, 2]) {
      serve(
        `UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-0000${k}-of-00002.gguf`,
        tinyGgufBytes({
          arch: 'qwen4exp',
          metadata: [
            ['split.no', { u16: k - 1 }],
            ['split.count', { u16: 2 }],
          ],
          tensors: [[`t${k}.weight`, [8]]],
        }),
      );
    }
    serve('mmproj-BF16.gguf', tinyGgufBytes({ arch: 'clip' }));
    serve('mmproj-F16.gguf', tinyGgufBytes({ arch: 'clip' }));
    await download('*UD-Q4_K_XL*');
    expect([...hub.downloaded].sort()).toEqual([
      'UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00002.gguf',
      'UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00002-of-00002.gguf',
      'mmproj-BF16.gguf',
    ]);
    expect(existsSync(join(outputDir, 'mmproj-BF16.gguf'))).toBe(true);
    const marker = JSON.parse(readFileSync(join(outputDir, '.mlx-download-complete.json'), 'utf8')) as {
      files: string[];
    };
    expect(marker.files).toContain('mmproj-BF16.gguf');
  });

  it('says a weight with no projector beside it loads text-only, and installs it', async () => {
    serve('Tiny-UD-Q4_K_M.gguf', tinyGgufBytes({ arch: 'inkling2' }));
    const log = vi.spyOn(console, 'log');
    try {
      await download('*Q4_K_M*');
      expect(log).toHaveBeenCalledWith(
        `No vision projector beside Tiny-UD-Q4_K_M.gguf in ${REPO}: it loads text-only.`,
      );
    } finally {
      log.mockRestore();
    }
    expect(hub.downloaded).toEqual(['Tiny-UD-Q4_K_M.gguf']);
    expect(existsSync(join(outputDir, '.mlx-download-complete.json'))).toBe(true);
  });

  it('refuses a glob selecting two tied BF16 projectors before downloading or writing the completion marker', async () => {
    for (const k of [1, 2]) {
      serve(
        `UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-0000${k}-of-00002.gguf`,
        tinyGgufBytes({
          arch: 'qwen4exp',
          metadata: [
            ['split.no', { u16: k - 1 }],
            ['split.count', { u16: 2 }],
          ],
          tensors: [[`t${k}.weight`, [8]]],
        }),
      );
    }
    serve('UD-Q4_K_XL/mmproj-a-BF16.gguf', tinyGgufBytes({ arch: 'clip' }));
    serve('UD-Q4_K_XL/mmproj-b-BF16.gguf', tinyGgufBytes({ arch: 'clip' }));
    await expect(download('*UD-Q4_K_XL*')).rejects.toThrow(
      /Refusing to download ambiguous vision projectors .*UD-Q4_K_XL\/mmproj-a-BF16\.gguf.*UD-Q4_K_XL\/mmproj-b-BF16\.gguf/,
    );
    expect(hub.downloaded).toEqual([]);
    expect(existsSync(join(outputDir, '.mlx-download-complete.json'))).toBe(false);
    expect(existsSync(join(outputDir, 'UD-Q4_K_XL'))).toBe(false);
  });

  it('adds the projector to a folder that holds the matched weight when the revision cannot be resolved', async () => {
    serve('Tiny-UD-Q4_K_M.gguf', tinyGgufBytes({ arch: 'inkling2' }));
    serve('mmproj-BF16.gguf', tinyGgufBytes({ arch: 'clip' }));
    await download('*Q4_K_M*');
    rmSync(join(outputDir, 'mmproj-BF16.gguf'));
    hub.downloaded = [];
    hub.noRevision = true;
    await download('*Q4_K_M*');
    expect(hub.downloaded).toEqual(['mmproj-BF16.gguf']);
    expect(existsSync(join(outputDir, 'mmproj-BF16.gguf'))).toBe(true);
  });
});

describe('planGgufProjectors', () => {
  it('adds nothing when the selection already holds a projector in the weight folder', () => {
    const repo = ['M-UD-Q4_K_M.gguf', 'mmproj-BF16.gguf', 'mmproj-F16.gguf'];
    expect(
      planGgufProjectors([['M-UD-Q4_K_M.gguf']], ['qwen35'], repo, ['M-UD-Q4_K_M.gguf', 'mmproj-F16.gguf']),
    ).toEqual({ add: [], without: [], conflicts: [] });
  });

  it('names the projectors of the folder when none names a precision the loader takes', () => {
    const repo = ['M-UD-Q4_K_M.gguf', 'mmproj-model.gguf', 'imatrix.gguf'];
    expect(planGgufProjectors([['M-UD-Q4_K_M.gguf']], ['qwen35'], repo, ['M-UD-Q4_K_M.gguf'])).toEqual({
      add: [],
      without: [{ weight: 'M-UD-Q4_K_M.gguf', tied: [], unranked: ['mmproj-model.gguf'] }],
      conflicts: [],
    });
  });

  it('takes a projector only from the folder of the weight', () => {
    const target = ['BF16/M-BF16-00001-of-00002.gguf', 'BF16/M-BF16-00002-of-00002.gguf'];
    expect(planGgufProjectors([target], ['qwen35'], [...target, 'mmproj-BF16.gguf'], target)).toEqual({
      add: [],
      without: [{ weight: target[0], tied: [], unranked: [] }],
      conflicts: [],
    });
    expect(planGgufProjectors([target], ['qwen35'], [...target, 'BF16/mmproj-BF16.gguf'], target)).toEqual({
      add: [{ path: 'BF16/mmproj-BF16.gguf', weight: target[0] }],
      without: [],
      conflicts: [],
    });
  });

  it('plans a parent-folder projector for qwen4exp shards in UD-Q4_K_XL/ when the subfolder has none', () => {
    const target = [
      'UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00002.gguf',
      'UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00002-of-00002.gguf',
    ];
    const repo = [...target, 'mmproj-BF16.gguf', 'mmproj-F16.gguf'];
    expect(planGgufProjectors([target], ['qwen4exp'], repo, target)).toEqual({
      add: [{ path: 'mmproj-BF16.gguf', weight: target[0] }],
      without: [],
      conflicts: [],
    });
    // Already selected in parent folder -> nothing added.
    expect(planGgufProjectors([target], ['qwen4exp'], repo, [...target, 'mmproj-BF16.gguf'])).toEqual({
      add: [],
      without: [],
      conflicts: [],
    });
    // Weight folder projector wins over parent folder projector.
    expect(planGgufProjectors([target], ['qwen4exp'], [...repo, 'UD-Q4_K_XL/mmproj-F16.gguf'], target)).toEqual({
      add: [{ path: 'UD-Q4_K_XL/mmproj-F16.gguf', weight: target[0] }],
      without: [],
      conflicts: [],
    });
    // Tied parent projectors fail closed; unranked parent projectors are reported.
    expect(
      planGgufProjectors([target], ['qwen4exp'], [...target, 'mmproj-a-BF16.gguf', 'mmproj-b-BF16.gguf'], target),
    ).toEqual({
      add: [],
      without: [{ weight: target[0], tied: ['mmproj-a-BF16.gguf', 'mmproj-b-BF16.gguf'], unranked: [] }],
      conflicts: [],
    });
    expect(planGgufProjectors([target], ['qwen4exp'], [...target, 'mmproj-Q8_0.gguf'], target)).toEqual({
      add: [],
      without: [{ weight: target[0], tied: [], unranked: ['mmproj-Q8_0.gguf'] }],
      conflicts: [],
    });
  });

  it('falls back to the parent-folder projector when the qwen4exp subfolder only has an unranked projector, but still fails closed on a valid sibling tie', () => {
    const target = [
      'UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00002.gguf',
      'UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00002-of-00002.gguf',
    ];
    // Unranked/quantized sibling projector does not block parent fallback (whether excluded or matched by a folder glob).
    const withUnrankedSibling = [...target, 'UD-Q4_K_XL/mmproj-Q8_0.gguf', 'mmproj-BF16.gguf'];
    expect(planGgufProjectors([target], ['qwen4exp'], withUnrankedSibling, target)).toEqual({
      add: [{ path: 'mmproj-BF16.gguf', weight: target[0] }],
      without: [],
      conflicts: [],
    });
    expect(
      planGgufProjectors([target], ['qwen4exp'], withUnrankedSibling, [...target, 'UD-Q4_K_XL/mmproj-Q8_0.gguf']),
    ).toEqual({
      add: [{ path: 'mmproj-BF16.gguf', weight: target[0] }],
      without: [],
      conflicts: [],
    });
    // When parent also has no projector, preserve the sibling's unranked diagnostic.
    expect(planGgufProjectors([target], ['qwen4exp'], [...target, 'UD-Q4_K_XL/mmproj-Q8_0.gguf'], target)).toEqual({
      add: [],
      without: [{ weight: target[0], tied: [], unranked: ['mmproj-Q8_0.gguf'] }],
      conflicts: [],
    });
    // Valid same-tier sibling tie stays ambiguous and does NOT fall back to parent.
    expect(
      planGgufProjectors(
        [target],
        ['qwen4exp'],
        [...target, 'UD-Q4_K_XL/mmproj-a-BF16.gguf', 'UD-Q4_K_XL/mmproj-b-BF16.gguf', 'mmproj-BF16.gguf'],
        target,
      ),
    ).toEqual({
      add: [],
      without: [{ weight: target[0], tied: ['mmproj-a-BF16.gguf', 'mmproj-b-BF16.gguf'], unranked: [] }],
      conflicts: [],
    });
    // Selected same-tier tie reports an explicit conflict rather than silently treating it as already-selected.
    expect(
      planGgufProjectors(
        [target],
        ['qwen4exp'],
        [...target, 'UD-Q4_K_XL/mmproj-a-BF16.gguf', 'UD-Q4_K_XL/mmproj-b-BF16.gguf', 'mmproj-BF16.gguf'],
        [...target, 'UD-Q4_K_XL/mmproj-a-BF16.gguf', 'UD-Q4_K_XL/mmproj-b-BF16.gguf'],
      ),
    ).toEqual({
      add: [],
      without: [],
      conflicts: [{ weight: target[0], tied: ['UD-Q4_K_XL/mmproj-a-BF16.gguf', 'UD-Q4_K_XL/mmproj-b-BF16.gguf'] }],
    });
    // Selected same-tier tie in the parent folder also reports an explicit conflict.
    expect(
      planGgufProjectors(
        [target],
        ['qwen4exp'],
        [...target, 'mmproj-a-BF16.gguf', 'mmproj-b-BF16.gguf'],
        [...target, 'mmproj-a-BF16.gguf', 'mmproj-b-BF16.gguf'],
      ),
    ).toEqual({
      add: [],
      without: [],
      conflicts: [{ weight: target[0], tied: ['mmproj-a-BF16.gguf', 'mmproj-b-BF16.gguf'] }],
    });
  });

  it('globSetLacksProjector detects missing parent-folder mmproj-BF16.gguf for qwen4exp subfolder weights', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'mlx-gguf-lacks-proj-'));
    try {
      const shard1 = 'UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00002.gguf';
      const shard2 = 'UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00002-of-00002.gguf';
      mkdirSync(join(dir, 'UD-Q4_K_XL'), { recursive: true });
      writeFileSync(join(dir, shard1), tinyGgufBytes({ arch: 'qwen4exp' }));
      writeFileSync(join(dir, shard2), tinyGgufBytes({ arch: 'qwen4exp' }));
      const remotePaths = [shard1, shard2, 'mmproj-BF16.gguf', 'mmproj-F16.gguf'];
      expect(await globSetLacksProjector(dir, ['UD-Q4_K_XL'], remotePaths, ['*UD-Q4_K_XL*'])).toBe(true);
      expect(await globSetLacksProjector(dir, ['UD-Q4_K_XL', 'mmproj-BF16.gguf'], remotePaths, ['*UD-Q4_K_XL*'])).toBe(
        false,
      );
      expect(await globSetLacksProjector(dir, ['UD-Q4_K_XL'], remotePaths, ['*UD-Q4_K_XL*', 'mmproj-BF16.gguf'])).toBe(
        false,
      );
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});
