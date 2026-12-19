import {
  existsSync,
  mkdirSync,
  mkdtempSync,
  readdirSync,
  readFileSync,
  rmSync,
  statSync,
  writeFileSync,
} from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';

import { afterEach, beforeEach, describe, expect, it, onTestFinished, vi } from 'vite-plus/test';

import {
  DOWNLOAD_COMPLETE_MARKER,
  markCompletionPartial,
  readCompletion,
  writeCompletion,
  type DownloadCompletion,
} from '../../packages/cli/src/commands/download-marker.js';
import { run } from '../../packages/cli/src/commands/download-model.js';
import {
  DOWNLOAD_COMPLETE_MARKER as DASHBOARD_MARKER,
  readCompletion as dashboardReadCompletion,
} from '../../packages/dashboard/src/models.js';

const hub = vi.hoisted(() => ({
  manifest: [] as Array<{ type: 'file'; path: string; size: number; content?: string }>,
  sha: '',
  snapshotDir: '',
  listCalls: 0,
  listError: null as Error | null,
  truncatePaths: new Set<string>(),
  downloaded: [] as string[],
}));

// Only safetensors files appear in this suite; guard against unexpected GGUF addon hits.
vi.mock('../../packages/cli/src/commands/download-gguf-check.js', () => ({
  checkGgufTargets: async ({ paths }: { paths: readonly string[] }) => {
    if (paths.some((path) => path.toLowerCase().endsWith('.gguf'))) {
      throw new Error(`unexpected GGUF target in download-marker test: ${paths.join(', ')}`);
    }
    return { targets: [], headerBytes: 0 };
  },
}));

// Only `run` below reaches the hub: the upstream is `hub.manifest` at `hub.sha`.
vi.mock('@huggingface/hub', () => ({
  downloadFile: async () => new Blob(['{}']),
  modelInfo: async () => ({ sha: hub.sha }),
  listFiles: async function* () {
    hub.listCalls += 1;
    if (hub.listError !== null) throw hub.listError;
    for (const entry of hub.manifest) yield entry;
  },
  downloadFileToCacheDir: async (params: { path: string }) => {
    hub.downloaded.push(params.path);
    const entry = hub.manifest.find((file) => file.path === params.path);
    const size = entry?.size ?? 1;
    const actualSize = hub.truncatePaths.has(params.path) ? Math.max(1, size - 10) : size;
    const snapshot = join(hub.snapshotDir, params.path);
    mkdirSync(dirname(snapshot), { recursive: true });
    const body =
      entry?.content !== undefined
        ? entry.content.slice(0, actualSize)
        : params.path === 'config.json'
          ? '{}'.padEnd(actualSize)
          : 'x'.repeat(actualSize);
    writeFileSync(snapshot, body);
    return snapshot;
  },
}));

describe('download marker', () => {
  let dir: string;

  beforeEach(() => {
    dir = mkdtempSync(join(tmpdir(), 'mlx-marker-test-'));
    hub.listCalls = 0;
    hub.listError = null;
    hub.truncatePaths = new Set();
    hub.downloaded = [];
  });

  afterEach(() => {
    rmSync(dir, { recursive: true, force: true });
  });

  const completion: DownloadCompletion = {
    repo: 'google/gemma-4-26B-A4B-it',
    revision: 'a'.repeat(40),
    files: ['config.json', 'model.safetensors'],
    completedAt: '2026-07-29T00:00:00.000Z',
  };

  it('readCompletion returns null when the marker file is absent', async () => {
    expect(await readCompletion(dir)).toBeNull();
  });

  it('readCompletion returns null on malformed JSON (mutation: a throw here would crash the gate)', async () => {
    writeFileSync(join(dir, DOWNLOAD_COMPLETE_MARKER), '{not json');
    expect(await readCompletion(dir)).toBeNull();
  });

  it('readCompletion returns null when a field has the wrong type', async () => {
    writeFileSync(join(dir, DOWNLOAD_COMPLETE_MARKER), JSON.stringify({ ...completion, files: ['config.json', 42] }));
    expect(await readCompletion(dir)).toBeNull();
  });

  it('round-trips through writeCompletion/readCompletion and leaves no temp file', async () => {
    await writeCompletion(dir, completion);
    expect(await readCompletion(dir)).toEqual(completion);
    // temp+rename must not leave `.tmp` droppings (mutation: writing the
    // final path directly could tear the marker on a crash)
    expect(readdirSync(dir)).toEqual([DOWNLOAD_COMPLETE_MARKER]);
    expect(existsSync(join(dir, `${DOWNLOAD_COMPLETE_MARKER}.tmp`))).toBe(false);
  });

  it('CONTRACT: filename is identical to the dashboard marker constant', () => {
    expect(DOWNLOAD_COMPLETE_MARKER).toBe(DASHBOARD_MARKER);
  });

  it('CONTRACT: a CLI-written marker is accepted by the dashboard readCompletion', async () => {
    await writeCompletion(dir, completion);
    expect(dashboardReadCompletion(dir)).toEqual(completion);
  });

  it('an adopted record survives the read, the partial mark and the write', async () => {
    const adopted = { 'config.json': { size: 12, mtimeNs: '1763700000123456789' } };
    writeFileSync(join(dir, DOWNLOAD_COMPLETE_MARKER), JSON.stringify({ ...completion, adopted }));
    const read = await readCompletion(dir);
    expect(read).toEqual({ ...completion, adopted });
    await writeCompletion(dir, markCompletionPartial(read!));
    expect(dashboardReadCompletion(dir)).toEqual({ ...completion, scope: 'partial', adopted });
    await writeCompletion(dir, (await readCompletion(dir))!);
    expect(dashboardReadCompletion(dir)?.adopted).toEqual(adopted);
  });

  it('a malformed adopted record is carried as it is', async () => {
    writeFileSync(join(dir, DOWNLOAD_COMPLETE_MARKER), JSON.stringify({ ...completion, adopted: 'x' }));
    await writeCompletion(dir, (await readCompletion(dir))!);
    expect(
      (JSON.parse(readFileSync(join(dir, DOWNLOAD_COMPLETE_MARKER), 'utf-8')) as { adopted: unknown }).adopted,
    ).toBe('x');
  });

  it('a sync to a new revision keeps the adopted record in the marker it writes', async () => {
    const repo = 'org/Tiny';
    hub.manifest = [
      { type: 'file', path: 'config.json', size: 12 },
      { type: 'file', path: 'model.safetensors', size: 30 },
    ];
    hub.sha = 'a'.repeat(40);
    hub.snapshotDir = mkdtempSync(join(tmpdir(), 'mlx-marker-snap-'));
    const cacheDir = mkdtempSync(join(tmpdir(), 'mlx-marker-cache-'));
    onTestFinished(() => {
      for (const path of [hub.snapshotDir, cacheDir]) rmSync(path, { recursive: true, force: true });
    });
    writeFileSync(join(dir, 'config.json'), '{}'.padEnd(12));
    writeFileSync(join(dir, 'model.safetensors'), 'x'.repeat(30));
    writeFileSync(join(dir, 'README.md'), '# my notes');
    const adopted = { 'config.json': { size: 12, mtimeNs: '1' }, 'model.safetensors': { size: 30, mtimeNs: '2' } };
    writeFileSync(
      join(dir, DOWNLOAD_COMPLETE_MARKER),
      JSON.stringify({
        repo,
        revision: 'c'.repeat(40),
        files: ['config.json', 'model.safetensors'],
        scope: 'full',
        completedAt: 'x',
        adopted,
      }),
    );
    const log = vi.spyOn(console, 'log').mockImplementation(() => {});
    onTestFinished(() => log.mockRestore());

    await run(['-m', repo, '-o', dir, '--cache-dir', cacheDir]);

    const written = dashboardReadCompletion(dir);
    expect(written?.revision).toBe('a'.repeat(40));
    expect(written?.adopted).toEqual(adopted);
  });

  it('marks an existing completion partial without losing its ownership identity', async () => {
    const partial = markCompletionPartial(completion);
    await writeCompletion(dir, partial);
    expect(await readCompletion(dir)).toEqual({ ...completion, scope: 'partial' });
    expect(dashboardReadCompletion(dir)).toEqual({ ...completion, scope: 'partial' });
  });

  it('downloads and certifies tokenizer-compat/* for RadixArk/Qwen4-35B-A3B-NVFP4 on fresh installs and repairs same-revision installs while reusing shards', async () => {
    const repo = 'RadixArk/Qwen4-35B-A3B-NVFP4';
    const indexJson = JSON.stringify({
      weight_map: {
        'model.layers.0.weight': 'model-00001-of-00002.safetensors',
        'model.layers.1.weight': 'model-00002-of-00002.safetensors',
      },
    });
    hub.sha = 'd'.repeat(40);
    hub.manifest = [
      { type: 'file', path: 'config.json', size: 12 },
      { type: 'file', path: 'model.safetensors.index.json', size: Buffer.byteLength(indexJson), content: indexJson },
      { type: 'file', path: 'model-00001-of-00002.safetensors', size: 40 },
      { type: 'file', path: 'model-00002-of-00002.safetensors', size: 44 },
      { type: 'file', path: 'tokenizer_config.json', size: 20 },
      { type: 'file', path: 'tiktoken.model', size: 99 },
      { type: 'file', path: 'encoding_qwen4.py', size: 99 },
      { type: 'file', path: 'original/model.safetensors', size: 999 },
      { type: 'file', path: 'tokenizer-compat/tokenizer.json', size: 50 },
      { type: 'file', path: 'tokenizer-compat/chat_template.jinja', size: 32 },
      { type: 'file', path: 'tokenizer-compat/tokenizer_config.json', size: 28 },
      { type: 'file', path: 'tokenizer-compat/vocab.json', size: 24 },
      { type: 'file', path: 'tokenizer-compat/merges.txt', size: 18 },
    ];
    hub.snapshotDir = mkdtempSync(join(tmpdir(), 'mlx-nvfp4-snap-'));
    const cacheDir = mkdtempSync(join(tmpdir(), 'mlx-nvfp4-cache-'));
    const freshDir = join(dir, 'fresh');
    const repairDir = join(dir, 'repair');
    onTestFinished(() => {
      for (const path of [hub.snapshotDir, cacheDir]) rmSync(path, { recursive: true, force: true });
    });
    const log = vi.spyOn(console, 'log').mockImplementation(() => {});
    onTestFinished(() => log.mockRestore());

    // 1. Fresh install selects root files + tokenizer-compat/*.json|*.jinja and certifies them.
    await run(['-m', repo, '--complete', '-o', freshDir, '--cache-dir', cacheDir]);
    const freshMarker = dashboardReadCompletion(freshDir);
    expect(freshMarker?.scope).toBe('full');
    expect(freshMarker?.revision).toBe(hub.sha);
    for (const expected of [
      'config.json',
      'model.safetensors.index.json',
      'model-00001-of-00002.safetensors',
      'model-00002-of-00002.safetensors',
      'tokenizer_config.json',
      'tokenizer-compat/tokenizer.json',
      'tokenizer-compat/chat_template.jinja',
      'tokenizer-compat/tokenizer_config.json',
      'tokenizer-compat/vocab.json',
    ]) {
      expect(freshMarker?.files, expected).toContain(expected);
      expect(existsSync(join(freshDir, expected)), expected).toBe(true);
    }
    for (const excluded of [
      'tiktoken.model',
      'encoding_qwen4.py',
      'original/model.safetensors',
      'tokenizer-compat/merges.txt',
    ]) {
      expect(freshMarker?.files, excluded).not.toContain(excluded);
      expect(existsSync(join(freshDir, excluded)), excluded).toBe(false);
    }

    // 2. Same-revision repair: pre-existing install + full marker missing tokenizer-compat/*.
    mkdirSync(repairDir, { recursive: true });
    writeFileSync(join(repairDir, 'config.json'), '{}'.padEnd(12));
    writeFileSync(join(repairDir, 'model.safetensors.index.json'), indexJson);
    writeFileSync(join(repairDir, 'model-00001-of-00002.safetensors'), 'x'.repeat(40));
    writeFileSync(join(repairDir, 'model-00002-of-00002.safetensors'), 'x'.repeat(44));
    writeFileSync(join(repairDir, 'tokenizer_config.json'), 'x'.repeat(20));
    writeFileSync(
      join(repairDir, DOWNLOAD_COMPLETE_MARKER),
      JSON.stringify({
        repo,
        revision: hub.sha,
        files: [
          'config.json',
          'model-00001-of-00002.safetensors',
          'model-00002-of-00002.safetensors',
          'model.safetensors.index.json',
          'tokenizer_config.json',
        ],
        scope: 'full',
        completedAt: '2026-12-06T00:00:00.000Z',
      }),
    );

    hub.downloaded = [];
    hub.listCalls = 0;
    await run(['-m', repo, '--complete', '-o', repairDir, '--cache-dir', cacheDir]);
    // Reuses all existing shards and root files; downloads ONLY missing tokenizer-compat/* files.
    expect([...hub.downloaded].sort()).toEqual([
      'tokenizer-compat/chat_template.jinja',
      'tokenizer-compat/tokenizer.json',
      'tokenizer-compat/tokenizer_config.json',
      'tokenizer-compat/vocab.json',
    ]);
    const repairedMarker = dashboardReadCompletion(repairDir);
    expect(repairedMarker?.files).toEqual(
      expect.arrayContaining([
        'tokenizer-compat/chat_template.jinja',
        'tokenizer-compat/tokenizer.json',
        'tokenizer-compat/tokenizer_config.json',
        'tokenizer-compat/vocab.json',
      ]),
    );
    expect(existsSync(join(repairDir, 'tokenizer-compat/tokenizer.json'))).toBe(true);

    // 3. Subsequent run at the same revision now short-circuits cleanly with zero listings or downloads.
    hub.downloaded = [];
    hub.listCalls = 0;
    await run(['-m', repo, '--complete', '-o', repairDir, '--cache-dir', cacheDir]);
    expect(hub.listCalls).toBe(0);
    expect(hub.downloaded).toEqual([]);

    // 4. Deleting only tokenizer-compat/chat_template.jinja on a matching-SHA retry repairs it without re-downloading weights.
    rmSync(join(repairDir, 'tokenizer-compat/chat_template.jinja'));
    hub.downloaded = [];
    hub.listCalls = 0;
    await run(['-m', repo, '--complete', '-o', repairDir, '--cache-dir', cacheDir]);
    expect(hub.downloaded).toEqual(['tokenizer-compat/chat_template.jinja']);
    expect(existsSync(join(repairDir, 'tokenizer-compat/chat_template.jinja'))).toBe(true);

    // 5. A matching-SHA marker that certified tokenizer-compat/tokenizer.json without chat_template.jinja still repairs chat_template.jinja.
    rmSync(join(repairDir, 'tokenizer-compat/chat_template.jinja'));
    writeFileSync(
      join(repairDir, DOWNLOAD_COMPLETE_MARKER),
      JSON.stringify({
        repo,
        revision: hub.sha,
        files: [
          'config.json',
          'model-00001-of-00002.safetensors',
          'model-00002-of-00002.safetensors',
          'model.safetensors.index.json',
          'tokenizer_config.json',
          'tokenizer-compat/tokenizer.json',
        ],
        scope: 'full',
        completedAt: '2026-12-06T00:00:00.000Z',
      }),
    );
    hub.downloaded = [];
    hub.listCalls = 0;
    await run(['-m', repo, '--complete', '-o', repairDir, '--cache-dir', cacheDir]);
    expect(hub.downloaded).toEqual(['tokenizer-compat/chat_template.jinja']);
    expect(dashboardReadCompletion(repairDir)?.files).toContain('tokenizer-compat/chat_template.jinja');
  });

  it('refuses to certify when a downloaded tokenizer-compat file is truncated', async () => {
    const repo = 'RadixArk/Qwen4-35B-A3B-NVFP4';
    hub.sha = 'e'.repeat(40);
    hub.manifest = [
      { type: 'file', path: 'config.json', size: 12 },
      { type: 'file', path: 'model.safetensors', size: 40 },
      { type: 'file', path: 'tokenizer-compat/tokenizer.json', size: 50 },
      { type: 'file', path: 'tokenizer-compat/chat_template.jinja', size: 32 },
    ];
    hub.truncatePaths = new Set(['tokenizer-compat/tokenizer.json']);
    hub.snapshotDir = mkdtempSync(join(tmpdir(), 'mlx-trunc-snap-'));
    const cacheDir = mkdtempSync(join(tmpdir(), 'mlx-trunc-cache-'));
    const outDir = join(dir, 'truncated');
    onTestFinished(() => {
      for (const path of [hub.snapshotDir, cacheDir]) rmSync(path, { recursive: true, force: true });
    });
    const log = vi.spyOn(console, 'log').mockImplementation(() => {});
    const err = vi.spyOn(console, 'error').mockImplementation(() => {});
    const exitSpy = vi.spyOn(process, 'exit').mockImplementation(((code?: number) => {
      throw new Error(`process.exit(${code ?? 0})`);
    }) as never);
    onTestFinished(() => {
      log.mockRestore();
      err.mockRestore();
      exitSpy.mockRestore();
    });

    await expect(run(['-m', repo, '--complete', '-o', outDir, '--cache-dir', cacheDir])).rejects.toThrow(
      'process.exit(1)',
    );
    expect(existsSync(join(outDir, DOWNLOAD_COMPLETE_MARKER))).toBe(false);
    expect(err.mock.calls.some((args) => String(args[0]).includes('tokenizer-compat/tokenizer.json'))).toBe(true);
  });

  it('short-circuits a complete tokenizer-less draft on matching SHA even when the remote tree endpoint fails', async () => {
    const repo = 'RadixArk/Qwen4-35B-A3B-Dflash2';
    hub.sha = 'f'.repeat(40);
    hub.listError = Object.assign(new Error('Api error with status 403'), { statusCode: 403 });
    const draftDir = join(dir, 'draft');
    const cacheDir = mkdtempSync(join(tmpdir(), 'mlx-draft-cache-'));
    onTestFinished(() => rmSync(cacheDir, { recursive: true, force: true }));
    mkdirSync(draftDir, { recursive: true });
    writeFileSync(join(draftDir, 'config.json'), '{}'.padEnd(12));
    writeFileSync(join(draftDir, 'model.safetensors'), 'x'.repeat(32));
    writeFileSync(
      join(draftDir, DOWNLOAD_COMPLETE_MARKER),
      JSON.stringify({
        repo,
        revision: hub.sha,
        files: ['config.json', 'model.safetensors'],
        scope: 'full',
        completedAt: '2026-12-06T00:00:00.000Z',
      }),
    );
    const log = vi.spyOn(console, 'log').mockImplementation(() => {});
    onTestFinished(() => log.mockRestore());

    await run(['-m', repo, '--complete', '-o', draftDir, '--cache-dir', cacheDir]);
    expect(hub.listCalls).toBe(1);
    expect(hub.downloaded).toEqual([]);
    expect(log.mock.calls.some((args) => String(args[0]).includes('Model already up to date'))).toBe(true);
  });

  it('downloads and certifies tiktoken.model for Cloudflare/clef-2 and repairs missing or uncertified tiktoken.model at the same revision', async () => {
    const repo = 'Cloudflare/clef-2';
    hub.sha = 'c'.repeat(40);
    hub.manifest = [
      { type: 'file', path: 'config.json', size: 12 },
      { type: 'file', path: 'model.safetensors', size: 40 },
      { type: 'file', path: 'joint_head_config.json', size: 16 },
      { type: 'file', path: 'joint_head.safetensors', size: 24 },
      { type: 'file', path: 'tokenizer_config.json', size: 20 },
      { type: 'file', path: 'tiktoken.model', size: 64 },
    ];
    hub.snapshotDir = mkdtempSync(join(tmpdir(), 'mlx-clef2-snap-'));
    const cacheDir = mkdtempSync(join(tmpdir(), 'mlx-clef2-cache-'));
    const freshDir = join(dir, 'clef2-fresh');
    const repairDir = join(dir, 'clef2-repair');
    onTestFinished(() => {
      for (const path of [hub.snapshotDir, cacheDir]) rmSync(path, { recursive: true, force: true });
    });
    const log = vi.spyOn(console, 'log').mockImplementation(() => {});
    onTestFinished(() => log.mockRestore());

    // 1. Fresh install selects and certifies tiktoken.model when no tokenizer.json or tokenizer-compat exists.
    await run(['-m', repo, '--complete', '-o', freshDir, '--cache-dir', cacheDir]);
    const freshMarker = dashboardReadCompletion(freshDir);
    expect(freshMarker?.scope).toBe('full');
    expect(freshMarker?.files).toContain('tiktoken.model');
    expect(existsSync(join(freshDir, 'tiktoken.model'))).toBe(true);

    // 2. Same-revision repair when tiktoken.model is missing from both disk and marker.
    mkdirSync(repairDir, { recursive: true });
    writeFileSync(join(repairDir, 'config.json'), '{}'.padEnd(12));
    writeFileSync(join(repairDir, 'model.safetensors'), 'x'.repeat(40));
    writeFileSync(join(repairDir, 'joint_head_config.json'), 'x'.repeat(16));
    writeFileSync(join(repairDir, 'joint_head.safetensors'), 'x'.repeat(24));
    writeFileSync(join(repairDir, 'tokenizer_config.json'), 'x'.repeat(20));
    writeFileSync(
      join(repairDir, DOWNLOAD_COMPLETE_MARKER),
      JSON.stringify({
        repo,
        revision: hub.sha,
        files: [
          'config.json',
          'joint_head.safetensors',
          'joint_head_config.json',
          'model.safetensors',
          'tokenizer_config.json',
        ],
        scope: 'full',
        completedAt: '2026-12-06T00:00:00.000Z',
      }),
    );

    hub.downloaded = [];
    hub.listCalls = 0;
    await run(['-m', repo, '--complete', '-o', repairDir, '--cache-dir', cacheDir]);
    expect(hub.downloaded).toEqual(['tiktoken.model']);
    expect(dashboardReadCompletion(repairDir)?.files).toContain('tiktoken.model');

    // 3. Same-revision marker that does NOT certify tiktoken.model even though a file is on disk must NOT short-circuit
    // without re-certifying tiktoken.model.
    writeFileSync(
      join(repairDir, DOWNLOAD_COMPLETE_MARKER),
      JSON.stringify({
        repo,
        revision: hub.sha,
        files: [
          'config.json',
          'joint_head.safetensors',
          'joint_head_config.json',
          'model.safetensors',
          'tokenizer_config.json',
        ],
        scope: 'full',
        completedAt: '2026-12-06T00:00:00.000Z',
      }),
    );
    hub.downloaded = [];
    hub.listCalls = 0;
    await run(['-m', repo, '--complete', '-o', repairDir, '--cache-dir', cacheDir]);
    expect(hub.listCalls).toBe(1);
    expect(dashboardReadCompletion(repairDir)?.files).toContain('tiktoken.model');

    // 4. Certified and matching remote manifest size: subsequent run verifies manifest once, reports up-to-date, and downloads 0 files.
    hub.downloaded = [];
    hub.listCalls = 0;
    log.mockClear();
    await run(['-m', repo, '--complete', '-o', repairDir, '--cache-dir', cacheDir]);
    expect(hub.listCalls).toBe(1);
    expect(hub.downloaded).toEqual([]);
    expect(log.mock.calls.some((args) => String(args[0]).includes('Model already up to date'))).toBe(true);

    // 5. Same-revision repair when certified tiktoken.model is truncated (non-empty, wrong byte size):
    // must NOT short-circuit — re-downloads ONLY tiktoken.model to full size while reusing all shards.
    writeFileSync(join(repairDir, 'tiktoken.model'), 'x'.repeat(10));
    expect(statSync(join(repairDir, 'tiktoken.model')).size).toBe(10);
    hub.downloaded = [];
    hub.listCalls = 0;
    log.mockClear();
    await run(['-m', repo, '--complete', '-o', repairDir, '--cache-dir', cacheDir]);
    expect(hub.listCalls).toBe(1);
    expect(hub.downloaded).toEqual(['tiktoken.model']);
    expect(statSync(join(repairDir, 'tiktoken.model')).size).toBe(64);
    expect(dashboardReadCompletion(repairDir)?.files).toContain('tiktoken.model');

    // 6. When the tree endpoint is unreachable, a certified tiktoken.model install fails open as up-to-date.
    hub.listError = Object.assign(new Error('Api error with status 403'), { statusCode: 403 });
    hub.downloaded = [];
    hub.listCalls = 0;
    log.mockClear();
    await run(['-m', repo, '--complete', '-o', repairDir, '--cache-dir', cacheDir]);
    expect(hub.listCalls).toBe(1);
    expect(hub.downloaded).toEqual([]);
    expect(log.mock.calls.some((args) => String(args[0]).includes('Model already up to date'))).toBe(true);
  });
});
