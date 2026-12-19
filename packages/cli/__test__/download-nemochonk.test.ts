import { existsSync, mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { afterEach, beforeEach, describe, expect, it, vi } from 'vite-plus/test';

const { mockModelInfo, mockListFiles, mockDownloadFileToCacheDir, mockDownloadFile } = vi.hoisted(() => ({
  mockModelInfo: vi.fn(),
  mockListFiles: vi.fn(),
  mockDownloadFileToCacheDir: vi.fn(),
  mockDownloadFile: vi.fn(),
}));

vi.mock('@huggingface/hub', () => ({
  modelInfo: mockModelInfo,
  listFiles: mockListFiles,
  downloadFileToCacheDir: mockDownloadFileToCacheDir,
  downloadFile: mockDownloadFile,
}));

vi.mock('../src/commands/hf-token.js', () => ({
  resolveHuggingFaceToken: vi.fn(async () => undefined),
  setToken: vi.fn(async () => {}),
}));

import { readCompletion } from '../src/commands/download-marker.js';
import { hasModelConfig, isModelAlreadyDownloaded } from '../src/commands/download-model-helpers.js';
import { findIncompleteOnDiskReason, run as runDownloadModel } from '../src/commands/download-model.js';

const tempDirs: string[] = [];
function makeTempDir(prefix: string): string {
  const dir = mkdtempSync(join(tmpdir(), prefix));
  tempDirs.push(dir);
  return dir;
}

beforeEach(() => {
  vi.clearAllMocks();
});

afterEach(() => {
  vi.restoreAllMocks();
  for (const dir of tempDirs.splice(0)) {
    rmSync(dir, { recursive: true, force: true });
  }
});

describe('Mistral/NemoChonk native checkpoint download verification', () => {
  it('recognizes HF config.json and Mistral-native params.json + tekken.json layouts', () => {
    expect(hasModelConfig(['config.json', 'model.safetensors'])).toBe(true);
    expect(hasModelConfig(['params.json', 'tekken.json', 'consolidated.safetensors'])).toBe(true);
    expect(hasModelConfig(['params.json', 'consolidated.safetensors'])).toBe(false);
    expect(hasModelConfig(['tekken.json', 'consolidated.safetensors'])).toBe(false);
    expect(hasModelConfig(['consolidated.safetensors'])).toBe(false);
  });

  it('treats native params.json + tekken.json + consolidated.safetensors as downloaded', () => {
    const dir = makeTempDir('nemochonk-dl-shape-');
    writeFileSync(join(dir, 'params.json'), JSON.stringify({ dim: 64, n_layers: 1 }));
    writeFileSync(join(dir, 'tekken.json'), JSON.stringify({ config: { version: 'v15' } }));
    writeFileSync(join(dir, 'consolidated.safetensors'), 'weights');

    expect(isModelAlreadyDownloaded(dir, ['params.json', 'tekken.json', 'consolidated.safetensors'])).toBe(true);
    expect(isModelAlreadyDownloaded(dir, ['params.json', 'consolidated.safetensors'])).toBe(false);
  });

  it('passes verification and writes the completion marker for a fresh native params.json + tekken.json + consolidated.safetensors download', async () => {
    const root = makeTempDir('nemochonk-dl-e2e-');
    const outDir = join(root, 'out');
    const cacheDir = join(root, 'cache');
    const fixturesDir = join(root, 'remote');
    mkdirSync(fixturesDir, { recursive: true });

    const remoteRevision = '0123456789abcdef0123456789abcdef01234567';
    const remoteContents: Record<string, string> = {
      'params.json': JSON.stringify({ dim: 64, n_layers: 2, hybrid_layer_pattern: 'M*' }),
      'tekken.json': JSON.stringify({ config: { version: 'v15', num_vocab_tokens: 100 } }),
      'consolidated.safetensors': 'synthetic-safetensors-payload',
    };
    const remoteEntries = Object.entries(remoteContents).map(([path, body]) => {
      const fixturePath = join(fixturesDir, path);
      writeFileSync(fixturePath, body);
      return {
        type: 'file' as const,
        path,
        size: Buffer.byteLength(body),
      };
    });

    mockModelInfo.mockResolvedValue({ sha: remoteRevision });
    mockListFiles.mockImplementation(async function* () {
      for (const entry of remoteEntries) yield entry;
    });
    mockDownloadFileToCacheDir.mockImplementation(async ({ path }: { path: string }) => join(fixturesDir, path));

    const logSpy = vi.spyOn(console, 'log').mockImplementation(() => {});
    const errSpy = vi.spyOn(console, 'error').mockImplementation(() => {});
    const exitSpy = vi.spyOn(process, 'exit').mockImplementation((code) => {
      throw new Error(`unexpected process.exit(${String(code)})`);
    });

    await runDownloadModel(['-m', 'mistralai/NemoChonk-Test', '-o', outDir, '--cache-dir', cacheDir]);

    expect(exitSpy).not.toHaveBeenCalled();
    expect(errSpy).not.toHaveBeenCalled();
    expect(existsSync(join(outDir, 'params.json'))).toBe(true);
    expect(existsSync(join(outDir, 'tekken.json'))).toBe(true);
    expect(existsSync(join(outDir, 'consolidated.safetensors'))).toBe(true);

    const completion = await readCompletion(outDir);
    expect(completion).not.toBeNull();
    expect(completion?.repo).toBe('mistralai/NemoChonk-Test');
    expect(completion?.revision).toBe(remoteRevision);
    expect(completion?.scope).toBe('full');
    expect(completion?.files).toEqual(['consolidated.safetensors', 'params.json', 'tekken.json']);

    const logs = logSpy.mock.calls.map((c) => String(c[0])).join('\n');
    expect(logs).toContain('✓ params.json');
    expect(logs).toContain('✓ tekken.json');
    expect(logs).toContain('✓ consolidated.safetensors');
    expect(logs).toContain('Model downloaded successfully!');
  });

  it('accepts --complete certification for native params.json + tekken.json + consolidated.safetensors', async () => {
    const root = makeTempDir('nemochonk-dl-complete-');
    const outDir = join(root, 'out');
    const cacheDir = join(root, 'cache');
    const fixturesDir = join(root, 'remote');
    mkdirSync(fixturesDir, { recursive: true });

    const remoteRevision = 'fedcba9876543210fedcba9876543210fedcba98';
    const remoteContents: Record<string, string> = {
      'params.json': JSON.stringify({ dim: 64, n_layers: 2 }),
      'tekken.json': JSON.stringify({ config: { version: 'v15' } }),
      'consolidated.safetensors': 'weights',
    };
    const remoteEntries = Object.entries(remoteContents).map(([path, body]) => {
      writeFileSync(join(fixturesDir, path), body);
      return { type: 'file' as const, path, size: Buffer.byteLength(body) };
    });

    mockModelInfo.mockResolvedValue({ sha: remoteRevision });
    mockListFiles.mockImplementation(async function* () {
      for (const entry of remoteEntries) yield entry;
    });
    mockDownloadFileToCacheDir.mockImplementation(async ({ path }: { path: string }) => join(fixturesDir, path));

    vi.spyOn(console, 'log').mockImplementation(() => {});
    vi.spyOn(console, 'error').mockImplementation(() => {});
    const exitSpy = vi.spyOn(process, 'exit').mockImplementation((code) => {
      throw new Error(`unexpected process.exit(${String(code)})`);
    });

    await runDownloadModel(['-m', 'mistralai/NemoChonk-Complete', '-o', outDir, '--cache-dir', cacheDir, '--complete']);

    expect(exitSpy).not.toHaveBeenCalled();
    const completion = await readCompletion(outDir);
    expect(completion?.scope).toBe('full');
    expect(completion?.files).toEqual(['consolidated.safetensors', 'params.json', 'tekken.json']);
  });

  it('refuses filtered --complete sync that would delete required indexed shards or certify a broken checkpoint (3B-TS-1)', async () => {
    const root = makeTempDir('nemochonk-dl-filtered-prune-');
    const outDir = join(root, 'out');
    const cacheDir = join(root, 'cache');
    const fixturesDir = join(root, 'remote');
    mkdirSync(outDir, { recursive: true });
    mkdirSync(fixturesDir, { recursive: true });

    const oldRevision = '1111111111111111111111111111111111111111';
    const newRevision = '2222222222222222222222222222222222222222';
    const indexJson = JSON.stringify({
      weight_map: {
        'tok_embeddings.weight': 'consolidated-00001-of-00002.safetensors',
        'output.weight': 'consolidated-00002-of-00002.safetensors',
      },
    });
    const remoteContents: Record<string, string> = {
      'params.json': JSON.stringify({ dim: 64, n_layers: 2, hybrid_layer_pattern: 'M-M*E', gdp: { n_qk_heads: 4 } }),
      'tekken.json': JSON.stringify({ config: { version: 'v15' } }),
      'consolidated.safetensors.index.json': indexJson,
      'consolidated-00001-of-00002.safetensors': 'shard-1-bytes',
      'consolidated-00002-of-00002.safetensors': 'shard-2-bytes',
    };
    const remoteEntries = Object.entries(remoteContents).map(([path, body]) => {
      writeFileSync(join(fixturesDir, path), body);
      writeFileSync(join(outDir, path), body);
      return { type: 'file' as const, path, size: Buffer.byteLength(body) };
    });

    const seededMarker = {
      repo: 'mistralai/NemoChonk-Sharded',
      revision: oldRevision,
      files: Object.keys(remoteContents).sort(),
      scope: 'full' as const,
      completedAt: '2026-12-18T00:00:00.000Z',
    };
    writeFileSync(join(outDir, '.mlx-download-complete.json'), JSON.stringify(seededMarker));

    mockModelInfo.mockResolvedValue({ sha: newRevision });
    mockListFiles.mockImplementation(async function* () {
      for (const entry of remoteEntries) yield entry;
    });
    mockDownloadFile.mockImplementation(async ({ path }: { path: string }) => {
      const body = remoteContents[path];
      return body === undefined ? undefined : new Blob([body]);
    });
    mockDownloadFileToCacheDir.mockImplementation(async ({ path }: { path: string }) => join(fixturesDir, path));

    vi.spyOn(console, 'log').mockImplementation(() => {});
    vi.spyOn(console, 'error').mockImplementation(() => {});

    // Case 1: glob selects shard 1 + index, omitting shard 2 -> must refuse before deleting shard 2.
    await expect(
      runDownloadModel([
        '-m',
        'mistralai/NemoChonk-Sharded',
        '-o',
        outDir,
        '--cache-dir',
        cacheDir,
        '-g',
        '*00001*',
        '-g',
        'consolidated.safetensors.index.json',
        '--complete',
      ]),
    ).rejects.toThrow(/consolidated-00002-of-00002\.safetensors/);

    expect(existsSync(join(outDir, 'consolidated-00001-of-00002.safetensors'))).toBe(true);
    expect(existsSync(join(outDir, 'consolidated-00002-of-00002.safetensors'))).toBe(true);
    expect(existsSync(join(outDir, 'consolidated.safetensors.index.json'))).toBe(true);
    expect(await readCompletion(outDir)).toEqual(seededMarker);
    expect(mockDownloadFileToCacheDir).not.toHaveBeenCalled();

    // Case 2: glob selects only shard 1 (omitting both index and shard 2) -> must refuse before pruning.
    await expect(
      runDownloadModel([
        '-m',
        'mistralai/NemoChonk-Sharded',
        '-o',
        outDir,
        '--cache-dir',
        cacheDir,
        '-g',
        '*00001*',
        '--complete',
      ]),
    ).rejects.toThrow(/consolidated-00002-of-00002\.safetensors|consolidated\.safetensors\.index\.json/);

    expect(existsSync(join(outDir, 'consolidated-00002-of-00002.safetensors'))).toBe(true);
    expect(existsSync(join(outDir, 'consolidated.safetensors.index.json'))).toBe(true);
    expect(await readCompletion(outDir)).toEqual(seededMarker);
    expect(mockDownloadFileToCacheDir).not.toHaveBeenCalled();

    // Case 3: filtered --complete sync over a sharded HF model.safetensors.index.json checkpoint also refuses to prune shard 2.
    const hfOutDir = join(root, 'hf-out');
    const hfFixturesDir = join(root, 'hf-remote');
    mkdirSync(hfOutDir, { recursive: true });
    mkdirSync(hfFixturesDir, { recursive: true });
    const hfIndex = JSON.stringify({
      weight_map: {
        'model.embed_tokens.weight': 'model-00001-of-00002.safetensors',
        'lm_head.weight': 'model-00002-of-00002.safetensors',
      },
    });
    const hfContents: Record<string, string> = {
      'config.json': JSON.stringify({ model_type: 'qwen3' }),
      'model.safetensors.index.json': hfIndex,
      'model-00001-of-00002.safetensors': 'hf-shard-1',
      'model-00002-of-00002.safetensors': 'hf-shard-2',
    };
    const hfEntries = Object.entries(hfContents).map(([path, body]) => {
      writeFileSync(join(hfFixturesDir, path), body);
      writeFileSync(join(hfOutDir, path), body);
      return { type: 'file' as const, path, size: Buffer.byteLength(body) };
    });
    const hfSeededMarker = {
      repo: 'Qwen/Qwen3-Sharded',
      revision: oldRevision,
      files: Object.keys(hfContents).sort(),
      scope: 'full' as const,
      completedAt: '2026-12-18T00:00:00.000Z',
    };
    writeFileSync(join(hfOutDir, '.mlx-download-complete.json'), JSON.stringify(hfSeededMarker));
    mockListFiles.mockImplementation(async function* () {
      for (const entry of hfEntries) yield entry;
    });
    mockDownloadFile.mockImplementation(async ({ path }: { path: string }) => {
      const body = hfContents[path];
      return body === undefined ? undefined : new Blob([body]);
    });
    mockDownloadFileToCacheDir.mockImplementation(async ({ path }: { path: string }) => join(hfFixturesDir, path));

    await expect(
      runDownloadModel([
        '-m',
        'Qwen/Qwen3-Sharded',
        '-o',
        hfOutDir,
        '--cache-dir',
        cacheDir,
        '-g',
        '*00001*',
        '-g',
        'model.safetensors.index.json',
        '--complete',
      ]),
    ).rejects.toThrow(/model-00002-of-00002\.safetensors/);
    expect(existsSync(join(hfOutDir, 'model-00002-of-00002.safetensors'))).toBe(true);
    expect(await readCompletion(hfOutDir)).toEqual(hfSeededMarker);
    expect(mockDownloadFileToCacheDir).not.toHaveBeenCalled();
  });

  it('rejects fresh sharded download missing an indexed shard in verifyDownload even when preflight remote index fetch is unavailable (3B-TS-1)', async () => {
    const root = makeTempDir('nemochonk-dl-fresh-partial-');
    const outDir = join(root, 'out');
    const cacheDir = join(root, 'cache');
    const fixturesDir = join(root, 'remote');
    mkdirSync(fixturesDir, { recursive: true });

    const remoteRevision = '3333333333333333333333333333333333333333';
    const indexJson = JSON.stringify({
      weight_map: {
        'tok_embeddings.weight': 'consolidated-00001-of-00002.safetensors',
        'output.weight': 'consolidated-00002-of-00002.safetensors',
      },
    });
    const remoteContents: Record<string, string> = {
      'params.json': JSON.stringify({ dim: 64, n_layers: 2, hybrid_layer_pattern: 'M-M*E', gdp: { n_qk_heads: 4 } }),
      'tekken.json': JSON.stringify({ config: { version: 'v15' } }),
      'consolidated.safetensors.index.json': indexJson,
      'consolidated-00001-of-00002.safetensors': 'shard-1-bytes',
      'consolidated-00002-of-00002.safetensors': 'shard-2-bytes',
    };
    const remoteEntries = Object.entries(remoteContents).map(([path, body]) => {
      writeFileSync(join(fixturesDir, path), body);
      return { type: 'file' as const, path, size: Buffer.byteLength(body) };
    });

    mockModelInfo.mockResolvedValue({ sha: remoteRevision });
    mockListFiles.mockImplementation(async function* () {
      for (const entry of remoteEntries) yield entry;
    });
    // Simulate unavailable remote index fetch in preflight so post-download verifyDownload must catch it.
    mockDownloadFile.mockResolvedValue(undefined);
    mockDownloadFileToCacheDir.mockImplementation(async ({ path }: { path: string }) => join(fixturesDir, path));

    vi.spyOn(console, 'log').mockImplementation(() => {});
    const errSpy = vi.spyOn(console, 'error').mockImplementation(() => {});
    const exitSpy = vi.spyOn(process, 'exit').mockImplementation(((code?: number) => {
      throw new Error(`process.exit(${String(code)})`);
    }) as never);

    await expect(
      runDownloadModel([
        '-m',
        'mistralai/NemoChonk-Sharded',
        '-o',
        outDir,
        '--cache-dir',
        cacheDir,
        '-g',
        '*00001*',
        '-g',
        'consolidated.safetensors.index.json',
        '--complete',
      ]),
    ).rejects.toThrow('process.exit(1)');

    expect(exitSpy).toHaveBeenCalledWith(1);
    expect(errSpy.mock.calls.some((args) => String(args[0]).includes('consolidated-00002-of-00002.safetensors'))).toBe(
      true,
    );
    expect(await readCompletion(outDir)).toBeNull();
  });

  it('requires valid non-empty tekken.json for config.json NemoChonk checkpoints while preserving HF tokenizer rules (3B-TS-4)', async () => {
    const hfNemoDir = makeTempDir('nemochonk-hf-cfg-');
    writeFileSync(join(hfNemoDir, 'config.json'), JSON.stringify({ model_type: 'nemochonk' }));
    writeFileSync(join(hfNemoDir, 'model.safetensors'), 'weights');
    writeFileSync(join(hfNemoDir, 'tokenizer.json'), '{}');

    // Missing tekken.json must NOT be bypassed by config.json + tokenizer.json.
    expect(isModelAlreadyDownloaded(hfNemoDir, ['config.json', 'model.safetensors', 'tokenizer.json'])).toBe(false);

    // Empty or malformed tekken.json must also be rejected.
    writeFileSync(join(hfNemoDir, 'tekken.json'), '');
    expect(isModelAlreadyDownloaded(hfNemoDir, ['config.json', 'model.safetensors', 'tekken.json'])).toBe(false);
    writeFileSync(join(hfNemoDir, 'tekken.json'), '{broken');
    expect(isModelAlreadyDownloaded(hfNemoDir, ['config.json', 'model.safetensors', 'tekken.json'])).toBe(false);

    // Valid non-empty tekken.json passes.
    writeFileSync(join(hfNemoDir, 'tekken.json'), JSON.stringify({ config: { version: 'v15' } }));
    expect(isModelAlreadyDownloaded(hfNemoDir, ['config.json', 'model.safetensors', 'tekken.json'])).toBe(true);

    // Architecture-probed NemoChonk config.json also requires tekken.json.
    const archNemoDir = makeTempDir('nemochonk-arch-cfg-');
    writeFileSync(
      join(archNemoDir, 'config.json'),
      JSON.stringify({ architectures: ['MistralLarge5ForConditionalGeneration'] }),
    );
    writeFileSync(join(archNemoDir, 'model.safetensors'), 'weights');
    expect(isModelAlreadyDownloaded(archNemoDir, ['config.json', 'model.safetensors'])).toBe(false);
    writeFileSync(join(archNemoDir, 'tekken.json'), JSON.stringify({ config: { version: 'v15' } }));
    expect(isModelAlreadyDownloaded(archNemoDir, ['config.json', 'model.safetensors', 'tekken.json'])).toBe(true);

    // Non-NemoChonk HF config.json continues to pass without tekken.json.
    const qwenDir = makeTempDir('qwen3-hf-cfg-');
    writeFileSync(join(qwenDir, 'config.json'), JSON.stringify({ model_type: 'qwen3' }));
    writeFileSync(join(qwenDir, 'model.safetensors'), 'weights');
    expect(isModelAlreadyDownloaded(qwenDir, ['config.json', 'model.safetensors'])).toBe(true);

    // End-to-end download verification rejects config.json NemoChonk repo missing tekken.json.
    const root = makeTempDir('nemochonk-hf-e2e-');
    const outDir = join(root, 'out');
    const cacheDir = join(root, 'cache');
    const fixturesDir = join(root, 'remote');
    mkdirSync(fixturesDir, { recursive: true });

    const remoteRevision = '4444444444444444444444444444444444444444';
    const hfConfigBody = JSON.stringify({ model_type: 'nemochonk', max_position_embeddings: 1048576 });
    const remoteContents: Record<string, string> = {
      'config.json': hfConfigBody,
      'tokenizer.json': '{}',
      'model.safetensors': 'weights',
    };
    const remoteEntries = Object.entries(remoteContents).map(([path, body]) => {
      writeFileSync(join(fixturesDir, path), body);
      return { type: 'file' as const, path, size: Buffer.byteLength(body) };
    });

    mockModelInfo.mockResolvedValue({ sha: remoteRevision });
    mockListFiles.mockImplementation(async function* () {
      for (const entry of remoteEntries) yield entry;
    });
    mockDownloadFile.mockImplementation(async ({ path }: { path: string }) => {
      const body = remoteContents[path];
      return body === undefined ? undefined : new Blob([body]);
    });
    mockDownloadFileToCacheDir.mockImplementation(async ({ path }: { path: string }) => join(fixturesDir, path));

    vi.spyOn(console, 'log').mockImplementation(() => {});
    const errSpy = vi.spyOn(console, 'error').mockImplementation(() => {});
    const exitSpy = vi.spyOn(process, 'exit').mockImplementation(((code?: number) => {
      throw new Error(`process.exit(${String(code)})`);
    }) as never);

    // Without --complete: verifyDownload rejects missing tekken.json and writes no marker.
    await expect(
      runDownloadModel(['-m', 'mistralai/NemoChonk-HF', '-o', outDir, '--cache-dir', cacheDir]),
    ).rejects.toThrow('process.exit(1)');
    expect(exitSpy).toHaveBeenCalledWith(1);
    expect(errSpy.mock.calls.some((args) => String(args[0]).includes('tekken.json'))).toBe(true);
    expect(await readCompletion(outDir)).toBeNull();

    // With --complete: preflight refuses to certify before writing anything to a fresh dir.
    const completeOutDir = join(root, 'out-complete');
    await expect(
      runDownloadModel(['-m', 'mistralai/NemoChonk-HF', '-o', completeOutDir, '--cache-dir', cacheDir, '--complete']),
    ).rejects.toThrow(/tekken\.json/);
    expect(existsSync(completeOutDir)).toBe(false);
  });

  it('refuses filtered --complete sync on unindexed multi-shard safetensors installs before pruning or certifying', async () => {
    const root = makeTempDir('nemochonk-dl-unindexed-shards-');
    const outDir = join(root, 'out');
    const cacheDir = join(root, 'cache');
    const fixturesDir = join(root, 'remote');
    mkdirSync(outDir, { recursive: true });
    mkdirSync(fixturesDir, { recursive: true });

    const oldRevision = '5555555555555555555555555555555555555555';
    const newRevision = '6666666666666666666666666666666666666666';
    const nemoContents: Record<string, string> = {
      'params.json': JSON.stringify({ dim: 64, n_layers: 2, hybrid_layer_pattern: 'M-M*E', gdp: { n_qk_heads: 4 } }),
      'tekken.json': JSON.stringify({ config: { version: 'v15' } }),
      'consolidated-00001-of-00002.safetensors': 'unindexed-shard-1',
      'consolidated-00002-of-00002.safetensors': 'unindexed-shard-2',
    };
    const nemoEntries = Object.entries(nemoContents).map(([path, body]) => {
      writeFileSync(join(fixturesDir, path), body);
      writeFileSync(join(outDir, path), body);
      return { type: 'file' as const, path, size: Buffer.byteLength(body) };
    });

    const seededMarker = {
      repo: 'mistralai/NemoChonk-Unindexed',
      revision: oldRevision,
      files: Object.keys(nemoContents).sort(),
      scope: 'full' as const,
      completedAt: '2026-12-18T00:00:00.000Z',
    };
    writeFileSync(join(outDir, '.mlx-download-complete.json'), JSON.stringify(seededMarker));

    mockModelInfo.mockResolvedValue({ sha: newRevision });
    mockListFiles.mockImplementation(async function* () {
      for (const entry of nemoEntries) yield entry;
    });
    mockDownloadFile.mockResolvedValue(undefined);
    mockDownloadFileToCacheDir.mockImplementation(async ({ path }: { path: string }) => join(fixturesDir, path));

    vi.spyOn(console, 'log').mockImplementation(() => {});
    vi.spyOn(console, 'error').mockImplementation(() => {});

    // Filtered --complete sync selecting only shard 1 must refuse before deleting shard 2 or altering the marker.
    await expect(
      runDownloadModel([
        '-m',
        'mistralai/NemoChonk-Unindexed',
        '-o',
        outDir,
        '--cache-dir',
        cacheDir,
        '-g',
        '*00001*',
        '--complete',
      ]),
    ).rejects.toThrow(/consolidated-00002-of-00002\.safetensors/);

    expect(existsSync(join(outDir, 'consolidated-00001-of-00002.safetensors'))).toBe(true);
    expect(existsSync(join(outDir, 'consolidated-00002-of-00002.safetensors'))).toBe(true);
    expect(await readCompletion(outDir)).toEqual(seededMarker);
    expect(mockDownloadFileToCacheDir).not.toHaveBeenCalled();

    // Fresh --complete sync selecting only shard 1 must also refuse before publishing anything.
    const freshDir = join(root, 'fresh-unindexed');
    await expect(
      runDownloadModel([
        '-m',
        'mistralai/NemoChonk-Unindexed',
        '-o',
        freshDir,
        '--cache-dir',
        cacheDir,
        '-g',
        '*00001*',
        '--complete',
      ]),
    ).rejects.toThrow(/consolidated-00002-of-00002\.safetensors/);
    expect(existsSync(freshDir)).toBe(false);
    expect(mockDownloadFileToCacheDir).not.toHaveBeenCalled();

    // Unindexed HF multi-shard install (`model-00001-of-00002.safetensors` + `model-00002-of-00002.safetensors`)
    // must likewise refuse to prune shard 2.
    const hfOutDir = join(root, 'hf-unindexed-out');
    const hfFixturesDir = join(root, 'hf-unindexed-remote');
    mkdirSync(hfOutDir, { recursive: true });
    mkdirSync(hfFixturesDir, { recursive: true });
    const hfContents: Record<string, string> = {
      'config.json': JSON.stringify({ model_type: 'qwen3' }),
      'model-00001-of-00002.safetensors': 'hf-unindexed-1',
      'model-00002-of-00002.safetensors': 'hf-unindexed-2',
    };
    const hfEntries = Object.entries(hfContents).map(([path, body]) => {
      writeFileSync(join(hfFixturesDir, path), body);
      writeFileSync(join(hfOutDir, path), body);
      return { type: 'file' as const, path, size: Buffer.byteLength(body) };
    });
    const hfSeededMarker = {
      repo: 'Qwen/Qwen3-Unindexed',
      revision: oldRevision,
      files: Object.keys(hfContents).sort(),
      scope: 'full' as const,
      completedAt: '2026-12-18T00:00:00.000Z',
    };
    writeFileSync(join(hfOutDir, '.mlx-download-complete.json'), JSON.stringify(hfSeededMarker));

    mockListFiles.mockImplementation(async function* () {
      for (const entry of hfEntries) yield entry;
    });
    mockDownloadFile.mockImplementation(async ({ path }: { path: string }) => {
      const body = hfContents[path];
      return body === undefined ? undefined : new Blob([body]);
    });
    mockDownloadFileToCacheDir.mockImplementation(async ({ path }: { path: string }) => join(hfFixturesDir, path));

    await expect(
      runDownloadModel([
        '-m',
        'Qwen/Qwen3-Unindexed',
        '-o',
        hfOutDir,
        '--cache-dir',
        cacheDir,
        '-g',
        '*00001*',
        '--complete',
      ]),
    ).rejects.toThrow(/model-00002-of-00002\.safetensors/);
    expect(existsSync(join(hfOutDir, 'model-00001-of-00002.safetensors'))).toBe(true);
    expect(existsSync(join(hfOutDir, 'model-00002-of-00002.safetensors'))).toBe(true);
    expect(await readCompletion(hfOutDir)).toEqual(hfSeededMarker);
    expect(mockDownloadFileToCacheDir).not.toHaveBeenCalled();

    // Post-download on-disk guard must also reject pruned, missing, or empty shards in unindexed shard groups.
    const allNemoPaths = Object.keys(nemoContents);
    expect(
      findIncompleteOnDiskReason({
        outputDir: outDir,
        surviving: ['params.json', 'tekken.json', 'consolidated-00001-of-00002.safetensors'],
        pruneList: ['consolidated-00002-of-00002.safetensors'],
        allRemotePaths: allNemoPaths,
        enforceCertifiedShardMembership: true,
      }),
    ).toContain('consolidated-00002-of-00002.safetensors');

    expect(
      findIncompleteOnDiskReason({
        outputDir: outDir,
        surviving: allNemoPaths,
        pruneList: [],
        allRemotePaths: allNemoPaths,
        enforceCertifiedShardMembership: true,
      }),
    ).toBeNull();

    // Empty shard 2 on disk must be rejected by findIncompleteOnDiskReason.
    writeFileSync(join(outDir, 'consolidated-00002-of-00002.safetensors'), '');
    expect(
      findIncompleteOnDiskReason({
        outputDir: outDir,
        surviving: allNemoPaths,
        pruneList: [],
        allRemotePaths: allNemoPaths,
        enforceCertifiedShardMembership: true,
      }),
    ).toContain('consolidated-00002-of-00002.safetensors');

    // Missing shard 2 on disk must be rejected by findIncompleteOnDiskReason.
    rmSync(join(outDir, 'consolidated-00002-of-00002.safetensors'));
    expect(
      findIncompleteOnDiskReason({
        outputDir: outDir,
        surviving: allNemoPaths,
        pruneList: [],
        allRemotePaths: allNemoPaths,
        enforceCertifiedShardMembership: true,
      }),
    ).toContain('consolidated-00002-of-00002.safetensors');

    // Same on-disk guard verification for unindexed HF model-*-of-*.safetensors shards.
    const allHfPaths = Object.keys(hfContents);
    expect(
      findIncompleteOnDiskReason({
        outputDir: hfOutDir,
        surviving: ['config.json', 'model-00001-of-00002.safetensors'],
        pruneList: ['model-00002-of-00002.safetensors'],
        allRemotePaths: allHfPaths,
        enforceCertifiedShardMembership: true,
      }),
    ).toContain('model-00002-of-00002.safetensors');
    expect(
      findIncompleteOnDiskReason({
        outputDir: hfOutDir,
        surviving: allHfPaths,
        pruneList: [],
        allRemotePaths: allHfPaths,
        enforceCertifiedShardMembership: true,
      }),
    ).toBeNull();
    writeFileSync(join(hfOutDir, 'model-00002-of-00002.safetensors'), '');
    expect(
      findIncompleteOnDiskReason({
        outputDir: hfOutDir,
        surviving: allHfPaths,
        pruneList: [],
        allRemotePaths: allHfPaths,
        enforceCertifiedShardMembership: true,
      }),
    ).toContain('model-00002-of-00002.safetensors');
  });

  it('refuses adapter-only --complete sync from pruning every unindexed base shard or certifying an adapter-only directory', async () => {
    const root = makeTempDir('nemochonk-dl-adapter-only-prune-');
    const outDir = join(root, 'out');
    const cacheDir = join(root, 'cache');
    const fixturesDir = join(root, 'remote');
    mkdirSync(outDir, { recursive: true });
    mkdirSync(fixturesDir, { recursive: true });

    const oldRevision = '7777777777777777777777777777777777777777';
    const newRevision = '8888888888888888888888888888888888888888';
    const hfContents: Record<string, string> = {
      'config.json': JSON.stringify({ model_type: 'qwen3' }),
      'model-00001-of-00002.safetensors': 'base-shard-1',
      'model-00002-of-00002.safetensors': 'base-shard-2',
      'adapter_model.safetensors': 'lora-adapter-weights',
    };
    const hfEntries = Object.entries(hfContents).map(([path, body]) => {
      writeFileSync(join(fixturesDir, path), body);
      writeFileSync(join(outDir, path), body);
      return { type: 'file' as const, path, size: Buffer.byteLength(body) };
    });
    const seededMarker = {
      repo: 'Qwen/Qwen3-Unindexed-With-Adapter',
      revision: oldRevision,
      files: Object.keys(hfContents).sort(),
      scope: 'full' as const,
      completedAt: '2026-12-18T00:00:00.000Z',
    };
    writeFileSync(join(outDir, '.mlx-download-complete.json'), JSON.stringify(seededMarker));

    mockModelInfo.mockResolvedValue({ sha: newRevision });
    mockListFiles.mockImplementation(async function* () {
      for (const entry of hfEntries) yield entry;
    });
    mockDownloadFile.mockImplementation(async ({ path }: { path: string }) => {
      const body = hfContents[path];
      return body === undefined ? undefined : new Blob([body]);
    });
    mockDownloadFileToCacheDir.mockImplementation(async ({ path }: { path: string }) => join(fixturesDir, path));

    vi.spyOn(console, 'log').mockImplementation(() => {});
    vi.spyOn(console, 'error').mockImplementation(() => {});

    // Existing install: `--glob adapter_model.safetensors --complete` puts both base shards on the
    // prune list; must refuse before deleting either base shard or altering the old marker.
    await expect(
      runDownloadModel([
        '-m',
        'Qwen/Qwen3-Unindexed-With-Adapter',
        '-o',
        outDir,
        '--cache-dir',
        cacheDir,
        '--glob',
        'adapter_model.safetensors',
        '--complete',
      ]),
    ).rejects.toThrow(/model-00001-of-00002\.safetensors/);

    expect(existsSync(join(outDir, 'model-00001-of-00002.safetensors'))).toBe(true);
    expect(existsSync(join(outDir, 'model-00002-of-00002.safetensors'))).toBe(true);
    expect(existsSync(join(outDir, 'adapter_model.safetensors'))).toBe(true);
    expect(await readCompletion(outDir)).toEqual(seededMarker);
    expect(mockDownloadFileToCacheDir).not.toHaveBeenCalled();

    // Fresh install: `--glob adapter_model.safetensors --complete` must likewise refuse to certify
    // an adapter-only directory when the repo has an unindexed primary shard group.
    const freshDir = join(root, 'fresh-adapter-only');
    await expect(
      runDownloadModel([
        '-m',
        'Qwen/Qwen3-Unindexed-With-Adapter',
        '-o',
        freshDir,
        '--cache-dir',
        cacheDir,
        '--glob',
        'adapter_model.safetensors',
        '--complete',
      ]),
    ).rejects.toThrow(/model-00001-of-00002\.safetensors/);
    expect(existsSync(freshDir)).toBe(false);
    expect(mockDownloadFileToCacheDir).not.toHaveBeenCalled();

    // Post-download on-disk guard must also refuse pruning all base shards in favor of an adapter.
    const allPaths = Object.keys(hfContents);
    expect(
      findIncompleteOnDiskReason({
        outputDir: outDir,
        surviving: ['config.json', 'adapter_model.safetensors'],
        pruneList: ['model-00001-of-00002.safetensors', 'model-00002-of-00002.safetensors'],
        allRemotePaths: allPaths,
        enforceCertifiedShardMembership: true,
      }),
    ).toContain('model-00001-of-00002.safetensors');

    expect(
      findIncompleteOnDiskReason({
        outputDir: outDir,
        surviving: ['config.json', 'adapter_model.safetensors'],
        pruneList: [],
        allRemotePaths: allPaths,
        enforceCertifiedShardMembership: true,
      }),
    ).toContain('model-00001-of-00002.safetensors');

    // Legitimate replacement layouts (single primary weight or complete replacement shard group)
    // and standalone adapter repos (no primary shard group) remain allowed.
    writeFileSync(join(outDir, 'model.safetensors'), 'single-primary-replacement');
    expect(
      findIncompleteOnDiskReason({
        outputDir: outDir,
        surviving: ['config.json', 'model.safetensors'],
        pruneList: ['model-00001-of-00002.safetensors', 'model-00002-of-00002.safetensors'],
        allRemotePaths: ['config.json', 'model.safetensors'],
        enforceCertifiedShardMembership: true,
      }),
    ).toBeNull();
    rmSync(join(outDir, 'model.safetensors'));

    writeFileSync(join(outDir, 'model-00001-of-00003.safetensors'), 'new-1');
    writeFileSync(join(outDir, 'model-00002-of-00003.safetensors'), 'new-2');
    writeFileSync(join(outDir, 'model-00003-of-00003.safetensors'), 'new-3');
    expect(
      findIncompleteOnDiskReason({
        outputDir: outDir,
        surviving: [
          'config.json',
          'model-00001-of-00003.safetensors',
          'model-00002-of-00003.safetensors',
          'model-00003-of-00003.safetensors',
        ],
        pruneList: ['model-00001-of-00002.safetensors', 'model-00002-of-00002.safetensors'],
        allRemotePaths: [
          'config.json',
          'model-00001-of-00003.safetensors',
          'model-00002-of-00003.safetensors',
          'model-00003-of-00003.safetensors',
        ],
        enforceCertifiedShardMembership: true,
      }),
    ).toBeNull();

    const standaloneLoraDir = makeTempDir('standalone-lora-');
    writeFileSync(join(standaloneLoraDir, 'config.json'), JSON.stringify({ model_type: 'qwen3' }));
    writeFileSync(join(standaloneLoraDir, 'adapter_model.safetensors'), 'standalone-adapter');
    expect(
      findIncompleteOnDiskReason({
        outputDir: standaloneLoraDir,
        surviving: ['config.json', 'adapter_model.safetensors'],
        pruneList: [],
        allRemotePaths: ['config.json', 'adapter_model.safetensors'],
        enforceCertifiedShardMembership: true,
      }),
    ).toBeNull();
  });

  it('preserves model.safetensors.index.json precedence over single-file weights for NemoChonk while keeping single-file override for standard HF families', async () => {
    const indexJson = JSON.stringify({
      weight_map: {
        'tok_embeddings.weight': 'model-00001-of-00002.safetensors',
        'output.weight': 'model-00002-of-00002.safetensors',
      },
    });

    // 1. NemoChonk (config.json + tekken.json) with model.safetensors OR weights.safetensors
    //    alongside model.safetensors.index.json whose shard 2 is missing must be rejected.
    for (const singleFile of ['model.safetensors', 'weights.safetensors'] as const) {
      const nemoDir = makeTempDir(`nemochonk-idx-prec-${singleFile}-`);
      writeFileSync(join(nemoDir, 'config.json'), JSON.stringify({ model_type: 'nemochonk' }));
      writeFileSync(join(nemoDir, 'tekken.json'), JSON.stringify({ config: { version: 'v15' } }));
      writeFileSync(join(nemoDir, singleFile), 'single-file-weights');
      writeFileSync(join(nemoDir, 'model.safetensors.index.json'), indexJson);
      writeFileSync(join(nemoDir, 'model-00001-of-00002.safetensors'), 'shard-1');

      const files = [
        'config.json',
        'tekken.json',
        singleFile,
        'model.safetensors.index.json',
        'model-00001-of-00002.safetensors',
      ];
      expect(
        findIncompleteOnDiskReason({
          outputDir: nemoDir,
          surviving: files,
          pruneList: [],
          allRemotePaths: files,
          enforceCertifiedShardMembership: true,
        }),
      ).toContain('model-00002-of-00002.safetensors');
      expect(isModelAlreadyDownloaded(nemoDir, files)).toBe(false);

      // Pruning the superseded index while keeping the single weight file remains valid.
      expect(
        findIncompleteOnDiskReason({
          outputDir: nemoDir,
          surviving: ['config.json', 'tekken.json', singleFile],
          pruneList: ['model.safetensors.index.json', 'model-00001-of-00002.safetensors'],
          allRemotePaths: ['config.json', 'tekken.json', singleFile],
          enforceCertifiedShardMembership: true,
        }),
      ).toBeNull();

      // Once every referenced shard exists, both checks pass.
      writeFileSync(join(nemoDir, 'model-00002-of-00002.safetensors'), 'shard-2');
      const fullFiles = [...files, 'model-00002-of-00002.safetensors'];
      expect(
        findIncompleteOnDiskReason({
          outputDir: nemoDir,
          surviving: fullFiles,
          pruneList: [],
          allRemotePaths: fullFiles,
          enforceCertifiedShardMembership: true,
        }),
      ).toBeNull();
      expect(isModelAlreadyDownloaded(nemoDir, fullFiles)).toBe(true);
    }

    // 2. Mistral-native NemoChonk (params.json + tekken.json) also enforces index precedence.
    const nativeDir = makeTempDir('nemochonk-native-idx-prec-');
    writeFileSync(join(nativeDir, 'params.json'), JSON.stringify({ dim: 64, n_layers: 2 }));
    writeFileSync(join(nativeDir, 'tekken.json'), JSON.stringify({ config: { version: 'v15' } }));
    writeFileSync(join(nativeDir, 'model.safetensors'), 'single-file-weights');
    writeFileSync(join(nativeDir, 'model.safetensors.index.json'), indexJson);
    writeFileSync(join(nativeDir, 'model-00001-of-00002.safetensors'), 'shard-1');
    const nativeFiles = [
      'params.json',
      'tekken.json',
      'model.safetensors',
      'model.safetensors.index.json',
      'model-00001-of-00002.safetensors',
    ];
    expect(
      findIncompleteOnDiskReason({
        outputDir: nativeDir,
        surviving: nativeFiles,
        pruneList: [],
        allRemotePaths: nativeFiles,
        enforceCertifiedShardMembership: true,
      }),
    ).toContain('model-00002-of-00002.safetensors');
    expect(isModelAlreadyDownloaded(nativeDir, nativeFiles)).toBe(false);

    // 3. Standard single-file-first HF family (Qwen3) keeps the single-file override.
    const qwenDir = makeTempDir('qwen3-single-overrides-idx-');
    writeFileSync(join(qwenDir, 'config.json'), JSON.stringify({ model_type: 'qwen3' }));
    writeFileSync(join(qwenDir, 'model.safetensors'), 'single-file-weights');
    writeFileSync(join(qwenDir, 'model.safetensors.index.json'), indexJson);
    const qwenFiles = ['config.json', 'model.safetensors', 'model.safetensors.index.json'];
    expect(
      findIncompleteOnDiskReason({
        outputDir: qwenDir,
        surviving: qwenFiles,
        pruneList: [],
        allRemotePaths: qwenFiles,
        enforceCertifiedShardMembership: true,
      }),
    ).toBeNull();
    expect(isModelAlreadyDownloaded(qwenDir, qwenFiles)).toBe(true);

    // 4. End-to-end download verification rejects a NemoChonk repo shipping model.safetensors
    //    alongside model.safetensors.index.json with a missing indexed shard (both preflight
    //    with --complete and post-download verifyDownload without --complete).
    const root = makeTempDir('nemochonk-idx-prec-e2e-');
    const cacheDir = join(root, 'cache');
    const fixturesDir = join(root, 'remote');
    mkdirSync(fixturesDir, { recursive: true });
    const remoteRevision = '9999999999999999999999999999999999999999';
    const remoteContents: Record<string, string> = {
      'config.json': JSON.stringify({ model_type: 'nemochonk' }),
      'tekken.json': JSON.stringify({ config: { version: 'v15' } }),
      'model.safetensors': 'single-file-weights',
      'model.safetensors.index.json': indexJson,
      'model-00001-of-00002.safetensors': 'shard-1',
    };
    const remoteEntries = Object.entries(remoteContents).map(([path, body]) => {
      writeFileSync(join(fixturesDir, path), body);
      return { type: 'file' as const, path, size: Buffer.byteLength(body) };
    });

    mockModelInfo.mockResolvedValue({ sha: remoteRevision });
    mockListFiles.mockImplementation(async function* () {
      for (const entry of remoteEntries) yield entry;
    });
    mockDownloadFile.mockImplementation(async ({ path }: { path: string }) => {
      const body = remoteContents[path];
      return body === undefined ? undefined : new Blob([body]);
    });
    mockDownloadFileToCacheDir.mockImplementation(async ({ path }: { path: string }) => join(fixturesDir, path));

    vi.spyOn(console, 'log').mockImplementation(() => {});
    const errSpy = vi.spyOn(console, 'error').mockImplementation(() => {});
    const exitSpy = vi.spyOn(process, 'exit').mockImplementation(((code?: number) => {
      throw new Error(`process.exit(${String(code)})`);
    }) as never);

    // Preflight (--complete) refuses before writing anything.
    const completeOutDir = join(root, 'out-complete');
    await expect(
      runDownloadModel([
        '-m',
        'mistralai/NemoChonk-Mixed',
        '-o',
        completeOutDir,
        '--cache-dir',
        cacheDir,
        '--complete',
      ]),
    ).rejects.toThrow(/model-00002-of-00002\.safetensors/);
    expect(existsSync(completeOutDir)).toBe(false);
    expect(mockDownloadFileToCacheDir).not.toHaveBeenCalled();

    // Regular run (verifyDownload) refuses to certify and writes no completion marker.
    const plainOutDir = join(root, 'out-plain');
    await expect(
      runDownloadModel(['-m', 'mistralai/NemoChonk-Mixed', '-o', plainOutDir, '--cache-dir', cacheDir]),
    ).rejects.toThrow('process.exit(1)');
    expect(exitSpy).toHaveBeenCalledWith(1);
    expect(errSpy.mock.calls.some((args) => String(args[0]).includes('model-00002-of-00002.safetensors'))).toBe(true);
    expect(await readCompletion(plainOutDir)).toBeNull();
  });

  it('rejects --complete --glob selecting weights.safetensors alone when a shard index lists it alongside another shard', async () => {
    const root = makeTempDir('nemochonk-weights-shard-member-');
    const cacheDir = join(root, 'cache');
    const remoteRevision = 'aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa';

    vi.spyOn(console, 'log').mockImplementation(() => {});
    vi.spyOn(console, 'error').mockImplementation(() => {});

    for (const indexFileName of ['consolidated.safetensors.index.json', 'model.safetensors.index.json'] as const) {
      const fixturesDir = join(root, `remote-${indexFileName}`);
      mkdirSync(fixturesDir, { recursive: true });

      const otherShard =
        indexFileName === 'consolidated.safetensors.index.json'
          ? 'consolidated-00002-of-00002.safetensors'
          : 'model-00002-of-00002.safetensors';
      const indexJson = JSON.stringify({
        weight_map: {
          'tok_embeddings.weight': 'weights.safetensors',
          'output.weight': otherShard,
        },
      });
      const remoteContents: Record<string, string> = {
        'config.json': JSON.stringify({ model_type: 'nemochonk' }),
        'tekken.json': JSON.stringify({ config: { version: 'v15' } }),
        [indexFileName]: indexJson,
        'weights.safetensors': 'shard-1-named-weights',
        [otherShard]: 'shard-2',
      };
      const remoteEntries = Object.entries(remoteContents).map(([path, body]) => {
        writeFileSync(join(fixturesDir, path), body);
        return { type: 'file' as const, path, size: Buffer.byteLength(body) };
      });

      mockModelInfo.mockResolvedValue({ sha: remoteRevision });
      mockListFiles.mockImplementation(async function* () {
        for (const entry of remoteEntries) yield entry;
      });
      mockDownloadFile.mockImplementation(async ({ path }: { path: string }) => {
        const body = remoteContents[path];
        return body === undefined ? undefined : new Blob([body]);
      });
      mockDownloadFileToCacheDir.mockImplementation(async ({ path }: { path: string }) => join(fixturesDir, path));

      // Fresh --complete --glob weights.safetensors must refuse before writing anything.
      const freshOutDir = join(root, `fresh-${indexFileName}`);
      await expect(
        runDownloadModel([
          '-m',
          'mistralai/NemoChonk-WeightsShard',
          '-o',
          freshOutDir,
          '--cache-dir',
          cacheDir,
          '--glob',
          'weights.safetensors',
          '--complete',
        ]),
      ).rejects.toThrow(otherShard);
      expect(existsSync(freshOutDir)).toBe(false);
      expect(mockDownloadFileToCacheDir).not.toHaveBeenCalled();

      // Post-download on-disk guard must also reject pruning the index + second shard to keep only weights.safetensors.
      const onDiskDir = join(root, `ondisk-${indexFileName}`);
      mkdirSync(onDiskDir, { recursive: true });
      for (const [path, body] of Object.entries(remoteContents)) {
        writeFileSync(join(onDiskDir, path), body);
      }
      expect(
        findIncompleteOnDiskReason({
          outputDir: onDiskDir,
          surviving: ['config.json', 'tekken.json', 'weights.safetensors'],
          pruneList: [indexFileName, otherShard],
          allRemotePaths: Object.keys(remoteContents),
          enforceCertifiedShardMembership: true,
        }),
      ).toContain(indexFileName);
    }
  });

  it('prefers a complete consolidated.safetensors.index.json over a lower-priority incomplete model.safetensors.index.json for NemoChonk', async () => {
    const root = makeTempDir('nemochonk-consolidated-precedence-');
    const outDir = join(root, 'out');
    const cacheDir = join(root, 'cache');
    const fixturesDir = join(root, 'remote');
    mkdirSync(fixturesDir, { recursive: true });

    const remoteRevision = 'bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb';
    const consolidatedIndex = JSON.stringify({
      weight_map: {
        'tok_embeddings.weight': 'consolidated-00001-of-00002.safetensors',
        'output.weight': 'consolidated-00002-of-00002.safetensors',
      },
    });
    const incompleteModelIndex = JSON.stringify({
      weight_map: {
        'tok_embeddings.weight': 'model-00001-of-00002.safetensors',
        'output.weight': 'model-00002-of-00002.safetensors',
      },
    });
    const remoteContents: Record<string, string> = {
      'config.json': JSON.stringify({ model_type: 'nemochonk' }),
      'tekken.json': JSON.stringify({ config: { version: 'v15' } }),
      'consolidated.safetensors.index.json': consolidatedIndex,
      'consolidated-00001-of-00002.safetensors': 'consolidated-shard-1',
      'consolidated-00002-of-00002.safetensors': 'consolidated-shard-2',
      'model.safetensors.index.json': incompleteModelIndex,
      'model-00001-of-00002.safetensors': 'hf-shard-1',
    };
    const remoteEntries = Object.entries(remoteContents).map(([path, body]) => {
      writeFileSync(join(fixturesDir, path), body);
      return { type: 'file' as const, path, size: Buffer.byteLength(body) };
    });

    mockModelInfo.mockResolvedValue({ sha: remoteRevision });
    mockListFiles.mockImplementation(async function* () {
      for (const entry of remoteEntries) yield entry;
    });
    mockDownloadFile.mockImplementation(async ({ path }: { path: string }) => {
      const body = remoteContents[path];
      return body === undefined ? undefined : new Blob([body]);
    });
    mockDownloadFileToCacheDir.mockImplementation(async ({ path }: { path: string }) => join(fixturesDir, path));

    vi.spyOn(console, 'log').mockImplementation(() => {});
    const errSpy = vi.spyOn(console, 'error').mockImplementation(() => {});
    const exitSpy = vi.spyOn(process, 'exit').mockImplementation((code) => {
      throw new Error(`unexpected process.exit(${String(code)})`);
    });

    // End-to-end --complete download exercises preflight, verifyDownload, and finalizeSync (findIncompleteOnDiskReason).
    await runDownloadModel([
      '-m',
      'mistralai/NemoChonk-DualIndex',
      '-o',
      outDir,
      '--cache-dir',
      cacheDir,
      '--complete',
    ]);

    expect(exitSpy).not.toHaveBeenCalled();
    expect(errSpy).not.toHaveBeenCalled();
    const completion = await readCompletion(outDir);
    expect(completion?.scope).toBe('full');
    expect(completion?.revision).toBe(remoteRevision);

    // Direct on-disk and local-completeness checks agree with the native loader and discovery.
    const allFiles = Object.keys(remoteContents);
    expect(
      findIncompleteOnDiskReason({
        outputDir: outDir,
        surviving: allFiles,
        pruneList: [],
        allRemotePaths: allFiles,
        enforceCertifiedShardMembership: true,
      }),
    ).toBeNull();
    expect(isModelAlreadyDownloaded(outDir, allFiles)).toBe(true);
  });
});
