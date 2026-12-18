/**
 * The GPU probe child of the packaged Windows app loads the addon with the bundled DLLs first on PATH. It never
 * JIT-compiles, so it gets no NVRTC headers folder and never waits on the first header install.
 */

import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import type { CatalogGpuInfo } from '@mlx-node/agent/catalog';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vite-plus/test';

import { probeHostGpu } from '../src/api/handlers/host.js';
import { createHostGpuCache, HOST_GPU_RETRY_MS } from '../src/runtime.js';

describe('probeHostGpu child env', () => {
  let dir: string;
  let addon: string;
  beforeEach(() => {
    dir = mkdtempSync(join(tmpdir(), 'mlx-host-probe-'));
    addon = join(dir, 'addon.cjs');
    // Stands in for the addon: reports the env it was loaded with through the probe's own output.
    writeFileSync(
      addon,
      `module.exports = { getRuntimeCapabilities: () => ({ backend: JSON.stringify({
        headers: process.env.MLX_NVRTC_HEADERS_DIR ?? null,
        cudaHome: process.env.CUDA_HOME ?? null,
        cudaPath: process.env.CUDA_PATH ?? null,
        sdpa: process.env.MLX_CUDA_USE_CUDNN_SDPA ?? null,
      }), totalMemoryBytes: 1 }) };`,
    );
  });
  afterEach(() => rmSync(dir, { recursive: true, force: true }));

  function probeEnv(cli: Record<string, unknown>): Promise<Record<string, unknown> | undefined> {
    return probeHostGpu({
      platform: 'win32',
      env: {
        PATH: process.env.PATH,
        CUDA_PATH: 'C:\\toolkit',
        MLX_DESKTOP_CLI: JSON.stringify({ executable: process.execPath, nativeAddon: addon, ...cli }),
      },
    }).then((gpu) => (gpu === undefined ? undefined : (JSON.parse(gpu.backend) as Record<string, unknown>)));
  }

  it('sets no NVRTC headers folder and no CUDA_HOME', async () => {
    const headers = join(dir, '.cache', 'mlx-node', 'nvrtc-headers');
    expect(await probeEnv({ nativeRuntimeDir: join(dir, 'native'), nvrtcHeadersDir: headers })).toEqual({
      headers: null,
      cudaHome: null,
      cudaPath: 'C:\\toolkit',
      sdpa: '0',
    });
  });

  it('sets no runtime env outside a packaged Windows app', async () => {
    expect(await probeEnv({})).toEqual({ headers: null, cudaHome: null, cudaPath: 'C:\\toolkit', sdpa: null });
  });
});

describe('createHostGpuCache', () => {
  const cudaGpu: CatalogGpuInfo = {
    backend: 'cuda',
    totalMemoryBytes: 24 * 1024 ** 3,
    isUnifiedMemory: false,
  };

  it('deduplicates concurrent in-flight probes into one call', async () => {
    let resolveProbe!: (value: CatalogGpuInfo | undefined) => void;
    const probe = vi.fn(
      () =>
        new Promise<CatalogGpuInfo | undefined>((resolve) => {
          resolveProbe = resolve;
        }),
    );
    const getGpu = createHostGpuCache(probe);

    const first = getGpu();
    const second = getGpu();
    expect(first).toBe(second);
    expect(probe).toHaveBeenCalledTimes(1);

    resolveProbe(cudaGpu);
    await expect(Promise.all([first, second])).resolves.toEqual([cudaGpu, cudaGpu]);
  });

  it('retries failed and undefined probes after the cooldown and recovers with valid bytes', async () => {
    let clock = 1_000;
    const probe = vi
      .fn<() => Promise<CatalogGpuInfo | undefined>>()
      .mockResolvedValueOnce(undefined)
      .mockRejectedValueOnce(new Error('probe timed out'))
      .mockResolvedValueOnce(cudaGpu);
    const getGpu = createHostGpuCache(probe, { now: () => clock });

    // First probe returns undefined -> suppressed during cooldown.
    expect(await getGpu()).toBeUndefined();
    expect(probe).toHaveBeenCalledTimes(1);

    clock += HOST_GPU_RETRY_MS - 1;
    expect(await getGpu()).toBeUndefined();
    expect(probe).toHaveBeenCalledTimes(1);

    // Cooldown elapsed -> retries, rejects -> suppressed during next cooldown.
    clock += 1;
    expect(await getGpu()).toBeUndefined();
    expect(probe).toHaveBeenCalledTimes(2);

    clock += HOST_GPU_RETRY_MS - 1;
    expect(await getGpu()).toBeUndefined();
    expect(probe).toHaveBeenCalledTimes(2);

    // Second cooldown elapsed -> retries and recovers with valid VRAM bytes.
    clock += 1;
    expect(await getGpu()).toEqual(cudaGpu);
    expect(probe).toHaveBeenCalledTimes(3);

    // Once succeeded, stays cached permanently even after another cooldown window.
    clock += HOST_GPU_RETRY_MS * 10;
    expect(await getGpu()).toEqual(cudaGpu);
    expect(probe).toHaveBeenCalledTimes(3);
  });

  it('stops retrying after abort', async () => {
    let clock = 0;
    const controller = new AbortController();
    const probe = vi.fn<() => Promise<CatalogGpuInfo | undefined>>().mockResolvedValue(undefined);
    const getGpu = createHostGpuCache(probe, { now: () => clock, signal: controller.signal });

    expect(await getGpu()).toBeUndefined();
    expect(probe).toHaveBeenCalledTimes(1);

    controller.abort();
    clock += HOST_GPU_RETRY_MS * 2;
    expect(await getGpu()).toBeUndefined();
    expect(probe).toHaveBeenCalledTimes(1);
  });
});
