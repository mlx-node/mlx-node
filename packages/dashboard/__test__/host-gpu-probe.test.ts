/**
 * The GPU probe child of the packaged Windows app loads the addon with the bundled DLLs first on PATH. It never
 * JIT-compiles, so it gets no NVRTC headers folder and never waits on the first header install.
 */

import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { afterEach, beforeEach, describe, expect, it } from 'vite-plus/test';

import { probeHostGpu } from '../src/api/handlers/host.js';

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
