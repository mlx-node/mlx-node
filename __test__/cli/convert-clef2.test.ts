import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { afterEach, beforeEach, describe, expect, it, vi } from 'vite-plus/test';

vi.mock('@mlx-node/core', () => ({
  convertModel: vi.fn(),
  convertForeignWeights: vi.fn(),
  preflightMuseDflashGguf: vi.fn(),
  convertGgufToSafetensors: vi.fn(),
}));

import { run as runConvert } from '../../packages/cli/src/commands/convert.js';

describe('mlx convert Clef-2 validation', () => {
  let tmp: string;
  let inputDir: string;

  beforeEach(() => {
    tmp = mkdtempSync(join(tmpdir(), 'mlx-convert-clef2-'));
    inputDir = join(tmp, 'clef-2');
    mkdirSync(inputDir);
  });

  afterEach(() => {
    vi.restoreAllMocks();
    rmSync(tmp, { recursive: true, force: true });
  });

  function mockExit() {
    const errSpy = vi.spyOn(console, 'error').mockImplementation(() => {});
    const logSpy = vi.spyOn(console, 'log').mockImplementation(() => {});
    const exitSpy = vi.spyOn(process, 'exit').mockImplementation(((code?: number) => {
      throw new Error(`process.exit(${code})`);
    }) as never);
    return { errSpy, logSpy, exitSpy };
  }

  it('documents clef in --help output', async () => {
    const logSpy = vi.spyOn(console, 'log').mockImplementation(() => {});
    await runConvert(['--help']);
    const output = logSpy.mock.calls.map((c) => String(c[0])).join('\n');
    expect(output).toContain('clef');
    expect(output).toContain('UD-Q6_K');
  });

  it('exits 1 with Error: when -q is missing or -m clef omits a Clef-2 recipe', async () => {
    const { errSpy, exitSpy } = mockExit();
    await expect(runConvert(['-i', inputDir, '-o', join(tmp, 'out'), '--q-recipe', 'UD-Q6_K'])).rejects.toThrow(
      'process.exit(1)',
    );
    expect(errSpy.mock.calls.map((c) => String(c[0])).join('\n')).toContain('Error: Clef-2 recipes require -q');
    expect(exitSpy).toHaveBeenCalledWith(1);

    errSpy.mockClear();
    await expect(runConvert(['-i', inputDir, '-o', join(tmp, 'out'), '-m', 'clef'])).rejects.toThrow('process.exit(1)');
    expect(errSpy.mock.calls.map((c) => String(c[0])).join('\n')).toContain('Error: --model-type clef requires -q');
  });

  it('validates --input and --imatrix-path before spawning Python', async () => {
    const { errSpy } = mockExit();

    await expect(
      runConvert(['-i', join(tmp, 'missing'), '-o', join(tmp, 'out'), '-q', '--q-recipe', 'UD-Q6_K']),
    ).rejects.toThrow('process.exit(1)');
    expect(errSpy.mock.calls.map((c) => String(c[0])).join('\n')).toContain('Error: Input directory not found');

    errSpy.mockClear();
    const fileInput = join(tmp, 'model.gguf');
    writeFileSync(fileInput, '');
    await expect(
      runConvert(['-i', fileInput, '-o', join(tmp, 'out'), '-q', '--q-recipe', 'UD-Q4_K_XL']),
    ).rejects.toThrow('process.exit(1)');
    expect(errSpy.mock.calls.map((c) => String(c[0])).join('\n')).toContain(
      'Error: Clef-2 conversion requires a BF16 input directory',
    );

    errSpy.mockClear();
    await expect(
      runConvert([
        '-i',
        inputDir,
        '-o',
        join(tmp, 'out'),
        '-q',
        '--q-recipe',
        'UD-Q6_K',
        '--imatrix-path',
        join(tmp, 'missing.gguf'),
      ]),
    ).rejects.toThrow('process.exit(1)');
    expect(errSpy.mock.calls.map((c) => String(c[0])).join('\n')).toContain('Error: imatrix file not found');

    errSpy.mockClear();
    const badExt = join(tmp, 'imatrix.bin');
    writeFileSync(badExt, '');
    await expect(
      runConvert(['-i', inputDir, '-o', join(tmp, 'out'), '-q', '--q-recipe', 'UD-Q6_K', '--imatrix-path', badExt]),
    ).rejects.toThrow('process.exit(1)');
    expect(errSpy.mock.calls.map((c) => String(c[0])).join('\n')).toContain(
      'Error: --imatrix-path must point to a .gguf or .gguf_file',
    );
  });

  it('prints a clean Error: and exits 1 when Python executable is missing instead of throwing ExecFileSyncError', async () => {
    const { errSpy } = mockExit();
    const prevPython = process.env.PYTHON;
    process.env.PYTHON = join(tmp, 'no-such-python-binary');
    try {
      await expect(runConvert(['-i', inputDir, '-o', join(tmp, 'out'), '-q', '--q-recipe', 'UD-Q6_K'])).rejects.toThrow(
        'process.exit(1)',
      );
      expect(errSpy.mock.calls.map((c) => String(c[0])).join('\n')).toContain(
        'Error: Clef-2 conversion failed: Python executable not found',
      );
    } finally {
      if (prevPython === undefined) delete process.env.PYTHON;
      else process.env.PYTHON = prevPython;
    }
  });
});
