import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';

import { agentBinName, MLX_AGENT_MIN_RELEASE } from '@mlx-node/agent/binary';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vite-plus/test';

import { PayloadError } from '../scripts/payload.js';
import {
  assertNvrtcBundledHeaders,
  assertWindowsAppRuntimeAssets,
  parseNvrtcBuiltinsVersion,
  readPackagedWindowsApp,
  selectWindowsRuntimeFiles,
  WINDOWS_ADDON,
  WINDOWS_AGENT_FILES,
  WINDOWS_APP_RUNTIME_DIRS,
  WINDOWS_APP_RUNTIME_FILES,
  WINDOWS_NVRTC_RUNTIME_HEADERS,
  WINDOWS_RUNTIME_DLLS,
} from '../scripts/windows-payload.js';

const dynamicDlls = ['cudnn_graph64_9.dll', 'cudnn_ops64_9.dll', 'nvrtc-builtins64_134.dll'];
const runtimeNames = [WINDOWS_ADDON, ...WINDOWS_RUNTIME_DLLS, ...dynamicDlls];
const pdfjsSampleFiles = [
  'node_modules/pdfjs-dist/wasm/openjpeg.wasm',
  'node_modules/pdfjs-dist/cmaps/Adobe-GB1-UCS2.bcmap',
  'node_modules/pdfjs-dist/standard_fonts/LiberationSans-Regular.ttf',
] as const;

describe('Windows runtime selection', () => {
  it('ships the addon, fixed CUDA/OpenBLAS libraries, split cuDNN, and NVRTC builtins once', () => {
    const selected = selectWindowsRuntimeFiles([...runtimeNames, 'unrelated.dll']);
    expect(selected[0]).toBe(WINDOWS_ADDON);
    expect(selected).toEqual(expect.arrayContaining(dynamicDlls));
    expect(selected).not.toContain('unrelated.dll');
    expect(selected.filter((name) => name === 'cudnn64_9.dll')).toHaveLength(1);
    expect(new Set(selected).size).toBe(selected.length);
  });

  it('fails closed on a missing fixed library or NVRTC builtins', () => {
    expect(() => selectWindowsRuntimeFiles(runtimeNames.filter((name) => name !== 'openblas.dll'))).toThrow(
      /openblas\.dll/,
    );
    expect(() => selectWindowsRuntimeFiles(runtimeNames.filter((name) => !name.startsWith('nvrtc-builtins')))).toThrow(
      /NVRTC builtins/,
    );
  });
});

describe('packaged Windows app', () => {
  let root: string;
  let app: string;
  beforeEach(() => {
    root = mkdtempSync(join(tmpdir(), 'mlx-windows-payload-'));
    app = join(root, 'Portato-win32-arm64');
    write('Portato.exe');
    for (const relPath of WINDOWS_APP_RUNTIME_FILES) write(`resources/app/${relPath}`, relPath);
    write('resources/app/package.json', JSON.stringify({ version: '0.0.21' }));
    for (const relPath of pdfjsSampleFiles) write(`resources/app/${relPath}`, relPath);
    for (const name of runtimeNames) write(`resources/native/${name}`, name);
    write('resources/native/mlx-agent.exe');
    write('resources/native/mlx-agent.exe.tag', MLX_AGENT_MIN_RELEASE);
    // The real nvrtc64_130_0.dll names the builtins DLL it loads.
    write('resources/native/nvrtc64_130_0.dll', 'MZ nvrtc-builtins64_134.dll\0 nvrtcInstallBundledHeaders\0');
    for (const header of WINDOWS_NVRTC_RUNTIME_HEADERS) write(`resources/native/include/${header}`);
    write('resources/native/include/cccl/cuda/__cccl_config');
    write('resources/native/include/cute/config.hpp');
    write('resources/native/include/cutlass/version.h');
  });
  afterEach(() => rmSync(root, { recursive: true, force: true }));

  function write(relative: string, contents = 'x'): void {
    const path = join(app, relative);
    mkdirSync(dirname(path), { recursive: true });
    writeFileSync(path, contents);
  }

  it('reads the version back and verifies every native runtime file', () => {
    const packaged = readPackagedWindowsApp(app);
    expect(packaged.version).toBe('0.0.21');
    expect(packaged.runtimeFiles).toEqual(selectWindowsRuntimeFiles(runtimeNames));
  });

  it('rejects a package missing Portato.exe or a native DLL or header', () => {
    rmSync(join(app, 'Portato.exe'));
    expect(() => readPackagedWindowsApp(app)).toThrow(/Portato Windows app/);

    write('Portato.exe');
    rmSync(join(app, 'resources/native/cudnn_ops64_9.dll'));
    expect(() => readPackagedWindowsApp(app)).toThrow(/cudnn_ops64_9\.dll/);
  });

  it.each(WINDOWS_AGENT_FILES)('rejects a package whose bundled agent file %s is missing or empty', (file) => {
    write(`resources/native/${file}`, '');
    expect(() => readPackagedWindowsApp(app)).toThrow(file);
    rmSync(join(app, 'resources/native', file));
    expect(() => readPackagedWindowsApp(app)).toThrow(PayloadError);
    expect(() => readPackagedWindowsApp(app)).toThrow(file);
  });

  it.each(['mlx-agent-v0.5.1', 'v99.0.0', ' \n'])('rejects a bundled agent with the tag %j', (tag) => {
    write('resources/native/mlx-agent.exe.tag', tag);
    expect(() => readPackagedWindowsApp(app)).toThrow(MLX_AGENT_MIN_RELEASE);
  });

  it('names the agent as the app looks for it on Windows', () => {
    const platform = vi.spyOn(process, 'platform', 'get').mockReturnValue('win32');
    try {
      expect(WINDOWS_AGENT_FILES).toEqual([agentBinName(), `${agentBinName()}.tag`]);
    } finally {
      platform.mockRestore();
    }
  });

  it('ships only MLX header trees and the two CUDA runtime headers, so no toolkit header shadows NVRTC', () => {
    write('resources/native/include/cuda_fp16.h');
    expect(() => readPackagedWindowsApp(app)).toThrow(/unexpected entries: cuda_fp16\.h/);
    rmSync(join(app, 'resources/native/include/cuda_fp16.h'));

    rmSync(join(app, 'resources/native/include/cuda_runtime_api.h'));
    expect(() => readPackagedWindowsApp(app)).toThrow(/cuda_runtime_api\.h/);
  });

  it('rejects an NVRTC that cannot install bundled CUDA headers', () => {
    rmSync(join(app, 'resources/native/nvrtc-builtins64_134.dll'));
    write('resources/native/nvrtc-builtins64_132.dll', 'nvrtc-builtins64_132.dll');
    write('resources/native/nvrtc64_130_0.dll', 'nvrtc-builtins64_132.dll\0');
    expect(() => readPackagedWindowsApp(app)).toThrow(/not NVRTC 13\.3 or newer/);
  });

  // The manifest has its own checks in readPackagedWindowsApp (present, string version).
  it.each(WINDOWS_APP_RUNTIME_FILES.filter((file) => file !== 'package.json'))(
    'rejects a packaged Windows app when required app runtime file %s is missing or empty',
    (relPath) => {
      const fullPath = join(app, 'resources/app', relPath);
      writeFileSync(fullPath, '');
      expect(() => assertWindowsAppRuntimeAssets(join(app, 'resources/app'))).toThrow(PayloadError);
      expect(() => readPackagedWindowsApp(app)).toThrow(relPath);

      rmSync(fullPath);
      expect(() => readPackagedWindowsApp(app)).toThrow(PayloadError);
      expect(() => readPackagedWindowsApp(app)).toThrow(relPath);
    },
  );

  it.each(WINDOWS_APP_RUNTIME_DIRS)(
    'rejects a packaged Windows app when pdfjs-dist asset directory %s is missing or empty',
    (relDir) => {
      const fullDir = join(app, 'resources/app', relDir);
      rmSync(fullDir, { recursive: true, force: true });
      expect(() => readPackagedWindowsApp(app)).toThrow(PayloadError);
      expect(() => readPackagedWindowsApp(app)).toThrow(relDir);

      mkdirSync(fullDir, { recursive: true });
      writeFileSync(join(fullDir, 'empty.dat'), '');
      expect(() => readPackagedWindowsApp(app)).toThrow(PayloadError);
      expect(() => readPackagedWindowsApp(app)).toThrow(relDir);
    },
  );
});

describe('NVRTC bundled headers', () => {
  let dir: string;
  beforeEach(() => {
    dir = mkdtempSync(join(tmpdir(), 'mlx-windows-nvrtc-'));
  });
  afterEach(() => rmSync(dir, { recursive: true, force: true }));

  it('reads the NVRTC version from the builtins DLL name', () => {
    expect(parseNvrtcBuiltinsVersion('nvrtc-builtins64_134.dll')).toEqual({ major: 13, minor: 4 });
    expect(parseNvrtcBuiltinsVersion('NVRTC-BUILTINS64_130.DLL')).toEqual({ major: 13, minor: 0 });
    expect(parseNvrtcBuiltinsVersion('nvrtc-builtins64_1310.dll')).toEqual({ major: 13, minor: 10 });
    expect(parseNvrtcBuiltinsVersion('nvrtc-builtins64_92.dll')).toBeNull();
    expect(parseNvrtcBuiltinsVersion('nvrtc-builtins64_13x.dll')).toBeNull();
    expect(parseNvrtcBuiltinsVersion('nvrtc64_130_0.dll')).toBeNull();
  });

  it('accepts NVRTC 13.3 and newer whose nvrtc64 loads the shipped builtins', () => {
    for (const name of ['nvrtc-builtins64_133.dll', 'nvrtc-builtins64_134.dll', 'nvrtc-builtins64_140.dll']) {
      writeFileSync(join(dir, 'nvrtc64_130_0.dll'), `MZ ${name}\0 nvrtcInstallBundledHeaders\0`);
      expect(() => assertNvrtcBundledHeaders(dir, ['nvrtc64_130_0.dll', name])).not.toThrow();
    }
  });

  it('rejects an older NVRTC, a mismatched pair, a missing install export, and zero or two builtins DLLs', () => {
    writeFileSync(join(dir, 'nvrtc64_130_0.dll'), 'MZ nvrtc-builtins64_134.dll\0');
    expect(() => assertNvrtcBundledHeaders(dir, ['nvrtc-builtins64_134.dll'])).toThrow(/nvrtcInstallBundledHeaders/);

    writeFileSync(join(dir, 'nvrtc64_130_0.dll'), 'MZ nvrtc-builtins64_132.dll\0');
    expect(() => assertNvrtcBundledHeaders(dir, ['nvrtc-builtins64_132.dll'])).toThrow(PayloadError);
    expect(() => assertNvrtcBundledHeaders(dir, ['nvrtc-builtins64_132.dll'])).toThrow(/13\.3 or newer/);

    expect(() => assertNvrtcBundledHeaders(dir, ['nvrtc-builtins64_134.dll'])).toThrow(/different NVRTC versions/);

    expect(() => assertNvrtcBundledHeaders(dir, [])).toThrow(/found 0/);
    expect(() => assertNvrtcBundledHeaders(dir, ['nvrtc-builtins64_133.dll', 'nvrtc-builtins64_134.dll'])).toThrow(
      /found 2/,
    );
  });
});
