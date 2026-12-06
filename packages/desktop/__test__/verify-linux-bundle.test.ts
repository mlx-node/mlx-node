import { describe, expect, it } from 'vite-plus/test';

import { isBundledCudaRuntime } from '../scripts/linux-payload.js';
import {
  addonDynamicProblems,
  parseElfDynamic,
  parseElfRelocFlags,
  parseVerifyLinuxBundleArgs,
  readElfMachine,
  requiredBundleFiles,
  searchPathLeaks,
} from '../scripts/verify-linux-bundle.js';

/** `readelf -d` of the addon from ci.yml `build-linux-arm64` (trimmed to the entries the gate reads, plus neighbours). */
const ADDON_DYNAMIC = `
Dynamic section at offset 0x65a1840 contains 40 entries:
  Tag        Type                         Name/Value
 0x0000000000000001 (NEEDED)             Shared library: [libstdc++.so.6]
 0x0000000000000001 (NEEDED)             Shared library: [libcudart.so.13]
 0x0000000000000001 (NEEDED)             Shared library: [libcublasLt.so.13]
 0x0000000000000001 (NEEDED)             Shared library: [libcufft.so.12]
 0x0000000000000001 (NEEDED)             Shared library: [libcusolver.so.12]
 0x0000000000000001 (NEEDED)             Shared library: [libnvrtc.so.13]
 0x0000000000000001 (NEEDED)             Shared library: [libcuda.so.1]
 0x0000000000000001 (NEEDED)             Shared library: [libcudnn.so.9]
 0x0000000000000001 (NEEDED)             Shared library: [liblapack.so.3]
 0x0000000000000001 (NEEDED)             Shared library: [libblas.so.3]
 0x0000000000000001 (NEEDED)             Shared library: [libgcc_s.so.1]
 0x0000000000000001 (NEEDED)             Shared library: [libm.so.6]
 0x0000000000000001 (NEEDED)             Shared library: [libc.so.6]
 0x0000000000000001 (NEEDED)             Shared library: [ld-linux-aarch64.so.1]
 0x000000000000001d (RUNPATH)            Library runpath: [/usr/local/cuda/lib64]
 0x000000000000000c (INIT)               0x18d1a8
 0x000000000000001e (FLAGS)              BIND_NOW
 0x000000006ffffffb (FLAGS_1)            Flags: NOW NODELETE
 0x0000000000000000 (NULL)               0x0
`;

function header(fields: { cls?: number; data?: number; machine?: number; length?: number }): Buffer {
  const bytes = Buffer.alloc(64);
  bytes.set([0x7f, 0x45, 0x4c, 0x46], 0);
  bytes[4] = fields.cls ?? 2;
  bytes[5] = fields.data ?? 1;
  if ((fields.data ?? 1) === 1) bytes.writeUInt16LE(fields.machine ?? 183, 18);
  else bytes.writeUInt16BE(fields.machine ?? 183, 18);
  return bytes.subarray(0, fields.length ?? 20);
}

describe('readElfMachine', () => {
  it('accepts a 64-bit little-endian AArch64 header', () => {
    expect(readElfMachine(header({}))).toBe('aarch64');
  });

  it.each([
    ['x86-64', { machine: 62 }],
    ['32-bit ARM', { cls: 1, machine: 40 }],
    ['ELFCLASS32 with the AArch64 machine', { cls: 1 }],
    ['big-endian', { data: 2 }],
    ['truncated', { length: 12 }],
  ])('flags a %s ELF', (_label, fields) => {
    expect(readElfMachine(header(fields))).toBe('other');
  });

  it('ignores files that are not ELF', () => {
    expect(readElfMachine(Buffer.from('#!/bin/sh\necho hi\n'))).toBeNull();
    expect(readElfMachine(Buffer.from([0xcf, 0xfa, 0xed, 0xfe, 0x0c, 0x00, 0x00, 0x01]))).toBeNull();
    expect(readElfMachine(Buffer.from([0x7f, 0x45]))).toBeNull();
  });
});

describe('parseElfDynamic', () => {
  it('reads NEEDED, RUNPATH and FLAGS from readelf output', () => {
    const dynamic = parseElfDynamic(ADDON_DYNAMIC);
    expect(dynamic.needed).toContain('libcudart.so.13');
    expect(dynamic.needed).toContain('libcudnn.so.9');
    expect(dynamic.needed).toHaveLength(14);
    expect(dynamic.runpath).toEqual(['/usr/local/cuda/lib64']);
    expect(dynamic.rpath).toEqual([]);
    expect(dynamic.staticTls).toBe(false);
  });

  it('splits colon-separated search paths and keeps RPATH apart from RUNPATH', () => {
    const dynamic = parseElfDynamic(
      [
        ' 0x000000000000000f (RPATH)              Library rpath: [$ORIGIN:/home/runner/work/x/target/release]',
        ' 0x000000000000001d (RUNPATH)            Library runpath: [/usr/local/cuda/lib64/:$ORIGIN]',
        ' 0x000000000000001e (FLAGS)              BIND_NOW STATIC_TLS',
      ].join('\n'),
    );
    expect(dynamic.rpath).toEqual(['$ORIGIN', '/home/runner/work/x/target/release']);
    expect(dynamic.runpath).toEqual(['/usr/local/cuda/lib64/', '$ORIGIN']);
    expect(dynamic.staticTls).toBe(true);
  });

  it('does not read FLAGS_1 or a flag name inside another word as static TLS', () => {
    expect(parseElfDynamic(' 0x000000006ffffffb (FLAGS_1)            Flags: NOW STATIC_TLS').staticTls).toBe(false);
    expect(parseElfDynamic(' 0x000000000000001e (FLAGS)              NOT_STATIC_TLS_X').staticTls).toBe(false);
  });
});

describe('parseElfRelocFlags', () => {
  it('finds initial-exec TLS relocations', () => {
    const relocs = [
      "Relocation section '.rela.dyn' at offset 0x8438 contains 65698 entries:",
      "    Offset             Info             Type               Symbol's Value  Symbol's Name + Addend",
      '00000000064aea30  0000000000000403 R_AARCH64_RELATIVE                        19ec40',
      '00000000065b0f18  0000002a00000406 R_AARCH64_TLS_TPREL64 0000000000000000 tls_var + 0',
    ].join('\n');
    expect(parseElfRelocFlags(relocs)).toEqual({ staticTls: true });
  });

  it('allows general-dynamic TLS descriptors', () => {
    expect(
      parseElfRelocFlags('00000000065b0f18  0000002a00000407 R_AARCH64_TLSDESC      0000000000000000 tls_var + 0'),
    ).toEqual({ staticTls: false });
  });
});

describe('addonDynamicProblems', () => {
  const good = parseElfDynamic(ADDON_DYNAMIC);
  const noTls = { staticTls: false };

  it('passes the addon CI builds', () => {
    expect(addonDynamicProblems(good, noTls)).toEqual([]);
  });

  it.each(['libcudart.so.13', 'libcudnn.so.9'])('fails without NEEDED %s', (library) => {
    const dynamic = { ...good, needed: good.needed.filter((entry) => entry !== library) };
    expect(addonDynamicProblems(dynamic, noTls)).toEqual([`missing NEEDED ${library}`]);
  });

  it('fails when RUNPATH does not reach the system CUDA', () => {
    expect(addonDynamicProblems({ ...good, runpath: ['/opt/cuda/lib64'] }, noTls)).toEqual([
      'RUNPATH does not contain /usr/local/cuda/lib64',
    ]);
    expect(addonDynamicProblems({ ...good, runpath: [], rpath: ['/usr/local/cuda/lib64'] }, noTls)).toHaveLength(1);
    expect(addonDynamicProblems({ ...good, runpath: ['/usr/local/cuda/lib64/'] }, noTls)).toEqual([]);
  });

  it('fails on NCCL', () => {
    expect(addonDynamicProblems({ ...good, needed: [...good.needed, 'libnccl.so.2'] }, noTls)).toEqual([
      'links libnccl.so.2',
    ]);
  });

  it('fails on static TLS from either the FLAGS entry or the relocations', () => {
    expect(addonDynamicProblems({ ...good, staticTls: true }, noTls)).toHaveLength(1);
    expect(addonDynamicProblems(good, { staticTls: true })).toHaveLength(1);
  });
});

describe('isBundledCudaRuntime', () => {
  it.each([
    'libcudart.so.13',
    'libcudart.so.13.0.96',
    'libcublasLt.so.13',
    'libcudnn.so.9',
    'libcudnn_ops.so.9.13.0',
    'libnvrtc.so.13',
    'libnvrtc-builtins.so.13.0',
    'libnvJitLink.so.13',
    'libcuda.so.1',
    'libcusparse.so.12',
    'libcurand.so.10',
  ])('flags %s', (name) => {
    expect(isBundledCudaRuntime(name)).toBe(true);
  });

  it.each([
    'mlx-core.linux-arm64-gnu.node',
    'libffmpeg.so',
    'libvulkan.so.1',
    'libcudart.h',
    'cuda_runtime.h',
    'libcurl.so.4',
    'libcups.so.2',
  ])('passes %s', (name) => {
    expect(isBundledCudaRuntime(name)).toBe(false);
  });
});

describe('searchPathLeaks', () => {
  it('flags home directories, cargo target dirs and the workspace', () => {
    expect(
      searchPathLeaks(
        ['$ORIGIN', '/usr/local/cuda/lib64', '/home/runner/lib', '/build/target/release/deps', '/ws/out/lib'],
        '/ws',
      ),
    ).toEqual(['/home/runner/lib', '/build/target/release/deps', '/ws/out/lib']);
  });

  it('ignores an unset workspace', () => {
    expect(searchPathLeaks(['/opt/lib'], undefined)).toEqual([]);
    expect(searchPathLeaks(['/opt/lib'], '')).toEqual([]);
  });
});

describe('requiredBundleFiles', () => {
  it('requires the addon, its three header markers, the agent and the AppArmor profile', () => {
    const files = requiredBundleFiles(false);
    expect(files).toContain('portato');
    expect(files).toContain('chrome-sandbox');
    expect(files).toContain('resources/native/mlx-core.linux-arm64-gnu.node');
    expect(files).toContain('resources/native/include/cccl/cuda/std/array');
    expect(files).toContain('resources/native/include/cute/tensor.hpp');
    expect(files).toContain('resources/native/include/cutlass/cutlass.h');
    expect(files).toContain('resources/native/mlx-agent');
    expect(files).toContain('resources/apparmor-profile');
    expect(files).not.toContain('resources/app-update.yml');
  });

  it('requires every bundle entry and kept package of the app', () => {
    const files = requiredBundleFiles(false);
    for (const file of ['resources/app/dist/main/index.js', 'resources/app/dist/cli.js']) {
      expect(files).toContain(file);
    }
    expect(files).toContain('resources/app/node_modules/@mlx-node/core/index.cjs');
    expect(files).toContain('resources/app/node_modules/@napi-rs/keyring-linux-arm64-gnu/keyring.linux-arm64-gnu.node');
  });

  it('requires the updater config only for an auto-updating build', () => {
    expect(requiredBundleFiles(true)).toContain('resources/app-update.yml');
  });
});

describe('parseVerifyLinuxBundleArgs', () => {
  it('parses the app directory and options', () => {
    expect(parseVerifyLinuxBundleArgs(['/opt/Portato'])).toEqual({
      appDir: '/opt/Portato',
      runtime: false,
      driverLibraryDir: undefined,
    });
    expect(
      parseVerifyLinuxBundleArgs(['/opt/Portato', '--runtime', '--driver-lib-dir', '/usr/local/cuda-13.0/compat']),
    ).toEqual({ appDir: '/opt/Portato', runtime: true, driverLibraryDir: '/usr/local/cuda-13.0/compat' });
  });

  it.each([
    [[], 'missing <appDir>'],
    [['/a', '/b'], 'unexpected argument: /b'],
    [['/a', '--bogus'], 'unknown option: --bogus'],
    [['/a', '--driver-lib-dir'], '--driver-lib-dir needs a directory'],
    [['/a', '--driver-lib-dir', '--runtime'], '--driver-lib-dir needs a directory'],
  ])('rejects %j', (argv, message) => {
    expect(parseVerifyLinuxBundleArgs(argv)).toBe(message);
  });
});
