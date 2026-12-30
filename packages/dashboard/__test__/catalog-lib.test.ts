import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { describe, expect, it } from 'vite-plus/test';

import { catalogBuildSlug, catalogTargetForSlug, MODEL_CATALOG } from '../../agent/src/catalog.js';
import { catalogBlocker, catalogWithState, heldByOtherBuild } from '../src/catalog.js';
import { recommendedCatalogMeta } from '../src/chat/service.js';
import { DOWNLOAD_COMPLETE_MARKER } from '../src/models.js';
import {
  buildOfferedOnHost,
  catalogBuildAt,
  catalogItemForHost,
  catalogItemsForHost,
  hasUpdate,
  modelBlurb,
  modelPresent,
  offeredOnHost,
  onboardingBuild,
  shownBuild,
} from '../ui/src/lib/catalog.js';
import type { CatalogBlocker, CatalogBuildItem, CatalogItem, HostGpuInfo } from '../ui/src/lib/types.js';
import { catalogActionState } from '../ui/src/pages/models/catalog.js';

describe('modelBlurb', () => {
  it('keeps the default case, then the catalog description', () => {
    expect(modelBlurb({ label: 'Qwen3.6', description: 'x', isDefault: true })).toBe(
      'Our recommended starting point for working with tools.',
    );
    expect(modelBlurb({ label: 'Qwen3.6', description: 'Plain description.' })).toBe('Plain description.');
  });

  it('gives the catalog entries without a special case their own description', () => {
    const qwen4 = MODEL_CATALOG.find((item) => item.label === 'Qwen4-35B-A3B')!;
    expect(modelBlurb(qwen4)).toBe('Our recommended starting point for working with tools.');
    for (const label of ['Inkling-2-Mini', 'Qwen3.8-27B', 'Qwen3.8-Flash-Next', 'Hy4.1-flash']) {
      const entry = MODEL_CATALOG.find((item) => item.label === label)!;
      expect(modelBlurb(entry), label).toBe(entry.description);
    }
  });
});

describe('catalogBuildAt', () => {
  function build(id: string, slug: string): CatalogBuildItem {
    return {
      id,
      hfRepo: 'org/model-GGUF',
      sizeGb: 1,
      source: 'GGUF',
      slug,
      installed: false,
      present: false,
      heldBy: null,
      blockedByForeignDir: false,
      blocker: null,
      localRevision: null,
      localAssetsRepo: null,
      localAssetsRevision: null,
      located: null,
      listed: false,
    };
  }
  const items: CatalogItem[] = [
    { label: 'A', description: '', builds: [build('UD-Q4_K_XL', 'a-gguf')] },
    { label: 'B', description: '', builds: [build('UD-Q4_K_XL', 'b-gguf'), build('UD-Q4_K_M', 'b-gguf-ud-q4_k_m')] },
  ];

  it('finds a later build of an entry by its folder, and nothing for a folder no build installs to', () => {
    expect(catalogBuildAt(items, 'b-gguf-ud-q4_k_m')?.id).toBe('UD-Q4_K_M');
    expect(catalogBuildAt(items, 'a-gguf')?.id).toBe('UD-Q4_K_XL');
    expect(catalogBuildAt(items, 'b')).toBeUndefined();
  });
});

describe('hasUpdate', () => {
  const base = {
    hfRepo: 'org/model',
    installed: true,
    localRevision: 'aaa',
    localAssetsRepo: null,
    localAssetsRevision: null,
    located: null,
    listed: false,
  };

  it('compares the primary revision only for a dashboard-owned install', () => {
    expect(hasUpdate(base, new Map([['org/model', 'bbb']]))).toBe(true);
    expect(hasUpdate(base, new Map([['org/model', 'aaa']]))).toBe(false);
    expect(hasUpdate({ ...base, installed: false }, new Map([['org/model', 'bbb']]))).toBe(false);
    expect(hasUpdate({ ...base, localRevision: null }, new Map([['org/model', 'bbb']]))).toBe(false);
    expect(hasUpdate(base, new Map([['org/model', null]]))).toBe(false);
  });

  it('treats a switched or missing assets source as an update, and a moved sidecar repo too', () => {
    expect(hasUpdate({ ...base, assetsRepo: 'org/base' }, new Map())).toBe(true);
    const sidecar = { ...base, assetsRepo: 'org/base', localAssetsRepo: 'org/base', localAssetsRevision: 's1' };
    expect(hasUpdate(sidecar, new Map([['org/base', 's1']]))).toBe(false);
    expect(hasUpdate(sidecar, new Map([['org/base', 's2']]))).toBe(true);
  });

  it('treats an install that lacks a file the catalog names as an update, with no revision known', () => {
    expect(hasUpdate({ ...base, lacksNamedFile: true }, new Map())).toBe(true);
    expect(hasUpdate({ ...base, installed: false, lacksNamedFile: true }, new Map())).toBe(false);
  });
});

describe('offeredOnHost', () => {
  const GIB = 2 ** 30;
  const host = (gib: number, platform?: string, gpu?: HostGpuInfo) => ({
    totalMemBytes: gib * GIB,
    diskFreeBytes: null,
    ...(platform === undefined ? {} : { platform }),
    ...(gpu === undefined ? {} : { gpu }),
  });

  it('offers an entry without a floor on any host, and before the host is known', () => {
    expect(offeredOnHost({}, host(8))).toBe(true);
    expect(offeredOnHost({}, undefined)).toBe(true);
  });

  it('never offers a hidden entry', () => {
    expect(offeredOnHost({ hidden: true }, host(512))).toBe(false);
  });

  it('offers an entry with a floor only once the host meets it', () => {
    expect(offeredOnHost({ minMemoryGb: 39 }, undefined)).toBe(false);
    expect(offeredOnHost({ minMemoryGb: 39 }, { totalMemBytes: 39 * GIB - 1, diskFreeBytes: null })).toBe(false);
    expect(offeredOnHost({ minMemoryGb: 39 }, host(39))).toBe(true);
    expect(offeredOnHost({ minMemoryGb: 39 }, host(128))).toBe(true);
  });

  it('offers platform-restricted entries only on matching platforms once host is known', () => {
    expect(offeredOnHost({ platforms: ['darwin'] }, undefined)).toBe(false);
    expect(offeredOnHost({ platforms: ['darwin'] }, host(128, 'darwin'))).toBe(true);
    expect(offeredOnHost({ platforms: ['darwin'] }, host(128, 'win32'))).toBe(false);
    expect(offeredOnHost({ platforms: ['darwin'] }, host(128, 'linux'))).toBe(false);
    // Legacy host payloads without `platform` still evaluate memory floors.
    expect(offeredOnHost({ platforms: ['darwin'] }, host(128))).toBe(true);
  });

  it('offers Qwen4-35B-A3B across darwin/win32/linux from 32 GiB, Qwen3.8-Flash-Next and Hy4.1-flash on darwin from 96 GiB, and requires >=96 GiB CUDA GPU for Hy4.1-flash on win32/linux', () => {
    const qwen4 = MODEL_CATALOG.find((item) => item.label === 'Qwen4-35B-A3B')!;
    expect(offeredOnHost(qwen4, undefined)).toBe(false);
    expect(offeredOnHost(qwen4, host(24, 'darwin'))).toBe(false);
    expect(offeredOnHost(qwen4, { totalMemBytes: 32 * GIB - 1, diskFreeBytes: null, platform: 'darwin' })).toBe(false);
    expect(offeredOnHost(qwen4, host(32, 'darwin'))).toBe(true);
    expect(offeredOnHost(qwen4, host(64, 'darwin'))).toBe(true);
    for (const label of ['Qwen3.8-Flash-Next', 'Hy4.1-flash']) {
      const entry = MODEL_CATALOG.find((item) => item.label === label)!;
      expect(offeredOnHost(entry, host(64, 'darwin')), label).toBe(false);
      expect(
        offeredOnHost(entry, { totalMemBytes: 96 * GIB - 1, diskFreeBytes: null, platform: 'darwin' }),
        label,
      ).toBe(false);
      expect(offeredOnHost(entry, host(96, 'darwin')), label).toBe(true);
      expect(offeredOnHost(entry, host(128, 'darwin')), label).toBe(true);
    }
    const hy4 = MODEL_CATALOG.find((item) => item.label === 'Hy4.1-flash')!;
    const flashNext = MODEL_CATALOG.find((item) => item.label === 'Qwen3.8-Flash-Next')!;
    const winSpark: HostGpuInfo = { backend: 'cuda', totalMemoryBytes: 102 * GIB };
    const linuxSpark: HostGpuInfo = { backend: 'cuda', totalMemoryBytes: 128 * GIB };
    const discrete24g: HostGpuInfo = { backend: 'cuda', totalMemoryBytes: 24 * GIB };
    const cpuOnly128g: HostGpuInfo = { backend: 'cpu', totalMemoryBytes: 128 * GIB };

    for (const [platform, sparkGpu] of [
      ['win32', winSpark],
      ['linux', linuxSpark],
    ] as const) {
      // Qwen4-35B-A3B requires >=32 GiB RAM and >=32 GiB CUDA GPU on Windows/Linux (fails closed on CPU-only / 24 GiB / unknown GPU).
      expect(offeredOnHost(qwen4, host(24, platform, sparkGpu)), `${platform} 24 GiB RAM qwen4`).toBe(false);
      expect(offeredOnHost(qwen4, host(32, platform, sparkGpu)), `${platform} 32 GiB spark qwen4`).toBe(true);
      expect(offeredOnHost(qwen4, host(128, platform, discrete24g)), `${platform} 24 GiB CUDA qwen4`).toBe(false);
      expect(offeredOnHost(qwen4, host(128, platform, cpuOnly128g)), `${platform} CPU-only qwen4`).toBe(false);
      expect(offeredOnHost(qwen4, host(128, platform)), `${platform} qwen4 no gpu`).toBe(false);
      // Spark host with >=96 GiB RAM and >=96 GiB CUDA pool -> offered.
      expect(offeredOnHost(hy4, host(128, platform, sparkGpu)), `${platform} spark`).toBe(true);
      expect(offeredOnHost(hy4, host(64, platform, sparkGpu)), `${platform} 64 GiB RAM`).toBe(false);
      // 128 GiB RAM desktop with 24 GiB discrete CUDA, CPU-only, or unknown GPU -> NOT offered.
      expect(offeredOnHost(hy4, host(128, platform, discrete24g)), `${platform} 24 GiB CUDA`).toBe(false);
      expect(offeredOnHost(hy4, host(128, platform, cpuOnly128g)), `${platform} CPU-only`).toBe(false);
      expect(offeredOnHost(hy4, host(128, platform)), `${platform} missing GPU`).toBe(false);
      // Qwen3.8-Flash-Next has no minGpuMemoryGb floor.
      expect(offeredOnHost(flashNext, host(128, platform)), `${platform} flashNext`).toBe(true);
    }
    expect(offeredOnHost(hy4, host(128, 'freebsd', linuxSpark))).toBe(false);
    expect(offeredOnHost(hy4, undefined)).toBe(false);
  });

  it('drops only GPU-gated builds via catalogItemForHost when an entry mixes gated and ungated builds', () => {
    const makeBuild = (id: string, slug: string, minGpuMemoryGb?: number): CatalogBuildItem => ({
      id,
      hfRepo: 'org/model-GGUF',
      sizeGb: 10,
      source: 'GGUF',
      ...(minGpuMemoryGb === undefined ? {} : { minGpuMemoryGb }),
      slug,
      installed: false,
      present: false,
      heldBy: null,
      blockedByForeignDir: false,
      blocker: null,
      localRevision: null,
      localAssetsRepo: null,
      localAssetsRevision: null,
      located: null,
      listed: false,
    });
    const mixed: CatalogItem = {
      label: 'Mixed',
      description: 'test',
      builds: [makeBuild('Standard', 'mixed-std'), makeBuild('SPARK-4Bit', 'mixed-spark', 96)],
    };
    const discreteHost = host(128, 'win32', { backend: 'cuda', totalMemoryBytes: 24 * GIB });
    const sparkHost = host(128, 'win32', { backend: 'cuda', totalMemoryBytes: 102 * GIB });
    expect(buildOfferedOnHost(mixed.builds[1], discreteHost)).toBe(false);
    expect(buildOfferedOnHost(mixed.builds[1], sparkHost)).toBe(true);
    expect(catalogItemForHost(mixed, discreteHost)?.builds.map((b) => b.id)).toEqual(['Standard']);
    expect(catalogItemForHost(mixed, sparkHost)).toBe(mixed);
  });

  it('gates Qwen4-35B-A3B UD-Q6_K at >=64 GiB RAM via buildOfferedOnHost and catalogItemForHost', () => {
    const qwen4 = MODEL_CATALOG.find((item) => item.label === 'Qwen4-35B-A3B')!;
    const q6 = qwen4.builds.find((b) => b.id === 'UD-Q6_K')!;
    const q4 = qwen4.builds.find((b) => b.id === 'UD-Q4_K_XL')!;

    expect(buildOfferedOnHost(q6, undefined)).toBe(false);
    expect(buildOfferedOnHost(q6, host(32, 'darwin'))).toBe(false);
    expect(buildOfferedOnHost(q6, host(63, 'darwin'))).toBe(false);
    expect(buildOfferedOnHost(q6, { totalMemBytes: 64 * GIB - 1, diskFreeBytes: null, platform: 'darwin' })).toBe(
      false,
    );
    expect(buildOfferedOnHost(q6, host(64, 'darwin'))).toBe(true);
    expect(buildOfferedOnHost(q6, host(128, 'darwin'))).toBe(true);
    expect(buildOfferedOnHost(q4, host(32, 'darwin'))).toBe(true);

    const modelsDir = mkdtempSync(join(tmpdir(), 'mlx-dashboard-qwen4-ram-'));
    try {
      const darwinItems = catalogWithState(modelsDir, 'darwin');
      const qwen4Item = darwinItems.find((item) => item.label === 'Qwen4-35B-A3B')!;
      expect(catalogItemForHost(qwen4Item, host(24, 'darwin'))).toBeUndefined();
      expect(catalogItemForHost(qwen4Item, host(32, 'darwin'))?.builds.map((b) => b.id)).toEqual(['UD-Q4_K_XL']);
      expect(catalogItemForHost(qwen4Item, host(63, 'darwin'))?.builds.map((b) => b.id)).toEqual(['UD-Q4_K_XL']);
      expect(catalogItemForHost(qwen4Item, host(64, 'darwin'))?.builds.map((b) => b.id)).toEqual([
        'UD-Q6_K',
        'UD-Q4_K_XL',
      ]);
      expect(catalogItemForHost(qwen4Item, host(128, 'darwin'))).toBe(qwen4Item);
      expect(catalogItemForHost(qwen4Item, undefined)).toBeUndefined();

      const inklingItem = darwinItems.find((item) => item.label === 'Inkling-2-Mini')!;
      const inklingOn = (gb: number) => catalogItemForHost(inklingItem, host(gb, 'darwin'))?.builds.map((b) => b.id);
      expect(inklingOn(47)).toEqual(['UD-Q4_K_M', 'UD-Q4_K_XL', 'Original']);
      expect(inklingOn(48)).toEqual(['Original', 'UD-Q4_K_M', 'UD-Q4_K_XL']);

      const clef2Item = darwinItems.find((item) => item.label === 'Clef-2 (35B-A3B)')!;
      expect(clef2Item.builds.map((b) => [b.id, b.slug, b.minMemoryGb, b.minGpuMemoryGb])).toEqual([
        ['UD-Q6_K', 'clef-2-gguf-ud-q6_k', 64, undefined],
      ]);
      expect(catalogItemForHost(clef2Item, host(24, 'darwin'))).toBeUndefined();
      expect(catalogItemForHost(clef2Item, host(32, 'darwin'))).toBeUndefined();
      expect(catalogItemForHost(clef2Item, host(63, 'darwin'))).toBeUndefined();
      expect(catalogItemForHost(clef2Item, host(64, 'darwin'))?.builds.map((b) => b.id)).toEqual(['UD-Q6_K']);
      expect(catalogItemForHost(clef2Item, host(128, 'darwin'))).toBe(clef2Item);
      expect(catalogItemForHost(clef2Item, undefined)).toBeUndefined();
    } finally {
      rmSync(modelsDir, { recursive: true, force: true });
    }
  });

  it('promotes the first offered chat entry via catalogItemsForHost when the default entry is omitted on host', () => {
    const modelsDir = mkdtempSync(join(tmpdir(), 'mlx-dashboard-default-promo-'));
    try {
      const darwinItems = catalogWithState(modelsDir, 'darwin');

      // 64 GiB darwin: Qwen4-35B-A3B stays default with both UD-Q6_K and UD-Q4_K_XL.
      const at64 = catalogItemsForHost(darwinItems, host(64, 'darwin'));
      expect(at64[0]!.label).toBe('Qwen4-35B-A3B');
      expect(at64[0]!.isDefault).toBe(true);
      expect(at64[0]!.builds.map((b) => b.id)).toEqual(['UD-Q6_K', 'UD-Q4_K_XL']);
      expect(at64.find((i) => i.label === 'Inkling-2-Mini')?.isDefault).toBeUndefined();

      // 32 GiB and 63 GiB darwin: Qwen4-35B-A3B stays default with ONLY UD-Q4_K_XL.
      for (const gib of [32, 63]) {
        const offered = catalogItemsForHost(darwinItems, host(gib, 'darwin'));
        expect(offered[0]!.label, `${gib} GiB`).toBe('Qwen4-35B-A3B');
        expect(offered[0]!.isDefault, `${gib} GiB`).toBe(true);
        expect(
          offered[0]!.builds.map((b) => b.id),
          `${gib} GiB`,
        ).toEqual(['UD-Q4_K_XL']);
        expect(offered.find((i) => i.label === 'Inkling-2-Mini')?.isDefault, `${gib} GiB`).toBeUndefined();
      }

      // Spark (linux/win32 unified CUDA >=32 GiB): Qwen4-35B-A3B stays default with NVFP4-MXFP8 promoted first.
      const winSpark: HostGpuInfo = { backend: 'cuda', totalMemoryBytes: 102 * GIB, isUnifiedMemory: true };
      const linuxSpark: HostGpuInfo = { backend: 'cuda', totalMemoryBytes: 128 * GIB, isUnifiedMemory: true };
      for (const [platform, sparkGpu] of [
        ['linux', linuxSpark],
        ['win32', winSpark],
      ] as const) {
        const offered = catalogItemsForHost(catalogWithState(modelsDir, platform), host(128, platform, sparkGpu));
        expect(offered[0]!.label, `${platform} spark`).toBe('Qwen4-35B-A3B');
        expect(offered[0]!.isDefault, `${platform} spark`).toBe(true);
        expect(
          offered[0]!.builds.map((b) => b.id),
          `${platform} spark`,
        ).toEqual(['NVFP4-MXFP8', 'UD-Q6_K', 'UD-Q4_K_XL']);
        expect(offered.find((i) => i.label === 'Inkling-2-Mini')?.isDefault, `${platform} spark`).toBeUndefined();

        const offered32 = catalogItemsForHost(catalogWithState(modelsDir, platform), host(32, platform, sparkGpu));
        expect(offered32[0]!.label, `${platform} spark 32 GiB`).toBe('Qwen4-35B-A3B');
        expect(offered32[0]!.isDefault, `${platform} spark 32 GiB`).toBe(true);
        expect(
          offered32[0]!.builds.map((b) => b.id),
          `${platform} spark 32 GiB`,
        ).toEqual(['NVFP4-MXFP8', 'UD-Q4_K_XL']);
      }

      // 24 GiB darwin, <32 GiB CUDA, CPU-only, missing GPU on non-darwin, and failed /host (undefined): Inkling-2-Mini promoted to default.
      const discrete24g: HostGpuInfo = { backend: 'cuda', totalMemoryBytes: 24 * GIB, isUnifiedMemory: false };
      const cpuOnly128g: HostGpuInfo = { backend: 'cpu', totalMemoryBytes: 128 * GIB };
      for (const [label, platformItems, targetHost] of [
        ['24 GiB darwin', darwinItems, host(24, 'darwin')],
        ['linux 24 GiB CUDA', catalogWithState(modelsDir, 'linux'), host(128, 'linux', discrete24g)],
        ['win32 CPU-only', catalogWithState(modelsDir, 'win32'), host(128, 'win32', cpuOnly128g)],
        ['linux missing GPU', catalogWithState(modelsDir, 'linux'), host(128, 'linux')],
        ['failed /host', darwinItems, undefined],
      ] as const) {
        const offered = catalogItemsForHost(platformItems, targetHost);
        const chatOffered = offered.filter((i) => i.category !== 'systemone');
        expect(
          chatOffered.map((i) => i.label),
          label,
        ).not.toContain('Qwen4-35B-A3B');
        expect(chatOffered[0]!.label, label).toBe('Inkling-2-Mini');
        expect(chatOffered[0]!.isDefault, label).toBe(true);
        expect(
          chatOffered.filter((i) => i.isDefault === true),
          label,
        ).toHaveLength(1);
        expect(
          offered.filter((i) => i.category === 'systemone' && i.isDefault === true),
          label,
        ).toHaveLength(0);
      }

      // When incoming items have no chat default, catalogItemsForHost does not invent one.
      const withoutDefault = darwinItems.map((item) => ({ ...item, isDefault: undefined }));
      const noDefaultOffered = catalogItemsForHost(withoutDefault, host(24, 'darwin'));
      expect(noDefaultOffered.some((i) => i.isDefault === true)).toBe(false);
    } finally {
      rmSync(modelsDir, { recursive: true, force: true });
    }
  });

  it('stably promotes preferOnUnifiedCuda builds via catalogItemForHost only on non-darwin unified-memory CUDA hosts', () => {
    const makeBuild = (id: string, slug: string, preferOnUnifiedCuda?: boolean): CatalogBuildItem => ({
      id,
      hfRepo: 'org/model',
      sizeGb: 10,
      source: 'GGUF',
      minGpuMemoryGb: 32,
      ...(preferOnUnifiedCuda ? { preferOnUnifiedCuda: true } : {}),
      slug,
      installed: false,
      present: false,
      heldBy: null,
      blockedByForeignDir: false,
      blocker: null,
      localRevision: null,
      localAssetsRepo: null,
      localAssetsRevision: null,
      located: null,
      listed: false,
    });
    const entry: CatalogItem = {
      label: 'Qwen4-35B-A3B',
      description: 'test',
      builds: [
        makeBuild('UD-Q6_K', 'qwen4-35b-a3b-gguf-ud-q6_k'),
        makeBuild('UD-Q4_K_XL', 'qwen4-35b-a3b-gguf'),
        makeBuild('NVFP4-MXFP8', 'qwen4-35b-a3b-nvfp4-mxfp8', true),
      ],
    };

    for (const platform of ['win32', 'linux'] as const) {
      const sparkHost = host(128, platform, { backend: 'cuda', totalMemoryBytes: 128 * GIB, isUnifiedMemory: true });
      const discreteHost = host(128, platform, { backend: 'cuda', totalMemoryBytes: 48 * GIB, isUnifiedMemory: false });
      const legacyCudaHost = host(128, platform, { backend: 'cuda', totalMemoryBytes: 48 * GIB });

      const onSpark = catalogItemForHost(entry, sparkHost);
      expect(
        onSpark?.builds.map((b) => b.id),
        `${platform} spark`,
      ).toEqual(['NVFP4-MXFP8', 'UD-Q6_K', 'UD-Q4_K_XL']);
      expect(onboardingBuild(onSpark!, []).id, `${platform} spark default`).toBe('NVFP4-MXFP8');

      const onDiscrete = catalogItemForHost(entry, discreteHost);
      expect(onDiscrete, `${platform} discrete preserves identity`).toBe(entry);
      expect(
        onDiscrete?.builds.map((b) => b.id),
        `${platform} discrete`,
      ).toEqual(['UD-Q6_K', 'UD-Q4_K_XL', 'NVFP4-MXFP8']);

      const onLegacy = catalogItemForHost(entry, legacyCudaHost);
      expect(onLegacy, `${platform} legacy preserves identity`).toBe(entry);
    }

    // Never promotes on darwin even if a synthetic payload sets gpu.isUnifiedMemory.
    const darwinHost = host(128, 'darwin', { backend: 'cuda', totalMemoryBytes: 128 * GIB, isUnifiedMemory: true });
    expect(catalogItemForHost(entry, darwinHost)).toBe(entry);
  });
});

describe('the build a card or a choice stands for', () => {
  function build(id: string, slug: string, present = false): CatalogBuildItem {
    return {
      id,
      hfRepo: 'org/model-GGUF',
      sizeGb: 1,
      source: 'GGUF',
      slug,
      installed: present,
      present,
      heldBy: null,
      blockedByForeignDir: false,
      blocker: null,
      localRevision: null,
      localAssetsRepo: null,
      localAssetsRevision: null,
      located: null,
      listed: false,
    };
  }
  const entry = (builds: CatalogBuildItem[]): CatalogItem => ({ label: 'M', description: '', builds });
  const plain = entry([build('XL', 'm'), build('K_M', 'm-k_m'), build('Original', 'orig')]);
  const secondOnDisk = entry([build('XL', 'm'), build('K_M', 'm-k_m', true), build('Original', 'orig', true)]);

  it('counts a model when any build is on disk', () => {
    expect(modelPresent(plain)).toBe(false);
    expect(modelPresent(secondOnDisk)).toBe(true);
  });

  it('Onboarding: the build with a job, else the first on disk, else the first', () => {
    expect(onboardingBuild(secondOnDisk, ['orig']).slug).toBe('orig');
    // Mutation: skip the on-disk step → `m` → red.
    expect(onboardingBuild(secondOnDisk, []).slug).toBe('m-k_m');
    expect(onboardingBuild(plain, ['elsewhere']).slug).toBe('m');
  });

  it('a card: the chosen build first, then the Onboarding rule', () => {
    expect(shownBuild(secondOnDisk, { M: 'm' }, { orig: {} }).slug).toBe('m');
    expect(shownBuild(secondOnDisk, {}, { orig: {} }).slug).toBe('orig');
    expect(shownBuild(secondOnDisk, {}, {}).slug).toBe('m-k_m');
    expect(shownBuild(plain, { Other: 'orig' }, {}).slug).toBe('m');
    // A chosen folder the entry no longer has falls back to the rule.
    expect(shownBuild(plain, { M: 'gone' }, {}).slug).toBe('m');
  });
});

describe('catalogActionState: the card each entry in the way gets', () => {
  const folder: CatalogBlocker = {
    kind: 'directory',
    fileCount: 4,
    sizeBytes: 7_612_909_326,
    truncated: false,
    names: [],
    listed: true,
    modelLike: true,
    holdsModel: true,
    linkTarget: null,
    dangling: false,
    linkToFile: false,
    locked: false,
  };
  const link: CatalogBlocker = { ...folder, kind: 'symlink', fileCount: 0, sizeBytes: 0, linkTarget: '/Volumes/M/x' };
  const absent = { present: false, heldBy: null, located: null };
  const idle = { job: undefined, updateAvailable: false };
  const state = (blocker: CatalogBlocker | null, refused = false, heldBy: string | null = null) =>
    catalogActionState({ ...absent, heldBy, blocker }, { ...idle, refused });

  it.each<[string, CatalogBlocker, string]>([
    ['a link to a folder of model files', link, 'cleanup'],
    ['a dead link', { ...link, holdsModel: false, dangling: true }, 'cleanup'],
    ['a file', { ...folder, kind: 'file', fileCount: 1, holdsModel: false, listed: false }, 'cleanup'],
    ['an empty folder', { ...folder, fileCount: 0, sizeBytes: 0, holdsModel: false, listed: false }, 'cleanup'],
    ['a folder of other files', { ...folder, fileCount: 2, holdsModel: false, listed: false }, 'cleanup'],
    ['a folder too large to list', { ...folder, fileCount: 2000, truncated: true }, 'cleanup'],
    // Mutation: drop the locked check → the locked folder of model files is an adopt → red.
    ['a folder the app cannot write', { ...folder, locked: true }, 'locked'],
    ['a locked folder too large to read', { ...folder, truncated: true, fileCount: 0, locked: true }, 'locked'],
    ['a folder of model files', folder, 'adopt'],
  ])('%s', (_name, blocker, expected) => {
    expect(state(blocker)).toBe(expected);
  });

  it('turns an adopt into a cleanup while Update refused this folder, and not a held folder', () => {
    expect(state(folder, true)).toBe('cleanup');
    expect(state(folder, false)).toBe('adopt');
    expect(state(null, false, 'UD-Q4_K_M')).toBe('held');
    expect(state(folder, true, 'UD-Q4_K_M')).toBe('held');
    expect(state(null)).toBe('install');
  });
});

describe('catalogWithState filters platform-specific builds to match catalogTargets', () => {
  it('exposes only downloadable Hy4.1-flash builds per platform, propagates minGpuMemoryGb, and gates non-darwin UI offers on CUDA VRAM', () => {
    const modelsDir = mkdtempSync(join(tmpdir(), 'mlx-dashboard-catalog-plat-'));
    try {
      const GIB = 2 ** 30;
      const cases: Array<[NodeJS.Platform, string[], HostGpuInfo | undefined]> = [
        ['darwin', ['Q4_K_M'], undefined],
        [
          'win32',
          ['SPARK-4Bit-Fast', 'SPARK-4Bit'],
          { backend: 'cuda', totalMemoryBytes: 102 * GIB, isUnifiedMemory: true },
        ],
        [
          'linux',
          ['SPARK-4Bit-Fast', 'SPARK-4Bit'],
          { backend: 'cuda', totalMemoryBytes: 128 * GIB, isUnifiedMemory: true },
        ],
      ];
      for (const [platform, expectedIds, gpu] of cases) {
        const items = catalogWithState(modelsDir, platform);
        const hy4 = items.find((item) => item.label === 'Hy4.1-flash')!;
        expect(
          hy4.builds.map((b) => b.id),
          platform,
        ).toEqual(expectedIds);
        expect(
          hy4.builds.map((b) => b.minGpuMemoryGb),
          platform,
        ).toEqual(platform === 'darwin' ? [undefined] : [96, 96]);
        const defaultBuild = onboardingBuild(hy4, []);
        expect(defaultBuild.id, platform).toBe(expectedIds[0]);
        expect(catalogTargetForSlug(defaultBuild.slug, platform)?.slug, platform).toBe(defaultBuild.slug);

        const supportedHost = {
          totalMemBytes: 128 * GIB,
          diskFreeBytes: null,
          platform,
          ...(gpu === undefined ? {} : { gpu }),
        };
        const qwen4Item = items.find((item) => item.label === 'Qwen4-35B-A3B');
        const inklingItem = items.find((item) => item.label === 'Inkling-2-Mini')!;
        expect(qwen4Item, `${platform} includes Qwen4-35B-A3B`).toBeDefined();
        expect(qwen4Item!.isDefault, `${platform} Qwen4 default`).toBe(true);
        expect(inklingItem.isDefault, `${platform} Inkling not default`).toBeUndefined();
        expect(offeredOnHost(qwen4Item!, supportedHost), `${platform} qwen4`).toBe(true);
        expect(qwen4Item!.draft).toMatchObject({
          label: 'Qwen4-35B-A3B DFlash2',
          hfRepo: 'RadixArk/Qwen4-35B-A3B-Dflash2',
          sizeGb: 0.79,
          autoInstall: true,
          slug: 'qwen4-35b-a3b-dflash2',
          present: false,
          installed: false,
        });
        expect(catalogTargetForSlug('qwen4-35b-a3b-dflash2', platform)?.repo).toBe('RadixArk/Qwen4-35B-A3B-Dflash2');
        if (platform === 'darwin') {
          expect(qwen4Item!.builds.map((b) => [b.id, b.slug, b.minMemoryGb, b.minGpuMemoryGb])).toEqual([
            ['UD-Q6_K', 'qwen4-35b-a3b-gguf-ud-q6_k', 64, 32],
            ['UD-Q4_K_XL', 'qwen4-35b-a3b-gguf', undefined, 32],
          ]);
          expect(qwen4Item!.builds.map((b) => b.preferOnUnifiedCuda)).toEqual([undefined, undefined]);
          expect(catalogTargetForSlug('qwen4-35b-a3b-gguf-ud-q6_k', 'darwin')?.repo).toBe('unsloth/Qwen4-35B-A3B-GGUF');
          expect(catalogTargetForSlug('qwen4-35b-a3b-nvfp4-mxfp8', 'darwin')).toBeUndefined();
          expect(catalogItemForHost(qwen4Item!, supportedHost)?.builds.map((b) => b.id)).toEqual([
            'UD-Q6_K',
            'UD-Q4_K_XL',
          ]);
        } else {
          expect(
            qwen4Item!.builds.map((b) => b.id),
            platform,
          ).toEqual(['UD-Q6_K', 'UD-Q4_K_XL', 'NVFP4-MXFP8']);
          expect(
            qwen4Item!.builds.map((b) => b.minMemoryGb),
            platform,
          ).toEqual([64, undefined, undefined]);
          expect(
            qwen4Item!.builds.map((b) => b.minGpuMemoryGb),
            platform,
          ).toEqual([32, 32, 32]);
          expect(
            qwen4Item!.builds.map((b) => b.preferOnUnifiedCuda),
            platform,
          ).toEqual([undefined, undefined, true]);
          expect(catalogTargetForSlug('qwen4-35b-a3b-gguf', platform)?.repo).toBe('unsloth/Qwen4-35B-A3B-GGUF');
          expect(catalogTargetForSlug('qwen4-35b-a3b-gguf-ud-q6_k', platform)?.repo).toBe('unsloth/Qwen4-35B-A3B-GGUF');
          expect(catalogTargetForSlug('qwen4-35b-a3b-nvfp4-mxfp8', platform)?.repo).toBe(
            'Brooooooklyn/Qwen4-35B-A3B-NVFP4-MXFP8',
          );
          // Spark (isUnifiedMemory: true) promotes NVFP4-MXFP8 to builds[0] while keeping UD-Q6_K and UD-Q4_K_XL selectable.
          const sparkQwen4 = catalogItemForHost(qwen4Item!, supportedHost);
          expect(
            sparkQwen4?.builds.map((b) => b.id),
            `${platform} spark build order`,
          ).toEqual(['NVFP4-MXFP8', 'UD-Q6_K', 'UD-Q4_K_XL']);
          expect(onboardingBuild(sparkQwen4!, []).id, `${platform} spark default`).toBe('NVFP4-MXFP8');
          const spark32Qwen4 = catalogItemForHost(qwen4Item!, {
            totalMemBytes: 32 * GIB,
            diskFreeBytes: null,
            platform,
            gpu: { backend: 'cuda', totalMemoryBytes: 32 * GIB, isUnifiedMemory: true },
          });
          expect(
            spark32Qwen4?.builds.map((b) => b.id),
            `${platform} spark 32 GiB RAM build order`,
          ).toEqual(['NVFP4-MXFP8', 'UD-Q4_K_XL']);
          expect(onboardingBuild(spark32Qwen4!, []).id, `${platform} spark 32 GiB default`).toBe('NVFP4-MXFP8');
          // Discrete CUDA (>=32 GiB, isUnifiedMemory: false) keeps UD-Q6_K first at >=64 GiB RAM.
          const discreteQwen4 = catalogItemForHost(qwen4Item!, {
            totalMemBytes: 128 * GIB,
            diskFreeBytes: null,
            platform,
            gpu: { backend: 'cuda', totalMemoryBytes: 48 * GIB, isUnifiedMemory: false },
          });
          expect(
            discreteQwen4?.builds.map((b) => b.id),
            `${platform} discrete build order`,
          ).toEqual(['UD-Q6_K', 'UD-Q4_K_XL', 'NVFP4-MXFP8']);
          // On a 32 GiB RAM discrete CUDA host, UD-Q6_K is gated out by minMemoryGb: 64.
          const discrete32Qwen4 = catalogItemForHost(qwen4Item!, {
            totalMemBytes: 32 * GIB,
            diskFreeBytes: null,
            platform,
            gpu: { backend: 'cuda', totalMemoryBytes: 32 * GIB, isUnifiedMemory: false },
          });
          expect(
            discrete32Qwen4?.builds.map((b) => b.id),
            `${platform} discrete 32 GiB RAM build order`,
          ).toEqual(['UD-Q4_K_XL', 'NVFP4-MXFP8']);
          // On a 24 GiB discrete CUDA host or CPU-only host, Qwen4-35B-A3B is not offered at all (all builds need >=32 GiB CUDA).
          expect(
            catalogItemForHost(qwen4Item!, {
              totalMemBytes: 128 * GIB,
              diskFreeBytes: null,
              platform,
              gpu: { backend: 'cuda', totalMemoryBytes: 24 * GIB },
            }),
            `${platform} 24 GiB CUDA qwen4`,
          ).toBeUndefined();
          expect(
            catalogItemForHost(qwen4Item!, {
              totalMemBytes: 128 * GIB,
              diskFreeBytes: null,
              platform,
              gpu: { backend: 'cpu', totalMemoryBytes: 128 * GIB },
            }),
            `${platform} CPU-only qwen4`,
          ).toBeUndefined();
          // Qwen3.8-Flash-Next remains eligible on Linux/Windows.
          const flashNext = items.find((item) => item.label === 'Qwen3.8-Flash-Next');
          expect(flashNext, `${platform} keeps Qwen3.8-Flash-Next`).toBeDefined();
          expect(offeredOnHost(flashNext!, supportedHost), `${platform} flashNext`).toBe(true);
          // Clairic Flash (9B) and Clairic (27B): Spark-exclusive NVFP4-MXFP8 on unified CUDA,
          // omitted on non-Spark discrete CUDA and CPU-only hosts.
          for (const [label, expectedRepo] of [
            ['Clairic Flash (9B)', 'Brooooooklyn/Clairic-Flash-NVFP4-MXFP8'],
            ['Clairic (27B)', 'Brooooooklyn/Clairic-NVFP4-MXFP8'],
          ] as const) {
            const clairicItem = items.find((item) => item.label === label);
            expect(clairicItem, `${platform} has ${label}`).toBeDefined();
            expect(
              clairicItem!.builds.map((b) => [b.id, b.hfRepo, b.unifiedCudaOnly]),
              `${platform} ${label} builds`,
            ).toEqual([['NVFP4-MXFP8', expectedRepo, true]]);
            const sparkClairic = catalogItemForHost(clairicItem!, {
              totalMemBytes: 128 * GIB,
              diskFreeBytes: null,
              platform,
              gpu: { backend: 'cuda', totalMemoryBytes: 128 * GIB, isUnifiedMemory: true },
            });
            expect(
              sparkClairic?.builds.map((b) => [b.id, b.hfRepo]),
              `${platform} Spark ${label}`,
            ).toEqual([['NVFP4-MXFP8', expectedRepo]]);
            // Failed GPU probe retains an already-installed Spark NVFP4-MXFP8 build for management.
            const withInstalledSpark = {
              ...clairicItem!,
              builds: clairicItem!.builds.map((b) => (b.id === 'NVFP4-MXFP8' ? { ...b, present: true } : b)),
            };
            const probeFailed = catalogItemForHost(withInstalledSpark, {
              totalMemBytes: 128 * GIB,
              diskFreeBytes: null,
              platform,
            });
            expect(
              probeFailed?.builds.map((b) => b.id),
              `${platform} GPU probe failed keeps present NVFP4-MXFP8 ${label}`,
            ).toEqual(['NVFP4-MXFP8']);
            expect(
              catalogItemForHost(clairicItem!, {
                totalMemBytes: 128 * GIB,
                diskFreeBytes: null,
                platform,
                gpu: { backend: 'cuda', totalMemoryBytes: 48 * GIB, isUnifiedMemory: false },
              }),
              `${platform} discrete ${label}`,
            ).toBeUndefined();
            expect(
              catalogItemForHost(clairicItem!, {
                totalMemBytes: 128 * GIB,
                diskFreeBytes: null,
                platform,
                gpu: { backend: 'cpu', totalMemoryBytes: 128 * GIB },
              }),
              `${platform} CPU ${label}`,
            ).toBeUndefined();
          }

          // Clef-2 (35B-A3B): Spark-exclusive NVFP4-MXFP8 on unified CUDA, omitted on non-Spark
          // discrete CUDA and CPU-only hosts, and retains already-present NVFP4-MXFP8 on failed
          // GPU probe while failing closed for fresh installs.
          const clef2Item = items.find((item) => item.label === 'Clef-2 (35B-A3B)')!;
          expect(clef2Item, `${platform} has Clef-2 (35B-A3B)`).toBeDefined();
          expect(
            clef2Item.builds.map((b) => [b.id, b.slug, b.unifiedCudaOnly]),
            `${platform} Clef-2 builds`,
          ).toEqual([['NVFP4-MXFP8', 'clef-2-nvfp4-mxfp8', true]]);
          const sparkClef2 = catalogItemForHost(clef2Item, {
            totalMemBytes: 128 * GIB,
            diskFreeBytes: null,
            platform,
            gpu: { backend: 'cuda', totalMemoryBytes: 128 * GIB, isUnifiedMemory: true },
          });
          expect(
            sparkClef2?.builds.map((b) => [b.id, b.hfRepo]),
            `${platform} Spark Clef-2`,
          ).toEqual([['NVFP4-MXFP8', 'Brooooooklyn/Clef-2-NVFP4-MXFP8']]);
          // Failed GPU probe retains already-present NVFP4-MXFP8 even though Clef-2 has minGpuMemoryGb.
          const withInstalledClef2Spark = {
            ...clef2Item,
            builds: clef2Item.builds.map((b) => (b.id === 'NVFP4-MXFP8' ? { ...b, present: true } : b)),
          };
          expect(
            catalogItemForHost(withInstalledClef2Spark, {
              totalMemBytes: 128 * GIB,
              diskFreeBytes: null,
              platform,
            })?.builds.map((b) => b.id),
            `${platform} GPU probe failed keeps present Clef-2 NVFP4-MXFP8`,
          ).toEqual(['NVFP4-MXFP8']);
          // Fresh install still fails closed when GPU probe fails, on CPU-only, or on non-Spark discrete CUDA.
          expect(
            catalogItemForHost(clef2Item, { totalMemBytes: 128 * GIB, diskFreeBytes: null, platform }),
            `${platform} GPU probe failed fresh Clef-2`,
          ).toBeUndefined();
          expect(
            catalogItemForHost(withInstalledClef2Spark, {
              totalMemBytes: 128 * GIB,
              diskFreeBytes: null,
              platform,
              gpu: { backend: 'cpu', totalMemoryBytes: 128 * GIB },
            }),
            `${platform} CPU-only Clef-2`,
          ).toBeUndefined();
          expect(
            catalogItemForHost(clef2Item, {
              totalMemBytes: 128 * GIB,
              diskFreeBytes: null,
              platform,
              gpu: { backend: 'cuda', totalMemoryBytes: 48 * GIB, isUnifiedMemory: false },
            }),
            `${platform} discrete Clef-2`,
          ).toBeUndefined();
        }
        expect(offeredOnHost(hy4, supportedHost), `${platform} supported`).toBe(true);
        if (platform !== 'darwin') {
          expect(
            offeredOnHost(hy4, {
              totalMemBytes: 128 * GIB,
              diskFreeBytes: null,
              platform,
              gpu: { backend: 'cuda', totalMemoryBytes: 24 * GIB },
            }),
            `${platform} 24 GiB discrete CUDA`,
          ).toBe(false);
          expect(
            offeredOnHost(hy4, {
              totalMemBytes: 128 * GIB,
              diskFreeBytes: null,
              platform,
              gpu: { backend: 'cpu', totalMemoryBytes: 128 * GIB },
            }),
            `${platform} CPU-only`,
          ).toBe(false);
          expect(
            offeredOnHost(hy4, { totalMemBytes: 128 * GIB, diskFreeBytes: null, platform }),
            `${platform} unknown GPU`,
          ).toBe(false);
        }

        // Every visible build on every offered entry must be accepted by the downloader allowlist.
        for (const item of items) {
          if (!offeredOnHost(item, supportedHost)) continue;
          expect(item.builds.length, `${platform}:${item.label}`).toBeGreaterThan(0);
          for (const build of item.builds) {
            expect(catalogTargetForSlug(build.slug, platform)?.slug, `${platform}:${item.label}:${build.id}`).toBe(
              build.slug,
            );
          }
        }
      }
    } finally {
      rmSync(modelsDir, { recursive: true, force: true });
    }
  });

  it('does not mark darwin Q4_K_M present when only a Windows/Linux SPARK-4Bit install exists in the shared Models dir', () => {
    const modelsDir = mkdtempSync(join(tmpdir(), 'mlx-dashboard-spark-darwin-'));
    try {
      const hy4Entry = MODEL_CATALOG.find((e) => e.label === 'Hy4.1-flash')!;
      const sparkBuild = hy4Entry.builds.find((b) => b.id === 'SPARK-4Bit')!;
      const sparkDir = join(modelsDir, catalogBuildSlug(sparkBuild, 'win32'));
      mkdirSync(sparkDir, { recursive: true });
      writeFileSync(join(sparkDir, 'config.json'), JSON.stringify({ model_type: 'hy_v4_flash' }));
      writeFileSync(join(sparkDir, 'Hy4.1-flash-SPARK-4Bit.gguf'), 'GGUF');
      writeFileSync(
        join(sparkDir, DOWNLOAD_COMPLETE_MARKER),
        JSON.stringify({
          repo: 'AngelSlim/Hy4.1-flash-GGUF',
          revision: 'deadbeef',
          completedAt: '2026-11-26T00:00:00.000Z',
          files: ['Hy4.1-flash-SPARK-4Bit.gguf', 'config.json'],
        }),
      );

      const darwinHy4 = catalogWithState(modelsDir, 'darwin').find((item) => item.label === 'Hy4.1-flash')!;
      expect(darwinHy4.builds).toHaveLength(1);
      expect(darwinHy4.builds[0].id).toBe('Q4_K_M');
      expect(darwinHy4.builds[0].present).toBe(false);
      expect(darwinHy4.builds[0].installed).toBe(false);
      expect(catalogActionState(darwinHy4.builds[0], { job: undefined, updateAvailable: false })).toBe('install');

      const winHy4 = catalogWithState(modelsDir, 'win32').find((item) => item.label === 'Hy4.1-flash')!;
      const winSpark = winHy4.builds.find((b) => b.id === 'SPARK-4Bit')!;
      const winFast = winHy4.builds.find((b) => b.id === 'SPARK-4Bit-Fast')!;
      expect(winSpark.present).toBe(true);
      expect(winSpark.installed).toBe(true);
      expect(winFast.present).toBe(false);
      expect(winFast.installed).toBe(false);

      // If a SPARK checkpoint occupies the unsuffixed `hy4.1-flash-gguf` folder
      // (macOS Q4_K_M's target slug), macOS must report `heldBy: 'SPARK-4Bit'`
      // and refuse install/replacement via both the catalog and `heldByOtherBuild`.
      const q4Build = hy4Entry.builds.find((b) => b.id === 'Q4_K_M')!;
      const q4Slug = catalogBuildSlug(q4Build, 'darwin');
      const unsuffixedDir = join(modelsDir, q4Slug);
      mkdirSync(unsuffixedDir, { recursive: true });
      writeFileSync(join(unsuffixedDir, 'config.json'), JSON.stringify({ model_type: 'hy_v4_flash' }));
      writeFileSync(join(unsuffixedDir, 'Hy4.1-flash-SPARK-4Bit.gguf'), 'GGUF');
      writeFileSync(
        join(unsuffixedDir, DOWNLOAD_COMPLETE_MARKER),
        JSON.stringify({
          repo: 'AngelSlim/Hy4.1-flash-GGUF',
          revision: 'deadbeef',
          completedAt: '2026-11-26T00:00:00.000Z',
          files: ['Hy4.1-flash-SPARK-4Bit.gguf', 'config.json'],
        }),
      );
      const darwinHeld = catalogWithState(modelsDir, 'darwin').find((item) => item.label === 'Hy4.1-flash')!.builds[0];
      expect(darwinHeld.present).toBe(false);
      expect(darwinHeld.installed).toBe(false);
      expect(darwinHeld.heldBy).toBe('SPARK-4Bit');
      expect(heldByOtherBuild(modelsDir, q4Slug, 'darwin')).toBe('SPARK-4Bit');
      expect(catalogActionState(darwinHeld, { job: undefined, updateAvailable: false })).toBe('held');
    } finally {
      rmSync(modelsDir, { recursive: true, force: true });
    }
  });

  it('tracks Qwen4-35B-A3B DFlash2 companion presence on darwin without cross-pairing Flash-Next', () => {
    const modelsDir = mkdtempSync(join(tmpdir(), 'mlx-dashboard-qwen4-draft-'));
    try {
      // A Flash-Next companion in modelsDir must NOT mark Qwen4-35B-A3B's draft present.
      const flashDraftDir = join(modelsDir, 'qwen3.8-flash-next-dflash2');
      mkdirSync(flashDraftDir, { recursive: true });
      writeFileSync(
        join(flashDraftDir, 'config.json'),
        JSON.stringify({
          architectures: ['DFlash2DraftModel'],
          hidden_size: 2560,
          num_target_layers: 48,
          is_causal: false,
        }),
      );
      writeFileSync(join(flashDraftDir, 'model.safetensors'), 'flash-next-draft');

      // An incompatible Flash-Next 2560-wide `draft/` inside `qwen4-35b-a3b-gguf/`
      // (both configless and with `config.json`) must NOT suppress RadixArk download.
      const qwen4RepoDir = join(modelsDir, 'qwen4-35b-a3b-gguf');
      const embeddedIncompatible = join(qwen4RepoDir, 'draft');
      mkdirSync(embeddedIncompatible, { recursive: true });
      writeFileSync(
        join(embeddedIncompatible, 'config.json'),
        JSON.stringify({
          architectures: ['DFlash2DraftModel'],
          hidden_size: 2560,
          num_target_layers: 48,
          is_causal: false,
        }),
      );
      writeFileSync(join(embeddedIncompatible, 'model.safetensors'), 'wrong-2560-draft');

      const beforeConfigless = catalogWithState(modelsDir, 'darwin').find((item) => item.label === 'Qwen4-35B-A3B')!;
      expect(beforeConfigless.draft?.slug).toBe('qwen4-35b-a3b-dflash2');
      expect(beforeConfigless.draft?.present).toBe(false);
      expect(beforeConfigless.draft?.installed).toBe(false);

      writeFileSync(join(qwen4RepoDir, 'config.json'), JSON.stringify({ model_type: 'qwen4_moe' }));
      const beforeConfigured = catalogWithState(modelsDir, 'darwin').find((item) => item.label === 'Qwen4-35B-A3B')!;
      expect(beforeConfigured.draft?.present).toBe(false);
      expect(beforeConfigured.draft?.installed).toBe(false);

      // A Flash-Next 2560-wide draft planted at the canonical RadixArk slug must NOT count as present either.
      const qwen4DraftDir = join(modelsDir, 'qwen4-35b-a3b-dflash2');
      mkdirSync(qwen4DraftDir, { recursive: true });
      writeFileSync(
        join(qwen4DraftDir, 'config.json'),
        JSON.stringify({
          architectures: ['DFlash2DraftModel'],
          hidden_size: 2560,
          num_target_layers: 48,
          is_causal: false,
        }),
      );
      writeFileSync(join(qwen4DraftDir, 'model.safetensors'), 'wrong-canonical-draft');
      const wrongCanonical = catalogWithState(modelsDir, 'darwin').find((item) => item.label === 'Qwen4-35B-A3B')!;
      expect(wrongCanonical.draft?.present).toBe(false);
      expect(wrongCanonical.draft?.installed).toBe(false);
      expect(wrongCanonical.draft?.blockedByForeignDir).toBe(true);

      // Installing the real RadixArk Qwen4-35B-A3B-Dflash2 companion marks Qwen4-35B-A3B's draft present + installed.
      writeFileSync(
        join(qwen4DraftDir, 'config.json'),
        JSON.stringify({
          architectures: ['DFlash2DraftModel'],
          model_type: 'qwen3',
          hidden_size: 2048,
          num_target_layers: null,
          is_causal: true,
          dflash_config: { block_size: 8 },
        }),
      );
      writeFileSync(join(qwen4DraftDir, 'model.safetensors'), 'qwen4-35b-draft');
      writeFileSync(
        join(qwen4DraftDir, DOWNLOAD_COMPLETE_MARKER),
        JSON.stringify({
          repo: 'RadixArk/Qwen4-35B-A3B-Dflash2',
          revision: 'abcdef01',
          completedAt: '2026-12-04T00:00:00.000Z',
          files: ['config.json', 'model.safetensors'],
        }),
      );

      const after = catalogWithState(modelsDir, 'darwin').find((item) => item.label === 'Qwen4-35B-A3B')!;
      expect(after.draft?.present).toBe(true);
      expect(after.draft?.installed).toBe(true);
      expect(after.draft?.localRevision).toBe('abcdef01');
    } finally {
      rmSync(modelsDir, { recursive: true, force: true });
    }
  });

  it('exposes Qwen4-35B-A3B, its NVFP4-MXFP8 build on linux/win32, blockers, and Chat picker recommendations across platforms', () => {
    const modelsDir = mkdtempSync(join(tmpdir(), 'mlx-dashboard-qwen4-platforms-'));
    try {
      mkdirSync(join(modelsDir, 'qwen4-35b-a3b-gguf'), { recursive: true });
      mkdirSync(join(modelsDir, 'qwen4-35b-a3b-gguf-ud-q6_k'), { recursive: true });
      mkdirSync(join(modelsDir, 'qwen4-35b-a3b-nvfp4-mxfp8'), { recursive: true });
      mkdirSync(join(modelsDir, 'qwen4-35b-a3b-dflash2'), { recursive: true });
      const qwen4GgufModel = {
        name: 'Qwen4-35B-A3B-UD-Q4_K_XL',
        base: 'Qwen4-35B-A3B',
        path: join(modelsDir, 'qwen4-35b-a3b-gguf', 'UD-Q4_K_XL', 'Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf'),
      };
      const qwen4Q6Model = {
        name: 'Qwen4-35B-A3B-UD-Q6_K',
        base: 'Qwen4-35B-A3B',
        path: join(modelsDir, 'qwen4-35b-a3b-gguf-ud-q6_k', 'UD-Q6_K', 'Qwen4-35B-A3B-UD-Q6_K-00001-of-00002.gguf'),
      };
      const qwen4Nvfp4Model = {
        name: 'qwen4-35b-a3b-nvfp4-mxfp8',
        base: 'qwen4-35b-a3b',
        path: join(modelsDir, 'qwen4-35b-a3b-nvfp4-mxfp8'),
      };
      const flashNextModel = {
        name: 'Qwen3.8-Flash-Next-UD-Q4_K_XL',
        base: 'Qwen3.8-Flash-Next',
        path: join(
          modelsDir,
          'qwen3.8-flash-next-gguf',
          'UD-Q4_K_XL',
          'Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf',
        ),
      };

      expect(recommendedCatalogMeta(qwen4GgufModel, 'darwin')?.recommended).toBe(true);
      expect(recommendedCatalogMeta(qwen4Q6Model, 'darwin')?.recommended).toBe(true);
      expect(recommendedCatalogMeta(flashNextModel, 'darwin')?.recommended).toBe(true);
      expect(catalogBlocker(modelsDir, 'qwen4-35b-a3b-gguf-ud-q6_k', 'darwin')).not.toBeNull();
      expect(catalogBlocker(modelsDir, 'qwen4-35b-a3b-nvfp4-mxfp8', 'darwin')).toBeNull();

      for (const platform of ['linux', 'win32'] as const) {
        const items = catalogWithState(modelsDir, platform);
        const qwen4 = items.find((item) => item.label === 'Qwen4-35B-A3B');
        expect(qwen4, platform).toBeDefined();
        expect(
          qwen4!.builds.map((b) => b.slug),
          platform,
        ).toEqual(['qwen4-35b-a3b-gguf-ud-q6_k', 'qwen4-35b-a3b-gguf', 'qwen4-35b-a3b-nvfp4-mxfp8']);
        expect(
          items.find((item) => item.label === 'Qwen3.8-Flash-Next'),
          platform,
        ).toBeDefined();
        expect(catalogBlocker(modelsDir, 'qwen4-35b-a3b-gguf', platform), platform).not.toBeNull();
        expect(catalogBlocker(modelsDir, 'qwen4-35b-a3b-gguf-ud-q6_k', platform), platform).not.toBeNull();
        expect(catalogBlocker(modelsDir, 'qwen4-35b-a3b-nvfp4-mxfp8', platform), platform).not.toBeNull();
        expect(catalogBlocker(modelsDir, 'qwen4-35b-a3b-dflash2', platform), platform).not.toBeNull();
        expect(recommendedCatalogMeta(qwen4GgufModel, platform)?.recommended, `${platform} qwen4 gguf rec`).toBe(true);
        expect(recommendedCatalogMeta(qwen4Q6Model, platform)?.recommended, `${platform} qwen4 q6 rec`).toBe(true);
        expect(recommendedCatalogMeta(qwen4Nvfp4Model, platform)?.recommended, `${platform} qwen4 nvfp4 rec`).toBe(
          true,
        );
        expect(recommendedCatalogMeta(flashNextModel, platform)?.recommended, `${platform} flash rec`).toBe(true);
      }
    } finally {
      rmSync(modelsDir, { recursive: true, force: true });
    }
  });

  it('prevents retired UD-Q4_K_XL installs from spoofing, blocking, or being silently replaced by UD-Q6_K', () => {
    const modelsDir = mkdtempSync(join(tmpdir(), 'mlx-dashboard-retired-q4-'));
    try {
      const shaOld = 'a'.repeat(40);
      const shaNew = 'b'.repeat(40);

      // 1. Pre-change Clef-2 UD-Q4_K_XL install in `clef-2-gguf` while `clef-2-gguf-ud-q6_k` is absent.
      const clef2Q4Dir = join(modelsDir, 'clef-2-gguf');
      mkdirSync(join(clef2Q4Dir, 'UD-Q4_K_XL'), { recursive: true });
      writeFileSync(join(clef2Q4Dir, 'config.json'), JSON.stringify({ model_type: 'qwen4_moe' }));
      writeFileSync(join(clef2Q4Dir, 'UD-Q4_K_XL', 'Clef-2-UD-Q4_K_XL-00001-of-00002.gguf'), 'q4-1');
      writeFileSync(join(clef2Q4Dir, 'UD-Q4_K_XL', 'Clef-2-UD-Q4_K_XL-00002-of-00002.gguf'), 'q4-2');
      writeFileSync(
        join(clef2Q4Dir, DOWNLOAD_COMPLETE_MARKER),
        JSON.stringify({
          repo: 'Brooooooklyn/Clef-2-GGUF',
          revision: shaOld,
          completedAt: '2026-12-13T00:00:00.000Z',
          files: [
            'config.json',
            'UD-Q4_K_XL/Clef-2-UD-Q4_K_XL-00001-of-00002.gguf',
            'UD-Q4_K_XL/Clef-2-UD-Q4_K_XL-00002-of-00002.gguf',
          ],
        }),
      );

      // 2. Pre-change Clairic & Clairic Flash UD-Q4_K_XL installs in `clairic-gguf` / `clairic-flash-gguf`.
      for (const [folder, weight, repo, assetsRepo] of [
        [
          'clairic-flash-gguf',
          'Clairic-Flash-UD-Q4_K_XL.gguf',
          'Brooooooklyn/Clairic-Flash-GGUF',
          'Cloudflare/clairic-flash',
        ],
        ['clairic-gguf', 'Clairic-UD-Q4_K_XL.gguf', 'Brooooooklyn/Clairic-GGUF', 'Cloudflare/clairic'],
      ] as const) {
        const dir = join(modelsDir, folder);
        mkdirSync(dir, { recursive: true });
        writeFileSync(join(dir, 'config.json'), JSON.stringify({ model_type: 'qwen3_5' }));
        writeFileSync(join(dir, weight), 'q4-weights');
        writeFileSync(join(dir, 'clair_head_config.json'), '{}');
        writeFileSync(join(dir, 'clair_head.safetensors'), 'head');
        writeFileSync(
          join(dir, DOWNLOAD_COMPLETE_MARKER),
          JSON.stringify({
            repo,
            revision: shaOld,
            assetsRepo,
            assetsRevision: shaOld,
            completedAt: '2026-12-13T00:00:00.000Z',
            files: ['config.json', weight, 'clair_head_config.json', 'clair_head.safetensors'],
          }),
        );
      }

      const darwinItems = catalogWithState(modelsDir, 'darwin');
      const remotes = new Map<string, string | null>([
        ['Brooooooklyn/Clef-2-GGUF', shaOld],
        ['Brooooooklyn/Clairic-Flash-GGUF', shaOld],
        ['Brooooooklyn/Clairic-GGUF', shaOld],
        // Even if only the tokenizer assetsRepo advances, retired Q4 installs must never trigger a Q6 Update.
        ['Cloudflare/clairic-flash', shaNew],
        ['Cloudflare/clairic', shaNew],
      ]);

      for (const [label, expectedSlug] of [
        ['Clef-2 (35B-A3B)', 'clef-2-gguf-ud-q6_k'],
        ['Clairic Flash (9B)', 'clairic-flash-gguf-ud-q6_k'],
        ['Clairic (27B)', 'clairic-gguf-ud-q6_k'],
      ] as const) {
        const build = darwinItems.find((item) => item.label === label)!.builds[0]!;
        expect(build.id, label).toBe('UD-Q6_K');
        expect(build.slug, label).toBe(expectedSlug);
        expect(build.present, `${label} present`).toBe(false);
        expect(build.installed, `${label} installed`).toBe(false);
        expect(build.heldBy, `${label} heldBy`).toBeNull();
        expect(build.blockedByForeignDir, `${label} blocked`).toBe(false);
        expect(hasUpdate(build, remotes), `${label} hasUpdate`).toBe(false);
      }

      // 3. A retired UD-Q4_K_XL weight placed directly at the UD-Q6_K slug is flagged as heldBy and never spoofed.
      const hijacked = join(modelsDir, 'clairic-gguf-ud-q6_k');
      mkdirSync(hijacked, { recursive: true });
      writeFileSync(join(hijacked, 'config.json'), JSON.stringify({ model_type: 'qwen3_5' }));
      writeFileSync(join(hijacked, 'Clairic-UD-Q4_K_XL.gguf'), 'q4-weights');
      writeFileSync(join(hijacked, 'clair_head_config.json'), '{}');
      writeFileSync(join(hijacked, 'clair_head.safetensors'), 'head');
      const hijackedBuild = catalogWithState(modelsDir, 'darwin').find((item) => item.label === 'Clairic (27B)')!
        .builds[0]!;
      expect(hijackedBuild.present).toBe(false);
      expect(hijackedBuild.installed).toBe(false);
      expect(hijackedBuild.heldBy).toBe('UD-Q4_K_XL');
      expect(heldByOtherBuild(modelsDir, 'clairic-gguf-ud-q6_k', 'darwin')).toBe('UD-Q4_K_XL');

      // 4. A different checkpoint (with a CLI download marker from another repo) at `clef-2-gguf-ud-q6_k`
      // must keep strict multi-quant protection (`heldBy: 'another model'`), never appearing installed or updatable.
      const foreignClef2 = join(modelsDir, 'clef-2-gguf-ud-q6_k');
      mkdirSync(foreignClef2, { recursive: true });
      writeFileSync(join(foreignClef2, 'config.json'), JSON.stringify({ model_type: 'qwen3' }));
      writeFileSync(join(foreignClef2, 'model.safetensors'), 'other-weights');
      writeFileSync(
        join(foreignClef2, DOWNLOAD_COMPLETE_MARKER),
        JSON.stringify({
          repo: 'someone/other-model',
          revision: shaOld,
          completedAt: '2026-12-13T00:00:00.000Z',
          files: ['config.json', 'model.safetensors'],
          scope: 'full',
        }),
      );
      const foreignClef2Build = catalogWithState(modelsDir, 'darwin').find((item) => item.label === 'Clef-2 (35B-A3B)')!
        .builds[0]!;
      expect(foreignClef2Build.present).toBe(false);
      expect(foreignClef2Build.installed).toBe(false);
      expect(foreignClef2Build.heldBy).toBe('another model');
      expect(heldByOtherBuild(modelsDir, 'clef-2-gguf-ud-q6_k', 'darwin')).toBe('another model');
      expect(catalogActionState(foreignClef2Build, { job: undefined, updateAvailable: true })).toBe('held');
      expect(hasUpdate(foreignClef2Build, new Map([['Brooooooklyn/Clef-2-GGUF', shaNew]]))).toBe(false);
    } finally {
      rmSync(modelsDir, { recursive: true, force: true });
    }
  });

  it('promotes Muse-Glimmer-1.5-30B NVFP4 on Spark with its win32/linux-only NVFP4 assistant companion', () => {
    const modelsDir = mkdtempSync(join(tmpdir(), 'mlx-dashboard-muse15-'));
    try {
      const GIB = 2 ** 30;
      const darwinItems = catalogWithState(modelsDir, 'darwin');
      const darwinMuse = darwinItems.find((item) => item.label === 'Muse-Glimmer-1.5-30B')!;
      expect(darwinMuse.builds.map((b) => [b.id, b.slug])).toEqual([['UD-Q4_K_XL', 'muse-glimmer-1.5-30b-gguf']]);
      expect(darwinMuse.draft).toBeUndefined();

      for (const [platform, sparkGpu] of [
        ['win32', { backend: 'cuda', totalMemoryBytes: 102 * GIB, isUnifiedMemory: true }],
        ['linux', { backend: 'cuda', totalMemoryBytes: 128 * GIB, isUnifiedMemory: true }],
      ] as const) {
        const items = catalogWithState(modelsDir, platform);
        const muse = items.find((item) => item.label === 'Muse-Glimmer-1.5-30B')!;
        expect(
          muse.builds.map((b) => [b.id, b.slug, b.preferOnUnifiedCuda]),
          platform,
        ).toEqual([
          ['UD-Q4_K_XL', 'muse-glimmer-1.5-30b-gguf', undefined],
          ['NVFP4', 'muse-glimmer-1.5-30b-nvfp4', true],
        ]);
        expect(muse.draft, platform).toMatchObject({
          label: 'Muse-Glimmer-1.5-30B NVFP4 Assistant',
          hfRepo: 'meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant',
          sizeGb: 1.74,
          autoInstall: true,
          slug: 'muse-glimmer-1.5-30b-nvfp4-assistant',
          present: false,
          installed: false,
        });

        const sparkMuse = catalogItemForHost(muse, {
          totalMemBytes: 128 * GIB,
          diskFreeBytes: null,
          platform,
          gpu: sparkGpu,
        });
        expect(
          sparkMuse?.builds.map((b) => b.id),
          `${platform} spark build order`,
        ).toEqual(['NVFP4', 'UD-Q4_K_XL']);
        expect(onboardingBuild(sparkMuse!, []).id, `${platform} spark onboarding build`).toBe('NVFP4');

        const discreteMuse = catalogItemForHost(muse, {
          totalMemBytes: 128 * GIB,
          diskFreeBytes: null,
          platform,
          gpu: { backend: 'cuda', totalMemoryBytes: 24 * GIB, isUnifiedMemory: false },
        });
        expect(
          discreteMuse?.builds.map((b) => b.id),
          `${platform} discrete build order`,
        ).toEqual(['UD-Q4_K_XL', 'NVFP4']);
      }

      // Installing the canonical NVFP4 assistant marks draft present + installed on win32/linux.
      const draftDir = join(modelsDir, 'muse-glimmer-1.5-30b-nvfp4-assistant');
      mkdirSync(draftDir, { recursive: true });
      writeFileSync(join(draftDir, 'config.json'), JSON.stringify({ architectures: ['DFlash2DraftModel'] }));
      writeFileSync(join(draftDir, 'model.safetensors'), 'nvfp4-draft');
      writeFileSync(
        join(draftDir, DOWNLOAD_COMPLETE_MARKER),
        JSON.stringify({
          repo: 'meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant',
          revision: '12345678',
          completedAt: '2026-12-24T00:00:00.000Z',
          files: ['config.json', 'model.safetensors'],
        }),
      );
      const after = catalogWithState(modelsDir, 'win32').find((item) => item.label === 'Muse-Glimmer-1.5-30B')!;
      expect(after.draft?.present).toBe(true);
      expect(after.draft?.installed).toBe(true);
      expect(after.draft?.localRevision).toBe('12345678');
    } finally {
      rmSync(modelsDir, { recursive: true, force: true });
    }
  });
});
