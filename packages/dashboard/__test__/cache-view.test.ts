import { describe, expect, it } from 'vite-plus/test';

import {
  buildCacheInventory,
  combinedCacheSummary,
  resolveCacheScope,
  selectCacheView,
  stripTrailingSep,
} from '../ui/src/lib/cache-view.js';
import {
  cacheResponse,
  cacheStateTier,
  coldTierHealth,
  dayStart,
  GIB,
  MIB,
  prefixCacheResponse,
  prefixNamespace,
  prefixRoot,
  stateTierDisk,
} from './helpers/observability-fixtures.js';

const NS_A = '62132159fd8db5abdc14b7c0c211955d';
const NS_B = '3e5088fc2280a1b2c3d4e5f677c10b0f';
const STARTS = Array.from({ length: 30 }, (_, i) => dayStart(29 - i));

function emptyPagedCache(overrides: Parameters<typeof cacheResponse>[0] = {}) {
  const base = cacheResponse();
  return cacheResponse({
    disk: {
      ...base.disk,
      exists: false,
      entryCount: 0,
      sidecarCount: 0,
      totalBytes: 0,
      sidecarBytes: 0,
      oldestMtime: null,
      newestMtime: null,
      ageHistogram: base.disk.ageHistogram.map((bucket) => ({ ...bucket, count: 0, bytes: 0 })),
    },
    trend: [],
    health: coldTierHealth(),
    ...overrides,
  });
}

describe('cache-view helpers', () => {
  it('strips trailing path separators without breaking root paths or POSIX backslashes', () => {
    expect(stripTrailingSep('/tmp/prefix-cache/')).toBe('/tmp/prefix-cache');
    expect(stripTrailingSep('/tmp/prefix-cache///')).toBe('/tmp/prefix-cache');
    expect(stripTrailingSep('/')).toBe('/');
    expect(stripTrailingSep('/tmp/cache\\')).toBe('/tmp/cache\\');
    expect(stripTrailingSep('/tmp/cache\\/')).toBe('/tmp/cache\\');
    expect(stripTrailingSep('C:\\cache\\')).toBe('C:\\cache');
    expect(stripTrailingSep('C:\\')).toBe('C:\\');
  });

  it('joins stateTiers and prefix namespaces by exact canonical folder path', () => {
    const tier = cacheStateTier({
      namespace: NS_A,
      root: `/private/tmp/prefix-cache/${NS_A}`,
      model: 'Trace-Model',
      live: true,
    });
    const prefix = prefixCacheResponse({
      roots: [
        prefixRoot({
          root: '/tmp/prefix-cache',
          canonicalRoot: '/private/tmp/prefix-cache',
          namespaces: [
            prefixNamespace({
              namespace: NS_A,
              canonicalFolder: `/private/tmp/prefix-cache/${NS_A}`,
              model: 'Live-Model',
              lock: 'held',
              bytes: 10 * GIB,
              files: 436,
            }),
            prefixNamespace({
              namespace: NS_B,
              canonicalFolder: `/private/tmp/prefix-cache/${NS_B}`,
              model: null,
              lock: 'free',
              bytes: 6 * GIB,
              files: 120,
            }),
          ],
        }),
      ],
    });
    const cache = emptyPagedCache({ stateTiers: [tier] });
    const inv = buildCacheInventory(cache, prefix, STARTS);

    expect(inv.stateEntries).toHaveLength(2);
    expect(inv.entries).toHaveLength(3); // 2 state + 1 paged

    const liveEntry = inv.stateEntries.find((entry) => entry.namespace === NS_A)!;
    expect(liveEntry.id).toBe(`state:/private/tmp/prefix-cache/${NS_A}`);
    expect(liveEntry.model).toBe('Live-Model');
    expect(liveEntry.label).toBe('Live-Model');
    expect(liveEntry.lock).toBe('held');
    expect(liveEntry.live).toBe(true);
    expect(liveEntry.deletable).toBe(false);
    expect(liveEntry.bytes).toBe(32 * GIB); // prefers stateTier.disk.totalBytes when exists
    expect(liveEntry.objects).toBe(436); // 328 state + 108 segments
    expect(liveEntry.totals.hits).toBe(67_304);

    const idleEntry = inv.stateEntries.find((entry) => entry.namespace === NS_B)!;
    expect(idleEntry.id).toBe(`state:/private/tmp/prefix-cache/${NS_B}`);
    expect(idleEntry.model).toBeNull();
    expect(idleEntry.label).toBe(`${NS_B.slice(0, 8)}…${NS_B.slice(-8)}`);
    expect(idleEntry.lock).toBe('free');
    expect(idleEntry.live).toBe(false);
    expect(idleEntry.deletable).toBe(true);
    expect(idleEntry.bytes).toBe(6 * GIB);
    expect(idleEntry.objects).toBe(120);
    expect(idleEntry.totals.hits).toBe(0);
  });

  it('never merges POSIX folders /tmp/cache and /tmp/cache\\ sharing a namespace and keeps delete metadata separate', () => {
    const plainTier = cacheStateTier({
      namespace: NS_A,
      root: `/tmp/cache/${NS_A}`,
      model: 'Plain-Model',
      live: false,
      disk: stateTierDisk({ root: `/tmp/cache/${NS_A}`, totalBytes: 12 * GIB }),
    });
    const backslashTier = cacheStateTier({
      namespace: NS_A,
      root: `/tmp/cache\\/${NS_A}`,
      model: 'Backslash-Model',
      live: false,
      disk: stateTierDisk({ root: `/tmp/cache\\/${NS_A}`, totalBytes: 4 * GIB }),
    });

    // With server-provided canonicalFolder.
    const prefixWithCanonical = prefixCacheResponse({
      roots: [
        prefixRoot({
          root: '/tmp/cache',
          canonicalRoot: '/tmp/cache',
          namespaces: [
            prefixNamespace({
              namespace: NS_A,
              canonicalFolder: `/tmp/cache/${NS_A}`,
              lock: 'held',
              openedMs: 1_700_000_000_001,
            }),
          ],
        }),
        prefixRoot({
          root: '/tmp/cache\\',
          canonicalRoot: '/tmp/cache\\',
          isDefault: false,
          namespaces: [
            prefixNamespace({
              namespace: NS_A,
              canonicalFolder: `/tmp/cache\\/${NS_A}`,
              lock: 'free',
              openedMs: 1_700_000_000_002,
            }),
          ],
        }),
      ],
    });
    const inv = buildCacheInventory(
      emptyPagedCache({ stateTiers: [plainTier, backslashTier] }),
      prefixWithCanonical,
      STARTS,
    );
    expect(inv.stateEntries).toHaveLength(2);
    const plain = inv.stateEntries.find((entry) => entry.canonicalRoot === `/tmp/cache/${NS_A}`)!;
    const backslash = inv.stateEntries.find((entry) => entry.canonicalRoot === `/tmp/cache\\/${NS_A}`)!;
    expect(plain.parentRoot).toBe('/tmp/cache');
    expect(plain.openedMs).toBe(1_700_000_000_001);
    expect(plain.deletable).toBe(false);
    expect(backslash.parentRoot).toBe('/tmp/cache\\');
    expect(backslash.openedMs).toBe(1_700_000_000_002);
    expect(backslash.deletable).toBe(true);

    // Without canonicalFolder (fallback joinPath): /tmp/cache\ must still never collide with /tmp/cache.
    const prefixFallback = prefixCacheResponse({
      roots: [
        prefixRoot({
          root: '/tmp/cache\\',
          canonicalRoot: '/tmp/cache\\',
          isDefault: false,
          namespaces: [
            prefixNamespace({
              namespace: NS_A,
              lock: 'free',
              openedMs: 1_700_000_000_002,
            }),
          ],
        }),
      ],
    });
    const invFallback = buildCacheInventory(emptyPagedCache({ stateTiers: [plainTier] }), prefixFallback, STARTS);
    expect(invFallback.stateEntries).toHaveLength(2);
    const plainUnmatched = invFallback.stateEntries.find((entry) => entry.canonicalRoot === `/tmp/cache/${NS_A}`)!;
    const backslashOnly = invFallback.stateEntries.find((entry) => entry.canonicalRoot === `/tmp/cache\\/${NS_A}`)!;
    expect(plainUnmatched.parentRoot).toBeNull();
    expect(plainUnmatched.openedMs).toBeNull();
    expect(plainUnmatched.deletable).toBe(false);
    expect(backslashOnly.parentRoot).toBe('/tmp/cache\\');
    expect(backslashOnly.openedMs).toBe(1_700_000_000_002);
    expect(backslashOnly.deletable).toBe(true);
  });

  it('keeps state scope IDs stable across adding or replacing another root with the same namespace', () => {
    const tierVolA = cacheStateTier({
      namespace: NS_A,
      root: `/vol-a/prefix-cache/${NS_A}`,
      model: 'Model-Vol-A',
      disk: stateTierDisk({ root: `/vol-a/prefix-cache/${NS_A}` }),
    });
    const tierVolB = cacheStateTier({
      namespace: NS_A,
      root: `/vol-b/prefix-cache/${NS_A}`,
      model: 'Model-Vol-B',
      disk: stateTierDisk({ root: `/vol-b/prefix-cache/${NS_A}` }),
    });
    const selectedId = `state:/vol-a/prefix-cache/${NS_A}`;

    // Single root still gets the canonical folder scope ID, not bare state:<namespace>.
    const invOnlyA = buildCacheInventory(emptyPagedCache({ stateTiers: [tierVolA] }), prefixCacheResponse(), STARTS);
    expect(invOnlyA.stateEntries[0]!.id).toBe(selectedId);
    expect(resolveCacheScope(selectedId, invOnlyA.entries)).toBe(selectedId);
    expect(resolveCacheScope(`state:${NS_A}`, invOnlyA.entries)).toBe('all');

    // Adding a second root with the same namespace preserves the existing selection.
    const invBoth = buildCacheInventory(
      emptyPagedCache({ stateTiers: [tierVolA, tierVolB] }),
      prefixCacheResponse(),
      STARTS,
    );
    expect(resolveCacheScope(selectedId, invBoth.entries)).toBe(selectedId);
    const viewBoth = selectCacheView(
      selectedId,
      emptyPagedCache({ stateTiers: [tierVolA, tierVolB] }),
      invBoth,
      STARTS,
    );
    expect(viewBoth.selectedEntry?.canonicalRoot).toBe(`/vol-a/prefix-cache/${NS_A}`);

    // Replacing vol-a with vol-b drops cleanly to 'all' instead of silently binding to vol-b.
    const invOnlyB = buildCacheInventory(emptyPagedCache({ stateTiers: [tierVolB] }), prefixCacheResponse(), STARTS);
    expect(resolveCacheScope(selectedId, invOnlyB.entries)).toBe('all');
  });

  it('propagates stateTier.disk.complete === false into entry.complete and inventory.counting', () => {
    const partialTier = cacheStateTier({
      namespace: NS_A,
      root: `/tmp/prefix-cache/${NS_A}`,
      disk: stateTierDisk({
        root: `/tmp/prefix-cache/${NS_A}`,
        complete: false,
      }),
    });
    const prefix = prefixCacheResponse({
      counting: false,
      roots: [
        prefixRoot({
          root: '/tmp/prefix-cache',
          canonicalRoot: '/tmp/prefix-cache',
          namespaces: [
            prefixNamespace({
              namespace: NS_A,
              canonicalFolder: `/tmp/prefix-cache/${NS_A}`,
              complete: true,
            }),
          ],
        }),
      ],
    });
    const inv = buildCacheInventory(emptyPagedCache({ stateTiers: [partialTier] }), prefix, STARTS);
    expect(inv.counting).toBe(true);
    expect(inv.stateEntries[0]!.complete).toBe(false);
    const stateView = selectCacheView(
      `state:/tmp/prefix-cache/${NS_A}`,
      emptyPagedCache({ stateTiers: [partialTier] }),
      inv,
      STARTS,
    );
    expect(stateView.usageHint).toContain('(counting…)');
    expect(stateView.objectsHint).toContain('(counting…)');
  });

  it('marks readError tiers incomplete without keeping inventory.counting spinning', () => {
    const erroredTier = cacheStateTier({
      namespace: NS_A,
      root: `/tmp/prefix-cache/${NS_A}`,
      disk: stateTierDisk({
        root: `/tmp/prefix-cache/${NS_A}`,
        complete: false,
        readError: 'EACCES',
      }),
    });
    const prefix = prefixCacheResponse({
      counting: false,
      roots: [
        prefixRoot({
          root: '/tmp/prefix-cache',
          canonicalRoot: '/tmp/prefix-cache',
          namespaces: [
            prefixNamespace({
              namespace: NS_A,
              canonicalFolder: `/tmp/prefix-cache/${NS_A}`,
              complete: true,
            }),
          ],
        }),
      ],
    });
    const inv = buildCacheInventory(emptyPagedCache({ stateTiers: [erroredTier] }), prefix, STARTS);
    expect(inv.counting).toBe(false);
    expect(inv.stateEntries[0]!.complete).toBe(false);
    expect(inv.stateEntries[0]!.readError).toBe('EACCES');
    const stateView = selectCacheView(
      `state:/tmp/prefix-cache/${NS_A}`,
      emptyPagedCache({ stateTiers: [erroredTier] }),
      inv,
      STARTS,
    );
    expect(stateView.usageHint).toContain('could not read: EACCES');
    expect(stateView.usageHint).not.toContain('counting');
    expect(stateView.objectsHint).toContain('could not read: EACCES');
  });

  it('handles legacy /api/cache payloads omitting stateTiers, scope.stateTiers, and scope.unrootedFaults', () => {
    const base = cacheResponse();
    const legacyScope = { ...base.scope };
    delete legacyScope.stateTiers;
    delete legacyScope.unrootedFaults;
    const legacyCache = {
      ...base,
      scope: legacyScope,
    };
    delete legacyCache.stateTiers;

    const inv = buildCacheInventory(legacyCache, undefined, STARTS);
    expect(inv.stateEntries).toEqual([]);
    expect(inv.pagedEntry?.objects).toBe(138);
    expect(inv.counting).toBe(false);

    const all = selectCacheView('all', legacyCache, inv, STARTS);
    expect(all.totalBytes).toBe(300 * MIB);
    expect(all.objects).toBe(138);
    expect(all.excludedNotes).toEqual([]);

    const summary = combinedCacheSummary(legacyCache, STARTS)!;
    expect(summary.totalBytes).toBe(300 * MIB);
    expect(summary.objects).toBe(138);
    expect(summary.hits).toBe(16_189);
  });

  it('marks age data unavailable for prefix-only model caches and partial in All caches', () => {
    const base = cacheResponse();
    const legacyCache = { ...base };
    delete legacyCache.stateTiers;
    const prefix = prefixCacheResponse({
      roots: [
        prefixRoot({
          root: '/tmp/prefix-cache',
          canonicalRoot: '/tmp/prefix-cache',
          namespaces: [
            prefixNamespace({
              namespace: NS_A,
              canonicalFolder: `/tmp/prefix-cache/${NS_A}`,
              bytes: 12 * GIB,
              files: 628,
            }),
          ],
        }),
      ],
    });
    const inv = buildCacheInventory(legacyCache, prefix, STARTS);
    expect(inv.stateEntries[0]!.hasAgeData).toBe(false);

    const stateView = selectCacheView(`state:/tmp/prefix-cache/${NS_A}`, legacyCache, inv, STARTS);
    expect(stateView.objects).toBe(628);
    expect(stateView.ageDataStatus).toBe('unavailable');

    const allWithPaged = selectCacheView('all', legacyCache, inv, STARTS);
    expect(allWithPaged.ageDataStatus).toBe('partial');

    const emptyLegacy = emptyPagedCache();
    delete emptyLegacy.stateTiers;
    const emptyInv = buildCacheInventory(emptyLegacy, prefix, STARTS);
    const allWithoutPaged = selectCacheView('all', emptyLegacy, emptyInv, STARTS);
    expect(allWithoutPaged.ageDataStatus).toBe('unavailable');
  });

  it('disambiguates duplicate namespaces across multiple roots using full folder paths', () => {
    const tierDefault = cacheStateTier({
      namespace: NS_A,
      root: `/tmp/prefix-cache/${NS_A}`,
      model: 'Qwen4-Default',
      live: true,
    });
    const tierExtra = cacheStateTier({
      namespace: NS_A,
      root: `/Volumes/fast/prefix-cache/${NS_A}`,
      model: 'Qwen4-Fast',
      live: false,
      disk: stateTierDisk({
        root: `/Volumes/fast/prefix-cache/${NS_A}`,
        totalBytes: 8 * GIB,
        quotaBytes: 0,
        quotaSource: 'none',
      }),
    });
    const prefix = prefixCacheResponse({
      roots: [
        prefixRoot({
          root: '/tmp/prefix-cache',
          isDefault: true,
          namespaces: [prefixNamespace({ namespace: NS_A, model: 'Qwen4-Default', lock: 'held' })],
        }),
        prefixRoot({
          root: '/Volumes/fast/prefix-cache',
          isDefault: false,
          namespaces: [prefixNamespace({ namespace: NS_A, model: 'Qwen4-Fast', lock: 'free' })],
          engines: [{ pid: 4411, host: 'serve', limitBytes: null }],
        }),
      ],
    });
    const inv = buildCacheInventory(emptyPagedCache({ stateTiers: [tierDefault, tierExtra] }), prefix, STARTS);

    expect(inv.stateEntries).toHaveLength(2);
    expect(inv.stateEntries.map((e) => e.id).sort()).toEqual(
      [`state:/tmp/prefix-cache/${NS_A}`, `state:/Volumes/fast/prefix-cache/${NS_A}`].sort(),
    );
    const extra = inv.stateEntries.find((e) => !e.isDefaultRoot)!;
    expect(extra.engineNote).toBe('mlx serve engine, pid 4411');
    expect(resolveCacheScope(extra.id, inv.entries)).toBe(extra.id);
    expect(resolveCacheScope(`state:${NS_A}`, inv.entries)).toBe('all');
  });

  it('never merges two different folders sharing a namespace and never attaches delete metadata across folders', () => {
    const tierVolA = cacheStateTier({
      namespace: NS_A,
      root: `/vol-a/prefix-cache/${NS_A}`,
      model: 'Model-Vol-A',
      live: false,
      disk: stateTierDisk({
        root: `/vol-a/prefix-cache/${NS_A}`,
        totalBytes: 32 * GIB,
      }),
    });
    const prefixVolB = prefixCacheResponse({
      roots: [
        prefixRoot({
          root: '/vol-b/prefix-cache',
          canonicalRoot: '/vol-b/prefix-cache',
          namespaces: [
            prefixNamespace({
              namespace: NS_A,
              model: null,
              lock: 'free',
              openedMs: 1_700_000_000_000,
              bytes: 6 * GIB,
              files: 120,
            }),
          ],
        }),
      ],
    });
    const inv = buildCacheInventory(emptyPagedCache({ stateTiers: [tierVolA] }), prefixVolB, STARTS);

    expect(inv.stateEntries).toHaveLength(2);
    expect(inv.stateEntries.map((entry) => entry.id).sort()).toEqual(
      [`state:/vol-a/prefix-cache/${NS_A}`, `state:/vol-b/prefix-cache/${NS_A}`].sort(),
    );

    const volA = inv.stateEntries.find((entry) => entry.canonicalRoot === `/vol-a/prefix-cache/${NS_A}`)!;
    expect(volA.parentRoot).toBeNull();
    expect(volA.openedMs).toBeNull();
    expect(volA.deletable).toBe(false);
    expect(volA.lock).toBe('unknown');
    expect(volA.totals.hits).toBe(67_304);

    const volB = inv.stateEntries.find((entry) => entry.canonicalRoot === `/vol-b/prefix-cache/${NS_A}`)!;
    expect(volB.parentRoot).toBe('/vol-b/prefix-cache');
    expect(volB.openedMs).toBe(1_700_000_000_000);
    expect(volB.deletable).toBe(true);
    expect(volB.totals.hits).toBe(0);

    // Same guarantee when an older/stubbed prefix payload omits canonicalRoot.
    const stubPrefix = prefixCacheResponse({
      roots: [
        prefixRoot({
          root: '/vol-b/prefix-cache',
          namespaces: [prefixNamespace({ namespace: NS_A, lock: 'free', openedMs: 1_700_000_000_000 })],
        }),
      ],
    });
    const invStub = buildCacheInventory(emptyPagedCache({ stateTiers: [tierVolA] }), stubPrefix, STARTS);
    expect(invStub.stateEntries).toHaveLength(2);
    expect(invStub.stateEntries.find((entry) => entry.canonicalRoot === `/vol-a/prefix-cache/${NS_A}`)?.deletable).toBe(
      false,
    );
  });

  it('folds unrooted cold-tier faults into All caches and combinedCacheSummary but keeps single-cache scopes isolated', () => {
    const tier = cacheStateTier({
      namespace: NS_A,
      health: coldTierHealth({ enqueued: 20, writeErrors: 0, writeErrorsTotal: 0 }),
    });
    const base = emptyPagedCache();
    const cache = emptyPagedCache({
      stateTiers: [tier],
      scope: {
        ...base.scope,
        stateTiers: { turns: 10, hits: 67_304, misses: 0 },
        unrootedFaults: {
          writeErrors: 1,
          writeErrorsTotal: 2,
          corruptions: 0,
          corruptionsTotal: 0,
          queueDrops: 3,
          queueDropsTotal: 4,
        },
      },
    });
    const inv = buildCacheInventory(cache, prefixCacheResponse(), STARTS);

    const all = selectCacheView('all', cache, inv, STARTS);
    expect(all.health.writeErrors).toBe(1);
    expect(all.health.writeErrorsTotal).toBe(2);
    expect(all.health.queueDrops).toBe(3);
    expect(all.health.queueDropsTotal).toBe(4);

    const combined = combinedCacheSummary(cache, STARTS)!;
    expect(combined.health.writeErrors).toBe(1);
    expect(combined.health.writeErrorsTotal).toBe(2);
    expect(combined.health.queueDrops).toBe(3);
    expect(combined.health.queueDropsTotal).toBe(4);

    const pagedOnly = selectCacheView('paged', cache, inv, STARTS);
    expect(pagedOnly.health.writeErrors).toBe(0);
    expect(pagedOnly.health.writeErrorsTotal).toBe(0);

    const stateOnly = selectCacheView(`state:${tier.root}`, cache, inv, STARTS);
    expect(stateOnly.health.writeErrors).toBe(0);
    expect(stateOnly.health.writeErrorsTotal).toBe(0);
  });

  it('resolves valid scopes and falls back to all for unknown values', () => {
    const tier = cacheStateTier({ namespace: NS_A });
    const inv = buildCacheInventory(emptyPagedCache({ stateTiers: [tier] }), prefixCacheResponse(), STARTS);
    expect(resolveCacheScope(null, inv.entries)).toBe('all');
    expect(resolveCacheScope('', inv.entries)).toBe('all');
    expect(resolveCacheScope('paged', inv.entries)).toBe('paged');
    expect(resolveCacheScope(`state:${tier.root}`, inv.entries)).toBe(`state:${tier.root}`);
    expect(resolveCacheScope(`state:${NS_A}`, inv.entries)).toBe('all');
    expect(resolveCacheScope('state:missing', inv.entries)).toBe('all');
  });

  it('aggregates all caches honestly with zero false exclusion warnings for stateTiers', () => {
    const tier = cacheStateTier({
      namespace: NS_A,
      health: coldTierHealth({
        enqueued: 108,
        evictions: 3,
        corruptions: 1,
        corruptionsTotal: 2,
        queueDrops: 2,
        queueDropsTotal: 5,
      }),
    });
    const cache = cacheResponse({
      stateTiers: [tier],
      scope: {
        ...cacheResponse().scope,
        stateTiers: { turns: 50, hits: 67_304, misses: 0 },
        legacy: { turns: 0, hits: 0, misses: 0 },
        otherRoots: { turns: 0, hits: 0, misses: 0 },
        unattributed: { turns: 0, hits: 0, misses: 0 },
      },
      health: {
        ...cacheResponse().health,
        enqueued: 500,
        evictions: 4,
        corruptions: 0,
        corruptionsTotal: 1,
        queueDrops: 1,
        queueDropsTotal: 8,
      },
    });
    const inv = buildCacheInventory(cache, prefixCacheResponse(), STARTS);
    const all = selectCacheView('all', cache, inv, STARTS);

    expect(all.totalBytes).toBe(300 * MIB + 32 * GIB);
    expect(all.objects).toBe(138 + 436);
    expect(all.totals.hits).toBe(16_189 + 67_304);
    expect(all.totals.misses).toBe(49);
    // Honest quota: both paged and state have data -> 0 (never sums independent quotas).
    expect(all.quotaBytes).toBe(0);
    // Health: SUM deltas, MAX *Total.
    expect(all.health.enqueued).toBe(608);
    expect(all.health.evictions).toBe(7);
    expect(all.health.corruptions).toBe(1);
    expect(all.health.corruptionsTotal).toBe(2);
    expect(all.health.queueDrops).toBe(3);
    expect(all.health.queueDropsTotal).toBe(8);
    // stateTiers turns are counted in 'all', so zero exclusion warnings!
    expect(all.excludedNotes).toEqual([]);
    expect(all.canEvictByAge).toBe(true);
    expect(all.showSidecarHealth).toBe(true);
  });

  it('reports single state tier quota honestly and disables age eviction when paged cache is empty', () => {
    const tier = cacheStateTier({ namespace: NS_A });
    const cache = emptyPagedCache({
      stateTiers: [tier],
      scope: {
        ...emptyPagedCache().scope,
        stateTiers: { turns: 40, hits: 67_304, misses: 0 },
      },
    });
    const inv = buildCacheInventory(cache, prefixCacheResponse(), STARTS);
    const all = selectCacheView('all', cache, inv, STARTS);

    expect(all.totalBytes).toBe(32 * GIB);
    expect(all.quotaBytes).toBe(100 * GIB);
    expect(all.canEvictByAge).toBe(false);
    expect(all.showSidecarHealth).toBe(false);
    expect(all.excludedNotes).toEqual([]);

    const stateOnly = selectCacheView(`state:${tier.root}`, cache, inv, STARTS);
    expect(stateOnly.path).toBe(tier.root);
    expect(stateOnly.canEvictByAge).toBe(false);
    expect(stateOnly.showSidecarHealth).toBe(false);
    expect(stateOnly.totals.hits).toBe(67_304);

    const pagedOnly = selectCacheView('paged', cache, inv, STARTS);
    expect(pagedOnly.totalBytes).toBe(0);
    expect(pagedOnly.canEvictByAge).toBe(true);
    expect(pagedOnly.showSidecarHealth).toBe(true);
    expect(pagedOnly.modelStateLookups).toBe(67_304);
  });

  it('computes combinedCacheSummary consistently for Overview and health checks', () => {
    expect(combinedCacheSummary(undefined)).toBeNull();

    // Paged-only preserves paged quota.
    const pagedOnly = cacheResponse({ stateTiers: [] });
    const s1 = combinedCacheSummary(pagedOnly, STARTS)!;
    expect(s1.totalBytes).toBe(300 * MIB);
    expect(s1.objects).toBe(138);
    expect(s1.quotaBytes).toBe(1024 * MIB);
    expect(s1.hits).toBe(16_189);
    expect(s1.misses).toBe(49);

    // State-tier-only (paged empty) preserves the single state tier's quota.
    const stateOnly = emptyPagedCache({
      stateTiers: [
        cacheStateTier({
          trend: [
            { t: dayStart(45), hits: 500, misses: 500, bytesWritten: 0, bytesRestored: 0 },
            { t: dayStart(0), hits: 90, misses: 10, bytesWritten: 0, bytesRestored: 0 },
          ],
          health: coldTierHealth({ writeErrorsTotal: 2 }),
        }),
      ],
    });
    const s2Window = combinedCacheSummary(stateOnly, STARTS)!;
    expect(s2Window.totalBytes).toBe(32 * GIB);
    expect(s2Window.objects).toBe(436);
    expect(s2Window.quotaBytes).toBe(100 * GIB);
    expect(s2Window.hits).toBe(90);
    expect(s2Window.misses).toBe(10);
    expect(s2Window.health.writeErrorsTotal).toBe(2);

    const s2All = combinedCacheSummary(stateOnly)!;
    expect(s2All.hits).toBe(590);
    expect(s2All.misses).toBe(510);

    // Mixed paged + state reports 0 quota instead of misleading ratio.
    const mixed = cacheResponse({ stateTiers: [cacheStateTier()] });
    const s3 = combinedCacheSummary(mixed, STARTS)!;
    expect(s3.totalBytes).toBe(300 * MIB + 32 * GIB);
    expect(s3.quotaBytes).toBe(0);
  });

  it('excludes deleted non-live state tiers from inventory entries while preserving their telemetry in All caches', () => {
    const liveTier = cacheStateTier({
      namespace: NS_A,
      root: `/tmp/prefix-cache/${NS_A}`,
      model: 'Live-Model',
      live: true,
    });
    const deletedTier = cacheStateTier({
      namespace: NS_B,
      root: `/tmp/prefix-cache/${NS_B}`,
      model: 'Deleted-Model',
      live: false,
      disk: stateTierDisk({
        root: `/tmp/prefix-cache/${NS_B}`,
        exists: false,
        stateCount: 0,
        stateBytes: 0,
        segmentCount: 0,
        segmentBytes: 0,
        blockCount: 0,
        blockBytes: 0,
        totalBytes: 0,
        quotaBytes: 0,
        quotaSource: 'none',
        oldestMtime: null,
        newestMtime: null,
        ageHistogram: [
          { label: '<1d', count: 0, bytes: 0 },
          { label: '1-7d', count: 0, bytes: 0 },
          { label: '7-30d', count: 0, bytes: 0 },
          { label: '>30d', count: 0, bytes: 0 },
        ],
      }),
      trend: [{ t: dayStart(1), hits: 500, misses: 25, bytesWritten: 100 * MIB, bytesRestored: 200 * MIB }],
      health: coldTierHealth({ enqueued: 16, evictions: 2, writeErrors: 1, writeErrorsTotal: 3 }),
    });
    const prefix = prefixCacheResponse({
      roots: [
        prefixRoot({
          root: '/tmp/prefix-cache',
          canonicalRoot: '/tmp/prefix-cache',
          namespaces: [
            prefixNamespace({
              namespace: NS_A,
              canonicalFolder: `/tmp/prefix-cache/${NS_A}`,
              model: 'Live-Model',
              lock: 'held',
              bytes: 32 * GIB,
              files: 436,
            }),
          ],
        }),
      ],
    });

    const cache = emptyPagedCache({ stateTiers: [liveTier, deletedTier] });
    const inv = buildCacheInventory(cache, prefix, STARTS);

    expect(inv.stateEntries.map((entry) => entry.namespace)).toEqual([NS_A]);
    expect(inv.entries.some((entry) => entry.id === `state:/tmp/prefix-cache/${NS_B}`)).toBe(false);
    expect(inv.historicalStateTiers).toHaveLength(1);
    expect(inv.historicalStateTiers[0]!.namespace).toBe(NS_B);
    expect(resolveCacheScope(`state:/tmp/prefix-cache/${NS_B}`, inv.entries)).toBe('all');

    const all = selectCacheView('all', cache, inv, STARTS);
    expect(all.totalBytes).toBe(32 * GIB);
    expect(all.objects).toBe(436);
    expect(all.totals.hits).toBe(67_304 + 500);
    expect(all.totals.misses).toBe(25);
    expect(all.totals.bytesWritten).toBe(92_814_133_576 + 100 * MIB);
    expect(all.totals.bytesRestored).toBe(24_217_527_192 + 200 * MIB);
    expect(all.health.enqueued).toBe(108 + 16);
    expect(all.health.evictions).toBe(2);
    expect(all.health.writeErrors).toBe(1);
    expect(all.health.writeErrorsTotal).toBe(3);

    // When only deleted tiers had lookups, paged empty-state hint still knows about model-state lookups.
    const deletedOnlyCache = emptyPagedCache({ stateTiers: [deletedTier] });
    const deletedOnlyInv = buildCacheInventory(deletedOnlyCache, prefixCacheResponse(), STARTS);
    expect(deletedOnlyInv.stateEntries).toEqual([]);
    expect(deletedOnlyInv.historicalStateTiers).toHaveLength(1);
    const pagedView = selectCacheView('paged', deletedOnlyCache, deletedOnlyInv, STARTS);
    expect(pagedView.modelStateLookups).toBe(525);
  });

  it('falls back to prefix bytes and file counts and marks age data unavailable when stateTier.disk.readError is set', () => {
    const erroredTier = cacheStateTier({
      namespace: NS_A,
      root: `/tmp/prefix-cache/${NS_A}`,
      disk: stateTierDisk({
        root: `/tmp/prefix-cache/${NS_A}`,
        exists: true,
        complete: false,
        readError: 'EIO',
        stateCount: 0,
        stateBytes: 0,
        segmentCount: 0,
        segmentBytes: 0,
        blockCount: 0,
        blockBytes: 0,
        totalBytes: 0,
        ageHistogram: [
          { label: '<1d', count: 0, bytes: 0 },
          { label: '1-7d', count: 0, bytes: 0 },
          { label: '7-30d', count: 0, bytes: 0 },
          { label: '>30d', count: 0, bytes: 0 },
        ],
      }),
    });
    const prefix = prefixCacheResponse({
      roots: [
        prefixRoot({
          root: '/tmp/prefix-cache',
          canonicalRoot: '/tmp/prefix-cache',
          namespaces: [
            prefixNamespace({
              namespace: NS_A,
              canonicalFolder: `/tmp/prefix-cache/${NS_A}`,
              bytes: 12 * GIB,
              files: 628,
            }),
          ],
        }),
      ],
    });

    const emptyPaged = emptyPagedCache({ stateTiers: [erroredTier] });
    const inv = buildCacheInventory(emptyPaged, prefix, STARTS);
    const entry = inv.stateEntries[0]!;
    expect(entry.objects).toBe(628);
    expect(entry.bytes).toBe(12 * GIB);
    expect(entry.hasAgeData).toBe(false);
    expect(entry.readError).toBe('EIO');

    const stateView = selectCacheView(`state:/tmp/prefix-cache/${NS_A}`, emptyPaged, inv, STARTS);
    expect(stateView.objects).toBe(628);
    expect(stateView.totalBytes).toBe(12 * GIB);
    expect(stateView.ageDataStatus).toBe('unavailable');

    const allWithoutPaged = selectCacheView('all', emptyPaged, inv, STARTS);
    expect(allWithoutPaged.ageDataStatus).toBe('unavailable');

    const withPaged = cacheResponse({ stateTiers: [erroredTier] });
    const invWithPaged = buildCacheInventory(withPaged, prefix, STARTS);
    const allWithPaged = selectCacheView('all', withPaged, invWithPaged, STARTS);
    expect(allWithPaged.ageDataStatus).toBe('partial');
  });
});
