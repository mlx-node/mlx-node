import { describe, expect, it } from 'vite-plus/test';

import { healthChecks, type HealthCheck } from '../ui/src/lib/health-checks.js';
import type { ModelsResponse } from '../ui/src/lib/types.js';
import {
  busyTotals,
  cacheResponse,
  cacheStateTier,
  coldTierHealth,
  GIB,
  governor,
  live,
  process,
  totals,
} from './helpers/observability-fixtures.js';

function row(checks: HealthCheck[], key: HealthCheck['key']): Pick<HealthCheck, 'tone' | 'text'> {
  const found = checks.find((check) => check.key === key);
  if (found === undefined) throw new Error(`no ${key} row`);
  return { tone: found.tone, text: found.text };
}

const NONE = { live: undefined, totals: undefined, cache: undefined, models: undefined };

function models(count: number, warnings: string[] = []): ModelsResponse {
  return {
    models: Array.from({ length: count }, (_, i) => ({
      name: `m${String(i)}`,
      path: `/models/m${String(i)}`,
      modelType: 'qwen3',
      quant: null,
      contextWindow: null,
      sizeBytes: 1,
      fileCount: 1,
      servedIds: [],
      located: null,
      link: false,
    })),
    warnings,
    dir: '/models',
  };
}

describe('healthChecks', () => {
  it('always gives five rows in a fixed order with their links', () => {
    const checks = healthChecks(NONE);
    expect(checks.map((check) => check.key)).toEqual(['engine', 'memory', 'turns', 'cache', 'models']);
    expect(checks.map((check) => check.to)).toEqual([
      '/engine',
      '/engine',
      '/metrics?tab=failures&range=24h',
      '/cache',
      '/models',
    ]);
    expect(checks.map((check) => check.text)).toEqual(['Unknown', '—', '—', '—', '—']);
  });

  it('reads the engine status first match wins', () => {
    const cases: Array<[Parameters<typeof live>[0], HealthCheck['tone'], string]> = [
      [{ status: 'untrusted' }, 'danger', 'Output not trustworthy'],
      [{ status: 'failed' }, 'danger', 'Failed'],
      [{ status: 'unresponsive' }, 'warning', 'Not responding'],
      [{ status: 'restarting' }, 'warning', 'Restarting'],
      [{ status: 'starting' }, 'warning', 'Starting'],
      [{ status: 'loading' }, 'neutral', 'Loading a model'],
      [{ status: 'running' }, 'success', 'Running'],
      [{ status: 'stopped' }, 'neutral', 'Stopped'],
    ];
    for (const [overrides, tone, text] of cases) {
      expect(row(healthChecks({ ...NONE, live: live(overrides) }), 'engine')).toEqual({ tone, text });
    }
  });

  it('grades memory against the wired limit of running processes', () => {
    const at = (active: number, wiredLimit: number) =>
      row(
        healthChecks({
          ...NONE,
          live: live({ processes: [process({ mem: { active, peak: active, cache: 0, wiredLimit, rss: 0 } })] }),
        }),
        'memory',
      );
    expect(at(10 * GIB, 100 * GIB)).toEqual({ tone: 'success', text: '10% of the wired limit' });
    expect(at(80 * GIB, 100 * GIB)).toEqual({ tone: 'warning', text: '80% of the wired limit' });
    expect(at(95 * GIB, 100 * GIB)).toEqual({ tone: 'danger', text: '95% of the wired limit' });
    expect(at(4 * GIB, 0)).toEqual({ tone: 'neutral', text: '4.0 GB in use, limit unknown' });
    expect(
      row(healthChecks({ ...NONE, live: live({ processes: [process({ status: 'unresponsive' })] }) }), 'memory'),
    ).toEqual({
      tone: 'neutral',
      text: '—',
    });
  });

  it('degrades memory health when the governor reports pressure, refused cache saves, or Metal OOM', () => {
    const withGov = (
      gov: Parameters<typeof governor>[0],
      mem: { active?: number; wiredLimit?: number } = {},
    ): Pick<HealthCheck, 'tone' | 'text'> =>
      row(
        healthChecks({
          ...NONE,
          live: live({
            processes: [
              process({
                mem: {
                  active: mem.active ?? 10 * GIB,
                  peak: mem.active ?? 10 * GIB,
                  cache: 0,
                  wiredLimit: mem.wiredLimit ?? 100 * GIB,
                  rss: 0,
                },
                governor: governor(gov),
              }),
            ],
          }),
        }),
        'memory',
      );

    // Healthy governor falls through to normal wired-limit grading.
    expect(withGov({})).toEqual({ tone: 'success', text: '10% of the wired limit' });
    // Warning pressure / !growthAllowed -> warning.
    expect(withGov({ hostPressure: 'warning', hostSpareBytes: 2 * GIB })).toEqual({
      tone: 'warning',
      text: 'Host memory tight (2.0 GB spare)',
    });
    expect(withGov({ growthAllowed: false, hostSpareBytes: null })).toEqual({
      tone: 'warning',
      text: 'Host memory pressure high',
    });
    // Refused prefix cache saves -> warning.
    expect(withGov({ publicationsRefused: 3 })).toEqual({
      tone: 'warning',
      text: '3 prefix cache saves blocked',
    });
    expect(withGov({ publicationsRefused: 1 })).toEqual({
      tone: 'warning',
      text: '1 prefix cache save blocked',
    });
    // Wired-limit danger (>= 95%) outranks governor warning.
    expect(withGov({ publicationsRefused: 2 }, { active: 96 * GIB, wiredLimit: 100 * GIB })).toEqual({
      tone: 'danger',
      text: '96% of the wired limit',
    });
    // Critical live pressure -> danger even with low wired-limit share.
    expect(withGov({ pressure: 'critical', hostSpareBytes: 512 * 1024 * 1024 })).toEqual({
      tone: 'danger',
      text: 'Critical host memory (512 MB spare)',
    });
    expect(withGov({ hostPressure: 'critical', hostSpareBytes: null })).toEqual({
      tone: 'danger',
      text: 'Critical host memory pressure',
    });
    expect(withGov({ pressure: 'critical', metalOutOfMemory: 1 })).toEqual({
      tone: 'danger',
      text: 'Critical memory pressure (1 Metal OOM)',
    });
    expect(withGov({ hostPressure: 'critical', metalOutOfMemory: 2 })).toEqual({
      tone: 'danger',
      text: 'Critical memory pressure (2 Metal OOMs)',
    });
    // Historical Metal OOM after recovery to normal pressure -> warning (not danger).
    expect(
      withGov({
        pressure: 'normal',
        hostPressure: 'normal',
        growthAllowed: true,
        publicationsRefused: 0,
        metalOutOfMemory: 2,
      }),
    ).toEqual({
      tone: 'warning',
      text: 'Recovered from 2 Metal OOMs in this run',
    });
    expect(withGov({ metalOutOfMemory: 1 })).toEqual({
      tone: 'warning',
      text: 'Recovered from 1 Metal OOM in this run',
    });
    // Wired-limit danger (>= 95%) outranks recovered Metal OOM warning.
    expect(withGov({ metalOutOfMemory: 2 }, { active: 96 * GIB, wiredLimit: 100 * GIB })).toEqual({
      tone: 'danger',
      text: '96% of the wired limit',
    });
    // Multi-process: historical OOM on a recovered process is not attributed to another critical process.
    expect(
      row(
        healthChecks({
          ...NONE,
          live: live({
            processes: [
              process({
                pid: 812,
                mem: { active: 10 * GIB, peak: 10 * GIB, cache: 0, wiredLimit: 100 * GIB, rss: 0 },
                governor: governor({ pressure: 'critical', hostSpareBytes: 512 * 1024 * 1024, metalOutOfMemory: 0 }),
              }),
              process({
                pid: 813,
                mem: { active: 10 * GIB, peak: 10 * GIB, cache: 0, wiredLimit: 100 * GIB, rss: 0 },
                governor: governor({ pressure: 'normal', hostSpareBytes: 18 * GIB, metalOutOfMemory: 2 }),
              }),
            ],
          }),
        }),
        'memory',
      ),
    ).toEqual({
      tone: 'danger',
      text: 'Critical host memory (512 MB spare)',
    });
  });

  it('grades failures over the last 24 hours', () => {
    const turns = (overrides: Parameters<typeof totals>[0]) =>
      row(healthChecks({ ...NONE, totals: totals(overrides) }), 'turns');
    expect(turns({ turns: 0 })).toEqual({ tone: 'neutral', text: 'None in 24 hours' });
    expect(turns({ turns: 10, ok: 10 })).toEqual({ tone: 'success', text: 'No failures in 24 hours' });
    expect(turns({ turns: 100, error: 3 })).toEqual({ tone: 'warning', text: '3 of 100 failed' });
    expect(turns({ turns: 100, error: 5 })).toEqual({ tone: 'danger', text: '5 of 100 failed' });
    expect(row(healthChecks({ ...NONE, totals: busyTotals() }), 'turns').tone).toBe('warning');
  });

  it('reads the disk cache faults across paged and model state tiers and never warns on a full quota', () => {
    const base = cacheResponse();
    const cache = (health: Partial<typeof base.health>, extra: Partial<typeof base> = {}) =>
      row(healthChecks({ ...NONE, cache: { ...base, ...extra, health: { ...base.health, ...health } } }), 'cache');
    expect(healthChecks({ ...NONE, cache: base }).find((item) => item.key === 'cache')?.label).toBe('Disk cache');
    expect(cache({ writeErrorsTotal: 1, corruptions: 1 })).toEqual({ tone: 'danger', text: 'Refusing writes' });
    expect(cache({ corruptionsTotal: 2 })).toEqual({ tone: 'danger', text: 'Corruption seen' });
    expect(cache({ queueDropsTotal: 4 })).toEqual({ tone: 'warning', text: 'Dropped writes' });
    expect(cache({}, { disk: { ...base.disk, entryCount: 0, sidecarCount: 0 }, trend: [] })).toEqual({
      tone: 'neutral',
      text: 'Empty',
    });
    expect(cache({}, { disk: { ...base.disk, totalBytes: base.disk.quotaBytes } })).toEqual({
      tone: 'success',
      text: 'Healthy',
    });

    // Empty paged cache + live model state tier reports Healthy and surfaces state-tier faults.
    const emptyPaged = {
      ...base,
      disk: { ...base.disk, exists: false, entryCount: 0, sidecarCount: 0, totalBytes: 0, sidecarBytes: 0 },
      trend: [],
      health: coldTierHealth(),
    };
    expect(row(healthChecks({ ...NONE, cache: { ...emptyPaged, stateTiers: [cacheStateTier()] } }), 'cache')).toEqual({
      tone: 'success',
      text: 'Healthy',
    });
    expect(
      row(
        healthChecks({
          ...NONE,
          cache: {
            ...emptyPaged,
            stateTiers: [cacheStateTier({ health: coldTierHealth({ writeErrorsTotal: 1 }) })],
          },
        }),
        'cache',
      ),
    ).toEqual({ tone: 'danger', text: 'Refusing writes' });
    expect(
      row(
        healthChecks({
          ...NONE,
          cache: {
            ...emptyPaged,
            stateTiers: [cacheStateTier({ health: coldTierHealth({ corruptionsTotal: 1 }) })],
          },
        }),
        'cache',
      ),
    ).toEqual({ tone: 'danger', text: 'Corruption seen' });
    expect(
      row(
        healthChecks({
          ...NONE,
          cache: {
            ...emptyPaged,
            stateTiers: [cacheStateTier({ health: coldTierHealth({ queueDropsTotal: 3 }) })],
          },
        }),
        'cache',
      ),
    ).toEqual({ tone: 'warning', text: 'Dropped writes' });

    // Rootless faults (cold_root IS NULL after a write error disabled persistence) surface on Overview.
    expect(
      row(
        healthChecks({
          ...NONE,
          cache: {
            ...emptyPaged,
            stateTiers: [cacheStateTier()],
            scope: {
              ...emptyPaged.scope,
              unrootedFaults: {
                writeErrors: 1,
                writeErrorsTotal: 1,
                corruptions: 0,
                corruptionsTotal: 0,
                queueDrops: 0,
                queueDropsTotal: 0,
              },
            },
          },
        }),
        'cache',
      ),
    ).toEqual({ tone: 'danger', text: 'Refusing writes' });
    expect(
      row(
        healthChecks({
          ...NONE,
          cache: {
            ...emptyPaged,
            stateTiers: [cacheStateTier()],
            scope: {
              ...emptyPaged.scope,
              unrootedFaults: {
                writeErrors: 0,
                writeErrorsTotal: 0,
                corruptions: 1,
                corruptionsTotal: 1,
                queueDrops: 0,
                queueDropsTotal: 0,
              },
            },
          },
        }),
        'cache',
      ),
    ).toEqual({ tone: 'danger', text: 'Corruption seen' });
    expect(
      row(
        healthChecks({
          ...NONE,
          cache: {
            ...emptyPaged,
            stateTiers: [cacheStateTier()],
            scope: {
              ...emptyPaged.scope,
              unrootedFaults: {
                writeErrors: 0,
                writeErrorsTotal: 0,
                corruptions: 0,
                corruptionsTotal: 0,
                queueDrops: 2,
                queueDropsTotal: 2,
              },
            },
          },
        }),
        'cache',
      ),
    ).toEqual({ tone: 'warning', text: 'Dropped writes' });
  });

  it('counts installed models and unreadable folders', () => {
    expect(row(healthChecks({ ...NONE, models: models(0) }), 'models')).toEqual({
      tone: 'neutral',
      text: 'None installed',
    });
    expect(row(healthChecks({ ...NONE, models: models(2, ['bad']) }), 'models')).toEqual({
      tone: 'warning',
      text: '1 folder could not be read',
    });
    expect(row(healthChecks({ ...NONE, models: models(6) }), 'models')).toEqual({
      tone: 'success',
      text: '6 installed',
    });
  });
});
