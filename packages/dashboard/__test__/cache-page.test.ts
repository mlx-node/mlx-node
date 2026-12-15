/**
 * @vitest-environment happy-dom
 */

import { act, createElement } from 'react';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import { WHOLE_PROMPT_CAPTURE_BLOCKS as SERVER_WHOLE_PROMPT_BLOCKS } from '../../server/src/host/persist-cache.js';
import type { ApiCall } from '../src/runtime.js';
import { WHOLE_PROMPT_CAPTURE_BLOCKS } from '../ui/src/lib/disk-cache.js';
import { toast } from '../ui/src/lib/toast.js';
import type { RuntimeLive } from '../ui/src/lib/types.js';
import { __setLiveRefetchMinMsForTests } from '../ui/src/lib/use-api.js';
import Cache from '../ui/src/pages/cache.js';
import {
  cacheDiskLimitResponse,
  cacheResponse,
  cacheStateTier,
  coldTierHealth,
  dayStart,
  GIB,
  live,
  MIB,
  prefixCacheResponse,
  prefixNamespace,
  prefixRoot,
  process,
  stateTierDisk,
} from './helpers/observability-fixtures.js';
import {
  byLabel,
  byRole,
  chartTable,
  deferred,
  renderPage,
  sequence,
  statValue,
  STUB_FAILURE,
  stubApi,
  stubError,
  waitFor,
  type RenderedPage,
  type StubbedApi,
} from './render.js';

const NS_LIVE = '62132159fd8db5abdc14b7c0c211955d';
const NS_IDLE = '3e5088fc2280a1b2c3d4e5f677c10b0f';

let mounted: RenderedPage | undefined;
let restoreApi: StubbedApi | undefined;

function cleanupMount(): void {
  mounted?.unmount();
  mounted = undefined;
  restoreApi?.();
  restoreApi = undefined;
}

afterEach(() => {
  vi.useRealTimers();
  __setLiveRefetchMinMsForTests(undefined);
  cleanupMount();
  vi.restoreAllMocks();
  document.body.innerHTML = '';
});

async function mountCache(
  routes: Record<string, unknown>,
  options: { url?: string; settledWhen?: string; onCall?: (call: ApiCall) => void } = {},
): Promise<RenderedPage> {
  restoreApi = stubApi(
    {
      '/cache/prefix': prefixCacheResponse(),
      '/cache/disk-limit': cacheDiskLimitResponse(),
      ...routes,
    },
    { onCall: options.onCall },
  );
  const settledWhen =
    options.settledWhen ?? (options.url?.includes('cache=paged') ? 'mlx-paged-v1' : 'Shared paged cache');
  mounted = await renderPage(
    createElement(MemoryRouter, { initialEntries: [options.url ?? '/cache'] }, createElement(Cache)),
    (text) => text.includes(settledWhen),
  );
  return mounted;
}

function click(element: Element | null | undefined): void {
  if (element === null || element === undefined) throw new Error('click: no element');
  act(() => {
    (element as HTMLElement).click();
  });
}

function buttonNamed(scope: ParentNode, name: string): HTMLButtonElement | null {
  return [...scope.querySelectorAll('button')].find((button) => (button.textContent ?? '').trim() === name) ?? null;
}

function dialog(): HTMLElement | null {
  const all = document.querySelectorAll<HTMLElement>('[role="dialog"]');
  return all.length === 0 ? null : all[all.length - 1];
}

function setInputValue(input: HTMLInputElement, value: string): void {
  act(() => {
    Reflect.set(HTMLInputElement.prototype, 'value', value, input);
    input.dispatchEvent(new Event('input', { bubbles: true }));
    input.dispatchEvent(new Event('change', { bubbles: true }));
  });
}

/** The `[kept, would be evicted]` cells per age bucket (paged scope). */
function ageRows(page: RenderedPage): string[][] {
  return chartTable(page.container, 'Objects by age').map((row) => row.slice(1, 3));
}

/** Push a snapshot until the disk cache line shows `state` (the watch opens a few turns after mount). */
async function pushLive(page: RenderedPage, snapshot: RuntimeLive, state: string): Promise<HTMLElement | null> {
  await waitFor(() => {
    act(() => restoreApi?.emitLive({ type: 'runtime', snapshot }));
    return page.container.querySelector(`[data-disk-cache="${state}"]`) !== null;
  }, 2000);
  return page.container.querySelector<HTMLElement>(`[data-disk-cache="${state}"]`);
}

function emptyPagedWithStateTiers() {
  const base = cacheResponse();
  const liveTier = cacheStateTier({ namespace: NS_LIVE, model: 'Qwen4-35B-A3B-UD-Q6_K', live: true });
  const idleTier = cacheStateTier({
    namespace: NS_IDLE,
    root: `/tmp/prefix-cache/${NS_IDLE}`,
    model: 'Qwen3.5-27B-4bit',
    live: false,
    disk: stateTierDisk({
      root: `/tmp/prefix-cache/${NS_IDLE}`,
      stateCount: 12,
      stateBytes: 2 * GIB,
      segmentCount: 4,
      segmentBytes: 4 * GIB,
      totalBytes: 6 * GIB,
      quotaBytes: 0,
      quotaSource: 'none',
      ageHistogram: [
        { label: '<1d', count: 0, bytes: 0 },
        { label: '1-7d', count: 10, bytes: 4 * GIB },
        { label: '7-30d', count: 6, bytes: 2 * GIB },
        { label: '>30d', count: 0, bytes: 0 },
      ],
    }),
    trend: [{ t: dayStart(1), hits: 500, misses: 10, bytesWritten: 100 * MIB, bytesRestored: 200 * MIB }],
    health: coldTierHealth({ enqueued: 16, evictions: 2 }),
  });
  return {
    cache: cacheResponse({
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
      scope: {
        ...base.scope,
        stateTiers: { turns: 85, hits: 67_804, misses: 10 },
      },
      health: coldTierHealth(),
      stateTiers: [liveTier, idleTier],
    }),
    prefix: prefixCacheResponse({
      roots: [
        prefixRoot({
          namespaces: [
            prefixNamespace({
              namespace: NS_LIVE,
              model: 'Qwen4-35B-A3B-UD-Q6_K',
              lock: 'held',
              bytes: 32 * GIB,
              files: 436,
            }),
            prefixNamespace({ namespace: NS_IDLE, model: 'Qwen3.5-27B-4bit', lock: 'free', bytes: 6 * GIB, files: 16 }),
          ],
        }),
      ],
    }),
  };
}

describe('Cache page disk cache line', () => {
  const turns = 'Last 30 days, all cache folders: 412 turns with it on, 3 off';

  it('says the switch of the running engine, the most one turn may capture, and the turns that ran with the tier on and off', async () => {
    const page = await mountCache({
      '/cache': cacheResponse({ scope: { ...cacheResponse().scope, enabledTurns: 412, disabledTurns: 3 } }),
    });
    const on = await pushLive(page, live(), 'on');
    expect(on?.textContent).toBe(`Disk cache:On·Per turn: up to the whole prompt, 10.0 s cap·${turns}`);
    const native = await pushLive(
      page,
      live({ processes: [process({ pid: 900, coldCapture: { blocks: 128, ms: 250 } })] }),
      'on',
    );
    await waitFor(() => (native?.textContent ?? '').includes('Per turn: up to 128 prefix blocks, 250 ms cap'));
    const off = await pushLive(
      page,
      live({ processes: [process({ persistPagedCache: false, coldCapture: null })] }),
      'off',
    );
    expect(off?.textContent).toBe(`Disk cache:Off·${turns}`);
    const older = await pushLive(
      page,
      live({ processes: [process({ persistPagedCache: null, coldCapture: null })] }),
      'unknown',
    );
    expect(older?.textContent).toBe(`Disk cache:Unknown(engine started before this field)·${turns}`);
    const none = await pushLive(page, live({ status: 'stopped', processes: [] }), 'no-engine');
    expect(none?.textContent).toContain('No engine(inference is not running)');
  });

  it('names the engine it reads when more than one runs', async () => {
    const page = await mountCache({
      '/cache': cacheResponse({ scope: { ...cacheResponse().scope, enabledTurns: 412, disabledTurns: 3 } }),
    });
    const two = live({
      processes: [
        process({ pid: 4242 }),
        process({ pid: 77, host: 'serve', persistPagedCache: false, coldCapture: null }),
      ],
    });
    const line = await pushLive(page, two, 'on');
    expect(line?.textContent).toBe(
      `Disk cache:On(Portato engine, pid 4242)·Per turn: up to the whole prompt, 10.0 s cap·${turns}`,
    );
  });

  it('puts each dot at the end of the item before it, so a wrapped line never starts with one', async () => {
    const page = await mountCache({
      '/cache': cacheResponse({ scope: { ...cacheResponse().scope, enabledTurns: 412, disabledTurns: 3 } }),
    });
    const items = (line: HTMLElement | null): string[] => [...(line?.children ?? [])].map((i) => i.textContent ?? '');
    const on = await pushLive(page, live(), 'on');
    expect(items(on)).toEqual(['Disk cache:', 'On·', 'Per turn: up to the whole prompt, 10.0 s cap·', turns]);
    const older = await pushLive(
      page,
      live({ processes: [process({ persistPagedCache: null, coldCapture: null })] }),
      'unknown',
    );
    expect(items(older)).toEqual(['Disk cache:', 'Unknown(engine started before this field)·', turns]);
  });

  it('reads the whole-prompt cap the server writes', () => {
    expect(WHOLE_PROMPT_CAPTURE_BLOCKS).toBe(SERVER_WHOLE_PROMPT_BLOCKS);
  });
});

describe('Cache page', () => {
  it('announces the eviction preview after a threshold change, not after a refetch', async () => {
    const grown = cacheResponse();
    grown.disk.ageHistogram = grown.disk.ageHistogram.map((bucket) => ({ ...bucket, count: bucket.count + 1 }));
    const page = await mountCache({ '/cache': sequence(cacheResponse(), grown) });
    const liveNodes = (): Element[] => [...page.container.querySelectorAll('[aria-live="polite"]')];
    expect(liveNodes().some((node) => (node.textContent ?? '').includes('would be removed'))).toBe(false);
    act(() => restoreApi?.emitLive({ type: 'data', version: 1, traces: true, runtime: false }));
    await waitFor(() => page.text().includes('10 objects · 50.0 MB would be removed'), 3000);
    expect(liveNodes().some((node) => (node.textContent ?? '').includes('would be removed'))).toBe(false);
    click(byRole(page.container, 'button', '1 day'));
    await waitFor(() =>
      liveNodes().some((node) => (node.textContent ?? '').includes('41 objects · 200 MB would be removed')),
    );
  });

  it('moves buckets between Kept and Would be evicted on the shared paged cache view', async () => {
    const page = await mountCache({ '/cache': cacheResponse() }, { url: '/cache?cache=paged' });
    expect(ageRows(page)).toEqual([
      ['100', '0'],
      ['30', '0'],
      ['0', '6'],
      ['0', '2'],
    ]);
    expect(page.text()).toContain('8 objects · 50.0 MB would be removed');
    click(byRole(page.container, 'button', '1 day'));
    await waitFor(() => page.text().includes('38 objects · 200 MB would be removed'));
    expect(ageRows(page)).toEqual([
      ['100', '0'],
      ['0', '30'],
      ['0', '6'],
      ['0', '2'],
    ]);
  });

  it('keeps an alarmed health hint on one cut line with its full text in the title', async () => {
    const base = cacheResponse();
    const page = await mountCache({
      '/cache': cacheResponse({ health: { ...base.health, queueDrops: 3, queueDropsTotal: 114 } }),
    });
    const tile = byRole(page.container, 'group', 'Queue drops');
    const hint = [...(tile?.querySelectorAll('[title]') ?? [])].find((node) =>
      (node.getAttribute('title') ?? '').startsWith('cumulative max 114'),
    );
    expect(hint?.textContent).toContain('Check');
    expect(hint?.className.split(' ')).not.toContain('flex-wrap');
    const text = hint?.querySelector('.truncate');
    expect(text?.textContent).toBe(hint?.getAttribute('title'));
  });

  it('switches the age chart to bytes', async () => {
    const page = await mountCache({ '/cache': cacheResponse() }, { url: '/cache?cache=paged' });
    click(byRole(page.container, 'button', 'Bytes'));
    await waitFor(() => page.text().includes('Prefix blocks and state sidecars · MB'));
    expect(chartTable(page.container, 'Objects by age')[1]!.slice(1, 3)).toEqual(['150', '0']);
  });

  it('prints no data, not 0 %, for a day without lookups in the hit-rate view', async () => {
    const page = await mountCache({ '/cache': cacheResponse() });
    click(byRole(page.container, 'button', 'Hit rate'));
    await waitFor(() => page.text().includes('Hits ÷ lookups per day'));
    const rows = chartTable(page.container, 'Cache hit rate per day');
    expect(rows).toHaveLength(30);
    expect(rows[0]![1]).toBe('no data');
    expect(rows[27]![1]).toBe('>99');
  });

  it('reads a hit rate with its percent sign once', async () => {
    const page = await mountCache({
      '/cache': cacheResponse({
        trend: [{ t: dayStart(0), hits: 91, misses: 9, bytesWritten: MIB, bytesRestored: MIB }],
      }),
    });
    click(byRole(page.container, 'button', 'Hit rate'));
    await waitFor(() => page.text().includes('Hits ÷ lookups per day'));
    const slider = byRole(page.container, 'figure', 'Cache hit rate per day')?.querySelector('[role="slider"]');
    const reading = slider?.getAttribute('aria-valuetext') ?? '';
    expect(reading).toContain(': 91%');
    expect(reading).not.toContain('%%');
    expect(reading).not.toContain('% %');
  });

  it('points an empty trend at the turns that ran with the disk cache off', async () => {
    const base = cacheResponse();
    const page = await mountCache({
      '/cache': { ...base, trend: [], scope: { ...base.scope, disabledTurns: 4 } },
    });
    expect(page.text()).toContain('No hits or misses recorded yet.');
    expect(page.text()).toContain('4 turns ran with the disk cache off, so nothing was looked up.');
  });

  it('keeps the confirm open with the error when the eviction fails', async () => {
    const page = await mountCache({ '/cache': sequence(cacheResponse(), STUB_FAILURE, cacheResponse()) });
    click(buttonNamed(page.container, 'Evict older'));
    await waitFor(() => dialog() !== null);
    expect(dialog()?.textContent).toContain('Evict old cache objects?');
    click(buttonNamed(dialog() as HTMLElement, 'Evict'));
    await waitFor(() =>
      (dialog()?.querySelector('[role="alert"]')?.textContent ?? '').includes('Failed to update cache'),
    );
    expect(dialog()).not.toBeNull();
  });

  it('toasts the result and reloads after a clear', async () => {
    const success = vi.spyOn(toast, 'success');
    const calls: string[] = [];
    const emptied = cacheResponse();
    emptied.disk = {
      ...emptied.disk,
      entryCount: 0,
      sidecarCount: 0,
      totalBytes: 0,
      sidecarBytes: 0,
      ageHistogram: emptied.disk.ageHistogram.map((bucket) => ({ ...bucket, count: 0, bytes: 0 })),
    };
    const page = await mountCache(
      { '/cache': sequence(cacheResponse(), { removed: 138, freedBytes: 300 * MIB }, emptied) },
      { onCall: (call) => calls.push(`${call.method} ${call.path}`) },
    );
    click(buttonNamed(page.container, 'Clear all'));
    await waitFor(() => dialog() !== null);
    expect(dialog()?.textContent).toContain('Removes all 138 objects');
    click(buttonNamed(dialog() as HTMLElement, 'Clear all'));
    await waitFor(() => success.mock.calls.length > 0, 2000);
    expect(success.mock.calls[0]![0]).toBe('Cleared shared paged cache');
    expect(success.mock.calls[0]![1]).toEqual({ description: '138 objects removed · 300 MB freed' });
    await waitFor(() => page.text().includes('Shared paged cache is empty.'));
    expect(calls.filter((call) => call.startsWith('GET /api/cache')).length).toBeGreaterThanOrEqual(2);
  });

  it('counts the tiles over the same 30 days as the chart footnotes', async () => {
    const page = await mountCache({
      '/cache': cacheResponse({
        trend: [
          { t: dayStart(45), hits: 50, misses: 50, bytesWritten: 100 * MIB, bytesRestored: 100 * MIB },
          { t: dayStart(0), hits: 3, misses: 1, bytesWritten: MIB, bytesRestored: 2 * MIB },
        ],
      }),
    });
    await waitFor(() => statValue(page.container, 'Bytes restored') !== '');
    expect(statValue(page.container, 'Bytes restored')).toBe('2.0 MB');
    expect(page.text()).toContain('1.0 MB written · 2.0 MB restored');
    expect(statValue(page.container, 'Hit rate')).toBe('75%');
    expect(page.text()).toContain('3 hits · 1 miss · all caches');
  });

  it('joins trend days onto the last 30 local days', async () => {
    const page = await mountCache({
      '/cache': cacheResponse({
        trend: [{ t: dayStart(0), hits: 3, misses: 1, bytesWritten: MIB, bytesRestored: 2 * MIB }],
      }),
    });
    const rows = chartTable(page.container, 'Cache hit / miss trend');
    expect(rows).toHaveLength(30);
    expect(rows[29]!.slice(1, 3)).toEqual(['3', '1']);
    expect(rows[0]!.slice(1, 3)).toEqual(['0', '0']);
  });
});

describe('Unified Cache page scopes and management', () => {
  it('shows combined totals in All caches without false exclusion warnings and keeps .coldseg out of eviction shading', async () => {
    const { cache, prefix } = emptyPagedWithStateTiers();
    const page = await mountCache({ '/cache': cache, '/cache/prefix': prefix });
    await waitFor(() => statValue(page.container, 'Usage') === '38.0 GB');
    expect(statValue(page.container, 'Objects')).toBe('452');
    expect(statValue(page.container, 'Hit rate')).toBe('>99%');
    expect(page.text()).not.toContain('Some turns are not counted here');
    // Paged cache is empty, so Manage cache shows the one-line status instead of disabled evict/clear buttons.
    expect(page.text()).toContain('Shared paged cache is empty.');
    expect(buttonNamed(page.container, 'Evict older')).toBeNull();
    // Sidecar tiles are hidden when paged is empty and no sidecars ran.
    expect(byRole(page.container, 'group', 'Sidecar captures')).toBeNull();
    // Objects by age uses a single series (no "Would be evicted" column).
    expect(chartTable(page.container, 'Objects by age')[0]).toHaveLength(2);
  });

  it('switches scope by clicking table rows, toggles back on re-click, and resets with Show all', async () => {
    const { cache, prefix } = emptyPagedWithStateTiers();
    const page = await mountCache({ '/cache': cache, '/cache/prefix': prefix });
    await waitFor(() => page.container.querySelector(`tr[data-namespace="${NS_LIVE}"]`) !== null);

    // Clicking the copy button inside the row does NOT select the row.
    const liveRow = page.container.querySelector(`tr[data-namespace="${NS_LIVE}"]`)!;
    click(byRole(liveRow, 'button', 'Copy cache folder'));
    expect(liveRow.getAttribute('data-selected')).toBeNull();

    // Clicking the row link selects the live model state cache.
    click(liveRow.querySelector('a[data-row-link]'));
    await waitFor(
      () => page.container.querySelector(`tr[data-namespace="${NS_LIVE}"]`)?.getAttribute('data-selected') === 'true',
    );
    expect(statValue(page.container, 'Usage')).toBe('32.0 GB');
    expect(page.text()).toContain(`/tmp/prefix-cache/${NS_LIVE}`);
    expect(byRole(page.container, 'group', 'Turns with disk cache off')).toBeNull();
    // In-use model cache disables Delete cache in Manage cache.
    const deleteBtn = buttonNamed(page.container, 'Delete cache');
    expect(deleteBtn?.getAttribute('aria-disabled')).toBe('true');

    // Clicking the selected row again returns to All caches.
    click(page.container.querySelector(`tr[data-namespace="${NS_LIVE}"] a[data-row-link]`));
    await waitFor(() => statValue(page.container, 'Usage') === '38.0 GB');
    expect(page.container.querySelector(`tr[data-namespace="${NS_LIVE}"]`)?.getAttribute('data-selected')).toBeNull();

    // Clicking idle row selects it and Show all resets back to All caches.
    click(page.container.querySelector(`tr[data-namespace="${NS_IDLE}"] a[data-row-link]`));
    await waitFor(() => statValue(page.container, 'Usage') === '6.0 GB');
    expect(buttonNamed(page.container, 'Delete cache')?.getAttribute('aria-disabled')).toBeNull();
    click(buttonNamed(page.container, 'Show all'));
    await waitFor(() => statValue(page.container, 'Usage') === '38.0 GB');

    // Opening the header Cache selector lists All caches, each model cache, and Shared paged cache.
    const trigger = byLabel(page.container, 'Cache');
    expect(trigger?.getAttribute('role')).toBe('combobox');
    act(() => {
      trigger?.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true }));
    });
    await waitFor(() => document.querySelectorAll('[role="option"]').length === 4);
    const options = [...document.querySelectorAll<HTMLElement>('[role="option"]')];
    expect(options.map((opt) => (opt.textContent ?? '').trim())).toEqual([
      'All caches',
      'Qwen4-35B-A3B-UD-Q6_K',
      'Qwen3.5-27B-4bit',
      'Shared paged cache',
    ]);
    click(options[1]);
    await waitFor(() => statValue(page.container, 'Usage') === '32.0 GB');
  });

  it('offers Show all caches when viewing an empty shared paged cache while model caches have lookups', async () => {
    const { cache, prefix } = emptyPagedWithStateTiers();
    const page = await mountCache({ '/cache': cache, '/cache/prefix': prefix }, { url: '/cache?cache=paged' });
    await waitFor(() => page.text().includes('Model state caches recorded 67.8K lookups'));
    const switchBtn = buttonNamed(page.container, 'Show all caches');
    expect(switchBtn).not.toBeNull();
    click(switchBtn);
    await waitFor(() => statValue(page.container, 'Usage') === '38.0 GB');
  });

  it('deletes an idle model state cache from Manage cache and returns to All caches', async () => {
    const success = vi.spyOn(toast, 'success');
    const { cache, prefix } = emptyPagedWithStateTiers();
    const afterCache = { ...cache, stateTiers: (cache.stateTiers ?? []).filter((t) => t.namespace !== NS_IDLE) };
    const afterPrefix = {
      ...prefix,
      roots: prefix.roots.map((root) => ({
        ...root,
        namespaces: root.namespaces.filter((ns) => ns.namespace !== NS_IDLE),
      })),
    };
    const page = await mountCache(
      {
        '/cache': sequence(cache, afterCache),
        '/cache/prefix': sequence(prefix, afterPrefix),
        [`DELETE /cache/prefix/${NS_IDLE}`]: {
          removed: 16,
          freedBytes: 6 * GIB,
          done: true,
          left: 0,
          directoryRemoved: true,
        },
      },
      {
        url: `/cache?cache=${encodeURIComponent(`state:/tmp/prefix-cache/${NS_IDLE}`)}`,
        settledWhen: `/tmp/prefix-cache/${NS_IDLE}`,
      },
    );
    await waitFor(() => buttonNamed(page.container, 'Delete cache')?.getAttribute('aria-disabled') === null);
    click(buttonNamed(page.container, 'Delete cache'));
    await waitFor(() => dialog() !== null);
    click(buttonNamed(dialog()!, 'Delete'));
    await waitFor(() => success.mock.calls.length > 0, 3000);
    await waitFor(() => statValue(page.container, 'Usage') === '32.0 GB');
    expect(page.container.querySelector(`tr[data-namespace="${NS_IDLE}"]`)).toBeNull();
  });

  it('reads, validates, discards, and saves the next-start disk limit', async () => {
    const success = vi.spyOn(toast, 'success');
    const calls: ApiCall[] = [];
    const page = await mountCache(
      {
        '/cache': cacheResponse(),
        'GET /cache/disk-limit': sequence(
          cacheDiskLimitResponse({ cacheDisk: 'auto' }),
          cacheDiskLimitResponse({ cacheDisk: '100G' }),
        ),
        'PUT /cache/disk-limit': sequence(
          stubError('E_BAD_REQUEST', 'Cache disk limit must be auto, 0 to turn it off, or a size such as 16G'),
          cacheDiskLimitResponse({ cacheDisk: '100G' }),
        ),
      },
      { onCall: (call) => calls.push(call) },
    );
    await waitFor(() => page.text().includes('Saved limit: auto'));
    const input = byLabel(page.container, 'Limit for the next engine start') as HTMLInputElement;
    expect(input.value).toBe('auto');
    expect(buttonNamed(page.container, 'Save limit')?.disabled).toBe(true);

    // Typing enables Save limit and shows Discard; Discard reverts.
    setInputValue(input, '50G');
    await waitFor(() => buttonNamed(page.container, 'Discard') !== null);
    click(buttonNamed(page.container, 'Discard'));
    await waitFor(() => input.value === 'auto');
    expect(buttonNamed(page.container, 'Discard')).toBeNull();

    // Invalid value surfaces the server validation message.
    setInputValue(input, 'bogus');
    await waitFor(() => buttonNamed(page.container, 'Save limit')?.disabled === false);
    click(buttonNamed(page.container, 'Save limit'));
    await waitFor(() => page.text().includes('Cache disk limit must be auto'));

    // Valid value saves via PUT /cache/disk-limit and updates the saved label.
    setInputValue(input, '100G');
    click(buttonNamed(page.container, 'Save limit'));
    await waitFor(() => page.text().includes('Saved limit: 100G'));
    expect(calls.filter((call) => call.method === 'PUT').map((call) => [call.path, call.body])).toEqual([
      ['/api/cache/disk-limit', { cacheDisk: 'bogus' }],
      ['/api/cache/disk-limit', { cacheDisk: '100G' }],
    ]);
    expect(success).toHaveBeenCalledWith('Saved cache disk limit', {
      description: 'Applies on the next engine start (100G).',
    });
    expect(page.container.querySelector('a[href="/engine"]')?.textContent).toBe('Open Engine');
  });

  it('uses only paged cache hits for the sidecar replay diagnostic in All caches', async () => {
    const stateTier = cacheStateTier({
      namespace: NS_LIVE,
      trend: [{ t: dayStart(0), hits: 500, misses: 0, bytesWritten: 10 * MIB, bytesRestored: 50 * MIB }],
      health: coldTierHealth(),
    });
    const noPagedHits = cacheResponse({
      trend: [],
      health: coldTierHealth({
        sidecarCaptureReached: 4,
        sidecarAlreadyPersisted: 4,
        sidecarInstalled: 0,
      }),
      stateTiers: [stateTier],
    });
    const prefix = prefixCacheResponse({
      roots: [
        prefixRoot({
          namespaces: [prefixNamespace({ namespace: NS_LIVE, model: 'Qwen4-35B-A3B-UD-Q6_K', lock: 'held' })],
        }),
      ],
    });

    const allPage = await mountCache({ '/cache': noPagedHits, '/cache/prefix': prefix });
    const allTile = byRole(allPage.container, 'group', 'Sidecar installs');
    expect(allTile).not.toBeNull();
    expect(allTile?.textContent).not.toContain('re-derived by a full replay');
    expect(allTile?.textContent).not.toContain('Check');
    expect(allTile?.textContent).toContain('no restored prefix carried family state in this window');

    cleanupMount();

    const pagedPage = await mountCache(
      { '/cache': noPagedHits, '/cache/prefix': prefix },
      { url: '/cache?cache=paged' },
    );
    const pagedTile = byRole(pagedPage.container, 'group', 'Sidecar installs');
    expect(pagedTile).not.toBeNull();
    expect(pagedTile?.textContent).toBe(allTile?.textContent);

    cleanupMount();

    // Positive control: when the paged cache itself has hits with persisted sidecars and 0 installs, alarm fires.
    const withPagedHits = cacheResponse({
      trend: [{ t: dayStart(0), hits: 12, misses: 0, bytesWritten: MIB, bytesRestored: 2 * MIB }],
      health: coldTierHealth({
        sidecarCaptureReached: 4,
        sidecarAlreadyPersisted: 4,
        sidecarInstalled: 0,
      }),
      stateTiers: [stateTier],
    });
    const alarmedPage = await mountCache({ '/cache': withPagedHits, '/cache/prefix': prefix });
    const alarmedTile = byRole(alarmedPage.container, 'group', 'Sidecar installs');
    expect(alarmedTile?.textContent).toContain('Check');
    expect(alarmedTile?.textContent).toContain('re-derived by a full replay');
  });

  it('dismisses the open delete popover in Manage cache if the selected folder disappears on refresh', async () => {
    __setLiveRefetchMinMsForTests(0);
    const { cache, prefix } = emptyPagedWithStateTiers();
    const otherRoot = '/vol-b/prefix-cache';
    const replacedCache = {
      ...cache,
      stateTiers: (cache.stateTiers ?? []).map((tier) =>
        tier.namespace === NS_IDLE
          ? { ...tier, root: `${otherRoot}/${NS_IDLE}`, disk: { ...tier.disk, root: `${otherRoot}/${NS_IDLE}` } }
          : tier,
      ),
    };
    const replacedPrefix = {
      ...prefix,
      roots: [
        prefixRoot({
          root: otherRoot,
          canonicalRoot: otherRoot,
          namespaces: [
            prefixNamespace({ namespace: NS_IDLE, canonicalFolder: `${otherRoot}/${NS_IDLE}`, lock: 'free' }),
          ],
        }),
      ],
    };
    const page = await mountCache(
      {
        '/cache': sequence(cache, replacedCache),
        '/cache/prefix': sequence(prefix, replacedPrefix),
      },
      {
        url: `/cache?cache=${encodeURIComponent(`state:/tmp/prefix-cache/${NS_IDLE}`)}`,
        settledWhen: `/tmp/prefix-cache/${NS_IDLE}`,
      },
    );
    await waitFor(() => buttonNamed(page.container, 'Delete cache')?.getAttribute('aria-disabled') === null);
    click(buttonNamed(page.container, 'Delete cache'));
    await waitFor(() => dialog() !== null);

    // Live refresh removes /tmp/prefix-cache/<NS_IDLE> and introduces /vol-b/prefix-cache/<NS_IDLE>.
    // The selection must not bind to /vol-b and the open delete confirmation popover must unmount.
    act(() => restoreApi?.emitLive({ type: 'data', version: 1, traces: true, runtime: false }));
    await waitFor(() => dialog() === null, 3000);
    expect(buttonNamed(page.container, 'Delete cache')).toBeNull();
  });

  it('reloads /api/cache while a state tier reports disk.complete === false until counting finishes', async () => {
    const { cache, prefix } = emptyPagedWithStateTiers();
    const partialCache = {
      ...cache,
      stateTiers: (cache.stateTiers ?? []).map((tier) =>
        tier.namespace === NS_IDLE ? { ...tier, disk: { ...tier.disk, totalBytes: 2 * GIB, complete: false } } : tier,
      ),
    };
    const completeCache = {
      ...cache,
      stateTiers: (cache.stateTiers ?? []).map((tier) =>
        tier.namespace === NS_IDLE ? { ...tier, disk: { ...tier.disk, totalBytes: 6 * GIB, complete: true } } : tier,
      ),
    };
    const calls: ApiCall[] = [];
    const page = await mountCache(
      {
        '/cache': sequence(partialCache, completeCache),
        '/cache/prefix': prefix,
      },
      { onCall: (call) => calls.push(call) },
    );
    await waitFor(
      () => calls.filter((call) => call.method === 'GET' && call.path.split('?')[0] === '/api/cache').length >= 2,
      3000,
    );
    await waitFor(() => {
      const idleRow = page.container.querySelector(`tr[data-namespace="${NS_IDLE}"]`);
      return (idleRow?.textContent ?? '').includes('6.0 GB') && !(idleRow?.textContent ?? '').includes('≥');
    }, 3000);
  });

  it('does not reload /api/cache in a loop when an incomplete state tier reports readError', async () => {
    const { cache, prefix } = emptyPagedWithStateTiers();
    const erroredCache = {
      ...cache,
      stateTiers: (cache.stateTiers ?? []).map((tier) =>
        tier.namespace === NS_IDLE
          ? { ...tier, disk: { ...tier.disk, totalBytes: 2 * GIB, complete: false, readError: 'EACCES' } }
          : tier,
      ),
    };
    const calls: ApiCall[] = [];
    const page = await mountCache(
      {
        '/cache': erroredCache,
        '/cache/prefix': prefix,
      },
      { onCall: (call) => calls.push(call) },
    );
    await waitFor(() => {
      const idleRow = page.container.querySelector(`tr[data-namespace="${NS_IDLE}"]`);
      return (idleRow?.textContent ?? '').includes('≥');
    }, 3000);
    await new Promise((resolve) => setTimeout(resolve, 350));
    expect(calls.filter((call) => call.method === 'GET' && call.path.split('?')[0] === '/api/cache')).toHaveLength(1);
    expect(page.text()).not.toContain('Counting model cache files…');
  });

  it('renders cleanly when connected to an older Remote Control host omitting stateTiers, scope.stateTiers, and scope.unrootedFaults', async () => {
    const base = cacheResponse();
    const legacyScope = { ...base.scope };
    delete legacyScope.stateTiers;
    delete legacyScope.unrootedFaults;
    const legacyPayload: Record<string, unknown> = {
      disk: base.disk,
      trend: base.trend,
      scope: legacyScope,
      health: base.health,
      restoreFamilies: base.restoreFamilies,
    };
    const page = await mountCache({
      '/cache': legacyPayload,
      '/cache/prefix': prefixCacheResponse(),
    });
    expect(statValue(page.container, 'Usage')).toBe('300 MB');
    expect(statValue(page.container, 'Objects')).toBe('138');
    expect(page.container.querySelector('tr[data-cache-id="paged"]')).not.toBeNull();
  });

  it('shows age data unavailable for prefix-only model caches on older hosts instead of claiming empty', async () => {
    const base = cacheResponse();
    const legacyPayload: Record<string, unknown> = {
      disk: base.disk,
      trend: base.trend,
      scope: base.scope,
      health: base.health,
      restoreFamilies: base.restoreFamilies,
    };
    const prefix = prefixCacheResponse({
      roots: [
        prefixRoot({
          root: '/tmp/prefix-cache',
          canonicalRoot: '/tmp/prefix-cache',
          namespaces: [
            prefixNamespace({
              namespace: NS_LIVE,
              canonicalFolder: `/tmp/prefix-cache/${NS_LIVE}`,
              model: 'Qwen4-35B-A3B-UD-Q6_K',
              bytes: 12 * GIB,
              files: 628,
            }),
          ],
        }),
      ],
    });
    const page = await mountCache(
      { '/cache': legacyPayload, '/cache/prefix': prefix },
      { url: `/cache?cache=${encodeURIComponent(`state:/tmp/prefix-cache/${NS_LIVE}`)}` },
    );
    expect(statValue(page.container, 'Objects')).toBe('628');
    expect(page.text()).toContain('Age breakdown unavailable.');
    expect(page.text()).not.toContain('No objects in this cache yet.');

    const allPage = await mountCache({ '/cache': legacyPayload, '/cache/prefix': prefix });
    expect(allPage.text()).toContain('excludes caches without age data');
  });

  it('closes open delete confirmation popovers when openedMs changes on /cache/prefix refresh', async () => {
    __setLiveRefetchMinMsForTests(0);
    const { cache, prefix } = emptyPagedWithStateTiers();
    const T1 = 1_700_000_000_000;
    const T2 = 1_700_000_060_000;
    const prefixWithOpened = (openedMs: number) => ({
      ...prefix,
      roots: prefix.roots.map((root) => ({
        ...root,
        namespaces: root.namespaces.map((ns) =>
          ns.namespace === NS_IDLE ? { ...ns, lock: 'free' as const, openedMs } : ns,
        ),
      })),
    });

    // 1. Caches table delete confirmation closes when openedMs advances from T1 to T2.
    const tablePage = await mountCache({
      '/cache': cache,
      '/cache/prefix': sequence(prefixWithOpened(T1), prefixWithOpened(T2)),
    });
    await waitFor(() => tablePage.container.querySelector(`tr[data-namespace="${NS_IDLE}"]`) !== null);
    const idleRow = tablePage.container.querySelector(`tr[data-namespace="${NS_IDLE}"]`)!;
    click(byRole(idleRow, 'button', `Delete cache ${NS_IDLE.slice(0, 8)}…`));
    await waitFor(() => dialog() !== null);
    act(() => restoreApi?.emitLive({ type: 'data', version: 1, traces: true, runtime: false }));
    await waitFor(() => dialog() === null, 3000);

    cleanupMount();

    // 2. Manage cache delete confirmation also closes when openedMs advances from T1 to T2.
    const managePage = await mountCache(
      {
        '/cache': cache,
        '/cache/prefix': sequence(prefixWithOpened(T1), prefixWithOpened(T2)),
      },
      {
        url: `/cache?cache=${encodeURIComponent(`state:/tmp/prefix-cache/${NS_IDLE}`)}`,
        settledWhen: `/tmp/prefix-cache/${NS_IDLE}`,
      },
    );
    await waitFor(() => buttonNamed(managePage.container, 'Delete cache')?.getAttribute('aria-disabled') === null);
    click(buttonNamed(managePage.container, 'Delete cache'));
    await waitFor(() => dialog() !== null);
    act(() => restoreApi?.emitLive({ type: 'data', version: 1, traces: true, runtime: false }));
    await waitFor(() => dialog() === null, 3000);
  });

  it('excludes deleted non-live state tiers from Caches table and scope selection while keeping their telemetry in All caches', async () => {
    const { cache, prefix } = emptyPagedWithStateTiers();
    const deletedTier = cacheStateTier({
      namespace: NS_IDLE,
      root: `/tmp/prefix-cache/${NS_IDLE}`,
      model: 'Qwen3.5-27B-4bit',
      live: false,
      disk: stateTierDisk({
        root: `/tmp/prefix-cache/${NS_IDLE}`,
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
      trend: [{ t: dayStart(1), hits: 500, misses: 10, bytesWritten: 100 * MIB, bytesRestored: 200 * MIB }],
      health: coldTierHealth({ enqueued: 16, evictions: 4, writeErrors: 1, writeErrorsTotal: 2 }),
    });
    const cacheWithDeleted = {
      ...cache,
      stateTiers: [cache.stateTiers![0]!, deletedTier],
    };
    const prefixWithoutDeleted = {
      ...prefix,
      roots: prefix.roots.map((root) => ({
        ...root,
        namespaces: root.namespaces.filter((ns) => ns.namespace !== NS_IDLE),
      })),
    };

    // Deep-linking to the deleted state tier falls back to All caches and never renders a row for it.
    const page = await mountCache(
      { '/cache': cacheWithDeleted, '/cache/prefix': prefixWithoutDeleted },
      { url: `/cache?cache=${encodeURIComponent(`state:/tmp/prefix-cache/${NS_IDLE}`)}` },
    );
    await waitFor(() => statValue(page.container, 'Usage') === '32.0 GB');
    expect(page.container.querySelector(`tr[data-namespace="${NS_IDLE}"]`)).toBeNull();
    expect(page.container.querySelector(`tr[data-namespace="${NS_LIVE}"]`)).not.toBeNull();
    expect(page.text()).toContain('67.8K hits · 10 misses · all caches');
    expect(statValue(page.container, 'Evictions')).toBe('4');
    expect(statValue(page.container, 'Write errors')).toBe('1');
  });

  it('resets unsaved disk-limit draft and ignores stale in-flight PUT across connection switches', async () => {
    const success = vi.spyOn(toast, 'success');
    const hostBCalls: ApiCall[] = [];
    const hostCCalls: ApiCall[] = [];
    const pendingHostBPut = deferred(cacheDiskLimitResponse({ cacheDisk: '100G' }));
    const pendingHostCPut = deferred(stubError('E_BAD_REQUEST', 'Stale host error'));

    const apiA = stubApi({
      '/cache': cacheResponse(),
      '/cache/prefix': prefixCacheResponse(),
      '/cache/disk-limit': cacheDiskLimitResponse({ cacheDisk: 'auto' }),
    });
    let apiB: StubbedApi | undefined;
    let apiC: StubbedApi | undefined;
    let apiD: StubbedApi | undefined;

    try {
      mounted = await renderPage(
        createElement(MemoryRouter, { initialEntries: ['/cache'] }, createElement(Cache)),
        (text) => text.includes('Saved limit: auto'),
      );
      const input = (): HTMLInputElement =>
        byLabel(mounted!.container, 'Limit for the next engine start') as HTMLInputElement;

      // 1. Edit draft on Host A, then switch connection to Host B -> draft resets to Host B's saved limit.
      setInputValue(input(), '50G');
      await waitFor(() => buttonNamed(mounted!.container, 'Discard') !== null);
      expect(input().value).toBe('50G');

      act(() => {
        apiB = stubApi(
          {
            '/cache': cacheResponse(),
            '/cache/prefix': prefixCacheResponse(),
            'GET /cache/disk-limit': cacheDiskLimitResponse({ cacheDisk: '200G' }),
            'PUT /cache/disk-limit': pendingHostBPut.body,
          },
          { onCall: (call) => hostBCalls.push(call) },
        );
      });
      await waitFor(() => mounted!.text().includes('Saved limit: 200G'), 2000);
      expect(input().value).toBe('200G');
      expect(buttonNamed(mounted!.container, 'Discard')).toBeNull();

      // 2. Start an in-flight PUT on Host B, switch to Host C, then let Host B's PUT resolve.
      setInputValue(input(), '100G');
      await waitFor(() => buttonNamed(mounted!.container, 'Save limit')?.disabled === false);
      click(buttonNamed(mounted!.container, 'Save limit'));
      await waitFor(() => hostBCalls.some((call) => call.method === 'PUT' && call.path === '/api/cache/disk-limit'));

      act(() => {
        apiC = stubApi(
          {
            '/cache': cacheResponse(),
            '/cache/prefix': prefixCacheResponse(),
            'GET /cache/disk-limit': cacheDiskLimitResponse({ cacheDisk: '64G' }),
            'PUT /cache/disk-limit': pendingHostCPut.body,
          },
          { onCall: (call) => hostCCalls.push(call) },
        );
      });
      await waitFor(() => mounted!.text().includes('Saved limit: 64G'), 2000);
      expect(input().value).toBe('64G');

      await act(async () => {
        pendingHostBPut.release();
        await new Promise((resolve) => setTimeout(resolve, 30));
      });
      expect(mounted.text()).toContain('Saved limit: 64G');
      expect(input().value).toBe('64G');
      expect(success).not.toHaveBeenCalled();

      // 3. Start a failing PUT on Host C, switch to Host D, then let Host C's PUT reject.
      setInputValue(input(), 'bad-limit');
      await waitFor(() => buttonNamed(mounted!.container, 'Save limit')?.disabled === false);
      click(buttonNamed(mounted!.container, 'Save limit'));
      await waitFor(() => hostCCalls.some((call) => call.method === 'PUT' && call.path === '/api/cache/disk-limit'));

      act(() => {
        apiD = stubApi({
          '/cache': cacheResponse(),
          '/cache/prefix': prefixCacheResponse(),
          'GET /cache/disk-limit': cacheDiskLimitResponse({ cacheDisk: '32G' }),
        });
      });
      await waitFor(() => mounted!.text().includes('Saved limit: 32G'), 2000);

      await act(async () => {
        pendingHostCPut.release();
        await new Promise((resolve) => setTimeout(resolve, 30));
      });
      expect(mounted.text()).toContain('Saved limit: 32G');
      expect(mounted.text()).not.toContain('Stale host error');
      expect(input().value).toBe('32G');
    } finally {
      pendingHostBPut.release();
      pendingHostCPut.release();
      mounted?.unmount();
      mounted = undefined;
      for (const api of [apiD, apiC, apiB, apiA]) {
        if (api !== undefined) {
          api();
          await api.closed;
        }
      }
    }
  });

  it('shows prefix file counts and read-error age-unavailable hint when stateTier.disk.readError is set', async () => {
    const { cache } = emptyPagedWithStateTiers();
    const erroredTier = cacheStateTier({
      namespace: NS_LIVE,
      root: `/tmp/prefix-cache/${NS_LIVE}`,
      model: 'Qwen4-35B-A3B-UD-Q6_K',
      disk: stateTierDisk({
        root: `/tmp/prefix-cache/${NS_LIVE}`,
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
              namespace: NS_LIVE,
              canonicalFolder: `/tmp/prefix-cache/${NS_LIVE}`,
              model: 'Qwen4-35B-A3B-UD-Q6_K',
              bytes: 12 * GIB,
              files: 628,
            }),
          ],
        }),
      ],
    });
    const page = await mountCache(
      { '/cache': { ...cache, stateTiers: [erroredTier] }, '/cache/prefix': prefix },
      { url: `/cache?cache=${encodeURIComponent(`state:/tmp/prefix-cache/${NS_LIVE}`)}` },
    );
    await waitFor(() => statValue(page.container, 'Objects') === '628');
    expect(statValue(page.container, 'Usage')).toBe('12.0 GB');
    expect(page.text()).toContain('Age breakdown unavailable.');
    expect(page.text()).toContain('Could not read this cache folder to measure file ages (EIO).');
    expect(page.text()).not.toContain('No objects in this cache yet.');
  });

  it('throttles incomplete state-tier scans and backs off exponentially when progress stalls', async () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout'] });
    const waitImmediate = async (predicate: () => boolean): Promise<void> => {
      for (let i = 0; i < 200; i += 1) {
        if (predicate()) return;
        await act(async () => {
          await new Promise<void>((resolve) => {
            setImmediate(resolve);
          });
        });
      }
      throw new Error('waitImmediate: condition not met');
    };

    try {
      const { cache, prefix } = emptyPagedWithStateTiers();
      const makePartial = (totalBytes: number, complete = false) => ({
        ...cache,
        stateTiers: (cache.stateTiers ?? []).map((tier) =>
          tier.namespace === NS_IDLE ? { ...tier, disk: { ...tier.disk, totalBytes, complete } } : tier,
        ),
      });

      const calls: ApiCall[] = [];
      const cacheGets = (): number =>
        calls.filter((call) => call.method === 'GET' && call.path.split('?')[0] === '/api/cache').length;

      restoreApi = stubApi(
        {
          '/cache': sequence(
            makePartial(2 * GIB, false),
            makePartial(2 * GIB, false),
            makePartial(2 * GIB, false),
            makePartial(2 * GIB, false),
            makePartial(2 * GIB, false),
            makePartial(2 * GIB, false),
            makePartial(4 * GIB, false),
            makePartial(6 * GIB, true),
          ),
          '/cache/prefix': prefix,
          '/cache/disk-limit': cacheDiskLimitResponse(),
        },
        { onCall: (call) => calls.push(call) },
      );

      globalThis.IS_REACT_ACT_ENVIRONMENT = true;
      const container = document.createElement('div');
      document.body.appendChild(container);
      const { createRoot } = await import('react-dom/client');
      const { withShellProviders } = await import('./render.js');
      const root = createRoot(container);
      mounted = {
        container,
        root,
        text: () => (container.textContent ?? '').trim(),
        unmount: () => {
          act(() => root.unmount());
          container.remove();
        },
      };

      await act(async () => {
        root.render(
          withShellProviders(createElement(MemoryRouter, { initialEntries: ['/cache'] }, createElement(Cache))),
        );
      });

      const settledAt = (count: number): boolean =>
        cacheGets() === count && container.querySelector('[data-page]')?.getAttribute('aria-busy') === null;

      await waitImmediate(
        () =>
          settledAt(1) &&
          (container.querySelector(`tr[data-namespace="${NS_IDLE}"]`)?.textContent ?? '').includes('2.0 GB'),
      );
      expect(cacheGets()).toBe(1);

      // Step 1 (initial incomplete): base delay 300 ms.
      await act(async () => {
        await vi.advanceTimersByTimeAsync(299);
      });
      expect(cacheGets()).toBe(1);
      await act(async () => {
        await vi.advanceTimersByTimeAsync(1);
      });
      await waitImmediate(() => settledAt(2));

      // Consecutive stalled responses back off: 600, 1200, 2400, 4800, capped at 5000 ms.
      for (const [expectedDelay, expectedCount] of [
        [600, 3],
        [1200, 4],
        [2400, 5],
        [4800, 6],
        [5000, 7],
      ] as const) {
        await act(async () => {
          await vi.advanceTimersByTimeAsync(expectedDelay - 1);
        });
        expect(cacheGets()).toBe(expectedCount - 1);
        await act(async () => {
          await vi.advanceTimersByTimeAsync(1);
        });
        await waitImmediate(() => settledAt(expectedCount));
      }

      // 7th response made progress (2 GiB -> 4 GiB), so delay resets to 300 ms.
      await waitImmediate(
        () =>
          settledAt(7) &&
          (container.querySelector(`tr[data-namespace="${NS_IDLE}"]`)?.textContent ?? '').includes('4.0 GB'),
      );
      await act(async () => {
        await vi.advanceTimersByTimeAsync(299);
      });
      expect(cacheGets()).toBe(7);
      await act(async () => {
        await vi.advanceTimersByTimeAsync(1);
      });
      await waitImmediate(() => settledAt(8));
      await waitImmediate(() => {
        const text = container.querySelector(`tr[data-namespace="${NS_IDLE}"]`)?.textContent ?? '';
        return text.includes('6.0 GB') && !text.includes('≥');
      });

      // Once complete, no further continuations are scheduled.
      await act(async () => {
        await vi.advanceTimersByTimeAsync(10_000);
      });
      expect(cacheGets()).toBe(8);
    } finally {
      vi.useRealTimers();
    }
  });
});
