/**
 * @vitest-environment happy-dom
 */

import { act, createElement } from 'react';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, describe, expect, it } from 'vite-plus/test';

import { visibleColumns } from '../ui/src/components/arc-x/data-table/data-table.js';
import { CHAT } from '../ui/src/lib/chat-strings.js';
import { ENGINE } from '../ui/src/lib/engine-strings.js';
import type { LocalModel, RuntimeLive, RuntimeSeries, SupervisorLive } from '../ui/src/lib/types.js';
import Engine from '../ui/src/pages/engine.js';
import { loadColumnsOf, procColumnsOf } from '../ui/src/pages/engine/history-section.js';
import { cssRules, cssValue } from './helpers/css-rules.js';
import {
  GIB,
  governor,
  liveModel,
  liveTurn,
  live,
  process,
  runtimeSeries,
  sched,
} from './helpers/observability-fixtures.js';
import {
  byLabel,
  byRole,
  chartTable,
  deferred,
  renderPage,
  STUB_FAILURE,
  statValue,
  stubApi,
  waitFor,
  type RenderedPage,
  type StubbedApi,
} from './render.js';

let mounted: RenderedPage | undefined;
let api: StubbedApi | undefined;

afterEach(() => {
  mounted?.unmount();
  mounted = undefined;
  api?.();
  api = undefined;
  document.body.innerHTML = '';
});

const SUPERVISOR: SupervisorLive = {
  state: 'lying',
  pid: 812,
  generation: 3,
  streak: 2,
  shortLivedFailures: 3,
  lastExit: { verdict: 'crash', code: 1, signal: null, atMs: Date.now() - 60_000 },
  healthStatus: 'error',
  nativeErrorCount: 20,
  nativeErrorsCapped: true,
  lastNativeErrorContext: 'metal_kernel',
  lastNativeErrorAt: Date.now() - 30_000,
  failureReason: null,
  writtenAt: Date.now(),
};

const MODEL: LocalModel = {
  name: 'qwen3.8-27b',
  path: '/models/qwen3.8-27b',
  modelType: 'qwen3_5',
  quant: null,
  contextWindow: 262_144,
  sizeBytes: GIB,
  fileCount: 3,
  servedIds: [],
  located: null,
  link: false,
};

async function mountEngine(url = '/engine', routes: Record<string, unknown> = {}): Promise<RenderedPage> {
  api = stubApi({
    '/runtime/series': runtimeSeries(),
    '/models': { models: [], warnings: [], dir: '/models' },
    ...routes,
  });
  mounted = await renderPage(createElement(MemoryRouter, { initialEntries: [url] }, createElement(Engine)), (text) =>
    text.includes('History'),
  );
  return mounted;
}

/** Push a snapshot until the page shows `until` (the watch opens over the port a few turns after mount). */
async function push(snapshot: RuntimeLive, until: (text: string) => boolean): Promise<void> {
  const page = mounted;
  if (page === undefined || api === undefined) throw new Error('push: nothing mounted');
  await waitFor(() => {
    act(() => api?.emitLive({ type: 'runtime', snapshot }));
    return until(page.text());
  }, 2000);
}

const OWNER = 'qwen3.8-27b';

/** The owner's model: paged, limit 1, its turns never went through the scheduler. */
function ownerSeries(
  over: { allocatedBlocks?: number; turns?: number | null; rangeTurns?: number; unread?: boolean } = {},
): RuntimeSeries {
  const base = runtimeSeries();
  const entry = base.sched[0];
  const latest = sched({
    blockCapacity: 16_384,
    allocatedBlocks: over.allocatedBlocks ?? 0,
    freeBlocks: 16_384 - (over.allocatedBlocks ?? 0),
    reclaimableBlocks: 0,
    watermarkBlocks: 0,
    reservedBlocks: 0,
    memoryCapacityBytes: 16 * 1024 ** 3,
    maxBatchOccupancy: 0,
    turns: over.turns === undefined ? 9 : over.turns,
  });
  const zero = Object.fromEntries(Object.keys(entry.delta).map((key) => [key, 0])) as unknown as typeof entry.delta;
  return {
    ...base,
    sched: [
      {
        procKey: entry.procKey,
        model: OWNER,
        latest,
        snapshots: over.unread === true ? [] : [latest],
        delta: { ...zero, occupancy: [], turns: over.rangeTurns ?? 9 },
      },
    ],
  };
}

function ownerLive(model: Parameters<typeof liveModel>[1] = {}): RuntimeLive {
  return live({
    processes: [process({ models: [liveModel(OWNER, { maxConcurrent: 1, pool: null, ...model })], turns: [] })],
  });
}

function poolRegion(page: RenderedPage): HTMLElement | null {
  return byRole(page.container, 'region', 'Block pool and batching');
}

/** label -> value + hint text of the KeyValue list named `name`. */
function keyValueRows(scope: HTMLElement, name: string): Map<string, string> {
  const out = new Map<string, string>();
  const list = scope.querySelector(`dl[aria-label="${name}"]`);
  for (const dt of list?.querySelectorAll('dt') ?? []) {
    out.set(dt.textContent ?? '', dt.nextElementSibling?.textContent ?? '');
  }
  return out;
}

describe('Engine page', () => {
  it('shows one empty state when no process runs', async () => {
    const page = await mountEngine('/engine', {
      '/models': { models: [MODEL], warnings: [], dir: '/models' },
    });
    await push(live({ status: 'stopped', processes: [] }), (text) => text.includes('Inference is not running'));
    expect(page.text()).toContain('Live status appears here when the engine starts.');
    expect(page.text()).not.toContain('Turns running in this process.');
  });

  it('prints the alert for each failing status', async () => {
    await mountEngine();
    await push(live({ status: 'failed', supervisor: { ...SUPERVISOR, state: 'failed' }, processes: [] }), (text) =>
      text.includes('Inference failed'),
    );
    expect(byRole(document.body, 'alert')?.textContent).toContain(
      'It stopped and was not restarted. Short-lived failures in a row: 3.',
    );
    // Mutation: print the count when it is 0 → red.
    const permanent = { ...SUPERVISOR, state: 'failed' as const, streak: 0, shortLivedFailures: 0 };
    permanent.lastExit = { verdict: 'crash', code: 78, signal: null, atMs: Date.now() - 60_000 };
    await push(live({ status: 'failed', supervisor: permanent, processes: [] }), (text) => text.includes('code 78'));
    expect(byRole(document.body, 'alert')?.textContent).toContain(
      'It stopped and was not restarted. Last exit: crash, code 78',
    );
    await push(
      live({ status: 'unresponsive', processes: [process({ status: 'unresponsive', ageMs: 42_000 })] }),
      (text) => text.includes('Inference is not responding'),
    );
    expect(mounted?.text()).toContain('No heartbeat for 42.0 s.');
    await push(live({ status: 'untrusted', supervisor: SUPERVISOR }), (text) =>
      text.includes('Output not trustworthy'),
    );
    expect(mounted?.text()).toContain('The process reported 20+ native errors, last in metal_kernel');
    // The Supervisor panel prints the same capped count.
    const panel = byRole(mounted!.container, 'region', 'Supervisor') ?? mounted!.container;
    expect(panel.textContent).toContain('20+');
    expect(mounted?.text()).toContain('not trustworthy');
  });

  it('names the reason in the restarting and failed alerts', async () => {
    const reason =
      'The models folder /Users/x/.mlx-node/models is a link to /Volumes/Disk/models, which is not available. Connect that disk, or change the link, then try again.';
    await mountEngine();
    const restarting = { ...SUPERVISOR, state: 'restarting' as const, streak: 3, failureReason: reason };
    await push(live({ status: 'restarting', supervisor: restarting, processes: [] }), (text) =>
      text.includes('Inference is restarting'),
    );
    expect(mounted?.text()).toContain(`Failures in a row: 3. Reason: ${reason}`);

    const failed = { ...SUPERVISOR, state: 'failed' as const, streak: 0, shortLivedFailures: 0, failureReason: reason };
    failed.lastExit = { verdict: 'crash', code: 78, signal: null, atMs: Date.now() - 60_000 };
    await push(live({ status: 'failed', supervisor: failed, processes: [] }), (text) =>
      text.includes('Inference failed'),
    );
    expect(byRole(document.body, 'alert')?.textContent).toContain(
      `It stopped and was not restarted. Reason: ${reason} Last exit: crash, code 78`,
    );

    // A reason without a closing period gets one.
    await push(
      live({ status: 'failed', supervisor: { ...failed, failureReason: 'database is locked' }, processes: [] }),
      (text) => text.includes('database is locked'),
    );
    expect(byRole(document.body, 'alert')?.textContent).toContain('Reason: database is locked. Last exit');
    // A reason cut short with an ellipsis gets none.
    await push(
      live({
        status: 'failed',
        supervisor: { ...failed, failureReason: 'mkdir failed at /Volumes/Di…' },
        processes: [],
      }),
      (text) => text.includes('/Volumes/Di…'),
    );
    expect(byRole(document.body, 'alert')?.textContent).toContain('Reason: mkdir failed at /Volumes/Di… Last exit');
  });

  it('follows the live snapshot in the Now items', async () => {
    const page = await mountEngine();
    await push(live(), (text) => text.includes('Output rate42.7'));
    await push(live({ processes: [process({ rates: { windowMs: 10_000, outputTps: 12.5, prefillTps: null } })] }), () =>
      statValue(page.container, 'Output rate').includes('12.5'),
    );
    expect(statValue(page.container, 'In flight')).toBe('1');
  });

  it('offers a process picker only with two live processes', async () => {
    const page = await mountEngine();
    await push(live(), (text) => text.includes('Output rate'));
    expect(page.container.textContent).not.toContain('pid 812');
    await push(live({ processes: [process(), process({ pid: 913, port: 52115 })] }), (text) =>
      text.includes('Portato · :52114 · pid 812'),
    );
    expect(byLabel(page.container, 'Process')).not.toBeNull();
  });

  it('explains a flat model and an unread pool', async () => {
    const empty = runtimeSeries({ sched: [] });
    const page = await mountEngine('/engine', { '/runtime/series': empty });
    await push(
      live({ processes: [process({ models: [liveModel('flat-model', { paged: false, pool: null })] })] }),
      (text) => text.includes('flat-model keeps no block pool'),
    );
    expect(poolRegion(page)?.textContent).toContain(
      'flat-model keeps no block pool. It runs one turn at a time. See each turn in Metrics.',
    );
    await push(live({ processes: [process({ models: [liveModel('paged-model', { pool: null })] })] }), (text) =>
      text.includes('There is no reading yet.'),
    );
    expect(page.text()).toContain('The pool is read when the model is idle. There is no reading yet.');
  });

  it('a model whose turns ran alone shows the pool as rows and one Batching note, not empty cards', async () => {
    const page = await mountEngine('/engine', { '/runtime/series': ownerSeries() });
    await push(ownerLive(), (text) => text.includes('turns ran in this range'));
    const region = poolRegion(page)!;
    const text = region.textContent ?? '';
    expect(region.querySelector('[role="img"]')).toBeNull();
    expect(text).not.toContain('Decode batch size');
    expect(text).not.toContain('Scheduler counters');
    const rows = keyValueRows(region, 'KV block pool');
    expect(rows.get('Capacity')).toBe('16,384 blocks16.0 GB');
    expect(rows.get('Held at rest')?.startsWith('0 blocks')).toBe(true);
    expect(rows.get('Held at rest')?.endsWith(' · after 9 turns')).toBe(true);
    expect(text).toContain(ENGINE.pool.noneHeld);
    expect(text).toContain('This model runs one turn at a time.');
    expect(text).toContain('9 turns ran in this range.');
    expect(text).toContain(ENGINE.pool.noScheduler);
    expect(region.querySelector('a[href="/metrics"]')?.textContent).toBe('Metrics');
  });

  it('a model with room for more turns whose turns ran alone does not say it runs one at a time', async () => {
    const page = await mountEngine('/engine', { '/runtime/series': ownerSeries() });
    await push(ownerLive({ maxConcurrent: 4 }), (text) => text.includes('turns ran in this range'));
    const text = poolRegion(page)?.textContent ?? '';
    expect(text).toContain(ENGINE.pool.eachAlone);
    expect(text).not.toContain(ENGINE.pool.oneAtATime);
  });

  it('a model that ran alone with blocks held draws the grid and the turn count, without the note', async () => {
    const page = await mountEngine('/engine', { '/runtime/series': ownerSeries({ allocatedBlocks: 1200 }) });
    await push(ownerLive(), (text) => text.includes('turns ran in this range'));
    const region = poolRegion(page)!;
    expect(region.querySelector('[role="img"]')).not.toBeNull();
    expect(region.textContent).toContain('1,200 of 16,384 blocks held · at rest · ');
    expect(region.textContent).toContain(' · after 9 turns');
    expect(region.textContent).not.toContain(ENGINE.pool.noneHeld);
  });

  it('a model with no turn in the range says why, in four cases', async () => {
    const cases: Array<[Parameters<typeof ownerSeries>[0], Parameters<typeof liveModel>[1], string]> = [
      [{ rangeTurns: 0 }, { inFlight: 1 }, ENGINE.pool.quietBusy],
      [{ rangeTurns: 0, turns: 0 }, {}, ENGINE.pool.quietNever],
      [{ rangeTurns: 0 }, {}, ENGINE.pool.quietRange],
      [{ rangeTurns: 0, unread: true }, {}, ENGINE.pool.quietUnread],
      [{ rangeTurns: 0, turns: 0, unread: true }, {}, ENGINE.pool.quietUnread],
    ];
    for (const [series, model, words] of cases) {
      const page = await mountEngine('/engine', { '/runtime/series': ownerSeries(series) });
      await push(ownerLive(model), (text) => text.includes(words));
      const text = poolRegion(page)?.textContent ?? '';
      expect(text).not.toContain('turns ran in this range');
      expect(text).not.toContain(ENGINE.pool.noneHeld);
      expect(text).not.toContain('Scheduler counters');
      for (const other of [
        ENGINE.pool.quietBusy,
        ENGINE.pool.quietNever,
        ENGINE.pool.quietRange,
        ENGINE.pool.quietUnread,
      ]) {
        if (other !== words) expect(text).not.toContain(other);
      }
      mounted?.unmount();
      mounted = undefined;
      api?.();
      api = undefined;
    }
  });

  it('a batched model keeps the three cards and counts its turns', async () => {
    const page = await mountEngine();
    await push(live(), (text) => text.includes('largest since load 4'));
    const region = poolRegion(page)!;
    expect(region.textContent).toContain('Scheduler counters');
    expect(region.textContent).toContain(ENGINE.pool.countersDescription);
    const counters = keyValueRows(region, 'Scheduler counters');
    expect([...counters.keys()][0]).toBe('Turns');
    expect(counters.get('Turns')).toBe('415all lanes');
    expect(region.textContent).toContain(' · after 430 turns');
    expect(region.textContent).not.toContain(ENGINE.pool.batchingTitle);
  });

  it('lists every loaded model in the switch, so a flat model can be chosen while another has records', async () => {
    const page = await mountEngine('/engine?model=flat-model');
    await push(
      live({
        processes: [
          process({ models: [liveModel('qwen3-8b'), liveModel('flat-model', { paged: false, pool: null })] }),
        ],
      }),
      (text) => text.includes('flat-model keeps no block pool'),
    );
    const region = poolRegion(page)!;
    const options = [...(byRole(region, 'group', 'Model')?.querySelectorAll('button') ?? [])].map(
      (button) => button.textContent,
    );
    expect(options).toEqual(['qwen3-8b', 'flat-model']);
  });

  it('names the memory row by the pool limit and keeps no promise of a later reading', async () => {
    const page = await mountEngine();
    await push(live(), (text) => text.includes('Block pool capacity'));
    expect(page.text()).toContain('limit of 1 paged model');
    expect(page.text()).not.toContain('Block pools at rest');
    for (const words of Object.values(ENGINE.pool)) {
      expect(words.includes('next idle moment')).toBe(false);
      expect(words.includes('busy period')).toBe(false);
    }
  });

  it('explains Process RSS in a tooltip on its label, not in a hint beside the value', async () => {
    const page = await mountEngine();
    await push(live(), (text) => text.includes('Process RSS'));
    const rows = keyValueRows(page.container, 'Memory');
    expect(rows.get('Process RSS')).not.toContain('Metal');
    const label = [...page.container.querySelectorAll('dl[aria-label="Memory"] dt span')].find(
      (node) => node.textContent === 'Process RSS',
    );
    expect(label?.getAttribute('tabindex')).toBe('0');
    act(() => (label as HTMLElement).focus());
    await waitFor(
      () =>
        document.body.textContent?.includes(
          'Overlaps with MLX active and KV cache pool rather than adding to them.',
        ) === true,
      2000,
    );
  });

  it('renders KV cache pool in SplitBar, distinct MLX peak and Peak footprint, Physical footprint, and ticker, plus legacy fallback', async () => {
    const page = await mountEngine();

    // 1. kvPool > 0 with physFootprint and peakPhysFootprint:
    //    - SplitBar includes KV cache pool segment + Peak footprint threshold
    //    - MLX peak and Peak footprint are shown as distinct monotonic rows
    //    - Physical footprint row is shown; Block pool capacity is omitted
    //    - Top ticker Meter uses active + kvPool
    await push(
      live({
        processes: [
          process({
            mem: {
              active: 12 * GIB,
              peak: 14 * GIB,
              cache: 2 * GIB,
              kvPool: 16 * GIB,
              wiredLimit: 64 * GIB,
              rss: 8 * GIB,
              physFootprint: 31 * GIB,
              peakPhysFootprint: 34 * GIB,
            },
          }),
        ],
      }),
      (text) => text.includes('KV cache pool'),
    );
    const memoryBar = (): HTMLElement | null => page.container.querySelector('[role="img"][aria-label^="MLX memory:"]');
    const barLabel = memoryBar()?.getAttribute('aria-label') ?? '';
    expect(barLabel).toContain('MLX active 12.0 GB');
    expect(barLabel).toContain('KV cache pool 16.0 GB');
    expect(barLabel).toContain('MLX cache (reusable) 2.0 GB');
    const peakFootprintMarker = page.container.querySelector('[title="Peak footprint"]') as HTMLElement | null;
    expect(peakFootprintMarker?.style.left).toBe(`${String((34 / 64) * 100)}%`);
    expect(page.container.querySelector('[title="MLX peak"]')).toBeNull();
    const rows = keyValueRows(page.container, 'Memory');
    expect(rows.get('MLX peak')).toBe('14.0 GBhighest since start');
    expect(rows.get('Peak footprint')).toBe('34.0 GBhighest since start');
    expect(rows.get('Physical footprint')).toBe('31.0 GB');
    expect(rows.has('Block pool capacity')).toBe(false);
    expect(statValue(page.container, 'MLX memory')).toBe('28.0 GB');
    const memDetailsBtn = byRole(page.container, 'button', 'MLX memory details');
    expect(memDetailsBtn).not.toBeNull();
    act(() => memDetailsBtn!.click());
    await waitFor(() => byRole(page.container, 'meter', 'MLX memory against the wired limit') !== null, 2000);
    expect(
      byRole(page.container, 'meter', 'MLX memory against the wired limit')?.getAttribute('aria-valuetext'),
    ).toContain('28.0 GB');
    expect(keyValueRows(page.container, 'MLX memory facts').get('KV cache pool')).toBe('16.0 GB');
    // MLX peak tooltip explains it excludes the paged KV cache pool.
    const mlxPeakLabel = [...page.container.querySelectorAll('dl[aria-label="Memory"] dt span')].find(
      (node) => node.textContent === 'MLX peak',
    );
    expect(mlxPeakLabel).toBeDefined();
    act(() => (mlxPeakLabel as HTMLElement).focus());
    await waitFor(() => document.body.textContent?.includes('Excludes the paged KV cache pool.') === true, 2000);

    // 2. kvPool === 0 without peakPhysFootprint: no KV cache pool segment, threshold uses MLX peak, Block pool capacity stays omitted, ticker uses active.
    await push(
      live({
        processes: [
          process({
            mem: {
              active: 12 * GIB,
              peak: 15 * GIB,
              cache: 2 * GIB,
              kvPool: 0,
              wiredLimit: 64 * GIB,
              rss: 8 * GIB,
            },
          }),
        ],
      }),
      () => keyValueRows(page.container, 'Memory').get('MLX peak') === '15.0 GBhighest since start',
    );
    expect(memoryBar()?.getAttribute('aria-label')).not.toContain('KV cache pool');
    expect((page.container.querySelector('[title="MLX peak"]') as HTMLElement | null)?.style.left).toBe(
      `${String((15 / 64) * 100)}%`,
    );
    expect(page.container.querySelector('[title="Peak footprint"]')).toBeNull();
    expect(keyValueRows(page.container, 'Memory').has('Peak footprint')).toBe(false);
    expect(keyValueRows(page.container, 'Memory').has('Physical footprint')).toBe(false);
    expect(keyValueRows(page.container, 'Memory').has('Block pool capacity')).toBe(false);
    expect(statValue(page.container, 'MLX memory')).toBe('12.0 GB');
    act(() => byRole(page.container, 'button', 'MLX memory details')?.click());
    await waitFor(() =>
      (
        byRole(page.container, 'meter', 'MLX memory against the wired limit')?.getAttribute('aria-valuetext') ?? ''
      ).includes('12.0 GB'),
    );
    expect(keyValueRows(page.container, 'MLX memory facts').has('KV cache pool')).toBe(false);

    // 3. Legacy snapshot (kvPool === undefined, peakPhysFootprint === undefined): no KV cache pool segment, MLX peak used, Block pool capacity fallback shown.
    await push(
      live({
        processes: [
          process({
            mem: {
              active: 18 * GIB,
              peak: 21 * GIB,
              cache: 2 * GIB,
              wiredLimit: 30 * GIB,
              rss: 1.2 * GIB,
            },
          }),
        ],
      }),
      () => keyValueRows(page.container, 'Memory').has('Block pool capacity'),
    );
    expect(memoryBar()?.getAttribute('aria-label')).not.toContain('KV cache pool');
    expect((page.container.querySelector('[title="MLX peak"]') as HTMLElement | null)?.style.left).toBe(
      `${String((21 / 30) * 100)}%`,
    );
    expect(page.container.querySelector('[title="Peak footprint"]')).toBeNull();
    const legacyRows = keyValueRows(page.container, 'Memory');
    expect(legacyRows.get('MLX peak')).toBe('21.0 GBhighest since start');
    expect(legacyRows.has('Peak footprint')).toBe(false);
    expect(legacyRows.has('Physical footprint')).toBe(false);
    expect(statValue(page.container, 'MLX memory')).toBe('18.0 GB');
  });

  it('keeps MLX peak strictly monotonic when kvPool shrinks or unloads without peakPhysFootprint', async () => {
    const page = await mountEngine();
    const memoryBar = (): HTMLElement | null => page.container.querySelector('[role="img"][aria-label^="MLX memory:"]');

    const states: Array<{ kvPool: number; expectedTicker: string; barPredicate: (label: string) => boolean }> = [
      { kvPool: 16 * GIB, expectedTicker: '28.0 GB', barPredicate: (label) => label.includes('KV cache pool 16.0 GB') },
      { kvPool: 4 * GIB, expectedTicker: '16.0 GB', barPredicate: (label) => label.includes('KV cache pool 4.0 GB') },
      { kvPool: 0, expectedTicker: '12.0 GB', barPredicate: (label) => !label.includes('KV cache pool') },
    ];

    for (const state of states) {
      await push(
        live({
          processes: [
            process({
              mem: {
                active: 12 * GIB,
                peak: 14 * GIB,
                cache: 2 * GIB,
                kvPool: state.kvPool,
                wiredLimit: 64 * GIB,
                rss: 8 * GIB,
              },
            }),
          ],
        }),
        () => state.barPredicate(memoryBar()?.getAttribute('aria-label') ?? ''),
      );
      expect(statValue(page.container, 'MLX memory')).toBe(state.expectedTicker);
      // Peak must never mix in current kvPool (which would fall 28 GB -> 16 GB -> 14 GB).
      const rows = keyValueRows(page.container, 'Memory');
      expect(rows.get('MLX peak')).toBe('14.0 GBhighest since start');
      expect(rows.has('Peak footprint')).toBe(false);
      expect((page.container.querySelector('[title="MLX peak"]') as HTMLElement | null)?.style.left).toBe(
        `${String((14 / 64) * 100)}%`,
      );
      expect(page.container.querySelector('[title="Peak footprint"]')).toBeNull();
    }
  });

  it('keeps Peak footprint threshold and distinct MLX peak when kvPool shrinks or unloads', async () => {
    const page = await mountEngine();
    const memoryBar = (): HTMLElement | null => page.container.querySelector('[role="img"][aria-label^="MLX memory:"]');

    const states: Array<{
      kvPool: number;
      physFootprint: number;
      expectedFootprint: string;
      barPredicate: (label: string) => boolean;
    }> = [
      {
        kvPool: 16 * GIB,
        physFootprint: 31 * GIB,
        expectedFootprint: '31.0 GB',
        barPredicate: (label) => label.includes('KV cache pool 16.0 GB'),
      },
      {
        kvPool: 4 * GIB,
        physFootprint: 19 * GIB,
        expectedFootprint: '19.0 GB',
        barPredicate: (label) => label.includes('KV cache pool 4.0 GB'),
      },
      {
        kvPool: 0,
        physFootprint: 15 * GIB,
        expectedFootprint: '15.0 GB',
        barPredicate: (label) => !label.includes('KV cache pool'),
      },
    ];

    for (const state of states) {
      await push(
        live({
          processes: [
            process({
              mem: {
                active: 12 * GIB,
                peak: 14 * GIB,
                cache: 2 * GIB,
                kvPool: state.kvPool,
                wiredLimit: 96 * GIB,
                rss: 8 * GIB,
                physFootprint: state.physFootprint,
                peakPhysFootprint: 80 * GIB,
              },
            }),
          ],
        }),
        () => state.barPredicate(memoryBar()?.getAttribute('aria-label') ?? ''),
      );
      // Threshold stays Peak footprint at 80 GiB across shrink and full unload (never flips to MLX peak).
      expect((page.container.querySelector('[title="Peak footprint"]') as HTMLElement | null)?.style.left).toBe(
        `${String((80 / 96) * 100)}%`,
      );
      expect(page.container.querySelector('[title="MLX peak"]')).toBeNull();
      const rows = keyValueRows(page.container, 'Memory');
      expect(rows.get('Peak footprint')).toBe('80.0 GBhighest since start');
      expect(rows.get('MLX peak')).toBe('14.0 GBhighest since start');
      expect(rows.get('Physical footprint')).toBe(state.expectedFootprint);
    }
  });

  it('shows KV cache pool line in History Memory over time only when any bucket has memKvPoolAvg > 0', async () => {
    const base = runtimeSeries();
    const withKv: RuntimeSeries = {
      ...base,
      points: [{ ...base.points[0], memKvPoolAvg: 12 * GIB }],
    };
    const page = await mountEngine('/engine', { '/runtime/series': withKv });
    await push(live(), (text) => text.includes('Memory over time'));
    await waitFor(() => {
      const figure = byRole(page.container, 'figure', 'Memory over time');
      return (figure?.textContent ?? '').includes('KV cache pool');
    });
    const rows = chartTable(page.container, 'Memory over time');
    const filled = rows.find((row) => row[1] !== 'no data');
    expect(filled?.slice(1)).toEqual(['18', '12', '2', '30']);

    mounted?.unmount();
    mounted = undefined;
    api?.();
    api = undefined;

    // When memKvPoolAvg is 0 across all buckets, omit the KV cache pool line.
    const zeroKv: RuntimeSeries = {
      ...base,
      points: [{ ...base.points[0], memKvPoolAvg: 0 }],
    };
    const pageZero = await mountEngine('/engine', { '/runtime/series': zeroKv });
    await push(live(), (text) => text.includes('Memory over time'));
    const zeroRows = chartTable(pageZero.container, 'Memory over time');
    const zeroFilled = zeroRows.find((row) => row[1] !== 'no data');
    expect(zeroFilled?.slice(1)).toEqual(['18', '2', '30']);
    expect(byRole(pageZero.container, 'figure', 'Memory over time')?.textContent).not.toContain('KV cache pool');
  });

  it('holds the pool region in its loading state, then its error state, never the empty one', async () => {
    const held = deferred(runtimeSeries());
    const page = await mountEngine('/engine', { '/runtime/series': held.body });
    await push(live(), (text) => text.includes('Output rate'));
    const pool = (): HTMLElement | null => byRole(page.container, 'region', 'Block pool and batching');
    expect(pool()?.querySelector('[aria-busy="true"]')).not.toBeNull();
    expect(pool()?.textContent).not.toContain(ENGINE.pool.unread);
    act(() => held.release());
    await waitFor(() => (pool()?.textContent ?? '').includes('1,716 of 4,096 blocks held'));
    mounted?.unmount();
    mounted = undefined;
    api?.();
    api = undefined;
    const failed = await mountEngine('/engine', { '/runtime/series': STUB_FAILURE });
    await push(live(), (text) => text.includes('Output rate'));
    const region = (): HTMLElement | null => byRole(failed.container, 'region', 'Block pool and batching');
    await waitFor(() => (region()?.textContent ?? '').includes('Try again'));
    expect(region()?.textContent).not.toContain(ENGINE.pool.unread);
  });

  it('keeps the pool pressure badge and its count on one line', async () => {
    const page = await mountEngine();
    await push(live(), (text) => text.includes('Pool pressure'));
    const counters = byRole(page.container, 'region', 'Block pool and batching');
    const badge = [...(counters?.querySelectorAll('dd') ?? [])].find((dd) =>
      (dd.textContent ?? '').includes('Pool pressure'),
    );
    const line = badge?.querySelector('span.inline-flex');
    expect(line?.className.split(' ')).toContain('whitespace-nowrap');
    expect(line?.className.split(' ')).not.toContain('flex-wrap');
    expect(line?.textContent).toBe('Pool pressure3');
  });

  it('charts decode steps per batch size and reads the high-water mark as since load', async () => {
    const page = await mountEngine();
    await push(live(), (text) => text.includes('largest since load 4'));
    expect(chartTable(page.container, 'Decode batch size').map((row) => row.slice(0, 2))).toEqual([
      ['Batch of 1', '100'],
      ['Batch of 2', '300'],
      ['Batch of 4', '100'],
    ]);
    expect(page.text()).toContain('mean batch 2.2 · largest since load 4 · 500 steps');
    expect(page.text()).toContain('1,716 of 4,096 blocks held · at rest');
  });

  it('lets a long hint shrink before a numeric value in the Memory rows (happy-dom has no layout: the rules are read)', () => {
    const rules = cssRules('components/arc-x/key-value/key-value.module.css');
    expect(cssValue(rules, ".root[data-layout='rows'] .value[data-numeric] .text", 'flex')).toBe('none');
    expect(cssValue(rules, ".root[data-layout='rows'] .hint", 'flex')).toBe('0 1 auto');
    expect(cssValue(rules, ".root[data-layout='rows'] .hint", 'text-overflow')).toBe('ellipsis');
  });

  it('gives the rows of a list one shared label column, so the values start at the same x (the rules are read)', () => {
    const rules = cssRules('components/arc-x/key-value/key-value.module.css');
    expect(cssValue(rules, ".root[data-layout='rows']", 'grid-template-columns')).toBe(
      'fit-content(50%) minmax(0, 1fr)',
    );
    expect(cssValue(rules, ".root[data-layout='rows'] > .row", 'grid-template-columns')).toBe('subgrid');
    expect(cssValue(rules, ".root[data-layout='rows'] > .row", 'grid-column')).toBe('1 / -1');
  });

  it('prints the memory unit once: plain axis numbers under GB, no low-sample rings on gauges', async () => {
    const page = await mountEngine();
    await push(live(), (text) => text.includes('Memory over time'));
    const figure = (): Element | null => byRole(page.container, 'figure', 'Memory over time');
    await waitFor(() => (figure()?.querySelectorAll('[class*="gutter"] > span').length ?? 0) > 2);
    const ticks = [...(figure()?.querySelectorAll('[class*="gutter"] > span') ?? [])].map(
      (node) => node.textContent ?? '',
    );
    for (const tick of ticks) {
      expect(tick).not.toContain('B');
    }
    const rows = chartTable(page.container, 'Memory over time');
    const filled = rows.find((row) => row[1] !== 'no data');
    expect(filled?.slice(1)).toEqual(['18', '2', '30']);
    expect(rows.flat().some((cell) => cell.includes('n='))).toBe(false);
  });

  it('sums the history tiles', async () => {
    const page = await mountEngine();
    await push(live(), (text) => text.includes('observed'));
    expect(statValue(page.container, 'Rejected requests')).toBe('2');
    expect(statValue(page.container, 'Busy time')).toBe('50%');
    expect(page.text()).toContain('30.0 s of 1m 00s observed');
    expect(statValue(page.container, 'Peak in flight')).toBe('2');
    expect(statValue(page.container, 'Model loads')).toBe('1');
    expect(page.text()).toContain('Queue full');
    const tile = byRole(page.container, 'group', 'Rejected requests');
    const hint = [...(tile?.querySelectorAll('[title]') ?? [])].find((node) =>
      (node.getAttribute('title') ?? '').startsWith('HTTP 429'),
    );
    expect(hint?.textContent).toContain('Queue full');
    expect(hint?.className.split(' ')).not.toContain('flex-wrap');
    expect(hint?.querySelector('.truncate')?.textContent).toBe(hint?.getAttribute('title'));
  });

  it('counts the turns in flight per served model, and names the alias a client asked for under the model', async () => {
    const page = await mountEngine();
    const now = Date.now();
    await push(
      live({
        now,
        processes: [
          process({
            turns: [
              liveTurn('a', { model: 'mlx-local', modelId: 'qwen3-8b', startedAt: now - 30_000 }),
              liveTurn('b', { model: 'qwen3-8b', modelId: 'qwen3-8b', startedAt: now - 125_000 }),
            ],
          }),
        ],
      }),
      (text) => text.includes('mlx-local'),
    );
    const table = byRole(page.container, 'table', 'Turns in flight');
    const section = table?.closest('section');
    expect(section?.querySelector('header p')?.textContent).toBe('2 turns on 1 model');
    const rows = [...(table?.querySelectorAll('tbody tr') ?? [])];
    expect(rows.map((row) => row.getAttribute('data-trace-id'))).toEqual(['b', 'a']);
    expect(rows.map((row) => row.querySelector('[data-model]')?.getAttribute('data-model'))).toEqual([
      'qwen3-8b',
      'qwen3-8b',
    ]);
    expect(rows.map((row) => row.querySelector('[data-model-detail]')?.textContent ?? null)).toEqual([
      null,
      'asked for mlx-local',
    ]);
    expect(rows[1]?.querySelector('[data-model-detail] [title]')?.getAttribute('title')).toBe(
      'The client asked for mlx-local; this model served it.',
    );
    expect(section?.textContent).not.toContain('start');
  });

  it('counts two served models as two, whatever the clients asked for', async () => {
    const page = await mountEngine();
    await push(
      live({
        processes: [
          process({
            turns: [
              liveTurn('a', { model: 'claude-sonnet-4-5', modelId: 'qwen3-8b' }),
              liveTurn('b', { model: 'qwen3-0.6b', modelId: 'qwen3-0.6b' }),
            ],
          }),
        ],
      }),
      (text) => text.includes('2 turns on 2 models'),
    );
    const table = byRole(page.container, 'table', 'Turns in flight');
    expect(table?.querySelectorAll('[data-model-detail]').length).toBe(1);
  });

  it('keeps one flight row on its one model, with no alias line', async () => {
    const page = await mountEngine();
    await push(live(), (text) => text.includes('1 turn on 1 model'));
    expect(byRole(page.container, 'table', 'Turns in flight')?.querySelector('[data-model-detail]')).toBeNull();
  });

  it('links in-flight turns with a clientSession to their session page and marks delegate turns with a Delegate badge', async () => {
    const page = await mountEngine();
    const now = Date.now();
    await push(
      live({
        now,
        processes: [
          process({
            turns: [
              liveTurn('del-turn', {
                model: 'qwen3-8b',
                clientSession: '019a0000-0000-7000-8000-0000000000aa',
                clientSource: 'delegate',
                startedAt: now - 10_000,
              }),
              liveTurn('plain-turn', {
                model: 'qwen3-8b',
                clientSession: null,
                startedAt: now - 5_000,
              }),
            ],
          }),
        ],
      }),
      (text) => text.includes('Delegate'),
    );
    const table = byRole(page.container, 'table', 'Turns in flight')!;
    const delegateRow = table.querySelector('tr[data-trace-id="del-turn"]')!;
    const plainRow = table.querySelector('tr[data-trace-id="plain-turn"]')!;
    expect(delegateRow.querySelector('a[data-row-link]')?.getAttribute('href')).toBe(
      '/sessions/019a0000-0000-7000-8000-0000000000aa',
    );
    expect(delegateRow.textContent).toContain('Delegate');
    expect(plainRow.querySelector('a[data-row-link]')).toBeNull();
    expect(plainRow.textContent).not.toContain('Delegate');
  });

  it('shows waiting for active turns when a slot-waiting turn carries slotReason exclusive', async () => {
    const page = await mountEngine();
    const now = Date.now();
    await push(
      live({
        now,
        processes: [
          process({
            turns: [
              liveTurn('exclusive-wait', {
                startedAt: now - 15_000,
                phase: 'slot',
                slotMs: 12_000,
                slotReason: 'exclusive',
              }),
              liveTurn('lane-wait', {
                startedAt: now - 6_000,
                phase: 'slot',
                slotMs: 5_000,
                slotReason: null,
              }),
            ],
          }),
        ],
      }),
      (text) => text.includes('waiting for active turns'),
    );
    const table = byRole(page.container, 'table', 'Turns in flight');
    const exclusiveRow = table?.querySelector('tr[data-trace-id="exclusive-wait"]');
    const laneRow = table?.querySelector('tr[data-trace-id="lane-wait"]');
    expect(exclusiveRow?.textContent).toContain('waiting for active turns · 0:12');
    expect(laneRow?.textContent).toContain('no free lane · 0:05');
  });

  it('keeps the Loaded cell of the models table on one line in a column wide enough for it, the full text in its title', async () => {
    const page = await mountEngine();
    await push(live(), (text) => text.includes('1h ago'));
    const table = [...page.container.querySelectorAll('table')].find((node) =>
      [...node.querySelectorAll('thead th')].some((th) => (th.textContent ?? '').trim() === 'Loaded'),
    );
    const heads = [...(table?.querySelectorAll('thead th') ?? [])];
    const index = heads.findIndex((th) => (th.textContent ?? '').trim() === 'Loaded');
    expect(table?.querySelectorAll('colgroup col')[index]?.getAttribute('style')).toContain('width: 116px');
    const cell = table?.querySelector('tbody tr')?.children[index];
    const line = cell?.querySelector('span');
    expect(line?.className.split(' ')).toContain('whitespace-nowrap');
    expect(line?.getAttribute('title')).toBe('1h ago · 8.20 s');
  });

  it('offers Unload in the Loaded models header while a model is loaded', async () => {
    const page = await mountEngine();
    await push(live(), (text) => text.includes('1h ago'));
    const panel = [...page.container.querySelectorAll('section')].find((node) =>
      node.querySelector('h2')?.textContent?.includes('Loaded models'),
    );
    const button = [...(panel?.querySelectorAll('button') ?? [])].find(
      (node) => node.textContent === CHAT.engine.unload,
    );
    expect(button).toBeDefined();
  });

  it('prints the quant on the caption line under the model name, not beside it', async () => {
    const local = {
      name: 'Qwen3-8B-4bit',
      path: '/models/Qwen3-8B-4bit',
      modelType: 'qwen3',
      quant: 'affine-4bit',
      contextWindow: 40_960,
      sizeBytes: 15 * 1024 ** 3,
      fileCount: 1,
      servedIds: ['qwen3-8b'],
    };
    const page = await mountEngine('/engine', { '/models': { models: [local], warnings: [], dir: '/models' } });
    await push(live(), (text) => text.includes('affine-4bit · 15.0 GB on disk'));
    const caption = page.container.querySelector('[data-model-detail]');
    expect(caption?.textContent).toBe('affine-4bit · 15.0 GB on disk');
    const badge = caption?.closest('[data-model]');
    expect(badge?.getAttribute('data-model')).toBe('qwen3-8b');
    expect(caption?.parentElement?.parentElement).toBe(badge);
    expect(caption?.parentElement?.contains(badge?.firstElementChild ?? null)).toBe(false);
  });

  it('says how many experts each model holds in memory on the caption line, and nothing for a model without the record', async () => {
    const local = {
      name: 'qwen3.8-flash-next-gguf',
      path: '/models/qwen3.8-flash-next-gguf',
      modelType: 'qwen4_exp',
      quant: 'Q4_K_M',
      contextWindow: 262_144,
      sizeBytes: 71 * 1024 ** 3,
      fileCount: 1,
      servedIds: ['flash-next'],
    };
    const page = await mountEngine('/engine', { '/models': { models: [local], warnings: [], dir: '/models' } });
    const models = [
      liveModel('flash-next', { modelType: 'qwen4_exp', experts: { inMemory: 409, total: 512, streaming: true } }),
      liveModel('flash-direct', { modelType: 'qwen4_exp', experts: { inMemory: 512, total: 512, streaming: false } }),
      liveModel('flash-rows', { modelType: 'qwen4_exp', experts: { inMemory: 0, total: 512, streaming: true } }),
      liveModel('qwen3-8b', { experts: null }),
    ];
    await push(live({ processes: [process({ models, turns: [] })] }), (text) =>
      text.includes('Experts: streaming from SSD'),
    );
    const table = byRole(page.container, 'table', 'Loaded models');
    const detailOf = (name: string): string | null | undefined =>
      table?.querySelector(`tr[data-model="${name}"] [data-model-detail]`)?.textContent;
    // MUTATION: swap inMemory and total in the partial line -> "Experts: 512 of 409 in memory, streaming".
    expect(detailOf('flash-next')).toBe('Q4_K_M · 71.0 GB on disk · Experts: 409 of 512 in memory, streaming');
    expect(detailOf('flash-direct')).toBe('Experts: 512 of 512 in memory');
    expect(detailOf('flash-rows')).toBe('Experts: streaming from SSD');
    expect(table?.querySelector('tr[data-model="qwen3-8b"]')).not.toBeNull();
    expect(detailOf('qwen3-8b')).toBeUndefined();
    expect(page.text()).not.toContain('512 of 409');
  });

  it('gives every table card one frame: the card, not a second one around the table', async () => {
    const page = await mountEngine();
    await push(live(), (text) => text.includes('1h ago'));
    const tables = [...page.container.querySelectorAll('table[data-density]')];
    const captions = tables.map((table) => table.querySelector('caption')?.textContent);
    expect(captions).toEqual(expect.arrayContaining(['Loaded models', 'Model loads', 'Processes']));
    for (const table of tables) {
      let panels = 0;
      for (let node = table.parentElement; node && node !== page.container; node = node.parentElement)
        if (node.tagName === 'SECTION' && node.hasAttribute('data-padding')) panels += 1;
      expect(panels).toBe(1);
    }
  });

  it('the history tables drop columns by priority as the card narrows, and every shown column fits', () => {
    const ids = (columns: Parameters<typeof visibleColumns>[0], width: number): string[] =>
      visibleColumns(columns, width).map((column) => (column as { id: string }).id);
    const loads = loadColumnsOf();
    const procs = procColumnsOf(new Map());
    expect([360, 440, 560, 720].map((width) => ids(loads, width))).toEqual([
      ['when', 'model', 'result'],
      ['when', 'model', 'result', 'took'],
      ['when', 'model', 'result', 'took', 'kind'],
      ['when', 'model', 'result', 'took', 'kind'],
    ]);
    expect([360, 440, 560, 720].map((width) => ids(procs, width))).toEqual([
      ['started', 'ran', 'state'],
      ['started', 'ran', 'state', 'host'],
      ['started', 'ran', 'state', 'host', 'version'],
      ['started', 'ran', 'state', 'host', 'version', 'chip'],
    ]);
    const need = (columns: ReadonlyArray<{ flex?: true; minWidth?: number; width?: number | string }>): number =>
      columns.reduce(
        (sum, column) =>
          sum + (column.flex === true ? (column.minWidth ?? 120) : typeof column.width === 'number' ? column.width : 0),
        0,
      );
    for (const width of [360, 440, 560, 720]) {
      expect(need(visibleColumns(loads, width))).toBeLessThanOrEqual(width);
      expect(need(visibleColumns(procs, width))).toBeLessThanOrEqual(width);
    }
    expect(loads.filter((column) => column.flex === true).map((column) => column.id)).toEqual(['model']);
  });

  it('prints a long model name whole in its load row with the name as its title; a process with no exit says so', async () => {
    const long = 'qwen3.6-35b-a3b-agentworld-instruct-ud-q4-k-xl-mlx-dwq-8bits';
    const base = runtimeSeries();
    const series = { ...base, loads: base.loads.map((load) => ({ ...load, model: long })) };
    const page = await mountEngine('/engine', { '/runtime/series': series });
    await waitFor(() => page.text().includes('No exit record'));
    expect(page.text()).not.toContain('Ended without exit');
    const cell = page.container.querySelector(`table [title="${long}"]`);
    expect([...cell!.querySelectorAll('[aria-hidden="true"]')].map((n) => n.textContent).join('')).toBe(long);
  });

  it('has exactly one polite live region', async () => {
    const page = await mountEngine();
    await push(live(), (text) => text.includes('Output rate'));
    await waitFor(() =>
      (page.container.querySelector('[aria-live]')?.textContent ?? '').includes('Inference running.'),
    );
    const regions = [...page.container.querySelectorAll('[aria-live]')].filter(
      (node) => node.getAttribute('aria-live') !== 'off',
    );
    expect(regions).toHaveLength(1);
    expect(regions[0].getAttribute('aria-live')).toBe('polite');
  });

  it('shows memory pressure alerts, Memory panel badges, and preserves the single aria-live region', async () => {
    const page = await mountEngine();
    const liveRegions = () =>
      [...page.container.querySelectorAll('[aria-live]')].filter((node) => node.getAttribute('aria-live') !== 'off');

    // 1) Healthy governor: no alert, Memory panel shows Normal host memory and no Prefix cache row.
    await push(live({ processes: [process({ governor: governor({ hostSpareBytes: 18 * GIB }) })] }), (text) =>
      text.includes('Host memory'),
    );
    expect(page.text()).not.toContain(ENGINE.memoryPressure.warningTitle);
    expect(page.text()).not.toContain(ENGINE.memoryPressure.refusedTitle);
    expect(page.text()).not.toContain(ENGINE.memoryPressure.criticalTitle);
    const healthyRows = keyValueRows(page.container, 'Memory');
    expect(healthyRows.get('Host memory')).toContain('Normal · 18.0 GB spare');
    expect(healthyRows.has('Prefix cache')).toBe(false);
    expect(healthyRows.has('Metal OOM')).toBe(false);

    // 2) Warning pressure (no SSD spill): warning alert + High badge in Memory panel.
    await push(
      live({
        processes: [
          process({
            governor: governor({
              pressure: 'warning',
              hostPressure: 'warning',
              growthAllowed: false,
              hostSpareBytes: 2 * GIB,
            }),
          }),
        ],
      }),
      (text) => text.includes(ENGINE.memoryPressure.warningTitle),
    );
    expect(page.text()).toContain('System memory is tight (2.0 GB spare). In-memory cache growth is paused');
    expect(keyValueRows(page.container, 'Memory').get('Host memory')).toContain('High2.0 GB spare');
    expect(liveRegions()).toHaveLength(1);
    expect(liveRegions()[0].textContent).toContain('Memory pressure is high.');

    // 3) Warning pressure with SSD spilling: SSD-spill copy + Prefix cache row.
    await push(
      live({
        processes: [
          process({
            governor: governor({
              pressure: 'warning',
              hostPressure: 'warning',
              growthAllowed: false,
              hostSpareBytes: 2 * GIB,
              diskStatePublications: 5,
            }),
          }),
        ],
      }),
      (text) => text.includes('spilling to SSD'),
    );
    expect(page.text()).toContain('Prefix cache states are spilling to SSD (5 saved to disk)');
    expect(keyValueRows(page.container, 'Memory').get('Prefix cache')).toContain('5 saved to SSD');

    // 4) Refused prefix cache saves (non-critical): refused alert + Cache limited badge.
    await push(
      live({
        processes: [
          process({
            governor: governor({
              pressure: 'warning',
              hostPressure: 'warning',
              growthAllowed: false,
              hostSpareBytes: 2 * GIB,
              hostSpareReserveBytes: 4 * GIB,
              publicationsRefused: 3,
              diskStatePublications: 5,
            }),
          }),
        ],
      }),
      (text) => text.includes(ENGINE.memoryPressure.refusedTitle),
    );
    expect(page.text()).toContain('Memory pressure blocked 3 prefix cache saves (2.0 GB spare, 4.0 GB reserve).');
    expect(keyValueRows(page.container, 'Memory').get('Prefix cache')).toContain('Cache limited3 saves blocked');
    expect(liveRegions()).toHaveLength(1);
    expect(liveRegions()[0].textContent).toContain('Prefix cache limited by memory (3 saves blocked).');

    // 5) Critical pressure: danger alert (role="alert") + Critical badge, still exactly one aria-live region.
    await push(
      live({
        processes: [
          process({
            governor: governor({
              pressure: 'critical',
              hostPressure: 'critical',
              growthAllowed: false,
              hostSpareBytes: 512 * 1024 * 1024,
              publicationsRefused: 3,
            }),
          }),
        ],
      }),
      (text) => text.includes(ENGINE.memoryPressure.criticalTitle),
    );
    expect(byRole(page.container, 'alert')?.textContent).toContain(ENGINE.memoryPressure.criticalBody);
    expect(keyValueRows(page.container, 'Memory').get('Host memory')).toContain('Critical512 MB spare');
    expect(liveRegions()).toHaveLength(1);
    expect(liveRegions()[0].getAttribute('aria-live')).toBe('polite');
    expect(liveRegions()[0].textContent).toContain('Memory pressure is critical.');

    // 6) Critical pressure with Metal OOM: critical OOM copy + Metal OOM row in danger state.
    await push(
      live({
        processes: [
          process({
            governor: governor({
              pressure: 'critical',
              hostPressure: 'critical',
              growthAllowed: false,
              hostSpareBytes: 512 * 1024 * 1024,
              publicationsRefused: 0,
              metalOutOfMemory: 2,
            }),
          }),
        ],
      }),
      (text) => text.includes('2 Metal out-of-memory errors'),
    );
    expect(byRole(page.container, 'alert')?.textContent).toContain('2 Metal out-of-memory errors');
    expect(keyValueRows(page.container, 'Memory').get('Metal OOM')).toBe('Critical2 in this process');
    const criticalOomBadge = [...page.container.querySelectorAll('dl[aria-label="Memory"] dt')]
      .find((dt) => dt.textContent === 'Metal OOM')
      ?.nextElementSibling?.querySelector('span.inline-flex > span');
    expect(criticalOomBadge?.className).toContain('danger');

    // 7) Recovery to normal pressure with historical Metal OOM: critical alert clears, Memory panel retains count.
    await push(
      live({
        processes: [
          process({
            governor: governor({
              pressure: 'normal',
              hostPressure: 'normal',
              growthAllowed: true,
              hostSpareBytes: 18 * GIB,
              publicationsRefused: 0,
              metalOutOfMemory: 2,
            }),
          }),
        ],
      }),
      (text) => text.includes('Recovered'),
    );
    expect(page.text()).not.toContain(ENGINE.memoryPressure.criticalTitle);
    expect(page.text()).not.toContain(ENGINE.memoryPressure.warningTitle);
    expect(page.text()).not.toContain(ENGINE.memoryPressure.refusedTitle);
    expect(byRole(page.container, 'alert')).toBeNull();
    const recoveredRows = keyValueRows(page.container, 'Memory');
    expect(recoveredRows.get('Host memory')).toContain('Normal · 18.0 GB spare');
    expect(recoveredRows.get('Metal OOM')).toBe('Recovered2 in this process');
    expect(liveRegions()).toHaveLength(1);
    expect(liveRegions()[0].textContent).not.toContain('Memory pressure is critical.');
  });

  it('clears the critical alert after Metal OOM recovery while surfacing the historical count in the Memory panel', async () => {
    const page = await mountEngine();
    await push(
      live({
        processes: [
          process({
            governor: governor({
              pressure: 'normal',
              hostPressure: 'normal',
              growthAllowed: true,
              hostSpareBytes: 18 * GIB,
              publicationsRefused: 0,
              metalOutOfMemory: 2,
            }),
          }),
        ],
      }),
      (text) => text.includes('Metal OOM'),
    );

    expect(page.text()).not.toContain(ENGINE.memoryPressure.criticalTitle);
    expect(byRole(page.container, 'alert')).toBeNull();
    const rows = keyValueRows(page.container, 'Memory');
    expect(rows.get('Host memory')).toContain('Normal · 18.0 GB spare');
    expect(rows.get('Metal OOM')).toBe('Recovered2 in this process');
    const oomBadge = [...page.container.querySelectorAll('dl[aria-label="Memory"] dt')]
      .find((dt) => dt.textContent === 'Metal OOM')
      ?.nextElementSibling?.querySelector('span.inline-flex > span');
    expect(oomBadge?.className).toContain('warning');
    expect(oomBadge?.className).not.toContain('danger');

    // Refused saves after returning to normal pressure use the earlier-in-this-run warning copy, not critical.
    await push(
      live({
        processes: [
          process({
            governor: governor({
              pressure: 'normal',
              hostPressure: 'normal',
              growthAllowed: true,
              hostSpareBytes: 18 * GIB,
              publicationsRefused: 2,
              metalOutOfMemory: 2,
            }),
          }),
        ],
      }),
      (text) => text.includes('earlier in this run'),
    );
    expect(byRole(page.container, 'alert')).toBeNull();
    expect(page.text()).toContain('Memory pressure blocked 2 prefix cache saves earlier in this run.');
    expect(keyValueRows(page.container, 'Memory').get('Metal OOM')).toBe('Recovered2 in this process');
  });
});
