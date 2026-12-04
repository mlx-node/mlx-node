/**
 * The app's own update in the Control Panel: MAIN's last state, answered by `GET /api/app/update` and pushed on the live
 * channel, and the window's actions handed back to MAIN, with a clear 503 in any runtime outside the app.
 */

import { mkdirSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { afterEach, beforeEach, describe, expect, it } from 'vite-plus/test';

import type { ApiContext } from '../src/api/context.js';
import { dispatch, routeThreadFor } from '../src/api/dispatch.js';
import type { ApiResponse } from '../src/api/errors.js';
import { ANSWERS_RUNNING, NO_APP_UPDATE_CONTROL } from '../src/api/handlers/app.js';
import {
  AppUpdateFeed,
  readAppUpdateAction,
  readAppUpdateState,
  type AppUpdateAction,
  type AppUpdateState,
} from '../src/app-update.js';
import type { LiveEvent } from '../src/live.js';
import { createDashboardRuntime, type DashboardRuntime } from '../src/runtime.js';

const READY: AppUpdateState = {
  status: 'ready',
  version: '0.0.29',
  percent: null,
  mode: 'install',
  announce: '0.0.29',
  checkedAt: 1_700_000_000_000,
};

function call(ctx: Partial<ApiContext>, method: string, body?: unknown): Promise<ApiResponse> {
  return dispatch(ctx as ApiContext, {
    method,
    pathname: '/api/app/update',
    query: new URLSearchParams(),
    body: body ?? null,
  });
}

describe('the app update state', () => {
  it('reads a state with exactly its six keys and valid values', () => {
    expect(readAppUpdateState(READY)).toEqual(READY);
    const downloading = { ...READY, status: 'downloading', percent: 42, announce: null, checkedAt: null };
    expect(readAppUpdateState(downloading)).toEqual(downloading);
    const none = { ...READY, status: 'disabled', version: null, mode: 'none', announce: null };
    expect(readAppUpdateState(none)).toEqual(none);
  });

  it.each<[string, unknown]>([
    ['null', null],
    ['an array', [READY]],
    ['a key too many', { ...READY, extra: true }],
    ['a key missing', { ...READY, checkedAt: undefined }],
    ['an unknown status', { ...READY, status: 'installed' }],
    ['an unknown mode', { ...READY, mode: 'winget' }],
    ['a percent over 100', { ...READY, percent: 101 }],
    ['a fractional percent', { ...READY, percent: 4.5 }],
    ['a version with a space', { ...READY, version: '0.0.29 beta' }],
    ['a long version', { ...READY, version: '1'.repeat(33) }],
    ['an empty announce', { ...READY, announce: '' }],
    ['a negative check time', { ...READY, checkedAt: -1 }],
  ])('refuses %s', (_name, value) => {
    expect(readAppUpdateState(value)).toBe(null);
  });

  it('reads an action body of exactly {action}', () => {
    for (const action of ['restart', 'check', 'download', 'seen']) expect(readAppUpdateAction({ action })).toBe(action);
    expect(readAppUpdateAction({ action: 'install' })).toBe(null);
    expect(readAppUpdateAction({ action: 'restart', now: true })).toBe(null);
    expect(readAppUpdateAction(null)).toBe(null);
    expect(readAppUpdateAction('restart')).toBe(null);
  });
});

describe('app update routes — handlers', () => {
  it('answer on the transport thread', () => {
    expect(routeThreadFor('GET', '/api/app/update')).toBe('main');
    expect(routeThreadFor('POST', '/api/app/update')).toBe('main');
    expect(routeThreadFor('DELETE', '/api/app/update')).toBe(null);
  });

  it('GET answers the last state, and null before one or outside the app', async () => {
    const appUpdate = new AppUpdateFeed();
    expect(await call({ appUpdate }, 'GET')).toEqual({ ok: true, status: 200, body: { state: null } });
    appUpdate.set(READY);
    expect(await call({ appUpdate }, 'GET')).toEqual({ ok: true, status: 200, body: { state: READY } });
    expect(await call({}, 'GET')).toEqual({ ok: true, status: 200, body: { state: null } });
  });

  it('POST hands each action to MAIN once', async () => {
    const asked: AppUpdateAction[] = [];
    const ctx = { appUpdateControl: (action: AppUpdateAction) => void asked.push(action) };
    for (const action of ['restart', 'check', 'download', 'seen'] as const) {
      expect(await call(ctx, 'POST', { action })).toEqual({ ok: true, status: 200, body: { requested: action } });
    }
    expect(asked).toEqual(['restart', 'check', 'download', 'seen']);
  });

  it('POST refuses a plain restart while answers run, and hands a confirmed one to MAIN as restart', async () => {
    const asked: AppUpdateAction[] = [];
    let busy = ['conv-1'];
    const ctx = {
      appUpdateControl: (action: AppUpdateAction) => void asked.push(action),
      chat: { busyConversations: () => busy },
    } as unknown as Partial<ApiContext>;
    expect(await call(ctx, 'POST', { action: 'restart' })).toMatchObject({
      ok: false,
      code: 'E_CONFLICT',
      status: 409,
      reason: ANSWERS_RUNNING,
    });
    expect(asked).toEqual([]);
    expect(await call(ctx, 'POST', { action: 'restart-anyway' })).toMatchObject({ ok: true, status: 200 });
    busy = [];
    expect(await call(ctx, 'POST', { action: 'restart' })).toMatchObject({ ok: true, status: 200 });
    expect(asked).toEqual(['restart', 'restart']);
  });

  it('POST refuses another body, and one the transport could not parse, without asking', async () => {
    const asked: AppUpdateAction[] = [];
    const ctx = { appUpdateControl: (action: AppUpdateAction) => void asked.push(action) };
    for (const body of [null, {}, { action: 'install' }, { action: 'restart', force: true }]) {
      expect(await call(ctx, 'POST', body)).toMatchObject({ ok: false, code: 'E_BAD_REQUEST', status: 400 });
    }
    const unparsed = await dispatch(ctx as unknown as ApiContext, {
      method: 'POST',
      pathname: '/api/app/update',
      query: new URLSearchParams(),
      body: null,
      bodyError: 'Malformed JSON body',
    });
    expect(unparsed).toMatchObject({ ok: false, code: 'E_BAD_REQUEST' });
    expect(asked).toEqual([]);
  });

  it('POST answers 503 no-app-update-control outside the desktop app', async () => {
    expect(await call({}, 'POST', { action: 'check' })).toEqual({
      ok: false,
      code: 'E_UNAVAILABLE',
      status: 503,
      message: 'Only the Portato app can update itself.',
      reason: NO_APP_UPDATE_CONTROL,
    });
  });
});

describe('app update — the runtime', () => {
  let base: string;
  let runtime: DashboardRuntime | undefined;

  beforeEach(() => {
    base = mkdtempSync(join(tmpdir(), 'dash-app-update-'));
    mkdirSync(join(base, 'models'), { recursive: true });
    mkdirSync(join(base, 'traces'), { recursive: true });
  });

  afterEach(async () => {
    await runtime?.close();
    runtime = undefined;
    rmSync(base, { recursive: true, force: true });
  });

  function start(appUpdateControl?: (action: AppUpdateAction) => void): DashboardRuntime {
    runtime = createDashboardRuntime({
      inProcessWorker: true,
      dbPath: ':memory:',
      modelsDir: join(base, 'models'),
      tracesDir: join(base, 'traces'),
      supervisorPath: join(base, 'supervisor.json'),
      agentHome: join(base, 'agent-home'),
      chat: { tempRoots: [], root: join(base, 'chat'), homeDir: join(base, 'home') },
      probeHostGpu: async () => undefined,
      appUpdateControl,
    });
    return runtime;
  }

  it('keeps a valid state for GET, drops an invalid one, and wires the control to POST', async () => {
    const asked: AppUpdateAction[] = [];
    const rt = start((action) => void asked.push(action));
    expect(await rt.call({ method: 'GET', path: '/api/app/update' })).toMatchObject({ body: { state: null } });
    expect(rt.setAppUpdate(READY)).toBe(true);
    expect(rt.setAppUpdate({ ...READY, status: 'nope' })).toBe(false);
    expect(await rt.call({ method: 'GET', path: '/api/app/update' })).toMatchObject({ body: { state: READY } });
    expect(await rt.call({ method: 'POST', path: '/api/app/update', body: { action: 'seen' } })).toMatchObject({
      ok: true,
    });
    expect(asked).toEqual(['seen']);
  });

  it('pushes the current state to a new live watch at once, and each new one after', () => {
    const rt = start();
    const early: LiveEvent[] = [];
    const stopEarly = rt.watchLive((event) => early.push(event));
    expect(early.filter((e) => e.type === 'app-update')).toEqual([]);
    rt.setAppUpdate(READY);
    expect(early.filter((e) => e.type === 'app-update')).toEqual([{ type: 'app-update', state: READY }]);

    const late: LiveEvent[] = [];
    const stopLate = rt.watchLive((event) => late.push(event));
    expect(late.filter((e) => e.type === 'app-update')).toEqual([{ type: 'app-update', state: READY }]);

    stopEarly();
    const seen = { ...READY, announce: null };
    rt.setAppUpdate(seen);
    expect(early.filter((e) => e.type === 'app-update')).toHaveLength(1);
    expect(late.filter((e) => e.type === 'app-update').at(-1)).toEqual({ type: 'app-update', state: seen });
    stopLate();
  });
});
