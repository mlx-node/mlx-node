/**
 * The Engine page's Start / Stop routes: a request handed to the runtime's `engineControl` (the desktop app's MAIN),
 * and a clear 503 in any runtime without one.
 */

import { mkdirSync, mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { afterEach, beforeEach, describe, expect, it } from 'vite-plus/test';

import type { ApiContext, EngineAction } from '../src/api/context.js';
import { dispatch, routeThreadFor } from '../src/api/dispatch.js';
import type { ApiResponse } from '../src/api/errors.js';
import { NO_ENGINE_CONTROL } from '../src/api/handlers/engine.js';
import { createDashboardRuntime, type DashboardRuntime } from '../src/runtime.js';

function post(ctx: Partial<ApiContext>, path: string, body?: unknown): Promise<ApiResponse> {
  return dispatch(ctx as ApiContext, { method: 'POST', pathname: path, query: new URLSearchParams(), body });
}

describe('engine routes — handlers', () => {
  it('answer on the transport thread', () => {
    expect(routeThreadFor('POST', '/api/engine/start')).toBe('main');
    expect(routeThreadFor('POST', '/api/engine/stop')).toBe('main');
    expect(routeThreadFor('GET', '/api/engine/start')).toBe(null);
  });

  it('hand start and stop to engineControl once each', async () => {
    const asked: EngineAction[] = [];
    const ctx = { engineControl: (action: EngineAction) => void asked.push(action) };
    expect(await post(ctx, '/api/engine/start')).toEqual({ ok: true, status: 200, body: { requested: 'start' } });
    expect(await post(ctx, '/api/engine/stop', {})).toEqual({ ok: true, status: 200, body: { requested: 'stop' } });
    expect(asked).toEqual(['start', 'stop']);
  });

  it('refuse a body, and a body the transport could not parse, without asking', async () => {
    const asked: EngineAction[] = [];
    const ctx = { engineControl: (action: EngineAction) => void asked.push(action) };
    const withBody = await post(ctx, '/api/engine/stop', { force: true });
    expect(withBody).toMatchObject({ ok: false, code: 'E_BAD_REQUEST', status: 400 });
    const unparsed = await dispatch(ctx as unknown as ApiContext, {
      method: 'POST',
      pathname: '/api/engine/start',
      query: new URLSearchParams(),
      body: null,
      bodyError: 'Malformed JSON body',
    });
    expect(unparsed).toMatchObject({ ok: false, code: 'E_BAD_REQUEST' });
    expect(asked).toEqual([]);
  });

  it('answer 503 no-engine-control outside the desktop app', async () => {
    for (const path of ['/api/engine/start', '/api/engine/stop']) {
      expect(await post({}, path)).toEqual({
        ok: false,
        code: 'E_UNAVAILABLE',
        status: 503,
        message: 'Only the Portato app can start or stop its engine.',
        reason: NO_ENGINE_CONTROL,
      });
    }
  });
});

describe('engine routes — the runtime option', () => {
  let base: string;
  let runtime: DashboardRuntime | undefined;

  beforeEach(() => {
    base = mkdtempSync(join(tmpdir(), 'dash-engine-'));
    mkdirSync(join(base, 'models'), { recursive: true });
    mkdirSync(join(base, 'traces'), { recursive: true });
  });

  afterEach(async () => {
    await runtime?.close();
    runtime = undefined;
    rmSync(base, { recursive: true, force: true });
  });

  function start(engineControl?: (action: EngineAction) => void): DashboardRuntime {
    runtime = createDashboardRuntime({
      inProcessWorker: true,
      dbPath: ':memory:',
      modelsDir: join(base, 'models'),
      tracesDir: join(base, 'traces'),
      agentHome: join(base, 'agent-home'),
      chat: { tempRoots: [], root: join(base, 'chat'), homeDir: join(base, 'home') },
      probeHostGpu: async () => undefined,
      engineControl,
    });
    return runtime;
  }

  it('wires engineControl to the routes, and says so on /api/host', async () => {
    const asked: EngineAction[] = [];
    const rt = start((action) => void asked.push(action));
    const host = await rt.call({ method: 'GET', path: '/api/host' });
    expect(host.ok && (host.body as { engineControl: boolean }).engineControl).toBe(true);
    expect(await rt.call({ method: 'POST', path: '/api/engine/stop' })).toMatchObject({ ok: true });
    expect(asked).toEqual(['stop']);
  });

  it('without engineControl: /api/host says false and the routes answer 503', async () => {
    const rt = start();
    const host = await rt.call({ method: 'GET', path: '/api/host' });
    expect(host.ok && (host.body as { engineControl: boolean }).engineControl).toBe(false);
    expect(await rt.call({ method: 'POST', path: '/api/engine/start' })).toMatchObject({
      ok: false,
      code: 'E_UNAVAILABLE',
      reason: NO_ENGINE_CONTROL,
    });
  });
});
