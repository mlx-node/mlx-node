import { createServer, type Server } from 'node:http';
import type { AddressInfo } from 'node:net';

import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

vi.mock('@mlx-node/core', () => ({ __internal__: { clearCache: () => {} } }));

import type { ModelPreloader } from '../../packages/server/src/endpoints/models.js';
import { createHandler } from '../../packages/server/src/handler.js';
import { createIdleSweeper } from '../../packages/server/src/idle-sweeper.js';
import { ModelWorkCoordinator } from '../../packages/server/src/model-work-coordinator.js';
import { ModelRegistry } from '../../packages/server/src/registry.js';

/**
 * `POST /v1/models/preload` at the handler: the token gate, the method, the body, the unknown name, the busy engine
 * that answers "no" at once without waiting, and the load that runs in the writer slot.
 */

const TOKEN = 'preload-test-token';

let servers: Server[] = [];

afterEach(async () => {
  const open = servers;
  servers = [];
  for (const server of open) {
    server.closeAllConnections();
    await new Promise<void>((resolve) => server.close(() => resolve()));
  }
});

async function serve(options: { preloadModel?: ModelPreloader; coordinator?: ModelWorkCoordinator }): Promise<string> {
  const handler = createHandler(new ModelRegistry(), {
    authToken: TOKEN,
    modelWorkCoordinator: options.coordinator ?? new ModelWorkCoordinator(),
    idleSweeper: createIdleSweeper(10, () => {}),
    ...(options.preloadModel === undefined ? {} : { preloadModel: options.preloadModel }),
  });
  const server = createServer((req, res) => void handler(req, res));
  servers.push(server);
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  return `http://127.0.0.1:${(server.address() as AddressInfo).port}/v1/models/preload`;
}

function preloader(
  answer = true,
): ModelPreloader & { load: ReturnType<typeof vi.fn<(name: string) => Promise<boolean>>> } {
  return { serves: (name) => name === 'beta', load: vi.fn(async () => answer) };
}

const post = (url: string, body: unknown = { model: 'beta' }, token: string | null = TOKEN, method = 'POST') =>
  fetch(url, {
    method,
    headers: { 'content-type': 'application/json', ...(token === null ? {} : { 'x-api-key': token }) },
    ...(method === 'POST' ? { body: typeof body === 'string' ? body : JSON.stringify(body) } : {}),
  });

describe('POST /v1/models/preload', () => {
  it('needs the token and POST', async () => {
    const preload = preloader();
    const url = await serve({ preloadModel: preload });
    expect((await post(url, undefined, null)).status).toBe(401);
    expect((await post(url, undefined, 'wrong')).status).toBe(401);
    expect((await post(url, undefined, TOKEN, 'GET')).status).toBe(405);
    expect(preload.load).not.toHaveBeenCalled();
  });

  it('a body with no model name is a 400, and a name the host does not serve is a 404', async () => {
    const preload = preloader();
    const url = await serve({ preloadModel: preload });
    expect((await post(url, 'not json')).status).toBe(400);
    expect((await post(url, {})).status).toBe(400);
    expect((await post(url, { model: 7 })).status).toBe(400);
    const unknown = await post(url, { model: 'gamma' });
    expect(unknown.status).toBe(404);
    expect(((await unknown.json()) as { error: { type: string } }).error.type).toBe('not_found_error');
    expect(preload.load).not.toHaveBeenCalled();
  });

  // Mutation: the load called outside `withModelLoad` → red (`held` is false).
  it('idle: loads in the writer slot and answers what the host decided', async () => {
    for (const answer of [true, false]) {
      const coordinator = new ModelWorkCoordinator();
      let held = false;
      const preload = preloader(answer);
      preload.load.mockImplementation(async () => {
        held = coordinator.writerActive;
        return answer;
      });
      const url = await serve({ preloadModel: preload, coordinator });
      const res = await post(url);
      expect(res.status).toBe(200);
      expect(await res.json()).toEqual({ preloaded: answer });
      expect(preload.load).toHaveBeenCalledWith('beta');
      expect(held).toBe(true);
    }
  });

  // Mutation: the busy check removed → red (the preload waits for the slot, then loads).
  it.each(['reader', 'writer', 'queued writer', 'request admitted for a load'] as const)(
    'a %s on the engine is a "no" at once, and nothing loads',
    async (kind) => {
      const coordinator = new ModelWorkCoordinator();
      let release = (): void => {};
      const hold = new Promise<void>((resolve) => {
        release = resolve;
      });
      const work: Array<Promise<unknown>> = [];
      let admission: { release(): void } | undefined;
      if (kind === 'reader') work.push(coordinator.withInference(() => hold));
      if (kind === 'writer') work.push(coordinator.withModelLoad(() => hold));
      if (kind === 'queued writer') {
        work.push(coordinator.withInference(() => hold));
        work.push(coordinator.withModelLoad(async () => {}));
      }
      if (kind === 'request admitted for a load') admission = coordinator.beginRequestLoadAdmission('alpha');
      const preload = preloader();
      const url = await serve({ preloadModel: preload, coordinator });
      const res = await post(url);
      expect(res.status).toBe(200);
      expect(await res.json()).toEqual({ preloaded: false });
      expect(preload.load).not.toHaveBeenCalled();
      release();
      admission?.release();
      await Promise.all(work);
      expect(await (await post(url)).json()).toEqual({ preloaded: true });
    },
  );

  it('is not a route on a handler with no preloader', async () => {
    const url = await serve({});
    expect((await post(url)).status).toBe(404);
  });
});
