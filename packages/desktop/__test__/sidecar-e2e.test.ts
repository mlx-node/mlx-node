/**
 * The built INFERENCE entry, forked as a real process, talking to a real
 * `InferenceHost` over the real wire protocol.
 *
 * `sidecar.test.ts` drives `runSidecar` against a stub host, which proves the
 * rules but cannot prove the one thing the entry is for: that
 * `createInferenceHost({ port: 0 })` reports the port it bound and that the
 * addon loads at all in a forked child. Both are only observable in a process
 * that actually did it.
 *
 * Skipped when the addon or the build is absent — both are gitignored and built
 * out of band, so "missing" is the normal state of a fresh checkout.
 */

import { fork } from 'node:child_process';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

import { afterEach, describe, expect, it } from 'vite-plus/test';

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '../../..');
const ENTRY = resolve(ROOT, 'packages/desktop/dist/inference/index.js');
const ADDON = resolve(ROOT, 'packages/core/mlx-core.darwin-arm64.node');
const RUNNABLE = existsSync(ENTRY) && existsSync(ADDON);

const dirs: string[] = [];
const kids: { kill(signal?: NodeJS.Signals): void }[] = [];

afterEach(() => {
  for (const child of kids.splice(0)) child.kill('SIGKILL');
  for (const dir of dirs.splice(0)) rmSync(dir, { recursive: true, force: true });
});

/** An entry that `detectModelType` recognises but nothing loads. */
function addModel(modelsDir: string, name: string): void {
  mkdirSync(join(modelsDir, name), { recursive: true });
  writeFileSync(join(modelsDir, name, 'config.json'), JSON.stringify({ model_type: 'qwen3' }));
}

function fakeModelsDir(names: readonly string[]): { home: string; modelsDir: string } {
  const home = mkdtempSync(join(tmpdir(), 'mlx-sidecar-e2e-'));
  dirs.push(home);
  const modelsDir = join(home, 'models');
  mkdirSync(modelsDir);
  for (const name of names) addModel(modelsDir, name);
  return { home, modelsDir };
}

interface Live {
  send(payload: unknown, id: number): Promise<{ ok: boolean; value?: unknown; error?: string }>;
  url: string;
  pid: number;
  home: string;
  stderr: string[];
  exit: Promise<{ code: number | null; signal: string | null }>;
  kill(signal: NodeJS.Signals): void;
}

async function startSidecar(
  env: Record<string, string> = {},
  models: readonly string[] = ['tiny-qwen3'],
): Promise<Live> {
  const { home, modelsDir } = fakeModelsDir(models);
  // The engine's own defaults are under test, not the developer's shell.
  const inherited = { ...process.env };
  delete inherited.MLX_PERSIST_PAGED_CACHE;
  delete inherited.MLX_AGENT_METRICS;
  const child = fork(ENTRY, [], {
    env: {
      ...inherited,
      // The child must not write a response store into the developer's real
      // ~/.mlx-node; `resolveMlxNodeHome()` is `$HOME/.mlx-node`.
      HOME: home,
      MLX_MODELS_DIR: modelsDir,
      // The whole point: the FILE, not its directory. See `child-env.ts`.
      NAPI_RS_NATIVE_LIBRARY_PATH: ADDON,
      ...env,
    },
    stdio: ['ignore', 'pipe', 'pipe', 'ipc'],
    serialization: 'advanced',
  });
  kids.push(child);

  const stderr: string[] = [];
  child.stderr?.on('data', (chunk: Buffer) => stderr.push(chunk.toString('utf8')));

  const exit = new Promise<{ code: number | null; signal: string | null }>((res) => {
    child.on('exit', (code, signal) => res({ code, signal }));
  });

  const url = await new Promise<string>((res, rej) => {
    const timer = setTimeout(() => rej(new Error(`no mlx:ready in 90s; stderr: ${stderr.join('')}`)), 90_000);
    child.on('message', (message: { kind?: string; url?: string }) => {
      if (message?.kind !== 'mlx:ready') return;
      clearTimeout(timer);
      res(message.url as string);
    });
    void exit.then(({ code }) => {
      clearTimeout(timer);
      rej(new Error(`sidecar exited ${code} before announcing; stderr: ${stderr.join('')}`));
    });
  });

  return {
    url,
    pid: child.pid!,
    home,
    stderr,
    exit,
    kill: (signal) => child.kill(signal),
    send(payload, id) {
      return new Promise((res, rej) => {
        const timer = setTimeout(() => rej(new Error(`request ${id} never answered`)), 30_000);
        const onMessage = (message: { kind?: string; id?: number; ok?: boolean }): void => {
          if (message?.kind !== 'mlx:response' || message.id !== id) return;
          clearTimeout(timer);
          child.off('message', onMessage);
          res(message as { ok: boolean });
        };
        child.on('message', onMessage);
        child.send({ kind: 'mlx:request', id, payload });
      });
    },
  };
}

describe.skipIf(!RUNNABLE)('the built sidecar entry', () => {
  it('announces the port it actually bound', { timeout: 120_000 }, async () => {
    const live = await startSidecar();

    // The socket is the authority. Reaching /health on the announced URL is the
    // only evidence that the handshake is honest — the URL is a string until
    // something connects to it.
    const response = await fetch(new URL('/health', live.url));
    expect(response.ok).toBe(true);
    const health = (await response.json()) as { status: string };
    expect(typeof health.status).toBe('string');

    // …and it is THIS process answering, not something else that happens to be
    // on that port.
    const info = await live.send({ op: 'info' }, 1);
    expect(info.ok).toBe(true);
    expect((info.value as { url: string }).url).toBe(live.url);
    expect(new URL(live.url).port).toBe(String((info.value as { port: number }).port));
  });

  it('serves the models it discovered', { timeout: 120_000 }, async () => {
    const live = await startSidecar();
    const models = await live.send({ op: 'models' }, 1);
    expect(models.ok).toBe(true);
    expect(models.value).toEqual([expect.objectContaining({ name: 'tiny-qwen3', modelType: 'qwen3' }) as unknown]);
  });

  it('turns the paged KV disk cache on unless MLX_PERSIST_PAGED_CACHE says off', { timeout: 240_000 }, async () => {
    const liveSwitch = async (env: Record<string, string>): Promise<unknown> => {
      const live = await startSidecar(env);
      const file = join(live.home, '.mlx-node', 'metrics', 'runtime', `live-${live.pid}.json`);
      for (let i = 0; i < 500 && !existsSync(file); i++) await new Promise((r) => setTimeout(r, 10));
      const value = (JSON.parse(readFileSync(file, 'utf8')) as { persistPagedCache?: unknown }).persistPagedCache;
      live.kill('SIGTERM');
      await live.exit;
      return value;
    };
    expect(await liveSwitch({})).toBe(true);
    expect(await liveSwitch({ MLX_PERSIST_PAGED_CACHE: '0' })).toBe(false);
  });

  it('runs close() and exits 0 on SIGTERM', { timeout: 120_000 }, async () => {
    const live = await startSidecar();
    live.kill('SIGTERM');
    const { code, signal } = await live.exit;

    // Exit 0 with NO signal is the case the supervisor's intent tracking exists
    // for: `utilityProcess.kill()` reports exactly this for a stop it asked for
    // AND for a sidecar that fell off the end of its entry. A sidecar that let
    // the default SIGTERM disposition kill it would report `signal: 'SIGTERM'`
    // here, and its host's temp root would be left behind.
    expect({ code, signal }).toEqual({ code: 0, signal: null });

    // The socket is gone, not merely unreferenced.
    await expect(fetch(new URL('/health', live.url), { signal: AbortSignal.timeout(2_000) })).rejects.toThrow();
  });

  it(
    'starts with no model, takes the first one over HTTP, and rewrites its endpoint file',
    { timeout: 120_000 },
    async () => {
      const live = await startSidecar({}, []);
      const file = join(live.home, '.mlx-node', 'desktop', 'inference.json');
      const endpoint = (): { pid: number; url: string; token: string; models: { name: string }[] } =>
        JSON.parse(readFileSync(file, 'utf8')) as never;
      const before = endpoint();
      expect(before).toMatchObject({ pid: live.pid, url: live.url, models: [] });
      expect(((await (await fetch(new URL('/health', live.url))).json()) as { status: string }).status).toBe('ok');

      addModel(join(live.home, 'models'), 'tiny-qwen3');
      const res = await fetch(new URL('/v1/models/refresh', live.url), {
        method: 'POST',
        headers: { 'x-api-key': before.token },
      });
      expect([res.status, await res.json()]).toEqual([200, { models: 1 }]);
      for (let i = 0; i < 500 && endpoint().models.length === 0; i++) await new Promise((r) => setTimeout(r, 10));
      expect(endpoint()).toMatchObject({ ...before, models: [{ name: 'tiny-qwen3' }] });

      live.kill('SIGTERM');
      expect((await live.exit).code).toBe(0);
      expect(existsSync(file)).toBe(false);
    },
  );
});
