/**
 * The INFERENCE sidecar's rules.
 *
 * The one that matters most is the handshake: the supervisor takes the URL that
 * arrives in `mlx:ready` as the authority on where `/health` lives and polls
 * nothing else, so a sidecar that announces a URL it is not listening on parks
 * the app in `starting` for a whole readiness budget and then reports a failure
 * that names the wrong cause. Every readiness test here therefore CONNECTS to
 * the announced URL rather than string-matching it, and the server behind it
 * answers with a per-test nonce so that reaching *something* is not mistaken for
 * reaching the host.
 */

import { randomUUID } from 'node:crypto';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { createServer, type Server } from 'node:http';
import { AddressInfo } from 'node:net';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { AGENT_HOST_THINKING } from '@mlx-node/server/host/agent-thinking';
import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import { writeCacheDiskSetting, writeStandbySetting } from '../../server/src/host/inference-settings.js';
import { ModelsDirUnavailableError } from '../../server/src/host/paths.js';
import { STARTUP_FAILURE_PREFIX } from '../src/inference/exit-codes.js';
import {
  endpointModels,
  EXIT_STARTUP_FAILED,
  handleSidecarRequest,
  isPermanentStartupFailure,
  NoParentChannelError,
  resolveParentChannel,
  runSidecar,
  SIDECAR_HOST_OPTIONS,
  SIDECAR_HOST_CLOSE_TIMEOUT_MS,
  sidecarCacheDiskSetting,
  sidecarHostOptions,
  turnJournalFromEnv,
  type ParentChannel,
  type SidecarHost,
} from '../src/inference/sidecar.js';

/** Stand-in for the per-process CSPRNG token the real entry mints. */
const TEST_AUTH_TOKEN = 'test-sidecar-token';

const servers: Server[] = [];
const tempDirs: string[] = [];

function tempSettingsPath(): string {
  const dir = mkdtempSync(join(tmpdir(), 'sidecar-cache-disk-'));
  tempDirs.push(dir);
  return join(dir, 'inference-settings.json');
}

afterEach(async () => {
  for (const server of servers.splice(0)) {
    await new Promise<void>((resolve) => server.close(() => resolve()));
  }
  for (const dir of tempDirs.splice(0)) rmSync(dir, { recursive: true, force: true });
});

/**
 * A `SidecarHost` backed by a REAL listening socket, exactly as
 * `createInferenceHost` is: `port: 0`, and the URL built from what the kernel
 * assigned rather than from what was asked for.
 */
async function realHost(overrides: Partial<SidecarHost> = {}): Promise<SidecarHost & { nonce: string }> {
  const nonce = randomUUID();
  const server = createServer((req, res) => {
    if (req.url === '/health') {
      res.writeHead(200, { 'Content-Type': 'application/json' }).end(JSON.stringify({ status: 'ok', nonce }));
      return;
    }
    res.writeHead(404).end();
  });
  servers.push(server);
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  const port = (server.address() as AddressInfo).port;
  return {
    nonce,
    url: `http://127.0.0.1:${port}`,
    port,
    modelsDir: '/models',
    boundModel: 'a-model',
    models: [
      {
        name: 'a-model',
        path: '/models/a-model',
        modelType: 'qwen3',
        base: 'a-model',
        variant: 'BF16',
        format: 'mlx',
        supportsImages: false,
      },
    ],
    logDir: null,
    wake: () => {},
    close: async () => {
      await new Promise<void>((resolve) => server.close(() => resolve()));
    },
    ...overrides,
  };
}

interface Harness {
  channel: ParentChannel;
  /** Everything posted to the supervisor, in order. */
  sent: Record<string, unknown>[];
  /** Deliver one supervisor → sidecar message. */
  deliver(message: unknown): void;
  stderr: string[];
  exits: number[];
  signal(): void;
  deps: Parameters<typeof runSidecar>[0];
}

function harness(createHost: (onModelsChanged: () => Promise<void>) => Promise<SidecarHost>): Harness {
  const sent: Record<string, unknown>[] = [];
  const stderr: string[] = [];
  const exits: number[] = [];
  let inbound: ((message: unknown) => void) | null = null;
  let stopHandler: (() => void) | null = null;

  const channel: ParentChannel = {
    post: (message) => sent.push(message as Record<string, unknown>),
    onMessage: (listener) => {
      inbound = listener;
    },
  };
  const h: Harness = {
    channel,
    sent,
    stderr,
    exits,
    deliver: (message) => inbound?.(message),
    signal: () => stopHandler?.(),
    deps: {
      channel,
      createHost,
      authToken: TEST_AUTH_TOKEN,
      onStopSignal: (handler) => {
        stopHandler = handler;
      },
      logError: (line) => stderr.push(line),
      exit: (code) => exits.push(code),
    },
  };
  return h;
}

/** A promise the test releases by hand, to hold `createHost` open. */
function deferred(): { promise: Promise<void>; release: () => void } {
  let release!: () => void;
  const promise = new Promise<void>((resolve) => {
    release = resolve;
  });
  return { promise, release };
}

const readyUrl = (sent: Record<string, unknown>[]): string => {
  const ready = sent.find((message) => message.kind === 'mlx:ready');
  expect(ready, `no mlx:ready in ${JSON.stringify(sent)}`).toBeDefined();
  return ready?.url as string;
};

describe('the readiness handshake', () => {
  it('announces a URL that is actually listening, and is actually the host', async () => {
    const host = await realHost();
    const h = harness(async () => host);
    await runSidecar(h.deps);

    // Connect. A string comparison would pass just as happily for a URL built by
    // arithmetic on the right port, which is the failure this exists to catch.
    const body = (await (await fetch(new URL('/health', readyUrl(h.sent)))).json()) as { nonce: string };
    expect(body.nonce).toBe(host.nonce);
  });

  it('binds an ephemeral port instead of reserving one first', () => {
    // `createInferenceHost` treats an omitted port as "pick one for me" and calls
    // `pickFreePort()` — bind, read, close, then listen again on the same number.
    // Losing that race is an EADDRINUSE at launch with no user-actionable cause.
    // `0` lets the kernel assign and the host reads the socket back.
    expect(SIDECAR_HOST_OPTIONS.port).toBe(0);
    // Loopback is what makes the supervisor's `isLoopbackHttpUrl` guard pass by
    // construction rather than by luck.
    expect(SIDECAR_HOST_OPTIONS.host).toBe('127.0.0.1');
  });

  it('gates the port with a secret, because loopback is not a closed door', () => {
    // Any local process can reach a loopback port, and so can JavaScript on any
    // page the user's browser is showing — `fetch('http://127.0.0.1:<port>')`
    // is an ordinary cross-origin request, and the server's pre-auth default of
    // `Access-Control-Allow-Origin: *` made the reply readable to it. Without a
    // token here, `/v1/messages` is open to every one of them.
    const options = sidecarHostOptions();
    expect(typeof options.authToken).toBe('string');
    // 32 CSPRNG bytes, base64url. A short or low-entropy value is worse than
    // none: it also switches CORS off, so the surface LOOKS protected.
    expect(options.authToken.length).toBeGreaterThanOrEqual(40);
  });

  it('mints a fresh token per process, never a build-time constant', () => {
    // A module-level constant would be identical in every install of the app,
    // which makes it a published password.
    const tokens = new Set(Array.from({ length: 8 }, () => sidecarHostOptions().authToken));
    expect(tokens.size).toBe(8);
  });

  // Mutation TPD1 (the desktop engine passes `byDefault: false`) → red.
  it('keeps the paged KV disk cache on, so a conversation resumes after a restart', () => {
    expect(sidecarHostOptions().persistPagedCache).toEqual({ byDefault: true });
  });

  it('names the desktop as the host kind of the runtime series', () => {
    expect(sidecarHostOptions().hostKind).toBe('desktop');
  });

  // The engine runs the app's agents. Mutation: drop the budget from the options → red.
  it('the desktop engine passes the agent hosts thinking budget, cycle guard and end text', () => {
    const options = sidecarHostOptions();
    expect(options.thinkingTokenBudget).toBe(AGENT_HOST_THINKING.tokenBudget);
    expect(options.thinkingCycleGuard).toBe(true);
    expect(options.thinkingEndText).toBe(AGENT_HOST_THINKING.endText);
    expect(options.thinkingLevels).toBe(true);
  });

  // Mutation: the option dropped → a family's own cap (8,192 for some) cuts replies below the app's setting.
  it('serves every model without its family output cap', () => {
    expect(sidecarHostOptions().uncappedOutput).toBe(true);
  });

  it('asks for the whole-prompt capture of the cold tier families', () => {
    expect(sidecarHostOptions().persistWholePrompt).toBe(true);
  });

  it('reads the app-saved SSD state cache limit into the host option, and leaves it auto when unsaved', async () => {
    const path = tempSettingsPath();
    // No file is the host default; never a leftover env value, and never a fixed budget.
    expect(sidecarHostOptions({}).cacheDisk).toBe('auto');
    expect(sidecarCacheDiskSetting(path)).toEqual({ cacheDisk: 'auto', problem: null });

    // The app's shared settings file holds the native text; the host takes the decimal byte count.
    await writeCacheDiskSetting(path, '100G');
    expect(sidecarCacheDiskSetting(path)).toEqual({ cacheDisk: String(100 * 1024 ** 3), problem: null });
    expect(sidecarHostOptions({}, sidecarCacheDiskSetting(path).cacheDisk).cacheDisk).toBe(String(100 * 1024 ** 3));
    await writeCacheDiskSetting(path, '0');
    expect(sidecarCacheDiskSetting(path)).toEqual({ cacheDisk: '0', problem: null });
  });

  it('falls back to auto and reports a shared settings file it cannot use', async () => {
    const path = tempSettingsPath();
    await writeCacheDiskSetting(path, 'auto');
    writeFileSync(path, '{ not json');
    const setting = sidecarCacheDiskSetting(path);
    expect(setting.cacheDisk).toBe('auto');
    expect(setting.problem).toContain('is not valid JSON');
    expect(setting.problem).toContain(path);
    expect(sidecarHostOptions({}, setting.cacheDisk).cacheDisk).toBe('auto');
  });

  it('keeps the bind that the token protects', () => {
    const options = sidecarHostOptions();
    expect(options.port).toBe(SIDECAR_HOST_OPTIONS.port);
    expect(options.host).toBe(SIDECAR_HOST_OPTIONS.host);
  });

  it('says nothing at all when the host cannot start', async () => {
    const h = harness(() => Promise.reject(new Error('responses.db is corrupt')));
    await runSidecar(h.deps);

    expect(h.sent).toEqual([]);
    // Exits immediately rather than waiting out the supervisor's 60 s readiness
    // budget, so the failure is visible at once with its reason attached.
    expect(h.exits).toEqual([1]);
    expect(h.stderr.join('\n')).toContain('responses.db is corrupt');
  });

  it('asks for an engine that also runs with no model, and is ready with none', async () => {
    expect(sidecarHostOptions().allowEmpty).toBe(true);
    const host = await realHost({ boundModel: null, models: [] });
    const h = harness(async () => host);
    await runSidecar(h.deps);
    expect(h.sent).toEqual([{ kind: 'mlx:ready', url: host.url, authToken: TEST_AUTH_TOKEN }]);
    expect(await handleSidecarRequest(host, { op: 'info' })).toMatchObject({ boundModel: null });
  });

  it('exits 78 with the plain sentence when the models folder is a link to a missing disk', async () => {
    // Mutation: drop the name from isPermanentStartupFailure → red (exits 1, six retries).
    const unavailable = new ModelsDirUnavailableError('/Users/x/.mlx-node/models', '/Volumes/Disk/models');
    expect(isPermanentStartupFailure(unavailable)).toBe(true);
    const h = harness(() => Promise.reject(unavailable));
    await runSidecar(h.deps);

    expect(h.exits).toEqual([EXIT_STARTUP_FAILED]);
    // The one line MAIN reads the reason from.
    expect(h.stderr).toEqual([`${STARTUP_FAILURE_PREFIX}${unavailable.message}`]);
    expect(unavailable.message).toBe(
      'The models folder /Users/x/.mlx-node/models is a link to /Volumes/Disk/models, which is not available. Connect that disk, or change the link, then try again.',
    );
  });

  it('exits 1, not 78, for a startup failure a retry could clear', async () => {
    // A locked responses.db rejects createHost exactly like a missing disk
    // does, but the lock is transient — 78 would tell the supervisor to
    // give up permanently after a single attempt.
    const h = harness(() => Promise.reject(new Error('database is locked')));
    await runSidecar(h.deps);

    expect(h.sent).toEqual([]);
    expect(h.exits).toEqual([1]);
    expect(h.stderr.join('\n')).toContain('database is locked');
  });
});

describe('requests', () => {
  it('answers every request with the matching id', async () => {
    const host = await realHost();
    const h = harness(async () => host);
    await runSidecar(h.deps);

    h.deliver({ kind: 'mlx:request', id: 7, payload: { op: 'info' } });
    h.deliver({ kind: 'mlx:request', id: 8, payload: { op: 'models' } });
    await tick();

    const replies = h.sent.filter((message) => message.kind === 'mlx:response');
    expect(replies.map((r) => r.id)).toEqual([7, 8]);
    expect(replies.every((r) => r.ok === true)).toBe(true);
    expect((replies[0].value as { url: string }).url).toBe(host.url);
    expect(replies[1].value).toEqual([{ name: 'a-model', path: '/models/a-model', modelType: 'qwen3' }]);
  });

  it('wakes the host when the supervisor says that the engine is ready', async () => {
    const wakes: boolean[] = [];
    const home = mkdtempSync(join(tmpdir(), 'mlx-standby-'));
    tempDirs.push(home);
    vi.stubEnv('HOME', home);
    vi.stubEnv('USERPROFILE', home);
    await writeStandbySetting(join(home, '.mlx-node', 'desktop', 'inference-settings.json'), true);
    const host = await realHost({ wake: (on) => void wakes.push(on) });
    const h = harness(async () => host);
    await runSidecar(h.deps);
    expect(wakes).toEqual([]);

    h.deliver({ kind: 'mlx:request', id: 9, payload: { op: 'wake' } });
    await tick();

    vi.unstubAllEnvs();
    expect(wakes).toEqual([true]);
    expect(h.sent.at(-1)).toMatchObject({ kind: 'mlx:response', id: 9, ok: true });
  });

  it('reports a failure rather than dropping a request it cannot answer', async () => {
    const h = harness(() => realHost());
    await runSidecar(h.deps);

    h.deliver({ kind: 'mlx:request', id: 1, payload: { op: 'nope' } });
    h.deliver({ kind: 'mlx:request', id: 2, payload: 'not an object' });
    await tick();

    const replies = h.sent.filter((message) => message.kind === 'mlx:response');
    // A dropped request is worse than a failed one: the supervisor's promise
    // hangs until its own timeout and the reason is lost.
    expect(replies.map((r) => [r.id, r.ok])).toEqual([
      [1, false],
      [2, false],
    ]);
    expect(String(replies[0].error)).toContain('unknown op');
  });

  it('answers a request that arrives before the host is up', async () => {
    const slow = deferred();
    const h = harness(async () => {
      await slow.promise;
      return realHost();
    });
    const running = runSidecar(h.deps);

    h.deliver({ kind: 'mlx:request', id: 4, payload: { op: 'info' } });
    await tick();

    // The supervisor only sends a request once it has seen a serving `/health`,
    // so this should not happen — but if it does, a dropped request leaves its
    // promise hanging for the full 60 s request timeout with no reason attached,
    // and the tray reports a healthy sidecar throughout.
    expect(h.sent).toEqual([{ kind: 'mlx:response', id: 4, ok: false, error: 'inference host is not up yet' }]);

    slow.release();
    await running;
  });

  it('ignores anything that is not an mlx:request', async () => {
    const h = harness(() => realHost());
    await runSidecar(h.deps);
    const before = h.sent.length;

    for (const junk of [null, 'hello', 42, { kind: 'mlx:response', id: 1 }, { kind: 'mlx:request' }]) {
      h.deliver(junk);
    }
    await tick();

    expect(h.sent.length).toBe(before);
  });
});

describe('handleSidecarRequest', () => {
  it('projects models field by field', async () => {
    const host = await realHost({
      // `DiscoveredModel` also carries a `preset`, which is the server package's
      // business and crosses a structured clone. Passing the object through would
      // break this channel the day a non-clonable member is added there.
      models: [{ name: 'm', path: '/p', modelType: 'gemma4', preset: { sampling: () => 1 } } as never],
    });
    const value = (await handleSidecarRequest(host, { op: 'models' })) as unknown[];
    expect(value).toEqual([{ name: 'm', path: '/p', modelType: 'gemma4' }]);
    expect(() => structuredClone(value)).not.toThrow();
  });
});

describe('endpointModels', () => {
  it('writes each served model field by field, with its base, variant, format, modelType, kind and images', () => {
    const models = [
      {
        name: 'm-Q4_K_M',
        path: '/m.gguf',
        modelType: 'qwen4_exp',
        base: 'm',
        variant: 'Q4_K_M',
        format: 'gguf',
        supportsImages: false,
      },
      {
        name: 'm-bf16',
        path: '/m-bf16',
        modelType: 'qwen4_exp',
        base: 'm',
        variant: 'BF16',
        format: 'mlx',
        supportsImages: true,
        preset: {},
      },
      {
        name: 'clairic-flash-4bit',
        path: '/clairic-flash-4bit',
        modelType: 'clairic',
        base: 'clairic-flash-4bit',
        variant: '4-bit',
        format: 'mlx',
        supportsImages: true,
      },
      {
        name: 'clef-flash',
        path: '/clef-flash',
        modelType: 'clef',
        base: 'clef-flash',
        variant: 'MLX',
        format: 'mlx',
        supportsImages: false,
      },
    ] as SidecarHost['models'];
    const value = endpointModels(models);
    expect(value).toEqual([
      {
        name: 'm-Q4_K_M',
        path: '/m.gguf',
        base: 'm',
        variant: 'Q4_K_M',
        format: 'gguf',
        modelType: 'qwen4_exp',
        kind: 'chat',
        images: false,
      },
      {
        name: 'm-bf16',
        path: '/m-bf16',
        base: 'm',
        variant: 'BF16',
        format: 'mlx',
        modelType: 'qwen4_exp',
        kind: 'chat',
        images: true,
      },
      {
        name: 'clairic-flash-4bit',
        path: '/clairic-flash-4bit',
        base: 'clairic-flash-4bit',
        variant: '4-bit',
        format: 'mlx',
        modelType: 'clairic',
        kind: 'decision',
        images: true,
      },
      {
        name: 'clef-flash',
        path: '/clef-flash',
        base: 'clef-flash',
        variant: 'MLX',
        format: 'mlx',
        modelType: 'clef',
        kind: 'decision',
        images: false,
      },
    ]);
  });

  it('carries checkpoint reasoningEfforts field by field when discovery resolved them', () => {
    const models = [
      {
        name: 'Qwen4-35B-A3B-UD-Q4_K_XL',
        path: '/models/qwen4-35b-a3b.gguf',
        modelType: 'qwen4_exp',
        base: 'Qwen4-35B-A3B',
        variant: 'UD-Q4_K_XL',
        format: 'gguf',
        supportsImages: false,
        reasoningEfforts: [
          { value: 'none', label: 'Off', extra: 'dropped' },
          { value: 'low', label: 'Low' },
          { value: 'high', label: 'High', default: true },
          { value: 'xhigh', label: 'X-High' },
        ],
      },
    ] as unknown as SidecarHost['models'];
    expect(endpointModels(models)).toEqual([
      {
        name: 'Qwen4-35B-A3B-UD-Q4_K_XL',
        path: '/models/qwen4-35b-a3b.gguf',
        base: 'Qwen4-35B-A3B',
        variant: 'UD-Q4_K_XL',
        format: 'gguf',
        modelType: 'qwen4_exp',
        kind: 'chat',
        images: false,
        reasoningEfforts: [
          { value: 'none', label: 'Off' },
          { value: 'low', label: 'Low' },
          { value: 'high', label: 'High', default: true },
          { value: 'xhigh', label: 'X-High' },
        ],
      },
    ]);
  });
});

describe('shutdown', () => {
  it('publishes discovery before readiness and releases it after host shutdown', async () => {
    const host = await realHost();
    const order: string[] = [];
    const h = harness(async () => ({
      ...host,
      close: async () => {
        order.push('close');
        await host.close();
      },
    }));
    h.deps.publishEndpoint = async (url) => {
      expect(url).toBe(host.url);
      expect(h.sent).toEqual([]);
      order.push('publish');
      return async () => {
        order.push('release');
      };
    };
    await runSidecar(h.deps);
    expect(order).toEqual(['publish']);
    h.signal();
    await tick();
    expect(order).toEqual(['publish', 'close', 'release']);
    expect(h.exits).toEqual([0]);
  });

  it('closes the host if publishing discovery fails', async () => {
    const host = await realHost();
    let closed = false;
    const h = harness(async () => ({
      ...host,
      close: async () => {
        closed = true;
        await host.close();
      },
    }));
    h.deps.publishEndpoint = async () => {
      throw new Error('publication failed');
    };
    await runSidecar(h.deps);
    expect(closed).toBe(true);
    expect(h.sent).toEqual([]);
    expect(h.exits).toEqual([1]);
  });

  describe('the endpoint file after a refresh', () => {
    /** A host whose list the test changes, and a publisher whose writes end when the test says so. */
    async function publishing() {
      const host = await realHost();
      const events: string[] = [];
      const writes: Array<{ finish(): void; fail(error: Error): void }> = [];
      let refreshed!: () => Promise<void>;
      const live = { models: host.models };
      const h = harness(async (onModelsChanged) => {
        refreshed = onModelsChanged;
        return {
          ...host,
          get models() {
            return live.models;
          },
          close: async () => {
            events.push('close');
            await host.close();
          },
        };
      });
      h.deps.publishEndpoint = (_url, models) => {
        const text = models.map((m) => m.name).join(',');
        events.push(`write ${text}`);
        return new Promise((resolve, reject) => {
          writes.push({
            finish: () => {
              events.push(`wrote ${text}`);
              resolve(async () => void events.push('release'));
            },
            fail: reject,
          });
        });
      };
      /** What the host does after a scan; answers how its wait for the file ended. */
      const refresh = (...names: string[]): Promise<'written' | 'failed'> => {
        live.models = names.map((name) => ({ ...host.models[0]!, name }));
        return refreshed().then(
          () => 'written',
          () => 'failed',
        );
      };
      return { h, events, writes, refresh };
    }

    it('is written again with the new list, one write at a time, and never with an older list last', async () => {
      const { h, events, writes, refresh } = await publishing();
      const running = runSidecar(h.deps);
      await tick();
      // Over HTTP, while the first write still runs.
      void refresh('a', 'b');
      void refresh('a', 'b', 'c');
      await tick();
      expect(events).toEqual(['write a-model']);
      writes[0]!.finish();
      await running;
      await tick();
      writes[1]!.finish();
      await tick();
      writes[2]!.finish();
      await tick();
      expect(events.filter((e) => e.startsWith('wrote')).at(-1)).toBe('wrote a,b,c');
      h.signal();
      await tick();
      expect(events.slice(-2)).toEqual(['close', 'release']);
    });

    // Mutation: the stop does not wait for the write → 'release' runs first and the file stays behind.
    it.each(['first', 'later'])('a stop during the %s write releases after it, and starts no other', async (which) => {
      const { h, events, writes, refresh } = await publishing();
      const running = runSidecar(h.deps);
      await tick();
      if (which === 'later') {
        writes[0]!.finish();
        await running;
        void refresh('a', 'b');
        void refresh('a', 'b', 'c');
        await tick();
      }
      h.signal();
      await tick();
      expect(h.exits).toEqual([]);
      writes.at(-1)!.finish();
      await running;
      await tick();
      const last = which === 'first' ? 'a-model' : 'a,b,c';
      expect(events.slice(-4)).toEqual([`write ${last}`, 'close', `wrote ${last}`, 'release']);
      expect(h.exits).toEqual([0]);
      expect(h.sent.length).toBe(which === 'first' ? 0 : 1);
    });

    it('the refresh waits for the file; a failed rewrite fails the refresh only, and the next one writes again', async () => {
      const { h, events, writes, refresh } = await publishing();
      const running = runSidecar(h.deps);
      await tick();
      writes[0]!.finish();
      await running;
      const failed = refresh('a', 'b');
      await tick();
      writes[1]!.fail(new Error('disk full'));
      expect(await failed).toBe('failed');
      expect(h.exits).toEqual([]);
      expect(h.stderr.join('\n')).toContain('disk full');
      let ended = false;
      const written = refresh('a', 'b', 'c').finally(() => (ended = true));
      await tick();
      expect(ended).toBe(false);
      writes[2]!.finish();
      expect(await written).toBe('written');
      h.signal();
      await tick();
      expect(events.at(-1)).toBe('release');
      expect(h.exits).toEqual([0]);
    });
  });

  it('closes the host and exits 0 on the stop signal', async () => {
    const host = await realHost();
    let closed = 0;
    let closeOptions: { timeoutMs?: number } | undefined;
    const h = harness(async () => ({
      ...host,
      close: async (options) => {
        closed += 1;
        closeOptions = options;
        await host.close();
      },
    }));
    await runSidecar(h.deps);

    h.signal();
    await tick();

    expect(closed).toBe(1);
    // The parent reserves a cleanup margin AFTER this bounded HTTP drain. If
    // this silently falls back to the server default, the two values can drift
    // back to equality and SIGKILL can interrupt logger/temp-root disposal.
    expect(closeOptions).toEqual({ timeoutMs: SIDECAR_HOST_CLOSE_TIMEOUT_MS });
    // 0, and the supervisor does NOT read it as success: it decides clean-vs-crash
    // from the intent it recorded before the kill, because `utilityProcess.kill()`
    // reports 0 either way.
    expect(h.exits).toEqual([0]);
  });

  it('still exits when close() throws', async () => {
    const host = await realHost({ close: () => Promise.reject(new Error('socket refused to die')) });
    const h = harness(async () => host);
    await runSidecar(h.deps);

    h.signal();
    await tick();

    // A host that will not close must not become a menubar app that will not
    // quit — the user's only remaining option is Force Quit.
    expect(h.exits).toEqual([0]);
    expect(h.stderr.join('\n')).toContain('socket refused to die');
  });

  it('is idempotent', async () => {
    const h = harness(() => realHost());
    await runSidecar(h.deps);
    h.signal();
    h.signal();
    await tick();
    expect(h.exits).toEqual([0]);
  });

  it('does not announce readiness for a host that is already stopping', async () => {
    const slow = deferred();
    const host = await realHost();
    let closed = 0;
    const h = harness(async () => {
      await slow.promise;
      return { ...host, close: async () => void (closed += 1) };
    });

    const running = runSidecar(h.deps);
    h.signal();
    slow.release();
    await running;

    expect(h.sent.filter((message) => message.kind === 'mlx:ready')).toEqual([]);
    // The host appeared after the decision to stop. Leaving it would strand a
    // listening socket nobody can reach.
    expect(closed).toBe(1);
  });
});

describe('resolveParentChannel', () => {
  it('prefers parentPort, whose message events carry { data }', () => {
    const posted: unknown[] = [];
    const seen: unknown[] = [];
    const inbound: ((event: { data: unknown }) => void)[] = [];
    const channel = resolveParentChannel({
      parentPort: {
        postMessage: (message) => posted.push(message),
        on: (_event, listener) => {
          inbound.push(listener);
        },
      },
      // Present too. `parentPort` exists ONLY in a utilityProcess, so preferring
      // it can never mis-detect; the other order would rest on `process.send`
      // being absent under Electron, which nothing documents.
      send: () => posted.push('WRONG CHANNEL'),
      on: () => {},
    });
    channel.onMessage((message) => seen.push(message));
    channel.post({ kind: 'mlx:ready' });
    for (const listener of inbound) listener({ data: { kind: 'mlx:request' } });

    expect(posted).toEqual([{ kind: 'mlx:ready' }]);
    // Unwrapped: `.on('message')` under `child_process` hands over the raw value
    // and a utilityProcess hands over a MessageEvent. The sidecar sees one shape.
    expect(seen).toEqual([{ kind: 'mlx:request' }]);
  });

  it('falls back to process.send, whose message events carry the raw value', () => {
    const posted: unknown[] = [];
    const seen: unknown[] = [];
    const inbound: ((message: unknown) => void)[] = [];
    const proc = {
      send(message: unknown) {
        // `process.send` reads `this` for the IPC channel; a detached reference
        // throws.
        expect(this).toBe(proc);
        posted.push(message);
      },
      on: (_event: 'message', listener: (message: unknown) => void) => {
        inbound.push(listener);
      },
    };
    const channel = resolveParentChannel(proc);
    channel.onMessage((message) => seen.push(message));
    channel.post({ kind: 'mlx:ready' });
    for (const listener of inbound) listener({ kind: 'mlx:request' });

    expect(posted).toEqual([{ kind: 'mlx:ready' }]);
    expect(seen).toEqual([{ kind: 'mlx:request' }]);
  });

  it('refuses to run with no parent at all', () => {
    // Running the entry by hand is a legitimate way to reproduce a wedge in a
    // terminal, and it must say so rather than throw a TypeError on the first
    // postMessage.
    expect(() => resolveParentChannel({ on: () => {} })).toThrow(NoParentChannelError);
  });
});

const tick = (): Promise<void> => new Promise((resolve) => setTimeout(resolve, 0));

describe('the turn journal env', () => {
  const a = 'a'.repeat(64);
  const b = '0123456789abcdef'.repeat(4);

  it('the sidecar reads its journal dir and quarantined list from its env', () => {
    expect(turnJournalFromEnv({})).toBeNull();
    expect(turnJournalFromEnv({ MLX_TURN_JOURNAL: '', MLX_QUARANTINED: a })).toBeNull();
    expect(turnJournalFromEnv({ MLX_TURN_JOURNAL: '/j', MLX_QUARANTINED: `${a},${b}` })).toEqual({
      dir: '/j',
      quarantined: new Set([a, b]),
    });
    expect(turnJournalFromEnv({ MLX_TURN_JOURNAL: '/j', MLX_QUARANTINED: '' })?.quarantined).toEqual(new Set());
    expect(turnJournalFromEnv({ MLX_TURN_JOURNAL: '/j' })?.quarantined).toEqual(new Set());
    const malformed = [a.slice(1), `${a}0`, a.toUpperCase(), `g${a.slice(1)}`, ''].join(',');
    expect(turnJournalFromEnv({ MLX_TURN_JOURNAL: '/j', MLX_QUARANTINED: `${malformed},${b}` })?.quarantined).toEqual(
      new Set([b]),
    );
  });

  it('hands the host its journal only when MAIN forced one', () => {
    expect('turnJournal' in sidecarHostOptions({})).toBe(false);
    expect(sidecarHostOptions({ MLX_TURN_JOURNAL: '/j', MLX_QUARANTINED: a }).turnJournal).toEqual({
      dir: '/j',
      quarantined: new Set([a]),
    });
  });
});
