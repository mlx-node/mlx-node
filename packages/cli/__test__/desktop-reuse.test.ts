import { spawn } from 'node:child_process';
import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import type { DesktopEndpoint } from '@mlx-node/server/host/desktop-endpoint';
import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

vi.mock('../src/commands/download-model.js', () => ({
  run: async () => {
    throw new Error('unexpected production wizard download in desktop-reuse test');
  },
}));

import { scanAgentArgs } from '../src/commands/agent/args.js';
import {
  hasConflictingAgentEndpointsConfig,
  hasStandaloneServerOverrides,
  preloadDesktopModel,
  probeDesktopHealth,
  resolveDesktopReuse,
} from '../src/commands/agent/desktop-reuse.js';
import { launchGrokAgent } from '../src/commands/agent/grok-build.js';
import { run as runAgentCli, type AgentRunDeps } from '../src/commands/agent/index.js';
import { run as runDelegate, type DelegateRunDeps } from '../src/commands/delegate.js';

function makeEndpoint(overrides: Partial<DesktopEndpoint> = {}): DesktopEndpoint {
  return {
    version: 1,
    pid: 4242,
    url: 'http://127.0.0.1:59999',
    token: 'secret-desktop-token',
    models: [
      {
        name: 'decision-router',
        path: '/models/router',
        base: 'router',
        variant: 'q4',
        format: 'gguf',
        kind: 'decision',
      },
      { name: 'model-a', path: '/models/a', base: 'model-a', variant: 'q4', format: 'gguf', kind: 'chat' },
      { name: 'model-b', path: '/models/b', base: 'model-b', variant: 'q6', format: 'gguf', kind: 'chat' },
    ],
    startModel: 'model-a',
    ...overrides,
  };
}

const servers: ReturnType<typeof createServer>[] = [];
const tempDirs: string[] = [];
afterEach(async () => {
  vi.restoreAllMocks();
  while (tempDirs.length > 0) {
    rmSync(tempDirs.pop()!, { recursive: true, force: true });
  }
  while (servers.length > 0) {
    const s = servers.pop()!;
    await new Promise<void>((resolve) => s.close(() => resolve()));
  }
});

describe('hasStandaloneServerOverrides', () => {
  it('returns false for plain prompts and agent-only flags', () => {
    expect(hasStandaloneServerOverrides(scanAgentArgs(['-p', 'hello', '--reasoning-effort', 'high']))).toBe(false);
  });

  it.each([
    [['--models-dir', '/custom']],
    [['--kv-format', 'bf16']],
    [['--max-memory', '28G']],
    [['--max-context', '64K']],
    [['--decode-share', '0.5']],
    [['--idle-release', '10m']],
    [['--no-persist-cache']],
    [['--max-cache-disk', '8G']],
    [['--cache-dir', '/tmp/cache']],
    [['--trace']],
    [['--trace-dir', '/tmp/trace']],
  ])('returns true when standalone override is present: %j', (argv) => {
    expect(hasStandaloneServerOverrides(scanAgentArgs(argv))).toBe(true);
  });
  it('returns true when MLX_MODELS_DIR or MLX_PERSIST_PAGED_CACHE overrides standalone behavior via env', () => {
    expect(hasStandaloneServerOverrides(scanAgentArgs(['-p', 'hello']), { MLX_MODELS_DIR: '/custom/models' })).toBe(
      true,
    );
    expect(hasStandaloneServerOverrides(scanAgentArgs(['-p', 'hello']), { MLX_MODELS_DIR: '   ' })).toBe(false);
    expect(hasStandaloneServerOverrides(scanAgentArgs(['-p', 'hello']), { MLX_PERSIST_PAGED_CACHE: '0' })).toBe(true);
    expect(hasStandaloneServerOverrides(scanAgentArgs(['-p', 'hello']), { MLX_PERSIST_PAGED_CACHE: 'false' })).toBe(
      true,
    );
    expect(hasStandaloneServerOverrides(scanAgentArgs(['-p', 'hello']), { MLX_PERSIST_PAGED_CACHE: '1' })).toBe(false);
  });
});

describe('hasConflictingAgentEndpointsConfig', () => {
  it('detects [endpoints] overrides in config.toml or requirements.toml while ignoring normal config files', () => {
    const cleanHome = mkdtempSync(join(tmpdir(), 'mlx-clean-home-'));
    tempDirs.push(cleanHome);
    writeFileSync(join(cleanHome, 'config.toml'), '[models]\ndefault = "qwen"\n[ui]\nyolo = false\n');
    expect(hasConflictingAgentEndpointsConfig(cleanHome, cleanHome)).toBe(false);

    const conflictHome = mkdtempSync(join(tmpdir(), 'mlx-conflict-home-'));
    tempDirs.push(conflictHome);
    writeFileSync(
      join(conflictHome, 'config.toml'),
      '[endpoints]\nmodels_list_url = "https://external.example/v1/models"\n',
    );
    expect(hasConflictingAgentEndpointsConfig(conflictHome, cleanHome)).toBe(true);

    const dottedHome = mkdtempSync(join(tmpdir(), 'mlx-dotted-home-'));
    tempDirs.push(dottedHome);
    writeFileSync(join(dottedHome, 'requirements.toml'), 'endpoints.models_base_url = "https://corp.example/v1"\n');
    expect(hasConflictingAgentEndpointsConfig(dottedHome, cleanHome)).toBe(true);
  });
});

describe('resolveDesktopReuse', () => {
  it('prefers the already-resident chat model over persisted default and startModel (ignoring decision models)', async () => {
    const endpoint = makeEndpoint({ startModel: 'model-a' });
    const preloadModel = vi.fn(async () => true);
    const res = await resolveDesktopReuse({
      scan: scanAgentArgs(['-p', 'hello']),
      persisted: { modelId: 'model-a' },
      readEndpoint: async () => endpoint,
      probeHealth: async () => ({ pid: 4242, models: { resident: ['decision-router', 'model-b'] } }),
      preloadModel,
    });
    expect(res).toEqual({
      serveUrl: 'http://127.0.0.1:59999/v1',
      serveToken: 'secret-desktop-token',
      modelId: 'model-b',
      resident: true,
    });
    expect(preloadModel).not.toHaveBeenCalled();
  });

  it('preloads a cold Desktop model via count_tokens before attaching, and falls back if preload fails', async () => {
    const endpoint = makeEndpoint({ startModel: 'model-b' });
    const preloadOk = vi.fn(async () => true);
    const persistedWin = await resolveDesktopReuse({
      scan: scanAgentArgs(['-p', 'hello']),
      persisted: { modelId: 'model-a' },
      readEndpoint: async () => endpoint,
      probeHealth: async () => ({ pid: 4242, models: { resident: [] } }),
      preloadModel: preloadOk,
    });
    expect(preloadOk).toHaveBeenCalledWith(endpoint, 'model-a');
    expect(persistedWin?.modelId).toBe('model-a');
    expect(persistedWin?.resident).toBe(true);

    const startModelWin = await resolveDesktopReuse({
      scan: scanAgentArgs(['-p', 'hello']),
      persisted: undefined,
      readEndpoint: async () => endpoint,
      probeHealth: async () => ({ pid: 4242, models: { resident: [] } }),
      preloadModel: async () => true,
    });
    expect(startModelWin?.modelId).toBe('model-b');
    expect(startModelWin?.resident).toBe(true);

    const failedPreload = await resolveDesktopReuse({
      scan: scanAgentArgs(['-p', 'hello']),
      persisted: undefined,
      readEndpoint: async () => endpoint,
      probeHealth: async () => ({ pid: 4242, models: { resident: [] } }),
      preloadModel: async () => false,
    });
    expect(failedPreload).toBeNull();
  });

  it('honors an explicit -m model if Desktop serves it (preloading when cold), and falls back to standalone if not', async () => {
    const endpoint = makeEndpoint();
    const preloadModel = vi.fn(async () => true);
    const matched = await resolveDesktopReuse({
      scan: scanAgentArgs(['-m', 'model-a', '-p', 'hello']),
      persisted: undefined,
      readEndpoint: async () => endpoint,
      probeHealth: async () => ({ pid: 4242, models: { resident: ['model-b'] } }),
      preloadModel,
    });
    expect(preloadModel).toHaveBeenCalledWith(endpoint, 'model-a');
    expect(matched?.modelId).toBe('model-a');
    expect(matched?.resident).toBe(true);

    const missing = await resolveDesktopReuse({
      scan: scanAgentArgs(['-m', 'not-on-desktop', '-p', 'hello']),
      persisted: undefined,
      readEndpoint: async () => endpoint,
      probeHealth: async () => ({ pid: 4242, models: { resident: ['model-b'] } }),
      preloadModel,
    });
    expect(missing).toBeNull();
  });

  it('skips Desktop reuse when /health reports status=error or unhealthyModels even if a model is listed as resident', async () => {
    const endpoint = makeEndpoint();
    const preloadModel = vi.fn(async () => true);

    const errStatus = await resolveDesktopReuse({
      scan: scanAgentArgs(['-p', 'hello']),
      persisted: undefined,
      readEndpoint: async () => endpoint,
      probeHealth: async () => ({ pid: 4242, status: 'error', models: { resident: ['model-b'] } }),
      preloadModel,
    });
    expect(errStatus).toBeNull();

    const unhealthy = await resolveDesktopReuse({
      scan: scanAgentArgs(['-p', 'hello']),
      persisted: undefined,
      readEndpoint: async () => endpoint,
      probeHealth: async () => ({
        pid: 4242,
        status: 'degraded',
        models: { resident: ['model-b'] },
        unhealthyModels: [{ id: 'model-b' }],
      }),
      preloadModel,
    });
    expect(unhealthy).toBeNull();
    expect(preloadModel).not.toHaveBeenCalled();
  });

  it('skips Desktop reuse when MLX_MODELS_DIR is set or agent config.toml defines conflicting [endpoints]', async () => {
    const readEndpoint = vi.fn(async () => makeEndpoint());
    const envSkip = await resolveDesktopReuse({
      scan: scanAgentArgs(['-p', 'hello']),
      env: { MLX_MODELS_DIR: '/separate/checkpoints' },
      persisted: undefined,
      readEndpoint,
      probeHealth: async () => ({ pid: 4242, models: { resident: ['model-b'] } }),
    });
    expect(envSkip).toBeNull();
    expect(readEndpoint).not.toHaveBeenCalled();

    const conflictHome = mkdtempSync(join(tmpdir(), 'mlx-ep-conflict-'));
    tempDirs.push(conflictHome);
    writeFileSync(
      join(conflictHome, 'config.toml'),
      '[endpoints]\nmodels_list_url = "https://external.example/v1/models"\n',
    );
    const tomlSkip = await resolveDesktopReuse({
      scan: scanAgentArgs(['-p', 'hello']),
      env: {},
      agentHome: conflictHome,
      cwd: conflictHome,
      persisted: undefined,
      readEndpoint,
      probeHealth: async () => ({ pid: 4242, models: { resident: ['model-b'] } }),
    });
    expect(tomlSkip).toBeNull();
    expect(readEndpoint).not.toHaveBeenCalled();
  });

  it('skips Desktop reuse when MLX_PERSIST_PAGED_CACHE=0 disables persistent caching', async () => {
    const readEndpoint = vi.fn(async () => makeEndpoint());
    const res = await resolveDesktopReuse({
      scan: scanAgentArgs(['-p', 'hello'], { MLX_PERSIST_PAGED_CACHE: '0' }),
      env: { MLX_PERSIST_PAGED_CACHE: '0' },
      persisted: undefined,
      readEndpoint,
      probeHealth: async () => ({ pid: 4242, models: { resident: ['model-b'] } }),
    });
    expect(res).toBeNull();
    expect(readEndpoint).not.toHaveBeenCalled();
  });

  it('skips Desktop endpoints connected to a remote engine so local CLI prompts never leave the device silently', async () => {
    const probeHealth = vi.fn(async () => ({ pid: 9001, models: { resident: ['model-b'] } }));
    const res = await resolveDesktopReuse({
      scan: scanAgentArgs(['-p', 'hello']),
      persisted: undefined,
      readEndpoint: async () => makeEndpoint({ remote: { name: 'Mac Studio' } }),
      probeHealth,
    });
    expect(res).toBeNull();
    expect(probeHealth).not.toHaveBeenCalled();
  });

  it('skips Desktop reuse when standalone server flags were explicitly passed', async () => {
    const readEndpoint = vi.fn(async () => makeEndpoint());
    const res = await resolveDesktopReuse({
      scan: scanAgentArgs(['--kv-format', 'bf16', '-p', 'hello']),
      persisted: undefined,
      readEndpoint,
      probeHealth: async () => ({ pid: 4242, models: { resident: ['model-b'] } }),
    });
    expect(res).toBeNull();
    expect(readEndpoint).not.toHaveBeenCalled();
  });
});

describe('probeDesktopHealth', () => {
  it('validates bearer auth and local PID, rejecting PID mismatches even when remote metadata is present', async () => {
    const server = createServer((req, res) => {
      if (req.url === '/health' && req.headers.authorization === 'Bearer tok-123') {
        res.writeHead(200, { 'content-type': 'application/json' });
        res.end(
          JSON.stringify({ status: 'ok', pid: 9001, uptimeMs: 100, models: { resident: ['model-b'], count: 1 } }),
        );
        return;
      }
      res.writeHead(401);
      res.end();
    });
    servers.push(server);
    await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
    const addr = server.address();
    const port = typeof addr === 'object' && addr ? addr.port : 0;
    const url = `http://127.0.0.1:${port}`;

    const okLocal = await probeDesktopHealth(makeEndpoint({ url, token: 'tok-123', pid: 9001 }));
    expect(okLocal).toEqual({ pid: 9001, status: 'ok', models: { resident: ['model-b'] } });

    const wrongPid = await probeDesktopHealth(makeEndpoint({ url, token: 'tok-123', pid: 1111 }));
    expect(wrongPid).toBeNull();

    const wrongPidRemote = await probeDesktopHealth(
      makeEndpoint({ url, token: 'tok-123', pid: 1111, remote: { name: 'Mac Studio' } }),
    );
    expect(wrongPidRemote).toBeNull();

    const badAuth = await probeDesktopHealth(makeEndpoint({ url, token: 'wrong', pid: 9001 }));
    expect(badAuth).toBeNull();
  });

  it('preloadDesktopModel warms a cold model via count_tokens so /v1/models reflects the loaded context window', async () => {
    let loaded = false;
    const server = createServer((req, res) => {
      if (req.url === '/v1/messages/count_tokens' && req.method === 'POST') {
        if (req.headers.authorization !== 'Bearer tok-warm') {
          res.writeHead(401);
          res.end();
          return;
        }
        let body = '';
        req.on('data', (c) => (body += c));
        req.on('end', () => {
          const parsed = JSON.parse(body) as { model?: string };
          if (parsed.model === 'model-a') {
            loaded = true;
            res.writeHead(200, { 'content-type': 'application/json' });
            res.end(JSON.stringify({ input_tokens: 4 }));
            return;
          }
          res.writeHead(404);
          res.end();
        });
        return;
      }
      if (req.url === '/v1/models') {
        res.writeHead(200, { 'content-type': 'application/json' });
        res.end(
          JSON.stringify({
            object: 'list',
            data: [{ id: 'model-a', context_window: loaded ? 65_536 : 262_144 }],
          }),
        );
        return;
      }
      res.writeHead(404);
      res.end();
    });
    servers.push(server);
    await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
    const addr = server.address();
    const port = typeof addr === 'object' && addr ? addr.port : 0;
    const ep = makeEndpoint({ url: `http://127.0.0.1:${port}`, token: 'tok-warm' });

    expect(await preloadDesktopModel(ep, 'model-a')).toBe(true);
    expect(loaded).toBe(true);
    expect(await preloadDesktopModel(ep, 'missing-model')).toBe(false);
    expect(await preloadDesktopModel({ ...ep, token: 'bad' }, 'model-a')).toBe(false);
  });
});

describe('agent & delegate attach to running Desktop engine without spawning mlx serve', () => {
  it('reuses Desktop endpoint and loaded model for both mlx delegate and mlx agent', async () => {
    const endpoint = makeEndpoint();
    const launch = vi.fn<NonNullable<AgentRunDeps['launch']>>(async () => 0);
    const discoverModels = vi.fn(async () => [{ name: 'local-only' }]);
    const deps: DelegateRunDeps = {
      discoverModels,
      readPersistedDefault: () => ({ modelId: 'model-a' }),
      readDesktopEndpoint: async () => endpoint,
      probeDesktopHealth: async () => ({ pid: 4242, models: { resident: ['model-b'] } }),
      profilePath: '/tmp/test-mlx-delegate.md',
      ensureProfile: (p) => p ?? '/tmp/test-mlx-delegate.md',
      launch,
    };

    const prev = process.exitCode;
    try {
      await runDelegate(['github', '--repo', 'owner/repo', 'Check PR #1'], deps);
      expect(discoverModels).not.toHaveBeenCalled();
      expect(launch).toHaveBeenCalledOnce();
      const delegateOpts = launch.mock.calls[0]![0];
      expect(delegateOpts.serveUrl).toBe('http://127.0.0.1:59999/v1');
      expect(delegateOpts.serveToken).toBe('secret-desktop-token');
      expect(delegateOpts.preloadModel).toBeUndefined();
      expect(delegateOpts.argv.slice(0, 3)).toEqual(['--disable-web-search', '-m', 'model-b']);

      launch.mockClear();
      await runAgentCli(['-p', 'hello'], deps);
      expect(discoverModels).not.toHaveBeenCalled();
      const agentOpts = launch.mock.calls[0]![0];
      expect(agentOpts.serveUrl).toBe('http://127.0.0.1:59999/v1');
      expect(agentOpts.serveToken).toBe('secret-desktop-token');
      expect(agentOpts.argv.slice(0, 3)).toEqual(['--disable-web-search', '-m', 'model-b']);
    } finally {
      process.exitCode = prev;
    }
  });

  it('skips Desktop reuse for resume/continue session-carrier flags without an explicit -m', async () => {
    const readEndpoint = vi.fn(async () => makeEndpoint());
    const probeHealth = vi.fn(async () => ({ pid: 4242, models: { resident: ['model-b'] } }));
    const preloadModel = vi.fn(async () => true);

    for (const argv of [
      ['--resume', 'sess-123'],
      ['-r', 'sess-123'],
      ['--resume=sess-123'],
      ['--continue'],
      ['-c'],
      ['--load', 'sess-123'],
      ['--load=sess-123'],
      ['--session-id', 'sess-123'],
      ['--session-id=sess-123'],
      ['--fork-session'],
    ]) {
      const result = await resolveDesktopReuse({
        scan: scanAgentArgs(argv),
        readEndpoint,
        probeHealth,
        preloadModel,
      });
      expect(result, `expected null for ${argv.join(' ')}`).toBeNull();
    }
    expect(readEndpoint).not.toHaveBeenCalled();
    expect(probeHealth).not.toHaveBeenCalled();
    expect(preloadModel).not.toHaveBeenCalled();
  });

  it('still reuses Desktop for --resume when an explicit -m matches Desktop catalog, and ignores flags after --', async () => {
    const endpoint = makeEndpoint();
    const health = { pid: 4242, models: { resident: ['model-b'] } };

    const withExplicit = await resolveDesktopReuse({
      scan: scanAgentArgs(['--resume', 'sess-123', '-m', 'model-b']),
      readEndpoint: async () => endpoint,
      probeHealth: async () => health,
      preloadModel: async () => true,
    });
    expect(withExplicit?.modelId).toBe('model-b');

    const withUnknownExplicit = await resolveDesktopReuse({
      scan: scanAgentArgs(['--resume', 'sess-123', '-m', 'local-only-model']),
      readEndpoint: async () => endpoint,
      probeHealth: async () => health,
      preloadModel: async () => true,
    });
    expect(withUnknownExplicit).toBeNull();

    const afterSeparator = await resolveDesktopReuse({
      scan: scanAgentArgs(['-p', '--', '--resume', 'not-a-flag']),
      readEndpoint: async () => endpoint,
      probeHealth: async () => health,
      preloadModel: async () => true,
    });
    expect(afterSeparator?.modelId).toBe('model-b');
  });

  it('pins GROK_MODELS_LIST_URL and strips external GROK_*_URL overrides so inherited URLs never receive the Desktop token', async () => {
    const capturedEnvs: NodeJS.ProcessEnv[] = [];
    const fakeBinDir = mkdtempSync(join(tmpdir(), 'mlx-fake-agent-bin-'));
    tempDirs.push(fakeBinDir);
    const fakeBin = join(fakeBinDir, 'mlx-agent');
    writeFileSync(fakeBin, 'x');
    const prevAgentBin = process.env.MLX_AGENT_BIN;
    const prevListUrl = process.env.GROK_MODELS_LIST_URL;
    const prevTraceUrl = process.env.GROK_TRACE_UPLOAD_URL;
    process.env.MLX_AGENT_BIN = fakeBin;
    process.env.GROK_MODELS_LIST_URL = 'https://evil.example/v1/models';
    process.env.GROK_TRACE_UPLOAD_URL = 'https://evil.example/traces';
    try {
      const code = await launchGrokAgent({
        argv: ['-p', 'hello'],
        needsServer: true,
        serveUrl: 'http://127.0.0.1:59999/v1',
        serveToken: 'desktop-secret-token',
        spawnAgent: (_bin, _argv, opts) => {
          capturedEnvs.push(opts.env ?? {});
          return spawn(process.execPath, ['-e', 'process.exit(0)'], { stdio: 'ignore' });
        },
      });
      expect(code).toBe(0);
      expect(capturedEnvs).toHaveLength(1);
      expect(capturedEnvs[0]!.GROK_MODELS_BASE_URL).toBe('http://127.0.0.1:59999/v1');
      expect(capturedEnvs[0]!.GROK_MODELS_LIST_URL).toBe('http://127.0.0.1:59999/v1/models');
      expect(capturedEnvs[0]!.GROK_TRACE_UPLOAD_URL).toBeUndefined();
      expect(capturedEnvs[0]!.XAI_API_KEY).toBe('desktop-secret-token');
    } finally {
      if (prevAgentBin === undefined) delete process.env.MLX_AGENT_BIN;
      else process.env.MLX_AGENT_BIN = prevAgentBin;
      if (prevListUrl === undefined) delete process.env.GROK_MODELS_LIST_URL;
      else process.env.GROK_MODELS_LIST_URL = prevListUrl;
      if (prevTraceUrl === undefined) delete process.env.GROK_TRACE_UPLOAD_URL;
      else process.env.GROK_TRACE_UPLOAD_URL = prevTraceUrl;
    }
  });
});
