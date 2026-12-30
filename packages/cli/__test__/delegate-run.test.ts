import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import type { DesktopEndpoint } from '@mlx-node/server/host/desktop-endpoint';
import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

// Every test injects `deps.wizard`; guard against accidental production download-model loading.
vi.mock('../src/commands/download-model.js', () => ({
  run: async () => {
    throw new Error('unexpected production wizard download in delegate-run test');
  },
}));

import { run as runAgentCli, type AgentRunDeps } from '../src/commands/agent/index.js';
import { detectOutputFormat, withStreamingJsonForPlain } from '../src/commands/delegate-output.js';
import {
  buildDelegateEnv,
  delegateAgentArgs,
  run as runDelegate,
  type DelegateRunDeps,
} from '../src/commands/delegate.js';

const FAKE_PROFILE = '/tmp/test-mlx-delegate.md';
const tempDirs: string[] = [];

function makeDesktopEndpoint(overrides: Partial<DesktopEndpoint> = {}): DesktopEndpoint {
  return {
    version: 1,
    pid: 4242,
    url: 'http://127.0.0.1:59999',
    token: 'desktop-test-token',
    models: [{ name: 'local', path: '/models/local', base: 'local', variant: 'q4', format: 'gguf', kind: 'chat' }],
    startModel: 'local',
    ...overrides,
  };
}

function fixture() {
  const launch = vi.fn<NonNullable<AgentRunDeps['launch']>>().mockResolvedValue(0);
  const endpoint = makeDesktopEndpoint();
  const deps: DelegateRunDeps = {
    resolveModelsDir: (explicit) => explicit ?? '/models',
    discoverModels: vi.fn().mockResolvedValue([{ name: 'local' }]),
    launch,
    readPersistedDefault: () => ({ modelId: 'local' }),
    readDesktopEndpoint: async () => endpoint,
    probeDesktopHealth: async () => ({ pid: endpoint.pid, models: { resident: ['local'] } }),
    preloadDesktopModel: async () => true,
    wizard: vi.fn().mockRejectedValue(new Error('Install a local model first')),
    profilePath: FAKE_PROFILE,
    ensureProfile: (p) => p ?? FAKE_PROFILE,
  };
  return { launch, deps };
}

afterEach(() => {
  vi.restoreAllMocks();
  while (tempDirs.length > 0) {
    rmSync(tempDirs.pop()!, { recursive: true, force: true });
  }
});

describe('delegate requires Portato Desktop and shares agent Desktop launch', () => {
  it.each([
    ['Summarize this project'],
    ['--reasoning-effort', 'high', '--output-format', 'json', 'Task'],
    ['--tools', 'read_file,run_terminal_cmd', '--plugin-dir', './plugin', 'Task'],
    ['--', '--model', '--no-persist-cache'],
  ])('shares Desktop launch configuration apart from the delegate profile/guard for %j', async (...args) => {
    const agent = fixture();
    const delegate = fixture();
    const previous = process.exitCode;
    try {
      const parsedArgs = delegateAgentArgs(args, { profilePath: FAKE_PROFILE });
      const fmt = detectOutputFormat(parsedArgs);
      const expectedArgs = fmt === 'plain' ? withStreamingJsonForPlain(parsedArgs) : parsedArgs;
      await runAgentCli(expectedArgs, {
        ...agent.deps,
        requireDesktop: true,
        extraEnv: buildDelegateEnv(process.env),
        outputGuard: fmt,
      });
      await runDelegate(args, delegate.deps);
      expect(delegate.launch).toHaveBeenCalledTimes(1);
      expect(delegate.launch.mock.calls[0]![0]).toEqual(agent.launch.mock.calls[0]![0]);
      expect(delegate.deps.discoverModels).not.toHaveBeenCalled();
    } finally {
      process.exitCode = previous;
    }
  });

  it('attaches to Desktop and preserves GitHub context, delegate env, and output guard', async () => {
    const { launch, deps } = fixture();
    const previous = process.exitCode;
    try {
      await runDelegate(['github', '--repo', 'owner/repo', 'Inspect run 42'], deps);
      const options = launch.mock.calls[0]![0];
      expect(options.serveUrl).toBe('http://127.0.0.1:59999/v1');
      expect(options.serveToken).toBe('desktop-test-token');
      expect(options.argv.slice(0, 3)).toEqual(['--disable-web-search', '-m', 'local']);
      expect(options.argv[options.argv.indexOf('-p') + 1]).toBe('Inspect run 42');
      expect(options.argv).toContain('--append-system-prompt');
      expect(options.argv).not.toContain('--system-prompt-override');
      expect(options.argv).not.toContain('--reasoning-effort');
      expect(options.modelsDir).toBeUndefined();
      expect(options.outputGuard).toBe('plain');
    } finally {
      process.exitCode = previous;
    }
  });

  it('refuses to run and never spawns standalone mlx serve when Portato Desktop is not running', async () => {
    const { launch, deps } = fixture();
    deps.readDesktopEndpoint = async () => null;
    const stderr = vi.spyOn(console, 'error').mockImplementation(() => {});
    const previous = process.exitCode;
    try {
      await runDelegate(['github', '--repo', 'owner/repo', 'Inspect PR #1'], deps);
      expect(process.exitCode).toBe(1);
      expect(stderr).toHaveBeenCalledWith(expect.stringContaining('Portato Desktop is not running'));
      expect(launch).not.toHaveBeenCalled();
      expect(deps.discoverModels).not.toHaveBeenCalled();
      expect(deps.wizard).not.toHaveBeenCalled();
    } finally {
      process.exitCode = previous;
    }
  });

  it('works through Portato launcher when MLX_MODELS_DIR matches Desktop modelsDir, and reports not-running when Desktop is closed', async () => {
    const prevModelsDir = process.env.MLX_MODELS_DIR;
    const previous = process.exitCode;
    process.env.MLX_MODELS_DIR = '/models';
    try {
      const running = fixture();
      running.deps.readDesktopEndpoint = async () => makeDesktopEndpoint({ modelsDir: '/models' });
      await runDelegate(['github', '--repo', 'owner/repo', 'Inspect PR #1'], running.deps);
      expect(running.launch).toHaveBeenCalledTimes(1);
      expect(running.launch.mock.calls[0]![0].serveUrl).toBe('http://127.0.0.1:59999/v1');

      const closed = fixture();
      closed.deps.readDesktopEndpoint = async () => null;
      const stderr = vi.spyOn(console, 'error').mockImplementation(() => {});
      process.exitCode = undefined;
      await runDelegate(['github', '--repo', 'owner/repo', 'Inspect PR #1'], closed.deps);
      expect(process.exitCode).toBe(1);
      expect(stderr).toHaveBeenCalledWith(expect.stringContaining('Portato Desktop is not running'));
      expect(closed.launch).not.toHaveBeenCalled();
    } finally {
      if (prevModelsDir === undefined) delete process.env.MLX_MODELS_DIR;
      else process.env.MLX_MODELS_DIR = prevModelsDir;
      process.exitCode = previous;
    }
  });

  it('refuses to run with a clear diagnostic when Desktop is unhealthy, remote, missing models, or standalone flags are passed', async () => {
    const cases: Array<{
      name: string;
      args: string[];
      mutate: (deps: DelegateRunDeps) => void;
      expected: string;
    }> = [
      {
        name: 'unresponsive health probe',
        args: ['Task'],
        mutate: (d) => {
          d.probeDesktopHealth = async () => null;
        },
        expected: 'not responding',
      },
      {
        name: 'unhealthy Desktop host',
        args: ['Task'],
        mutate: (d) => {
          d.probeDesktopHealth = async () => ({ pid: 4242, status: 'error', models: { resident: [] } });
        },
        expected: 'unhealthy',
      },
      {
        name: 'remote Desktop engine',
        args: ['Task'],
        mutate: (d) => {
          d.readDesktopEndpoint = async () => makeDesktopEndpoint({ remote: { name: 'Studio' } });
        },
        expected: 'remote engine "Studio"',
      },
      {
        name: 'Desktop has no chat models',
        args: ['Task'],
        mutate: (d) => {
          d.readDesktopEndpoint = async () => makeDesktopEndpoint({ models: [] });
        },
        expected: 'no local chat models',
      },
      {
        name: 'requested model missing on Desktop',
        args: ['-m', 'missing-model', 'Task'],
        mutate: () => {},
        expected: 'Model "missing-model" is not available in Portato Desktop',
      },
      {
        name: 'standalone server flag passed',
        args: ['--models-dir', '/other/models', 'Task'],
        mutate: () => {},
        expected: '--models-dir',
      },
      {
        name: 'Desktop preload fails',
        args: ['Task'],
        mutate: (d) => {
          d.probeDesktopHealth = async () => ({ pid: 4242, models: { resident: [] } });
          d.preloadDesktopModel = async () => false;
        },
        expected: 'failed to load model "local"',
      },
    ];

    const previous = process.exitCode;
    try {
      for (const tc of cases) {
        const { launch, deps } = fixture();
        tc.mutate(deps);
        const stderr = vi.spyOn(console, 'error').mockImplementation(() => {});
        process.exitCode = undefined;
        await runDelegate(tc.args, deps);
        expect(process.exitCode, tc.name).toBe(1);
        expect(stderr, tc.name).toHaveBeenCalledWith(expect.stringContaining(tc.expected));
        expect(launch, tc.name).not.toHaveBeenCalled();
        expect(deps.discoverModels, tc.name).not.toHaveBeenCalled();
        stderr.mockRestore();
      }
    } finally {
      process.exitCode = previous;
    }
  });

  it('allows resuming a saved session on Desktop when its summary.json model is available, and fails clearly otherwise', async () => {
    const tmpHome = mkdtempSync(join(tmpdir(), 'mlx-delegate-resume-'));
    tempDirs.push(tmpHome);
    const sessDir = join(tmpHome, 'sessions', 'encoded-cwd', 'sess-ok');
    mkdirSync(sessDir, { recursive: true });
    writeFileSync(join(sessDir, 'summary.json'), JSON.stringify({ current_model_id: 'local' }), 'utf8');

    const prevAgentHome = process.env.MLX_AGENT_HOME;
    const previous = process.exitCode;
    process.env.MLX_AGENT_HOME = tmpHome;
    try {
      const okCase = fixture();
      await runDelegate(['-r', 'sess-ok', 'Follow up'], okCase.deps);
      expect(okCase.launch).toHaveBeenCalledTimes(1);
      expect(okCase.launch.mock.calls[0]![0].serveUrl).toBe('http://127.0.0.1:59999/v1');

      const missingCase = fixture();
      const stderr = vi.spyOn(console, 'error').mockImplementation(() => {});
      await runDelegate(['-r', 'sess-missing', 'Follow up'], missingCase.deps);
      expect(process.exitCode).toBe(1);
      expect(stderr).toHaveBeenCalledWith(expect.stringContaining('Pass -m <model>'));
      expect(missingCase.launch).not.toHaveBeenCalled();

      // Fresh `--session-id` starts a new conversation and attaches to Desktop with `-m local`.
      const freshSession = fixture();
      process.exitCode = undefined;
      await runDelegate(['--session-id', '11111111-1111-4111-8111-111111111111', 'New task'], freshSession.deps);
      expect(freshSession.launch).toHaveBeenCalledTimes(1);
      const freshArgv = freshSession.launch.mock.calls[0]![0].argv;
      expect(freshArgv.slice(0, 3)).toEqual(['--disable-web-search', '-m', 'local']);
      expect(freshArgv[freshArgv.indexOf('--session-id') + 1]).toBe('11111111-1111-4111-8111-111111111111');
    } finally {
      if (prevAgentHome === undefined) delete process.env.MLX_AGENT_HOME;
      else process.env.MLX_AGENT_HOME = prevAgentHome;
      process.exitCode = previous;
    }
  });

  it('lets runtime failures propagate through the same CLI error handling', async () => {
    const { launch, deps } = fixture();
    launch.mockRejectedValue(new Error('Agent failed'));
    await expect(runDelegate(['Task'], deps)).rejects.toThrow('Agent failed');
  });

  it('forwards --version and --help even when Portato Desktop is not running', async () => {
    const { launch, deps } = fixture();
    deps.readDesktopEndpoint = async () => null;
    const log = vi.spyOn(console, 'log').mockImplementation(() => {});
    const previous = process.exitCode;
    try {
      await runDelegate(['--version'], deps);
      expect(launch).toHaveBeenCalledWith({ argv: ['--version'], needsServer: false });
      expect(deps.discoverModels).not.toHaveBeenCalled();
      expect(process.exitCode).toBe(0);

      launch.mockClear();
      await runDelegate(['--help'], deps);
      expect(launch).toHaveBeenCalledWith({ argv: ['--help'], needsServer: false });
      expect(log).toHaveBeenCalledWith(expect.stringContaining('Requires a running\nPortato Desktop'));

      // Passthrough tokens that are not serverless one-shots still enforce the Desktop gate.
      launch.mockClear();
      const stderr = vi.spyOn(console, 'error').mockImplementation(() => {});
      process.exitCode = undefined;
      await runDelegate(['install'], deps);
      expect(process.exitCode).toBe(1);
      expect(stderr).toHaveBeenCalledWith(expect.stringContaining('Portato Desktop is not running'));
      expect(launch).not.toHaveBeenCalled();
    } finally {
      process.exitCode = previous;
    }
  });
});
