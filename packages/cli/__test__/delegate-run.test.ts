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

function fixture() {
  const launch = vi.fn<NonNullable<AgentRunDeps['launch']>>().mockResolvedValue(0);
  const deps: DelegateRunDeps = {
    resolveModelsDir: (explicit) => explicit ?? '/models',
    discoverModels: vi.fn().mockResolvedValue([{ name: 'local' }]),
    launch,
    readPersistedDefault: () => ({ modelId: 'local' }),
    readDesktopEndpoint: async () => null,
    wizard: vi.fn().mockRejectedValue(new Error('Install a local model first')),
    profilePath: FAKE_PROFILE,
    ensureProfile: (p) => p ?? FAKE_PROFILE,
  };
  return { launch, deps };
}

afterEach(() => vi.restoreAllMocks());

describe('delegate shares agent startup', () => {
  it.each([
    ['Summarize this project'],
    ['--reasoning-effort', 'high', '--output-format', 'json', 'Task'],
    ['--resume', 'existing-session', 'Continue'],
    ['--models-dir', '/other/models', '--model', 'local', '--no-persist-cache', 'Task'],
    ['--tools', 'read_file,run_terminal_cmd', '--plugin-dir', './plugin', 'Task'],
    ['--', '--model', '--no-persist-cache'],
  ])('shares agent runtime configuration apart from the delegate profile/guard for %j', async (...args) => {
    const agent = fixture();
    const delegate = fixture();
    const previous = process.exitCode;
    try {
      const parsedArgs = delegateAgentArgs(args, { profilePath: FAKE_PROFILE });
      const fmt = detectOutputFormat(parsedArgs);
      const expectedArgs = fmt === 'plain' ? withStreamingJsonForPlain(parsedArgs) : parsedArgs;
      await runAgentCli(expectedArgs, {
        ...agent.deps,
        extraEnv: buildDelegateEnv(process.env),
        outputGuard: fmt,
      });
      await runDelegate(args, delegate.deps);
      expect(delegate.launch).toHaveBeenCalledTimes(1);
      expect(delegate.launch.mock.calls[0]![0]).toEqual(agent.launch.mock.calls[0]![0]);
    } finally {
      process.exitCode = previous;
    }
  });

  it('retains local-only model selection, cache/session defaults, and GitHub context for legacy callers', async () => {
    const { launch, deps } = fixture();
    const previous = process.exitCode;
    try {
      await runDelegate(['github', '--repo', 'owner/repo', 'Inspect run 42'], deps);
      const options = launch.mock.calls[0]![0];
      expect(options.argv.slice(0, 3)).toEqual(['--disable-web-search', '-m', 'local']);
      expect(options.preloadModel).toBe('local');
      expect(options.argv[options.argv.indexOf('-p') + 1]).toBe('Inspect run 42');
      expect(options.argv).toContain('--append-system-prompt');
      expect(options.argv).not.toContain('--system-prompt-override');
      expect(options.argv).not.toContain('--reasoning-effort');
      expect(options.modelsDir).toBe('/models');
      expect(options.outputGuard).toBe('plain');
    } finally {
      process.exitCode = previous;
    }
  });

  it('uses the same no-model failure and never starts inference', async () => {
    const { launch, deps } = fixture();
    deps.discoverModels = vi.fn().mockResolvedValue([]);
    const stderr = vi.spyOn(console, 'error').mockImplementation(() => {});
    const previous = process.exitCode;
    try {
      await runDelegate(['Task'], deps);
      expect(process.exitCode).toBe(1);
      expect(stderr).toHaveBeenCalledWith('Install a local model first');
      expect(launch).not.toHaveBeenCalled();
    } finally {
      process.exitCode = previous;
    }
  });

  it('lets runtime failures propagate through the same CLI error handling', async () => {
    const { launch, deps } = fixture();
    launch.mockRejectedValue(new Error('Agent failed'));
    await expect(runDelegate(['Task'], deps)).rejects.toThrow('Agent failed');
  });

  it('forwards headless one-shots to the binary without a model, server, or output guard', async () => {
    const { launch, deps } = fixture();
    const previous = process.exitCode;
    try {
      await runDelegate(['--version'], deps);
      expect(launch).toHaveBeenCalledWith({ argv: ['--version'], needsServer: false });
      expect(deps.discoverModels).not.toHaveBeenCalled();
      expect(process.exitCode).toBe(0);
    } finally {
      process.exitCode = previous;
    }
  });
});
