import { existsSync, mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

// No test invokes the production first-run download wizard.
vi.mock('../src/commands/download-model.js', () => ({
  run: async () => {
    throw new Error('unexpected production wizard download in delegate test');
  },
}));

import {
  buildDelegateEnv,
  bundledDelegateProfilePath,
  DELEGATE_AGENT_NAME,
  DELEGATE_DEFAULT_ARGS,
  DELEGATE_ISOLATION_ENV,
  DELEGATE_SYSTEM_PROMPT,
  DELEGATE_TOOLS,
  delegateAgentArgs,
  delegateProfileMarkdown,
  delegateProfilePath,
  ensureDelegateProfile,
  parseDelegateArgs,
  run,
  type DelegateRunDeps,
} from '../src/commands/delegate.js';

const FAKE_PROFILE = '/tmp/test-mlx-delegate.md';

function baseDeps(launch: NonNullable<DelegateRunDeps['launch']>): DelegateRunDeps {
  return {
    resolveModelsDir: () => '/models',
    discoverModels: async () => [{ name: 'local' }],
    readPersistedDefault: () => ({ modelId: 'local' }),
    readDesktopEndpoint: async () => null,
    profilePath: FAKE_PROFILE,
    ensureProfile: (p) => p ?? FAKE_PROFILE,
    launch,
  };
}

const tempDirs: string[] = [];
afterEach(() => {
  vi.restoreAllMocks();
  while (tempDirs.length > 0) {
    rmSync(tempDirs.pop()!, { recursive: true, force: true });
  }
});

describe('delegate agent arguments', () => {
  it('injects the mlx-delegate profile, valid tools, and folds positionals into -p', () => {
    const args = ['--reasoning-effort', 'high', '--resume', 'session-id', '@context.md', 'Explain this'];
    expect(delegateAgentArgs(args, { profilePath: FAKE_PROFILE })).toEqual([
      '--agent',
      FAKE_PROFILE,
      '--tools',
      DELEGATE_TOOLS,
      '--permission-mode',
      'auto',
      '-p',
      '@context.md Explain this',
      '--reasoning-effort',
      'high',
      '--resume',
      'session-id',
    ]);
    expect(DELEGATE_TOOLS).toBe('read_file,run_terminal_cmd');
    expect(DELEGATE_DEFAULT_ARGS).toEqual(['--tools', 'read_file,run_terminal_cmd', '--permission-mode', 'auto']);
    // Must not use --system-prompt-override by default, which causes mlx-agent to drop --append-system-prompt.
    expect(delegateAgentArgs(args, { profilePath: FAKE_PROFILE })).not.toContain('--system-prompt-override');
  });

  it('keeps agent metadata and package commands usable without prompt mode', () => {
    for (const args of [['--help'], ['--version'], ['export', 'session.jsonl'], ['config'], ['update']]) {
      const parsed = parseDelegateArgs(args, { profilePath: FAKE_PROFILE });
      expect(parsed.args).toEqual(args);
      expect(parsed.isPassthroughCommand).toBe(true);
    }
  });

  it.each([[], ['github', '--repo', 'owner/repo']])(
    'captures approval separately from model arguments: %j',
    (...prefix) => {
      const { args, callerApproved } = parseDelegateArgs([...prefix, '--caller-approved', 'Check PR #148'], {
        profilePath: FAKE_PROFILE,
      });
      expect(callerApproved).toBe(true);
      expect(args).not.toContain('--caller-approved');
      expect(args[args.indexOf('--permission-mode') + 1]).toBe('bypassPermissions');
      expect(args[args.indexOf('-p') + 1]).toBe('Check PR #148');
    },
  );

  it.each([
    ['--system-prompt-override', '--caller-approved'],
    ['github', '--append-system-prompt', '--caller-approved'],
    ['github', '--', '--caller-approved'],
    ['--models-dir', '--caller-approved'],
    ['github', '--repo=owner/repo', 'The prompt contains --caller-approved'],
  ])('does not authorize from an option value or prompt: %j', (...args) => {
    expect(parseDelegateArgs(args, { profilePath: FAKE_PROFILE }).callerApproved).toBe(false);
  });

  it.each([
    [['--kv-format', 'bf16', 'Check PR #148']],
    [['--kv-format=bf16', 'Check PR #148']],
    [['-p', 'Check PR #148', '--kv-format', 'bf16']],
    [['--kv-format', 'bf16', '-p', 'Check PR #148']],
    [['-p', 'Check PR #148', '--kv-format=bf16']],
    [['github', '--repo', 'owner/repo', '--kv-format', 'bf16', 'Check PR #148']],
  ])('reads the --kv-format value, not the prompt: %j', async (argv) => {
    const launch = vi.fn<NonNullable<DelegateRunDeps['launch']>>(async () => 0);
    await run(argv, baseDeps(launch));
    expect(launch).toHaveBeenCalledOnce();
    const options = launch.mock.calls[0]![0];
    expect(options).toMatchObject({ kvFormat: 'bf16' });
    expect(options.argv[options.argv.indexOf('-p') + 1]).toBe('Check PR #148');
    expect(options.argv.filter((arg) => arg.startsWith('--kv-format'))).toEqual([]);
    expect(options.argv).not.toContain('bf16');
  });

  it.each([
    [['--max-memory', '28G', 'Check PR #148']],
    [['-p', 'Check PR #148', '--max-memory', '28G']],
    [['github', '--repo', 'owner/repo', '--max-memory', '28G', 'Check PR #148']],
  ])('reads the --max-memory value, not the prompt: %j', async (argv) => {
    const launch = vi.fn<NonNullable<DelegateRunDeps['launch']>>(async () => 0);
    await run(argv, baseDeps(launch));
    expect(launch).toHaveBeenCalledOnce();
    const options = launch.mock.calls[0]![0];
    expect(options).toMatchObject({ maxMemoryBytes: 30_064_771_072 });
    expect(options.argv[options.argv.indexOf('-p') + 1]).toBe('Check PR #148');
    expect(options.argv.filter((arg) => arg.startsWith('--max-memory'))).toEqual([]);
    expect(options.argv).not.toContain('28G');
  });

  it.each([
    [['--max-context', '100K', 'Check PR #148']],
    [['-p', 'Check PR #148', '--max-context', '100K']],
    [['github', '--repo', 'owner/repo', '--max-context', '100K', 'Check PR #148']],
  ])('reads the --max-context value, not the prompt: %j', async (argv) => {
    const launch = vi.fn<NonNullable<DelegateRunDeps['launch']>>(async () => 0);
    await run(argv, baseDeps(launch));
    expect(launch).toHaveBeenCalledOnce();
    const options = launch.mock.calls[0]![0];
    expect(options).toMatchObject({ maxContextTokens: 102_400 });
    expect(options.argv[options.argv.indexOf('-p') + 1]).toBe('Check PR #148');
    expect(options.argv.filter((arg) => arg.startsWith('--max-context'))).toEqual([]);
    expect(options.argv).not.toContain('100K');
  });

  it.each([[['--idle-release', '30m', 'Check PR #148']], [['-p', 'Check PR #148', '--idle-release', '30m']]])(
    'reads the --idle-release value, not the prompt: %j',
    async (argv) => {
      const launch = vi.fn<NonNullable<DelegateRunDeps['launch']>>(async () => 0);
      await run(argv, baseDeps(launch));
      expect(launch).toHaveBeenCalledOnce();
      const options = launch.mock.calls[0]![0];
      expect(options).toMatchObject({ idleReleaseSeconds: 1800 });
      expect(options.argv[options.argv.indexOf('-p') + 1]).toBe('Check PR #148');
      expect(options.argv.filter((arg) => arg.startsWith('--idle-release'))).toEqual([]);
      expect(options.argv).not.toContain('30m');
    },
  );

  it('rejects ambiguous approval values', () => {
    expect(() => parseDelegateArgs(['github', '--caller-approved=false', 'Task'])).toThrow('takes no value');
  });

  it.each([
    [false, 'auto'],
    [true, 'bypassPermissions'],
  ])('forwards approval as the worker permission mode (%s -> %s)', async (approved, mode) => {
    const launch = vi.fn<NonNullable<DelegateRunDeps['launch']>>(async () => 0);
    await run(
      ['github', ...(approved ? ['--caller-approved'] : []), '--repo', 'owner/repo', 'Check PR #148'],
      baseDeps(launch),
    );
    expect(launch).toHaveBeenCalledOnce();
    const options = launch.mock.calls[0]![0];
    expect(options).toMatchObject({ modelsDir: '/models', outputGuard: 'plain' });
    expect(options.argv).toContain('--permission-mode');
    expect(options.argv[options.argv.indexOf('--permission-mode') + 1]).toBe(mode);
    expect(options.argv).not.toContain('--caller-approved');
    expect(options.argv).not.toContain('--system-prompt-override');
    expect(options.argv[options.argv.indexOf('--agent') + 1]).toBe(FAKE_PROFILE);
    expect(options.argv[options.argv.indexOf('--output-format') + 1]).toBe('streaming-json');
    expect(options.argv[options.argv.indexOf('-p') + 1]).toContain('Check PR #148');
    expect(options.extraEnv).toMatchObject(DELEGATE_ISOLATION_ENV);
    expect(JSON.parse(options.extraEnv!.GROK_CONFIG!)).toMatchObject({
      models: { extra_headers: { 'x-mlx-client': 'delegate' } },
    });
  });

  it('uses the mlx-delegate profile with GitHub context via --append-system-prompt (no override conflict)', () => {
    const args = delegateAgentArgs(['github', '--repo', 'owner/repo', '--pr=42', 'Explain failed checks'], {
      profilePath: FAKE_PROFILE,
    });
    const context = args[args.indexOf('--append-system-prompt') + 1];
    expect(args).not.toContain('--system-prompt-override');
    expect(args[args.indexOf('--agent') + 1]).toBe(FAKE_PROFILE);
    expect(context).toContain('GitHub repository: owner/repo.');
    expect(context).toContain('Pull request: #42.');
    expect(context).toContain('read-only');
    expect(args[args.indexOf('-p') + 1]).toBe('Explain failed checks');
    expect(DELEGATE_SYSTEM_PROMPT).toContain('Do not invoke another agent');
  });

  it('folds GitHub context into explicit --system-prompt-override so mlx-agent never drops it', () => {
    const args = delegateAgentArgs(
      ['github', '--repo', 'owner/repo', '--pr', '42', '--system-prompt-override', 'Custom base prompt', 'Check CI'],
      { profilePath: FAKE_PROFILE },
    );
    expect(args).not.toContain('--append-system-prompt');
    const override = args[args.indexOf('--system-prompt-override') + 1];
    expect(override).toContain('Custom base prompt');
    expect(override).toContain('GitHub repository: owner/repo.');
    expect(override).toContain('Pull request: #42.');
    expect(override).toContain('read-only');
  });

  it('merges GitHub context with an explicit --append-system-prompt without duplicating the flag', () => {
    const args = delegateAgentArgs(
      ['github', '--repo', 'owner/repo', '--append-system-prompt', 'Extra caller rule', 'Check CI'],
      { profilePath: FAKE_PROFILE },
    );
    expect(args.filter((a) => a === '--append-system-prompt')).toHaveLength(1);
    const merged = args[args.indexOf('--append-system-prompt') + 1];
    expect(merged).toContain('GitHub repository: owner/repo.');
    expect(merged).toContain('Extra caller rule');
  });

  it('does not duplicate --tools, --permission-mode, or --agent when the caller passes them', () => {
    const args = delegateAgentArgs(
      ['--tools', 'read_file', '--permission-mode', 'default', '--agent', '/custom.md', 'Check file'],
      { profilePath: FAKE_PROFILE },
    );
    expect(args.filter((a) => a === '--tools')).toHaveLength(1);
    expect(args[args.indexOf('--tools') + 1]).toBe('read_file');
    expect(args.filter((a) => a === '--permission-mode')).toHaveLength(1);
    expect(args[args.indexOf('--permission-mode') + 1]).toBe('default');
    expect(args.filter((a) => a === '--agent')).toHaveLength(1);
    expect(args[args.indexOf('--agent') + 1]).toBe('/custom.md');
  });

  it('accepts authorized-write context without granting permission or widening tools', () => {
    const args = delegateAgentArgs(['github', '--allow-write', '--repo=owner/repo', 'Post the approved comment'], {
      profilePath: FAKE_PROFILE,
    });
    expect(args[args.indexOf('--append-system-prompt') + 1]).toContain('explicitly authorized');
    expect(args).not.toContain('--allow-write');
    expect(args[args.indexOf('--tools') + 1]).toBe('read_file,run_terminal_cmd');
    expect(args[args.indexOf('--permission-mode') + 1]).toBe('auto');
  });

  it.each(['--model', '--resume', '--permission-mode'])(
    'does not consume a GitHub-looking value belonging to %s',
    (option) => {
      const args = delegateAgentArgs(['github', option, '--repo', '--pr', '42', 'Task'], {
        profilePath: FAKE_PROFILE,
      });
      expect(args.slice(-2)).toEqual([option, '--repo']);
      expect(args[args.indexOf('-p') + 1]).toBe('Task');
      expect(args[args.indexOf('--append-system-prompt') + 1]).toContain('Pull request: #42.');
    },
  );

  it('keeps --repo value opaque inside --system-prompt-override and --append-system-prompt', () => {
    const overArgs = delegateAgentArgs(['github', '--system-prompt-override', '--repo', '--pr', '42', 'Task'], {
      profilePath: FAKE_PROFILE,
    });
    const overVal = overArgs[overArgs.indexOf('--system-prompt-override') + 1];
    expect(overVal).toContain('--repo');
    expect(overVal).toContain('Pull request: #42.');
    expect(overArgs[overArgs.indexOf('-p') + 1]).toBe('Task');

    const appArgs = delegateAgentArgs(['github', '--append-system-prompt', '--repo', '--pr', '42', 'Task'], {
      profilePath: FAKE_PROFILE,
    });
    const appVal = appArgs[appArgs.indexOf('--append-system-prompt') + 1];
    expect(appVal).toContain('--repo');
    expect(appVal).toContain('Pull request: #42.');
    expect(appArgs[appArgs.indexOf('-p') + 1]).toBe('Task');
  });

  it('treats tokens after -- as literal prompt text', () => {
    const args = delegateAgentArgs(
      ['github', '--repo', 'owner/repo', '--', '--model', '--repo', '--no-persist-cache'],
      {
        profilePath: FAKE_PROFILE,
      },
    );
    expect(args).not.toContain('--');
    expect(args[args.indexOf('-p') + 1]).toBe('--model --repo --no-persist-cache');
    expect(args[args.indexOf('--append-system-prompt') + 1]).toContain('GitHub repository: owner/repo.');
  });

  it('keeps print prompts and conditional agent option values opaque', () => {
    const args = delegateAgentArgs(
      ['github', '-p', 'Task --repo other/repo', '--permission-mode', 'auto', '--repo', 'owner/repo'],
      { profilePath: FAKE_PROFILE },
    );
    expect(args[args.indexOf('-p') + 1]).toBe('Task --repo other/repo');
    expect(args.filter((a) => a === '--permission-mode')).toHaveLength(1);
    expect(args[args.indexOf('--permission-mode') + 1]).toBe('auto');
    expect(args[args.indexOf('--append-system-prompt') + 1]).toContain('GitHub repository: owner/repo.');
  });

  it.each([
    ['github', '--repo'],
    ['github', '--repo', '--pr'],
    ['github', '--repo=bad'],
    ['github', '--repo=a/b/c'],
    ['github', '--pr'],
    ['github', '--pr', 'not-a-number'],
  ])('rejects invalid compatibility arguments before starting an agent: %j', (...args) => {
    expect(() => delegateAgentArgs(args, { profilePath: FAKE_PROFILE })).toThrow();
  });

  it('rewrites explicit --output-format plain to streaming-json without duplicating the flag', async () => {
    const launch = vi.fn<NonNullable<DelegateRunDeps['launch']>>(async () => 0);
    await run(['--output-format', 'plain', 'Check status'], baseDeps(launch));
    const options = launch.mock.calls[0]![0];
    expect(options.outputGuard).toBe('plain');
    expect(options.argv.filter((a) => a === '--output-format' || a.startsWith('--output-format='))).toHaveLength(1);
    expect(options.argv[options.argv.indexOf('--output-format') + 1]).toBe('streaming-json');
  });

  it('preserves explicit --output-format plain with --json-schema as json so schema output is not stripped', async () => {
    const launch = vi.fn<NonNullable<DelegateRunDeps['launch']>>(async () => 0);
    await run(['--output-format', 'plain', '--json-schema', '{"type":"object"}', 'Check status'], baseDeps(launch));
    const options = launch.mock.calls[0]![0];
    expect(options.outputGuard).toBe('json');
    expect(options.argv).not.toContain('streaming-json');
    expect(options.argv[options.argv.indexOf('--output-format') + 1]).toBe('plain');
  });

  it('ships a read-only bundled mlx-delegate.md asset matching delegateProfileMarkdown() and skips profile writes when caller passes --agent', async () => {
    const bundled = bundledDelegateProfilePath();
    expect(existsSync(bundled)).toBe(true);
    expect(readFileSync(bundled, 'utf8')).toBe(delegateProfileMarkdown());
    expect(delegateProfilePath()).toBe(bundled);
    expect(ensureDelegateProfile()).toBe(bundled);

    const launch = vi.fn<NonNullable<DelegateRunDeps['launch']>>(async () => 0);
    const ensureProfile = vi.fn(() => {
      throw new Error('must not write default profile when caller passed --agent');
    });
    await run(['--agent', '/custom/agent.md', 'Check status'], {
      ...baseDeps(launch),
      profilePath: undefined,
      ensureProfile,
    });
    expect(ensureProfile).not.toHaveBeenCalled();
    expect(launch).toHaveBeenCalledOnce();
    const options = launch.mock.calls[0]![0];
    expect(options.argv[options.argv.indexOf('--agent') + 1]).toBe('/custom/agent.md');
  });

  it('preserves explicit --output-format json verbatim while enabling the json output guard', async () => {
    const launch = vi.fn<NonNullable<DelegateRunDeps['launch']>>(async () => 0);
    await run(['--output-format', 'json', 'Check status'], baseDeps(launch));
    const options = launch.mock.calls[0]![0];
    expect(options.outputGuard).toBe('json');
    expect(options.argv[options.argv.indexOf('--output-format') + 1]).toBe('json');
  });

  it('writes the mlx-delegate profile markdown with agentsMd: false, discoverSkills: false, and mcpInheritance: none', () => {
    const dir = mkdtempSync(join(tmpdir(), 'mlx-delegate-profile-'));
    tempDirs.push(dir);
    const target = join(dir, 'delegate', `${DELEGATE_AGENT_NAME}.md`);
    const written = ensureDelegateProfile(target);
    expect(written).toBe(target);
    expect(existsSync(target)).toBe(true);
    const content = readFileSync(target, 'utf8');
    expect(content).toBe(delegateProfileMarkdown());
    expect(content).toContain(`name: ${DELEGATE_AGENT_NAME}`);
    expect(content).toContain('promptMode: full');
    expect(content).toContain('agentsMd: false');
    expect(content).toContain('discoverSkills: false');
    expect(content).toContain('mcpInheritance: none');
    expect(content).toContain(DELEGATE_SYSTEM_PROMPT);
  });

  it('merges x-mlx-client: delegate into inherited GROK_CONFIG without clobbering existing fields', () => {
    const env = buildDelegateEnv({
      GROK_CONFIG: JSON.stringify({
        models: { max_retries: 2, extra_headers: { 'x-custom': 'keep' } },
        features: { fast: true },
      }),
    });
    expect(env).toMatchObject(DELEGATE_ISOLATION_ENV);
    expect(JSON.parse(env.GROK_CONFIG!)).toEqual({
      models: {
        max_retries: 2,
        extra_headers: { 'x-custom': 'keep', 'x-mlx-client': 'delegate' },
      },
      features: { fast: true },
    });
  });

  it('prints delegate usage on --help and forwards --help to the agent binary without a server', async () => {
    const launch = vi.fn<NonNullable<DelegateRunDeps['launch']>>(async () => 0);
    const ensureProfile = vi.fn((p?: string) => p ?? FAKE_PROFILE);
    const stdout = vi.spyOn(console, 'log').mockImplementation(() => {});
    const previous = process.exitCode;
    try {
      await run(['--help'], { launch, ensureProfile, readDesktopEndpoint: async () => null });
      expect(stdout).toHaveBeenCalledWith(expect.stringContaining('Usage: mlx delegate'));
      expect(stdout).toHaveBeenCalledWith(expect.stringContaining('Uses MLX Agent'));
      expect(stdout).not.toHaveBeenCalledWith(expect.stringContaining('grok build'));
      expect(ensureProfile).not.toHaveBeenCalled();
      expect(launch).toHaveBeenCalledWith({ argv: ['--help'], needsServer: false });
      expect(process.exitCode).toBe(0);
    } finally {
      process.exitCode = previous;
    }
  });
});
