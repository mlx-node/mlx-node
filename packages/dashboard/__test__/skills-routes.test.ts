/**
 * Route, remote-scope, and RPC cancellation coverage for `/api/skills/*`:
 * - thread ownership (`main`) and 503 unavailable handling across all 12 `/api/skills/*` endpoints
 * - strict query, path-param, and JSON body validation
 * - full install / detail / check-updates / update / remove / cancel-plan / marketplace lifecycle via `createDashboardRuntime`
 * - Remote (`Full control`) access via `createRemoteScopedRuntime` (skills allowed, `canReveal: false`, reveal & 1Password blocked)
 * - `RpcClient.call(..., { signal })` `{ kind: 'cancel', id }` propagation on `AbortSignal` abort
 */

import { execFileSync } from 'node:child_process';
import {
  chmodSync,
  existsSync,
  mkdirSync,
  mkdtempSync,
  readFileSync,
  realpathSync,
  rmSync,
  writeFileSync,
} from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { MessageChannel } from 'node:worker_threads';

import { afterEach, beforeEach, describe, expect, it, vi } from 'vite-plus/test';

import type { MainApiContext } from '../src/api/context.js';
import { dispatchMain, routeThreadFor } from '../src/api/dispatch.js';
import { failure, type ApiResponse } from '../src/api/errors.js';
import { MemoryGmailSecretStore } from '../src/chat/gmail-account/secrets.js';
import { MemorySecretStore } from '../src/chat/providers/secrets.js';
import type { AgentCliRunner } from '../src/chat/user-skills/marketplace.js';
import {
  SKILL_REFUSAL_REASONS,
  type CheckUpdatesResponse,
  type MarketplacesResponse,
  type RemoveSkillResponse,
  type SkillDetailResponse,
  type SkillInstallResponse,
  type SkillPlanResponse,
  type SkillsListResponse,
  type UpdateSkillResponse,
} from '../src/chat/user-skills/types.js';
import type { GitRun } from '../src/chat/work-git.js';
import { NO_REVEAL } from '../src/export/types.js';
import { createRemoteScopedRuntime } from '../src/remote/scope.js';
import { createRpcClient } from '../src/rpc/client.js';
import { serveRuntimeOverPort, type RpcRuntime } from '../src/rpc/host.js';
import { bindEventTargetPort, type RpcPortEvents } from '../src/rpc/port.js';
import type { RpcRequest } from '../src/rpc/protocol.js';
import { createDashboardRuntime, type ApiCall, type DashboardRuntime } from '../src/runtime.js';

let base: string;
let runtime: DashboardRuntime | undefined;
const portCleanups: Array<() => void> = [];

beforeEach(() => {
  base = realpathSync(mkdtempSync(join(tmpdir(), 'dash-skills-routes-')));
});

afterEach(async () => {
  while (portCleanups.length > 0) {
    try {
      portCleanups.pop()?.();
    } catch {
      // Already torn down.
    }
  }
  await runtime?.close();
  runtime = undefined;
  rmSync(base, { recursive: true, force: true });
});

function writeFiles(root: string, files: Record<string, string>): void {
  for (const [rel, content] of Object.entries(files)) {
    const full = join(root, ...rel.split('/'));
    mkdirSync(join(full, '..'), { recursive: true });
    writeFileSync(full, content);
  }
}

function gitSync(args: readonly string[], cwd: string): string {
  return execFileSync(
    'git',
    [
      '-c',
      'commit.gpgsign=false',
      '-c',
      'tag.gpgSign=false',
      '-c',
      'tag.forceSignAnnotated=false',
      '-c',
      'init.defaultBranch=main',
      ...args,
    ],
    {
      cwd,
      encoding: 'utf8',
      env: {
        ...process.env,
        GIT_CONFIG_GLOBAL: '/dev/null',
        GIT_CONFIG_NOSYSTEM: '1',
        GIT_AUTHOR_NAME: 'Portato Test',
        GIT_AUTHOR_EMAIL: 'test@portato.local',
        GIT_COMMITTER_NAME: 'Portato Test',
        GIT_COMMITTER_EMAIL: 'test@portato.local',
        GIT_TERMINAL_PROMPT: '0',
      },
    },
  ).trim();
}

interface GitFixture {
  bareDir: string;
  bareUrl: string;
  workDir: string;
  commit(files: Record<string, string>, message: string): string;
}

function createGitFixture(name: string): GitFixture {
  const bareDir = join(base, 'git', `${name}.git`);
  const workDir = join(base, 'git', `${name}-work`);
  mkdirSync(bareDir, { recursive: true });
  mkdirSync(workDir, { recursive: true });
  gitSync(['init', '--bare', bareDir], bareDir);
  gitSync(['init', workDir], workDir);
  gitSync(['remote', 'add', 'origin', bareDir], workDir);

  return {
    bareDir,
    bareUrl: `file://${bareDir}`,
    workDir,
    commit(files: Record<string, string>, message: string): string {
      writeFiles(workDir, files);
      gitSync(['add', '-A'], workDir);
      gitSync(['commit', '--quiet', '-m', message], workDir);
      gitSync(['push', '--quiet', 'origin', 'HEAD:refs/heads/main'], workDir);
      gitSync(['symbolic-ref', 'HEAD', 'refs/heads/main'], bareDir);
      return gitSync(['rev-parse', 'HEAD'], workDir).toLowerCase();
    },
  };
}

interface ScriptedMarketplaces {
  calls: string[][];
  runAgent: AgentCliRunner;
}

function createScriptedMarketplaces(): ScriptedMarketplaces {
  const calls: string[][] = [];
  const configured = new Map<string, { name: string; kind: 'git'; source: { url: string; branch: string } }>();

  const ok = (stdout: string): GitRun => ({ ended: 'exit', code: 0, stdout, stderr: '' });
  const fail = (stderr: string): GitRun => ({ ended: 'exit', code: 1, stdout: '', stderr });

  const runAgent: AgentCliRunner = async (args) => {
    calls.push([...args]);
    if (args[0] === 'inspect') {
      return ok(
        JSON.stringify({
          projectTrusted: true,
          skills: [],
          permissions: { marketplaceAllowlist: [], marketplaceLockdownSources: [], managedMarketplaces: [] },
        }),
      );
    }
    if (args[0] === 'plugin' && args[1] === 'marketplace' && args[2] === 'list') {
      return ok(JSON.stringify([...configured.values()]));
    }
    if (args[0] === 'plugin' && args[1] === 'list') {
      return ok(JSON.stringify([]));
    }
    if (args[0] === 'plugin' && args[1] === 'marketplace' && args[2] === 'add') {
      const source = args[4] ?? '';
      const slash = source.indexOf('/');
      const marketName = slash === -1 ? source : source.slice(0, slash);
      if (configured.has(marketName)) return fail('marketplace already exists');
      configured.set(marketName, {
        name: marketName,
        kind: 'git',
        source: { url: `https://github.com/${source}.git`, branch: 'main' },
      });
      return ok('added');
    }
    if (args[0] === 'plugin' && args[1] === 'marketplace' && args[2] === 'update') {
      const target = args[4];
      if (target !== undefined && !configured.has(target)) return fail('marketplace not found');
      return ok('updated');
    }
    if (args[0] === 'plugin' && args[1] === 'marketplace' && args[2] === 'remove') {
      const target = args[4] ?? '';
      if (!configured.has(target)) return fail('marketplace not found');
      configured.delete(target);
      return ok('removed');
    }
    return fail('unexpected command');
  };

  return { calls, runAgent };
}

interface TestRuntime {
  rt: DashboardRuntime;
  homeDir: string;
  agentHome: string;
  systemConfigDir: string;
  projectDir: string;
  fixturesDir: string;
  marketplaces: ScriptedMarketplaces;
}

function startRuntime(opts?: {
  allowFileProtocol?: boolean;
  runAgent?: AgentCliRunner;
  baseEnv?: NodeJS.ProcessEnv;
  systemConfigDir?: string;
  claudeManagedSettingsPath?: string | null;
}): TestRuntime {
  const homeDir = join(base, 'home');
  const agentHome = join(homeDir, '.mlx-agent');
  const systemConfigDir = opts?.systemConfigDir ?? join(base, 'etc-grok');
  const claudeManagedSettingsPath =
    opts?.claudeManagedSettingsPath !== undefined ? opts.claudeManagedSettingsPath : null;
  const projectDir = join(homeDir, 'projects', 'app-one');
  const fixturesDir = join(base, 'fixtures');
  mkdirSync(homeDir, { recursive: true });
  mkdirSync(agentHome, { recursive: true });
  mkdirSync(projectDir, { recursive: true });
  mkdirSync(fixturesDir, { recursive: true });
  mkdirSync(join(base, 'models'), { recursive: true });
  mkdirSync(join(base, 'traces'), { recursive: true });

  const marketplaces = createScriptedMarketplaces();
  runtime = createDashboardRuntime({
    inProcessWorker: true,
    dbPath: ':memory:',
    modelsDir: join(base, 'models'),
    tracesDir: join(base, 'traces'),
    supervisorPath: join(base, 'supervisor.json'),
    agentHome,
    chat: {
      tempRoots: [],
      root: join(homeDir, '.mlx-node', 'chat'),
      homeDir,
      baseEnv: opts?.baseEnv ?? { PATH: process.env.PATH ?? '/usr/bin:/bin', HOME: homeDir },
      secrets: new MemorySecretStore(),
      gmail: { secrets: new MemoryGmailSecretStore() },
    },
    probeHostGpu: async () => undefined,
    revealControl: () => {},
    userSkills: {
      allowFileProtocol: opts?.allowFileProtocol ?? true,
      runAgent: opts?.runAgent ?? marketplaces.runAgent,
      systemConfigDir,
      claudeManagedSettingsPath,
    },
  });

  return { rt: runtime, homeDir, agentHome, systemConfigDir, projectDir, fixturesDir, marketplaces };
}

async function expectOkBody<T>(call: Promise<ApiResponse>, expectedStatus = 200): Promise<T> {
  const res = await call;
  expect(res.ok, res.ok ? 'ok' : `${res.code}: ${res.message}`).toBe(true);
  expect(res.status).toBe(expectedStatus);
  return (res as { ok: true; status: number; body: T }).body;
}

async function flush(turns = 4): Promise<void> {
  for (let i = 0; i < turns; i += 1) await new Promise((resolve) => setTimeout(resolve, 0));
}

describe('skills routes — thread ownership & unavailable service', () => {
  it.each<[string, string]>([
    ['GET', '/api/skills'],
    ['DELETE', '/api/skills'],
    ['GET', '/api/skills/detail'],
    ['POST', '/api/skills/plan'],
    ['POST', '/api/skills/install'],
    ['DELETE', '/api/skills/plan/plan-123'],
    ['POST', '/api/skills/check-updates'],
    ['POST', '/api/skills/update'],
    ['GET', '/api/skills/marketplaces'],
    ['POST', '/api/skills/marketplaces'],
    ['POST', '/api/skills/marketplaces/official/refresh'],
    ['DELETE', '/api/skills/marketplaces/official'],
  ])('owns %s %s on the main thread', (method, pathname) => {
    expect(routeThreadFor(method, pathname)).toBe('main');
  });

  it('returns null for disallowed methods on /api/skills/* paths', () => {
    expect(routeThreadFor('POST', '/api/skills')).toBeNull();
    expect(routeThreadFor('PUT', '/api/skills')).toBeNull();
    expect(routeThreadFor('POST', '/api/skills/detail')).toBeNull();
    expect(routeThreadFor('GET', '/api/skills/plan')).toBeNull();
    expect(routeThreadFor('GET', '/api/skills/install')).toBeNull();
    expect(routeThreadFor('PUT', '/api/skills/marketplaces/official')).toBeNull();
  });

  it('returns 503 E_UNAVAILABLE across all 12 endpoints when ctx.userSkills is absent', async () => {
    const ctx = { modelsDir: base, tracesDir: base, runtimeDir: base } as unknown as MainApiContext;
    const routes: Array<[string, string]> = [
      ['GET', '/api/skills'],
      ['DELETE', '/api/skills'],
      ['GET', '/api/skills/detail'],
      ['POST', '/api/skills/plan'],
      ['POST', '/api/skills/install'],
      ['DELETE', '/api/skills/plan/plan-1'],
      ['POST', '/api/skills/check-updates'],
      ['POST', '/api/skills/update'],
      ['GET', '/api/skills/marketplaces'],
      ['POST', '/api/skills/marketplaces'],
      ['POST', '/api/skills/marketplaces/official/refresh'],
      ['DELETE', '/api/skills/marketplaces/official'],
    ];
    for (const [method, pathname] of routes) {
      const res = await dispatchMain(ctx, { method, pathname, query: new URLSearchParams(), body: null });
      expect(res, `${method} ${pathname}`).toMatchObject({ ok: false, status: 503, code: 'E_UNAVAILABLE' });
    }
  });
});

describe('skills routes — input validation', () => {
  it('rejects invalid scopes, unknown keys, malformed planIds, bad marketplace names, and disallowed bodies', async () => {
    const { rt } = startRuntime();

    const badCalls: ApiCall[] = [
      // GET /api/skills
      { method: 'GET', path: '/api/skills?scope=global' },
      { method: 'GET', path: '/api/skills?extra=1' },
      { method: 'GET', path: '/api/skills?scope=user&scope=project' },
      { method: 'GET', path: '/api/skills', body: { unexpected: true } },
      // GET /api/skills/detail
      { method: 'GET', path: '/api/skills/detail' },
      { method: 'GET', path: '/api/skills/detail?scope=invalid&name=foo' },
      { method: 'GET', path: '/api/skills/detail?name=..' },
      { method: 'GET', path: '/api/skills/detail?name=a%2Fb' },
      { method: 'GET', path: '/api/skills/detail?name=foo&dirName=' },
      { method: 'GET', path: '/api/skills/detail?name=foo&dirName=..' },
      { method: 'GET', path: '/api/skills/detail?name=foo&dirName=.hidden' },
      { method: 'GET', path: '/api/skills/detail?name=foo&dirName=a%2Fb' },
      { method: 'GET', path: `/api/skills/detail?name=foo&dirName=${'a'.repeat(101)}` },
      { method: 'GET', path: '/api/skills/detail?name=foo&path=' },
      { method: 'GET', path: '/api/skills/detail?name=foo&path=%20%20%20' },
      { method: 'GET', path: '/api/skills/detail?name=foo&path=relative%2Fdir' },
      { method: 'GET', path: '/api/skills/detail?name=foo&path=..' },
      { method: 'GET', path: '/api/skills/detail?name=foo&path=%2Ftmp%2Fbad%00path' },
      { method: 'GET', path: `/api/skills/detail?name=foo&path=/${'a'.repeat(4096)}` },
      { method: 'GET', path: '/api/skills/detail?name=foo&path=%2Fa&path=%2Fb' },
      { method: 'GET', path: '/api/skills/detail?name=foo&extra=1' },
      { method: 'GET', path: '/api/skills/detail?name=foo', body: { bad: 1 } },
      // POST /api/skills/plan
      { method: 'POST', path: '/api/skills/plan', body: null },
      { method: 'POST', path: '/api/skills/plan', body: {} },
      { method: 'POST', path: '/api/skills/plan', body: { source: { kind: 'git', input: 'o/r' } } },
      {
        method: 'POST',
        path: '/api/skills/plan',
        body: { source: { kind: 'git', input: 'o/r' }, target: { scope: 'user' }, extra: 1 },
      },
      {
        method: 'POST',
        path: '/api/skills/plan',
        body: { source: { kind: 'ftp', input: 'o/r' }, target: { scope: 'user' } },
      },
      {
        method: 'POST',
        path: '/api/skills/plan',
        body: { source: { kind: 'git', input: 'o/r', extra: 1 }, target: { scope: 'user' } },
      },
      {
        method: 'POST',
        path: '/api/skills/plan',
        body: { source: { kind: 'git', input: '   ' }, target: { scope: 'user' } },
      },
      {
        method: 'POST',
        path: '/api/skills/plan',
        body: { source: { kind: 'local', path: '' }, target: { scope: 'user' } },
      },
      {
        method: 'POST',
        path: '/api/skills/plan',
        body: { source: { kind: 'marketplace', marketplace: 'a/b', plugin: 'p' }, target: { scope: 'user' } },
      },
      {
        method: 'POST',
        path: '/api/skills/plan',
        body: { source: { kind: 'marketplace', marketplace: '..', plugin: 'p' }, target: { scope: 'user' } },
      },
      {
        method: 'POST',
        path: '/api/skills/plan',
        body: { source: { kind: 'marketplace', marketplace: '-flag', plugin: 'p' }, target: { scope: 'user' } },
      },
      {
        method: 'POST',
        path: '/api/skills/plan',
        body: { source: { kind: 'marketplace', marketplace: 'ok', plugin: '..' }, target: { scope: 'user' } },
      },
      {
        method: 'POST',
        path: '/api/skills/plan',
        body: { source: { kind: 'git', input: 'o/r' }, target: { scope: 'team' } },
      },
      {
        method: 'POST',
        path: '/api/skills/plan',
        body: { source: { kind: 'git', input: 'o/r' }, target: { scope: 'user', extra: 1 } },
      },
      { method: 'POST', path: '/api/skills/plan', body: null, bodyError: 'Invalid JSON' },
      // POST /api/skills/install
      { method: 'POST', path: '/api/skills/install', body: {} },
      { method: 'POST', path: '/api/skills/install', body: { planId: '../escape', selectedNames: ['a'] } },
      { method: 'POST', path: '/api/skills/install', body: { planId: 'has space', selectedNames: ['a'] } },
      { method: 'POST', path: '/api/skills/install', body: { planId: 'plan-1', selectedNames: [] } },
      { method: 'POST', path: '/api/skills/install', body: { planId: 'plan-1', selectedNames: [123] } },
      { method: 'POST', path: '/api/skills/install', body: { planId: 'plan-1', selectedNames: ['a/b'] } },
      {
        method: 'POST',
        path: '/api/skills/install',
        body: { planId: 'plan-1', selectedNames: ['a'], overwrite: 'yes' },
      },
      {
        method: 'POST',
        path: '/api/skills/install',
        body: { planId: 'plan-1', selectedNames: ['a'], overwriteNames: 'a' },
      },
      {
        method: 'POST',
        path: '/api/skills/install',
        body: { planId: 'plan-1', selectedNames: ['a'], overwriteNames: [123] },
      },
      {
        method: 'POST',
        path: '/api/skills/install',
        body: { planId: 'plan-1', selectedNames: ['a'], overwriteNames: ['a/b'] },
      },
      {
        method: 'POST',
        path: '/api/skills/install',
        body: { planId: 'plan-1', selectedNames: ['a'], overwriteNames: ['Upper'] },
      },
      {
        method: 'POST',
        path: '/api/skills/install',
        body: { planId: 'plan-1', selectedNames: ['a'], overwriteNames: ['yolo'] },
      },
      {
        method: 'POST',
        path: '/api/skills/install',
        body: { planId: 'plan-1', selectedNames: ['a'], overwriteNames: ['a', 'a'] },
      },
      {
        method: 'POST',
        path: '/api/skills/install',
        body: {
          planId: 'plan-1',
          selectedNames: ['a'],
          overwriteNames: Array.from({ length: 51 }, (_, idx) => `s-${String(idx)}`),
        },
      },
      { method: 'POST', path: '/api/skills/install', body: { planId: 'plan-1', selectedNames: ['a'], extra: true } },
      // DELETE /api/skills/plan/:id
      { method: 'DELETE', path: '/api/skills/plan/bad%2Fid' },
      { method: 'DELETE', path: '/api/skills/plan/bad.dot' },
      { method: 'DELETE', path: '/api/skills/plan/plan-1', body: { unexpected: true } },
      // POST /api/skills/check-updates
      { method: 'POST', path: '/api/skills/check-updates', body: {} },
      { method: 'POST', path: '/api/skills/check-updates', body: { scope: 'global' } },
      { method: 'POST', path: '/api/skills/check-updates', body: { scope: 'user', extra: 1 } },
      // POST /api/skills/update
      { method: 'POST', path: '/api/skills/update', body: { scope: 'user' } },
      { method: 'POST', path: '/api/skills/update', body: { scope: 'invalid', name: 'a' } },
      { method: 'POST', path: '/api/skills/update', body: { scope: 'user', name: '..' } },
      { method: 'POST', path: '/api/skills/update', body: { scope: 'user', name: 'a', dirName: 123 } },
      { method: 'POST', path: '/api/skills/update', body: { scope: 'user', name: 'a', dirName: '' } },
      { method: 'POST', path: '/api/skills/update', body: { scope: 'user', name: 'a', dirName: '..' } },
      { method: 'POST', path: '/api/skills/update', body: { scope: 'user', name: 'a', dirName: '../x' } },
      { method: 'POST', path: '/api/skills/update', body: { scope: 'user', name: 'a', dirName: '.hidden' } },
      { method: 'POST', path: '/api/skills/update', body: { scope: 'user', name: 'a', dirName: 'a/b' } },
      { method: 'POST', path: '/api/skills/update', body: { scope: 'user', name: 'a', dirName: 'a\\b' } },
      { method: 'POST', path: '/api/skills/update', body: { scope: 'user', name: 'a', dirName: 'a'.repeat(101) } },
      { method: 'POST', path: '/api/skills/update', body: { scope: 'user', name: 'a', force: 'true' } },
      { method: 'POST', path: '/api/skills/update', body: { scope: 'user', name: 'a', extra: 1 } },
      // DELETE /api/skills
      { method: 'DELETE', path: '/api/skills' },
      { method: 'DELETE', path: '/api/skills', body: { scope: 'user' } },
      { method: 'DELETE', path: '/api/skills', body: { scope: 'invalid', name: 'a' } },
      { method: 'DELETE', path: '/api/skills', body: { scope: 'user', name: 'a/b' } },
      { method: 'DELETE', path: '/api/skills', body: { scope: 'user', name: 'a', dirName: 123 } },
      { method: 'DELETE', path: '/api/skills', body: { scope: 'user', name: 'a', dirName: '' } },
      { method: 'DELETE', path: '/api/skills', body: { scope: 'user', name: 'a', dirName: '..' } },
      { method: 'DELETE', path: '/api/skills', body: { scope: 'user', name: 'a', dirName: '.hidden' } },
      { method: 'DELETE', path: '/api/skills', body: { scope: 'user', name: 'a', dirName: 'a/b' } },
      { method: 'DELETE', path: '/api/skills', body: { scope: 'user', name: 'a', dirName: 'a\\b' } },
      { method: 'DELETE', path: '/api/skills', body: { scope: 'user', name: 'a', dirName: 'a'.repeat(101) } },
      { method: 'DELETE', path: '/api/skills', body: { scope: 'user', name: 'a', extra: 1 } },
      // Marketplaces
      { method: 'GET', path: '/api/skills/marketplaces', body: { extra: 1 } },
      { method: 'POST', path: '/api/skills/marketplaces', body: {} },
      { method: 'POST', path: '/api/skills/marketplaces', body: { source: '' } },
      { method: 'POST', path: '/api/skills/marketplaces', body: { source: '-flag' } },
      { method: 'POST', path: '/api/skills/marketplaces', body: { source: 'acme/repo', extra: 1 } },
      { method: 'POST', path: '/api/skills/marketplaces/bad%2Fname/refresh' },
      { method: 'POST', path: '/api/skills/marketplaces/-flag/refresh' },
      { method: 'POST', path: '/api/skills/marketplaces/official/refresh', body: { extra: 1 } },
      { method: 'DELETE', path: '/api/skills/marketplaces/bad%2Fname' },
      { method: 'DELETE', path: '/api/skills/marketplaces/-flag' },
      { method: 'DELETE', path: '/api/skills/marketplaces/official', body: { extra: 1 } },
    ];

    for (const call of badCalls) {
      const res = await rt.call(call);
      expect(res, `${call.method} ${call.path} ${JSON.stringify(call.body)}`).toMatchObject({
        ok: false,
        status: 400,
        code: 'E_BAD_REQUEST',
      });
    }

    // Literal `..` segment (when dispatched without WHATWG URL dot-segment collapsing) is also refused with 400.
    for (const [method, pathname] of [
      ['POST', '/api/skills/marketplaces/../refresh'],
      ['DELETE', '/api/skills/marketplaces/..'],
    ] as const) {
      const res = await dispatchMain(rt.context, { method, pathname, query: new URLSearchParams(), body: null });
      expect(res, `${method} ${pathname}`).toMatchObject({
        ok: false,
        status: 400,
        code: 'E_BAD_REQUEST',
        reason: SKILL_REFUSAL_REASONS.invalidSource,
      });
    }
  });
});

describe('skills routes — full lifecycle', () => {
  it('drives all 12 endpoints through plan, cancel, install, detail, check-updates, update, remove, and marketplaces', async () => {
    const { rt, agentHome, projectDir, marketplaces } = startRuntime({ allowFileProtocol: true });
    const repo = createGitFixture('route-skills');
    const sha1 = repo.commit(
      {
        'skills/route-skill/SKILL.md': '---\nname: route-skill\ndescription: Route skill v1\n---\nHello v1.',
        'skills/route-skill/scripts/helper.sh': '#!/bin/sh\necho ok\n',
      },
      'initial skill',
    );

    // 1. Initial GET /api/skills
    const emptyList = await expectOkBody<SkillsListResponse>(rt.call({ method: 'GET', path: '/api/skills' }));
    expect(emptyList.scope).toBe('user');
    expect(emptyList.canReveal).toBe(false);
    expect(emptyList.skills).toEqual([]);

    // 2. Plan & cancel via DELETE /api/skills/plan/:id
    const cancelledPlan = await expectOkBody<SkillPlanResponse>(
      rt.call({
        method: 'POST',
        path: '/api/skills/plan',
        body: { source: { kind: 'git', input: repo.bareUrl }, target: { scope: 'user' } },
      }),
    );
    expect(cancelledPlan.resolvedSha).toBe(sha1);
    const cancelFirst = await expectOkBody<{ cancelled: boolean }>(
      rt.call({ method: 'DELETE', path: `/api/skills/plan/${cancelledPlan.planId}` }),
    );
    expect(cancelFirst).toEqual({ cancelled: true });
    const cancelSecond = await expectOkBody<{ cancelled: boolean }>(
      rt.call({ method: 'DELETE', path: `/api/skills/plan/${cancelledPlan.planId}` }),
    );
    expect(cancelSecond).toEqual({ cancelled: false });

    // 3. Plan & install via POST /api/skills/install
    const plan = await expectOkBody<SkillPlanResponse>(
      rt.call({
        method: 'POST',
        path: '/api/skills/plan',
        body: { source: { kind: 'git', input: repo.bareUrl }, target: { scope: 'user' } },
      }),
    );
    const installed = await expectOkBody<SkillInstallResponse>(
      rt.call({
        method: 'POST',
        path: '/api/skills/install',
        body: { planId: plan.planId, selectedNames: ['route-skill'] },
      }),
    );
    expect(installed).toEqual({ installed: ['route-skill'] });
    expect(existsSync(join(agentHome, 'skills', 'route-skill', 'SKILL.md'))).toBe(true);

    // 4. GET /api/skills/detail
    const detail = await expectOkBody<SkillDetailResponse>(
      rt.call({ method: 'GET', path: '/api/skills/detail?scope=user&name=route-skill' }),
    );
    expect(detail.canReveal).toBe(false);
    expect(detail.skill.name).toBe('route-skill');
    expect(detail.markdown).toContain('Hello v1.');
    expect(detail.files.find((f) => f.path === 'scripts/helper.sh')?.isScript).toBe(true);

    // 5. Push commit 2, check updates, then update
    const sha2 = repo.commit(
      {
        'skills/route-skill/SKILL.md': '---\nname: route-skill\ndescription: Route skill v2\n---\nHello v2.',
      },
      'v2 skill',
    );

    const updates = await expectOkBody<CheckUpdatesResponse>(
      rt.call({ method: 'POST', path: '/api/skills/check-updates', body: { scope: 'user' } }),
    );
    expect(updates.updates).toEqual([
      {
        name: 'route-skill',
        origin: 'git',
        currentSha: sha1,
        latestSha: sha2,
        hasUpdate: true,
        modifiedLocally: false,
      },
    ]);

    const updated = await expectOkBody<UpdateSkillResponse>(
      rt.call({ method: 'POST', path: '/api/skills/update', body: { scope: 'user', name: 'route-skill' } }),
    );
    expect(updated.previousSha).toBe(sha1);
    expect(updated.resolvedSha).toBe(sha2);

    const detailAfter = await expectOkBody<SkillDetailResponse>(
      rt.call({ method: 'GET', path: '/api/skills/detail?scope=user&name=route-skill' }),
    );
    expect(detailAfter.markdown).toContain('Hello v2.');

    // 6. DELETE /api/skills with JSON body
    const removed = await expectOkBody<RemoveSkillResponse>(
      rt.call({ method: 'DELETE', path: '/api/skills', body: { scope: 'user', name: 'route-skill' } }),
    );
    expect(removed).toEqual({ removed: 'route-skill' });
    const afterRemove = await expectOkBody<SkillsListResponse>(rt.call({ method: 'GET', path: '/api/skills' }));
    expect(afterRemove.skills).toEqual([]);

    // 7. Project scope plan -> install -> list -> remove
    const projPlan = await expectOkBody<SkillPlanResponse>(
      rt.call({
        method: 'POST',
        path: '/api/skills/plan',
        body: { source: { kind: 'git', input: repo.bareUrl }, target: { scope: 'project', project: projectDir } },
      }),
    );
    await expectOkBody<SkillInstallResponse>(
      rt.call({
        method: 'POST',
        path: '/api/skills/install',
        body: { planId: projPlan.planId, selectedNames: ['route-skill'] },
      }),
    );
    const projList = await expectOkBody<SkillsListResponse>(
      rt.call({ method: 'GET', path: `/api/skills?scope=project&project=${encodeURIComponent(projectDir)}` }),
    );
    expect(projList.scope).toBe('project');
    expect(projList.skills.map((s) => s.name)).toEqual(['route-skill']);
    await expectOkBody<RemoveSkillResponse>(
      rt.call({
        method: 'DELETE',
        path: '/api/skills',
        body: { scope: 'project', project: projectDir, name: 'route-skill' },
      }),
    );

    // 8. Marketplace routes: list -> add -> refresh -> remove
    const initialMarkets = await expectOkBody<MarketplacesResponse>(
      rt.call({ method: 'GET', path: '/api/skills/marketplaces' }),
    );
    expect(initialMarkets).toEqual({ agentAvailable: true, sources: [], entries: [] });

    const addedMarkets = await expectOkBody<MarketplacesResponse>(
      rt.call({ method: 'POST', path: '/api/skills/marketplaces', body: { source: 'acme/skills-market' } }),
    );
    expect(addedMarkets.sources.map((s) => s.name)).toEqual(['acme']);

    const refreshedMarkets = await expectOkBody<MarketplacesResponse>(
      rt.call({ method: 'POST', path: '/api/skills/marketplaces/acme/refresh' }),
    );
    expect(refreshedMarkets.sources.map((s) => s.name)).toEqual(['acme']);

    const removedMarkets = await expectOkBody<MarketplacesResponse>(
      rt.call({ method: 'DELETE', path: '/api/skills/marketplaces/acme' }),
    );
    expect(removedMarkets.sources).toEqual([]);

    expect(marketplaces.calls).toContainEqual(['plugin', 'marketplace', 'add', '--', 'acme/skills-market']);
    expect(marketplaces.calls).toContainEqual(['plugin', 'marketplace', 'update', '--', 'acme']);
    expect(marketplaces.calls).toContainEqual(['plugin', 'marketplace', 'remove', '--', 'acme']);
  });

  it('routes overwriteNames on POST /api/skills/install and dirName on GET /api/skills/detail and DELETE /api/skills', async () => {
    const { rt, agentHome, fixturesDir } = startRuntime();

    // 1. Test `overwriteNames` on POST /api/skills/install.
    const srcV1 = join(fixturesDir, 'route-ov-v1');
    const srcV2 = join(fixturesDir, 'route-ov-v2');
    writeFiles(srcV1, { 'SKILL.md': '---\nname: alpha\ndescription: V1\n---\nRoute V1.' });
    writeFiles(srcV2, {
      'skills/alpha/SKILL.md': '---\nname: alpha\ndescription: V2\n---\nRoute V2.',
      'skills/beta/SKILL.md': '---\nname: beta\ndescription: Beta\n---\nRoute Beta.',
    });

    const p1 = await expectOkBody<SkillPlanResponse>(
      rt.call({
        method: 'POST',
        path: '/api/skills/plan',
        body: { source: { kind: 'local', path: srcV1 }, target: { scope: 'user' } },
      }),
    );
    await expectOkBody<SkillInstallResponse>(
      rt.call({
        method: 'POST',
        path: '/api/skills/install',
        body: { planId: p1.planId, selectedNames: ['alpha'] },
      }),
    );

    const p2 = await expectOkBody<SkillPlanResponse>(
      rt.call({
        method: 'POST',
        path: '/api/skills/plan',
        body: { source: { kind: 'local', path: srcV2 }, target: { scope: 'user' } },
      }),
    );
    // Rejects when overwriteNames omits conflicting `alpha`.
    const denied = await rt.call({
      method: 'POST',
      path: '/api/skills/install',
      body: { planId: p2.planId, selectedNames: ['alpha', 'beta'], overwriteNames: [] },
    });
    expect(denied).toMatchObject({
      ok: false,
      status: 409,
      code: 'E_CONFLICT',
      reason: SKILL_REFUSAL_REASONS.conflict,
    });

    // Succeeds when overwriteNames explicitly approves `alpha`.
    const approved = await expectOkBody<SkillInstallResponse>(
      rt.call({
        method: 'POST',
        path: '/api/skills/install',
        body: { planId: p2.planId, selectedNames: ['alpha', 'beta'], overwriteNames: ['alpha'] },
      }),
    );
    expect(approved).toEqual({ installed: ['alpha', 'beta'] });

    // 2. Test `dirName` on GET /api/skills/detail and DELETE /api/skills when folder basename != frontmatter name.
    writeFiles(join(agentHome, 'skills', 'custom-dir'), {
      'SKILL.md': '---\nname: aliased\ndescription: Aliased via dirName\n---\nAliased body.',
    });
    writeFiles(join(agentHome, 'skills', 'aliased'), {
      'keep.txt': 'sibling must stay intact',
    });

    const detail = await expectOkBody<SkillDetailResponse>(
      rt.call({ method: 'GET', path: '/api/skills/detail?scope=user&name=aliased&dirName=custom-dir' }),
    );
    expect(detail.skill.name).toBe('aliased');
    expect(detail.skill.dirName).toBe('custom-dir');
    expect(detail.markdown).toContain('Aliased body.');

    // DELETE without dirName refuses instead of deleting sibling `aliased`.
    const conflictRemove = await rt.call({
      method: 'DELETE',
      path: '/api/skills',
      body: { scope: 'user', name: 'aliased' },
    });
    expect(conflictRemove).toMatchObject({
      ok: false,
      status: 409,
      code: 'E_CONFLICT',
      reason: SKILL_REFUSAL_REASONS.conflict,
    });
    expect(existsSync(join(agentHome, 'skills', 'aliased', 'keep.txt'))).toBe(true);

    // DELETE with dirName removes ONLY `custom-dir`.
    const okRemove = await expectOkBody<RemoveSkillResponse>(
      rt.call({
        method: 'DELETE',
        path: '/api/skills',
        body: { scope: 'user', name: 'aliased', dirName: 'custom-dir' },
      }),
    );
    expect(okRemove).toEqual({ removed: 'aliased' });
    expect(existsSync(join(agentHome, 'skills', 'custom-dir'))).toBe(false);
    expect(existsSync(join(agentHome, 'skills', 'aliased', 'keep.txt'))).toBe(true);

    // 3. Test `dirName` on POST /api/skills/update: mismatched dirName refuses 409 conflict; matching dirName updates cleanly.
    writeFiles(srcV2, {
      'skills/alpha/SKILL.md': '---\nname: alpha\ndescription: V3\n---\nRoute Alpha V3.',
      'skills/beta/SKILL.md': '---\nname: beta\ndescription: Beta V3\n---\nRoute Beta V3.',
    });
    writeFileSync(
      join(agentHome, 'skills', 'alpha', 'SKILL.md'),
      '---\nname: beta\ndescription: Renamed locally\n---\nEdited alpha claiming beta.',
    );
    writeFileSync(
      join(agentHome, 'skills', 'beta', 'SKILL.md'),
      '---\nname: beta\ndescription: Beta local\n---\nBeta local edits MUST survive.',
    );

    const mismatchUpdate = await rt.call({
      method: 'POST',
      path: '/api/skills/update',
      body: { scope: 'user', name: 'beta', dirName: 'alpha', force: true },
    });
    expect(mismatchUpdate).toMatchObject({
      ok: false,
      status: 409,
      code: 'E_CONFLICT',
      reason: SKILL_REFUSAL_REASONS.conflict,
    });
    expect(readFileSync(join(agentHome, 'skills', 'beta', 'SKILL.md'), 'utf8')).toContain(
      'Beta local edits MUST survive.',
    );

    const okUpdate = await expectOkBody<UpdateSkillResponse>(
      rt.call({
        method: 'POST',
        path: '/api/skills/update',
        body: { scope: 'user', name: 'alpha', dirName: 'alpha', force: true },
      }),
    );
    expect(okUpdate.name).toBe('alpha');
    expect(readFileSync(join(agentHome, 'skills', 'alpha', 'SKILL.md'), 'utf8')).toContain('Route Alpha V3.');
    expect(readFileSync(join(agentHome, 'skills', 'beta', 'SKILL.md'), 'utf8')).toContain(
      'Beta local edits MUST survive.',
    );
  });

  it('forwards valid path on GET /api/skills/detail to return an exact external duplicate skill', async () => {
    let externalSkillPath = '';
    const { rt, homeDir, agentHome } = startRuntime({
      runAgent: async (args) => {
        if (args[0] === 'inspect') {
          return {
            ended: 'exit',
            code: 0,
            stdout: JSON.stringify({
              projectTrusted: true,
              skills: [
                {
                  name: 'dup',
                  description: 'External agents duplicate',
                  source: { type: 'user', path: join(externalSkillPath, 'SKILL.md') },
                  userInvocable: true,
                  disabled: false,
                },
              ],
              permissions: { marketplaceAllowlist: [], marketplaceLockdownSources: [], managedMarketplaces: [] },
            }),
            stderr: '',
          };
        }
        return { ended: 'exit', code: 0, stdout: '[]', stderr: '' };
      },
    });

    const nativeDir = join(agentHome, 'skills', 'dup');
    const agentsDir = join(homeDir, '.agents', 'skills', 'dup');
    writeFiles(nativeDir, { 'SKILL.md': '---\nname: dup\ndescription: Native dup\n---\nNative route body.' });
    writeFiles(agentsDir, {
      'SKILL.md': '---\nname: dup\ndescription: External agents dup\n---\nExternal route body.',
    });
    externalSkillPath = realpathSync(agentsDir);

    const extDetail = await expectOkBody<SkillDetailResponse>(
      rt.call({
        method: 'GET',
        path: `/api/skills/detail?${new URLSearchParams({ scope: 'user', name: 'dup', path: externalSkillPath }).toString()}`,
      }),
    );
    expect(extDetail.skill.name).toBe('dup');
    expect(extDetail.skill.path).toBe(externalSkillPath);
    expect(extDetail.skill.canRemove).toBe(false);
    expect(extDetail.skill.dirName).toBeUndefined();
    expect(extDetail.skill.origin).toBe('agents');
    expect(extDetail.markdown).toContain('External route body.');

    // Native dirName returns native copy; contradictory dirName + external path returns 404.
    const nativeDetail = await expectOkBody<SkillDetailResponse>(
      rt.call({ method: 'GET', path: '/api/skills/detail?scope=user&name=dup&dirName=dup' }),
    );
    expect(nativeDetail.skill.canRemove).toBe(true);
    expect(nativeDetail.skill.dirName).toBe('dup');
    expect(nativeDetail.markdown).toContain('Native route body.');

    const contradictory = await rt.call({
      method: 'GET',
      path: `/api/skills/detail?${new URLSearchParams({ scope: 'user', name: 'dup', dirName: 'dup', path: externalSkillPath }).toString()}`,
    });
    expect(contradictory).toMatchObject({ ok: false, status: 404, code: 'E_NOT_FOUND' });

    // POSIX folder names containing a tab character (`Tab\tSeparated`) are accepted via URL-encoded `path`.
    if (process.platform !== 'win32') {
      await rt.close();
      const fallback = startRuntime({
        runAgent: async () => ({ ended: 'exit', code: 1, stdout: '', stderr: 'inspect unavailable' }),
      });
      const fallbackTabDir = join(fallback.homeDir, '.agents', 'skills', 'Tab\tSeparated');
      writeFiles(fallbackTabDir, {
        'SKILL.md': '---\nname: tab-separated\ndescription: Tab folder\n---\nTab separated route body.',
      });
      const fallbackTabRealPath = realpathSync(fallbackTabDir);
      const tabDetail = await expectOkBody<SkillDetailResponse>(
        fallback.rt.call({
          method: 'GET',
          path: `/api/skills/detail?${new URLSearchParams({ scope: 'user', name: 'tab-separated', path: fallbackTabRealPath }).toString()}`,
        }),
      );
      expect(tabDetail.skill.name).toBe('tab-separated');
      expect(tabDetail.skill.path).toBe(fallbackTabRealPath);
      expect(tabDetail.skill.dirName).toBeUndefined();
      expect(tabDetail.markdown).toContain('Tab separated route body.');
    }
  });

  it('blocks POST /api/skills/plan with 403/503 policy-blocked on agent-shaped lockdown or malformed schema without invoking git', async () => {
    const fakeGitDir = join(base, 'sentinel-git-bin');
    const gitLogPath = join(base, 'sentinel-git-invocations.log');
    mkdirSync(fakeGitDir, { recursive: true });
    const fakeGitPath = join(fakeGitDir, 'git');
    writeFileSync(
      fakeGitPath,
      [
        '#!/bin/sh',
        'if [ "$1" = "--version" ]; then',
        '  echo "git version 2.40.0"',
        '  exit 0',
        'fi',
        `printf '%s\\n' "$*" >> "${gitLogPath}"`,
        'exit 99',
        '',
      ].join('\n'),
      { mode: 0o755 },
    );
    chmodSync(fakeGitPath, 0o755);

    let inspectPayload: Record<string, unknown> = {
      projectTrusted: true,
      skills: [],
      permissions: {
        marketplaceAllowlist: [],
        marketplaceLockdownSources: [{ source: '/etc/grok/requirements.toml', advisory: false }],
        managedMarketplaces: [],
      },
    };

    const { rt } = startRuntime({
      baseEnv: { PATH: `${fakeGitDir}:${process.env.PATH ?? '/usr/bin:/bin'}`, HOME: join(base, 'home') },
      runAgent: async (args) => {
        if (args[0] === 'inspect') {
          return { ended: 'exit', code: 0, stdout: JSON.stringify(inspectPayload), stderr: '' };
        }
        return { ended: 'exit', code: 0, stdout: '[]', stderr: '' };
      },
    });

    // 1. Structured lockdown source with advisory: false -> 403 policy-blocked.
    const listedHard = await expectOkBody<SkillsListResponse>(rt.call({ method: 'GET', path: '/api/skills' }));
    expect(listedHard.policy.lockedDown).toBe(true);
    const hardRes = await rt.call({
      method: 'POST',
      path: '/api/skills/plan',
      body: { source: { kind: 'git', input: 'acme/skills' }, target: { scope: 'user' } },
    });
    expect(hardRes).toMatchObject({
      ok: false,
      status: 403,
      code: 'E_FORBIDDEN',
      reason: SKILL_REFUSAL_REASONS.policyBlocked,
    });

    // 2. Structured lockdown source with advisory: true -> also 403 policy-blocked.
    inspectPayload = {
      projectTrusted: true,
      skills: [],
      permissions: {
        marketplaceAllowlist: [],
        marketplaceLockdownSources: [{ source: '/etc/grok/requirements.toml', advisory: true }],
        managedMarketplaces: [],
      },
    };
    const advisoryRes = await rt.call({
      method: 'POST',
      path: '/api/skills/plan',
      body: { source: { kind: 'git', input: 'acme/skills' }, target: { scope: 'user' } },
    });
    expect(advisoryRes).toMatchObject({
      ok: false,
      status: 403,
      code: 'E_FORBIDDEN',
      reason: SKILL_REFUSAL_REASONS.policyBlocked,
    });

    // 3. Malformed policy schema -> 503 policy-blocked (fail closed).
    inspectPayload = {
      projectTrusted: true,
      skills: [],
      permissions: {
        marketplaceAllowlist: [],
        marketplaceLockdownSources: [{ unexpected: true }],
        managedMarketplaces: [],
      },
    };
    const malformedRes = await rt.call({
      method: 'POST',
      path: '/api/skills/plan',
      body: { source: { kind: 'git', input: 'acme/skills' }, target: { scope: 'user' } },
    });
    expect(malformedRes).toMatchObject({
      ok: false,
      status: 503,
      code: 'E_UNAVAILABLE',
      reason: SKILL_REFUSAL_REASONS.policyBlocked,
    });

    // Git was NEVER invoked for clone/fetch/ls-remote!
    expect(existsSync(gitLogPath)).toBe(false);
  });

  it('forwards req.signal in handleSkillsInstall and handleSkillsRemove so aborted queued calls never execute', async () => {
    const repo = createGitFixture('route-queue-abort');
    repo.commit(
      { 'skills/keep-me/SKILL.md': '---\nname: keep-me\ndescription: v1\n---\nRoute v1.' },
      'initial route v1',
    );

    let pauseInspect = false;
    let markInspectEntered!: () => void;
    const inspectEntered = new Promise<void>((resolve) => {
      markInspectEntered = resolve;
    });
    let releaseInspect!: () => void;
    const inspectGate = new Promise<void>((resolve) => {
      releaseInspect = resolve;
    });

    const { rt, agentHome, fixturesDir } = startRuntime({
      allowFileProtocol: true,
      runAgent: async (args) => {
        if (args[0] === 'inspect') {
          if (pauseInspect) {
            markInspectEntered();
            await inspectGate;
          }
          return {
            ended: 'exit',
            code: 0,
            stdout: JSON.stringify({
              projectTrusted: true,
              skills: [],
              permissions: { marketplaceAllowlist: [], marketplaceLockdownSources: [], managedMarketplaces: [] },
            }),
            stderr: '',
          };
        }
        return { ended: 'exit', code: 0, stdout: '[]', stderr: '' };
      },
    });

    // Install `keep-me` v1 and stage a local plan for `skip-me`.
    const initPlan = await expectOkBody<SkillPlanResponse>(
      rt.call({
        method: 'POST',
        path: '/api/skills/plan',
        body: { source: { kind: 'git', input: repo.bareUrl }, target: { scope: 'user' } },
      }),
    );
    await expectOkBody<SkillInstallResponse>(
      rt.call({
        method: 'POST',
        path: '/api/skills/install',
        body: { planId: initPlan.planId, selectedNames: ['keep-me'] },
      }),
    );

    const localSrc = join(fixturesDir, 'route-skip-me');
    writeFiles(localSrc, { 'SKILL.md': '---\nname: skip-me\ndescription: Skip\n---\nSkip me.' });
    const skipPlan = await expectOkBody<SkillPlanResponse>(
      rt.call({
        method: 'POST',
        path: '/api/skills/plan',
        body: { source: { kind: 'local', path: localSrc }, target: { scope: 'user' } },
      }),
    );

    // Push v2 and hold the mutation queue via POST /api/skills/update.
    repo.commit({ 'skills/keep-me/SKILL.md': '---\nname: keep-me\ndescription: v2\n---\nRoute v2.' }, 'route v2');
    pauseInspect = true;
    const slowUpdateCall = rt.call({
      method: 'POST',
      path: '/api/skills/update',
      body: { scope: 'user', name: 'keep-me' },
    });
    await inspectEntered;

    // Queue DELETE /api/skills and POST /api/skills/install with AbortSignals, then abort both before update finishes.
    const removeCtrl = new AbortController();
    const installCtrl = new AbortController();
    const removeCall = rt.call(
      { method: 'DELETE', path: '/api/skills', body: { scope: 'user', name: 'keep-me' } },
      removeCtrl.signal,
    );
    const installCall = rt.call(
      {
        method: 'POST',
        path: '/api/skills/install',
        body: { planId: skipPlan.planId, selectedNames: ['skip-me'] },
      },
      installCtrl.signal,
    );

    removeCtrl.abort();
    installCtrl.abort();

    expect(await removeCall).toMatchObject({
      ok: false,
      status: 400,
      code: 'E_BAD_REQUEST',
      reason: SKILL_REFUSAL_REASONS.aborted,
    });
    expect(await installCall).toMatchObject({
      ok: false,
      status: 400,
      code: 'E_BAD_REQUEST',
      reason: SKILL_REFUSAL_REASONS.aborted,
    });

    // Release slow update and confirm neither aborted mutation touched disk.
    pauseInspect = false;
    releaseInspect();
    await expectOkBody<UpdateSkillResponse>(slowUpdateCall);

    expect(existsSync(join(agentHome, 'skills', 'keep-me', 'SKILL.md'))).toBe(true);
    expect(existsSync(join(agentHome, 'skills', 'skip-me'))).toBe(false);
  });

  it('enforces multi-layer policy intersection, dotted require_sha, and execute-bit dirty-edit guard via HTTP routes', async () => {
    const repoA = createGitFixture('route-layer-a');
    const repoShared = createGitFixture('route-layer-shared');
    repoA.commit({ 'skills/only-a/SKILL.md': '---\nname: only-a\ndescription: A\n---\nA' }, 'a');
    const sharedSha = repoShared.commit(
      { 'skills/shared-skill/SKILL.md': '---\nname: shared-skill\ndescription: Shared\n---\nShared' },
      'shared',
    );

    const { rt, agentHome, systemConfigDir, fixturesDir } = startRuntime({
      allowFileProtocol: true,
      runAgent: async (args) => {
        if (args[0] === 'inspect') {
          return {
            ended: 'exit',
            code: 0,
            stdout: JSON.stringify({
              projectTrusted: true,
              skills: [],
              permissions: {
                marketplaceAllowlist: [repoA.bareUrl, repoShared.bareUrl],
                marketplaceLockdownSources: [],
                managedMarketplaces: [],
              },
            }),
            stderr: '',
          };
        }
        return { ended: 'exit', code: 0, stdout: '[]', stderr: '' };
      },
    });

    mkdirSync(systemConfigDir, { recursive: true });
    writeFileSync(
      join(agentHome, 'requirements.toml'),
      `strict_known_marketplaces = [{ source = "git", url = "${repoA.bareUrl}" }, { source = "git", url = "${repoShared.bareUrl}" }]\n`,
    );
    writeFileSync(
      join(systemConfigDir, 'managed_config.toml'),
      `strict_known_marketplaces = [{ source = "git", url = "${repoShared.bareUrl}" }]\nmarketplace.require_sha = true\n`,
    );

    const listedPolicy = await expectOkBody<SkillsListResponse>(rt.call({ method: 'GET', path: '/api/skills' }));
    expect(listedPolicy.policy).toEqual({ lockedDown: false, requireSha: true, allowlistCount: 1 });

    // repoA is blocked by multi-layer intersection even though inspect reported it in the union.
    expect(
      await rt.call({
        method: 'POST',
        path: '/api/skills/plan',
        body: { source: { kind: 'git', input: repoA.bareUrl }, target: { scope: 'user' } },
      }),
    ).toMatchObject({ ok: false, status: 403, code: 'E_FORBIDDEN', reason: SKILL_REFUSAL_REASONS.policyBlocked });

    // repoShared without full SHA is blocked by dotted `marketplace.require_sha = true`.
    expect(
      await rt.call({
        method: 'POST',
        path: '/api/skills/plan',
        body: { source: { kind: 'git', input: `${repoShared.bareUrl}@main` }, target: { scope: 'user' } },
      }),
    ).toMatchObject({ ok: false, status: 403, code: 'E_FORBIDDEN', reason: SKILL_REFUSAL_REASONS.requireSha });

    // repoShared pinned to full SHA succeeds!
    const okPlan = await expectOkBody<SkillPlanResponse>(
      rt.call({
        method: 'POST',
        path: '/api/skills/plan',
        body: { source: { kind: 'git', input: `${repoShared.bareUrl}@${sharedSha}` }, target: { scope: 'user' } },
      }),
    );
    expect(okPlan.resolvedSha).toBe(sharedSha);
    await expectOkBody<{ cancelled: boolean }>(
      rt.call({ method: 'DELETE', path: `/api/skills/plan/${okPlan.planId}` }),
    );

    // POSIX execute-bit-only edit detection over routes
    if (process.platform !== 'win32') {
      const localExecDir = join(fixturesDir, 'route-exec-skill');
      writeFiles(localExecDir, {
        'SKILL.md': '---\nname: route-exec\ndescription: Exec test\n---\nRun script.',
        'scripts/run.sh': '#!/bin/sh\necho hi\n',
      });
      chmodSync(join(localExecDir, 'scripts', 'run.sh'), 0o755);

      const pExec = await expectOkBody<SkillPlanResponse>(
        rt.call({
          method: 'POST',
          path: '/api/skills/plan',
          body: { source: { kind: 'local', path: localExecDir }, target: { scope: 'user' } },
        }),
      );
      await expectOkBody<SkillInstallResponse>(
        rt.call({
          method: 'POST',
          path: '/api/skills/install',
          body: { planId: pExec.planId, selectedNames: ['route-exec'] },
        }),
      );

      chmodSync(join(agentHome, 'skills', 'route-exec', 'scripts', 'run.sh'), 0o600);
      const afterChmod = await expectOkBody<SkillsListResponse>(rt.call({ method: 'GET', path: '/api/skills' }));
      expect(afterChmod.skills.find((s) => s.name === 'route-exec')?.modifiedLocally).toBe(true);

      expect(
        await rt.call({
          method: 'POST',
          path: '/api/skills/update',
          body: { scope: 'user', name: 'route-exec' },
        }),
      ).toMatchObject({ ok: false, status: 409, code: 'E_CONFLICT', reason: SKILL_REFUSAL_REASONS.localEdits });
    }
  });
});

describe('skills routes — Remote (Full control) scope', () => {
  it('allows all /api/skills* routes with canReveal: false while keeping /api/app/reveal and /api/onepassword/* blocked', async () => {
    const { rt, fixturesDir } = startRuntime({ allowFileProtocol: true });
    const scoped = createRemoteScopedRuntime(rt);

    const localSkillDir = join(fixturesDir, 'remote-local-skill');
    writeFiles(localSkillDir, {
      'SKILL.md': '---\nname: remote-skill\ndescription: Installed over remote control\n---\nRemote body.',
    });

    // GET /api/skills allowed & returns canReveal: false
    const listed = await expectOkBody<SkillsListResponse>(scoped.call({ method: 'GET', path: '/api/skills' }));
    expect(listed.canReveal).toBe(false);

    // POST /api/skills/plan + DELETE /api/skills/plan/:id allowed
    const cancelledPlan = await expectOkBody<SkillPlanResponse>(
      scoped.call({
        method: 'POST',
        path: '/api/skills/plan',
        body: { source: { kind: 'local', path: localSkillDir }, target: { scope: 'user' } },
      }),
    );
    expect(
      await expectOkBody<{ cancelled: boolean }>(
        scoped.call({ method: 'DELETE', path: `/api/skills/plan/${cancelledPlan.planId}` }),
      ),
    ).toEqual({ cancelled: true });

    // POST /api/skills/plan + POST /api/skills/install allowed
    const plan = await expectOkBody<SkillPlanResponse>(
      scoped.call({
        method: 'POST',
        path: '/api/skills/plan',
        body: { source: { kind: 'local', path: localSkillDir }, target: { scope: 'user' } },
      }),
    );
    await expectOkBody<SkillInstallResponse>(
      scoped.call({
        method: 'POST',
        path: '/api/skills/install',
        body: { planId: plan.planId, selectedNames: ['remote-skill'] },
      }),
    );

    // GET /api/skills/detail allowed & returns canReveal: false
    const detail = await expectOkBody<SkillDetailResponse>(
      scoped.call({ method: 'GET', path: '/api/skills/detail?scope=user&name=remote-skill' }),
    );
    expect(detail.canReveal).toBe(false);
    expect(detail.skill.name).toBe('remote-skill');

    // POST /api/skills/check-updates & POST /api/skills/update allowed
    const check = await expectOkBody<CheckUpdatesResponse>(
      scoped.call({ method: 'POST', path: '/api/skills/check-updates', body: { scope: 'user' } }),
    );
    expect(check.updates.map((u) => u.name)).toEqual(['remote-skill']);

    const updated = await expectOkBody<UpdateSkillResponse>(
      scoped.call({ method: 'POST', path: '/api/skills/update', body: { scope: 'user', name: 'remote-skill' } }),
    );
    expect(updated.name).toBe('remote-skill');

    // DELETE /api/skills allowed
    const removed = await expectOkBody<RemoveSkillResponse>(
      scoped.call({ method: 'DELETE', path: '/api/skills', body: { scope: 'user', name: 'remote-skill' } }),
    );
    expect(removed).toEqual({ removed: 'remote-skill' });

    // Marketplace routes allowed over remote scope
    await expectOkBody<MarketplacesResponse>(scoped.call({ method: 'GET', path: '/api/skills/marketplaces' }));
    const added = await expectOkBody<MarketplacesResponse>(
      scoped.call({ method: 'POST', path: '/api/skills/marketplaces', body: { source: 'remoteorg/market' } }),
    );
    expect(added.sources.map((s) => s.name)).toEqual(['remoteorg']);
    await expectOkBody<MarketplacesResponse>(
      scoped.call({ method: 'POST', path: '/api/skills/marketplaces/remoteorg/refresh' }),
    );
    const afterDel = await expectOkBody<MarketplacesResponse>(
      scoped.call({ method: 'DELETE', path: '/api/skills/marketplaces/remoteorg' }),
    );
    expect(afterDel.sources).toEqual([]);

    // Host-only endpoints remain blocked on the exact same scoped runtime.
    const revealRes = await scoped.call({ method: 'POST', path: '/api/app/reveal', body: { path: localSkillDir } });
    expect(revealRes).toMatchObject({
      ok: false,
      status: 503,
      code: 'E_UNAVAILABLE',
      reason: NO_REVEAL,
    });

    const opState = await scoped.call({ method: 'GET', path: '/api/onepassword' });
    expect(opState).toMatchObject({ ok: false, status: 403, code: 'E_FORBIDDEN' });

    const opConnect = await scoped.call({ method: 'POST', path: '/api/onepassword/connect', body: {} });
    expect(opConnect).toMatchObject({ ok: false, status: 403, code: 'E_FORBIDDEN' });
  });
});

describe('RPC AbortSignal cancellation', () => {
  it('fails fast with reason aborted when signal is already aborted before call()', async () => {
    const posted: RpcRequest[] = [];
    const client = createRpcClient({
      postMessage(msg: unknown): void {
        posted.push(msg as RpcRequest);
      },
      listen: () => () => {},
      close: () => {},
    });
    portCleanups.push(() => client.close());

    const controller = new AbortController();
    controller.abort();
    const res = await client.call(
      { method: 'POST', path: '/api/skills/plan', body: {} },
      { signal: controller.signal },
    );
    expect(res).toMatchObject({
      ok: false,
      status: 400,
      code: 'E_BAD_REQUEST',
      reason: SKILL_REFUSAL_REASONS.aborted,
    });
    expect(posted).toEqual([]);
  });

  it('posts { kind: "cancel", id } when AbortSignal aborts in-flight and cleans up listener on normal completion', async () => {
    const posted: RpcRequest[] = [];
    let events: RpcPortEvents | undefined;
    const client = createRpcClient(
      {
        postMessage(msg: unknown): void {
          posted.push(msg as RpcRequest);
        },
        listen(next): () => void {
          events = next;
          return () => {};
        },
        close: () => {},
      },
      { timeoutMs: 60_000, cancellationGraceMs: 5_000 },
    );
    portCleanups.push(() => client.close());

    // 1. In-flight abort posts `{ kind: 'cancel', id: 1 }`.
    const c1 = new AbortController();
    const p1 = client.call({ method: 'POST', path: '/api/skills/plan', body: {} }, { signal: c1.signal });
    expect(posted).toEqual([{ kind: 'call', id: 1, call: { method: 'POST', path: '/api/skills/plan', body: {} } }]);

    c1.abort();
    expect(posted).toEqual([
      { kind: 'call', id: 1, call: { method: 'POST', path: '/api/skills/plan', body: {} } },
      { kind: 'cancel', id: 1 },
    ]);

    events!.onMessage({
      kind: 'response',
      id: 1,
      response: failure('E_BAD_REQUEST', 'Repository fetch was cancelled.', SKILL_REFUSAL_REASONS.aborted),
    });
    expect(await p1).toMatchObject({ ok: false, code: 'E_BAD_REQUEST', reason: SKILL_REFUSAL_REASONS.aborted });

    // 2. Normal completion detaches the abort listener so aborting afterwards sends no cancel.
    const c2 = new AbortController();
    const p2 = client.call({ method: 'GET', path: '/api/skills' }, { signal: c2.signal });
    events!.onMessage({ kind: 'response', id: 2, response: { ok: true, status: 200, body: { ok: true } } });
    expect(await p2).toEqual({ ok: true, status: 200, body: { ok: true } });

    const beforeAbortCount = posted.length;
    c2.abort();
    expect(posted).toHaveLength(beforeAbortCount);
  });

  it('propagates AbortSignal cancel across a real MessageChannel to abort the host runtime signal', async () => {
    const hostSignals: Array<AbortSignal | undefined> = [];
    const hostRuntime: RpcRuntime = {
      call(_call: ApiCall, signal?: AbortSignal): Promise<ApiResponse> {
        hostSignals.push(signal);
        return new Promise<ApiResponse>((resolve) => {
          signal?.addEventListener(
            'abort',
            () => resolve(failure('E_BAD_REQUEST', 'Repository fetch was cancelled.', SKILL_REFUSAL_REASONS.aborted)),
            { once: true },
          );
        });
      },
      subscribe: () => () => {},
      watchLive: () => () => {},
    };

    const { port1, port2 } = new MessageChannel();
    port1.unref();
    port2.unref();
    const dispose = serveRuntimeOverPort(hostRuntime, bindEventTargetPort(port2));
    const client = createRpcClient(bindEventTargetPort(port1), { timeoutMs: 60_000, cancellationGraceMs: 5_000 });
    portCleanups.push(() => {
      client.close();
      dispose();
    });

    const controller = new AbortController();
    const pending = client.call({ method: 'POST', path: '/api/skills/plan', body: {} }, { signal: controller.signal });
    await flush();
    expect(hostSignals).toHaveLength(1);
    expect(hostSignals[0]?.aborted).toBe(false);

    controller.abort();
    const res = await pending;
    expect(hostSignals[0]?.aborted).toBe(true);
    expect(res).toMatchObject({
      ok: false,
      code: 'E_BAD_REQUEST',
      reason: SKILL_REFUSAL_REASONS.aborted,
    });
  });

  it('bounds an unacknowledged AbortSignal cancel with E_TIMEOUT after cancellationGraceMs', async () => {
    vi.useFakeTimers();
    try {
      const posted: RpcRequest[] = [];
      const client = createRpcClient(
        {
          postMessage(msg: unknown): void {
            posted.push(msg as RpcRequest);
          },
          listen: () => () => {},
          close: () => {},
        },
        { timeoutMs: 60_000, cancellationGraceMs: 50 },
      );

      const controller = new AbortController();
      const pending = client.call(
        { method: 'POST', path: '/api/skills/plan', body: {} },
        { signal: controller.signal },
      );
      controller.abort();
      expect(posted).toEqual([
        { kind: 'call', id: 1, call: { method: 'POST', path: '/api/skills/plan', body: {} } },
        { kind: 'cancel', id: 1 },
      ]);

      await vi.advanceTimersByTimeAsync(50);
      expect(await pending).toMatchObject({ ok: false, code: 'E_TIMEOUT', status: 504 });
      client.close();
    } finally {
      vi.useRealTimers();
    }
  });
});
