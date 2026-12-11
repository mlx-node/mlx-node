/**
 * @vitest-environment happy-dom
 */

/** Settings → Coding Skills GUI: layout, scope & folder picking, detail drawer, 2-step installer, updates/remove, and marketplaces. */

import { MessageChannel } from 'node:worker_threads';

import { act, createElement } from 'react';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, describe, expect, it, onTestFinished, vi } from 'vite-plus/test';

import { failure, type ApiResponse } from '../src/api/errors.js';
import { serveRuntimeOverPort } from '../src/rpc/host.js';
import { bindEventTargetPort } from '../src/rpc/port.js';
import type { ApiCall } from '../src/runtime.js';
import { connectDashboardApi, disconnectDashboardApi } from '../ui/src/lib/api.js';
import type { ConversationRow } from '../ui/src/lib/chat-types.js';
import { FOLDER_PICKED_MESSAGE, PICK_FOLDER_MESSAGE } from '../ui/src/lib/pick-folder.js';
import { SKILLS } from '../ui/src/lib/skills-strings.js';
import type {
  CheckUpdatesResponse,
  MarketplaceCatalogEntry,
  MarketplacesResponse,
  MarketplaceSourceInfo,
  PlannedSkill,
  SkillDetailResponse,
  SkillListItem,
  SkillPlanResponse,
  SkillPolicyInfo,
  SkillsListResponse,
  UpdateSkillResponse,
} from '../ui/src/lib/skills-types.js';
import { toast } from '../ui/src/lib/toast.js';
import { CodingTab } from '../ui/src/pages/settings/coding.js';
import {
  accessibleName,
  allByRole,
  byLabel,
  byRole,
  READY_CHAT_HOST,
  renderPage,
  waitFor,
  type RenderedPage,
} from './render.js';

const HOME = '/Users/me';
const USER_TARGET = `${HOME}/.mlx-agent/skills`;
const PROJECT_ALPHA = `${HOME}/work/alpha`;
const PROJECT_BETA = `${HOME}/work/beta`;
const PROJECT_GAMMA = `${HOME}/work/gamma`;
const FULL_SHA = 'abcdef1234567890abcdef1234567890abcdef12';
const NEXT_SHA = '1234567890abcdef1234567890abcdef12345678';

const DEFAULT_POLICY: SkillPolicyInfo = { lockedDown: false, requireSha: false, allowlistCount: 0 };

function ok(body: unknown): ApiResponse {
  return { ok: true, status: 200, body };
}

function workConversation(id: string, cwd: string | null, updatedAt: number, noFolder?: true): ConversationRow {
  return {
    id,
    mode: 'work',
    title: id,
    cwd,
    ...(noFolder === true ? { noFolder: true as const } : {}),
    modelId: 'qwen3.5-4b',
    createdAt: updatedAt - 1000,
    updatedAt,
    hot: false,
    permissionMode: 'ask',
    turns: 1,
  };
}

function makeSkill(overrides: Partial<SkillListItem> & Pick<SkillListItem, 'name'>): SkillListItem {
  const scope = overrides.scope ?? 'user';
  const baseDir = scope === 'user' ? USER_TARGET : `${PROJECT_ALPHA}/.mlx-agent/skills`;
  return {
    description: `Description for ${overrides.name}`,
    scope,
    origin: 'github',
    path: `${baseDir}/${overrides.name}`,
    managed: true,
    canRemove: true,
    modifiedLocally: false,
    userInvocable: true,
    disabled: false,
    ...overrides,
  };
}

function makeListResponse(overrides: Partial<SkillsListResponse> = {}): SkillsListResponse {
  return {
    scope: 'user',
    targetDir: USER_TARGET,
    projectTrusted: null,
    gitAvailable: true,
    agentAvailable: true,
    canReveal: false,
    policy: DEFAULT_POLICY,
    skills: [],
    ...overrides,
  };
}

function makeMarketplaces(
  sources: MarketplaceSourceInfo[] = [],
  entries: MarketplaceCatalogEntry[] = [],
  agentAvailable = true,
): MarketplacesResponse {
  return { agentAvailable, sources, entries };
}

function makePlannedSkill(overrides: Partial<PlannedSkill> & Pick<PlannedSkill, 'name'>): PlannedSkill {
  return {
    description: `Planned ${overrides.name}`,
    userInvocable: true,
    files: [{ path: 'SKILL.md', bytes: 512, isScript: false }],
    totalBytes: 512,
    hasScripts: false,
    relDir: overrides.name,
    conflict: false,
    conflictManaged: false,
    ...overrides,
  };
}

type RouteHandler = (call: ApiCall, signal?: AbortSignal) => ApiResponse | Promise<ApiResponse>;

interface SkillsHarness {
  calls: ApiCall[];
  stop(): Promise<void>;
}

/**
 * Serves the dashboard RPC over a real MessagePort so tests exercise `RpcClient`,
 * query-string routing, and real host-side `AbortSignal` cancellation.
 */
function startSkillsServer(handler: RouteHandler): SkillsHarness {
  const { port1, port2 } = new MessageChannel();
  const closed = new Promise<void>((resolve) => {
    port1.once('close', resolve);
  });
  port1.unref();
  port2.unref();
  const calls: ApiCall[] = [];
  const dispose = serveRuntimeOverPort(
    {
      call: async (call: ApiCall, signal?: AbortSignal): Promise<ApiResponse> => {
        calls.push(call);
        return handler(call, signal);
      },
      subscribe: () => () => {},
      watchLive: () => () => {},
      watchChat: (scope, send) => {
        if (scope.scope === 'host') {
          send({ type: 'state', state: READY_CHAT_HOST });
        } else {
          send({ type: 'gone', seq: 1, reason: 'unknown' });
        }
        return () => {};
      },
    },
    bindEventTargetPort(port2),
  );
  connectDashboardApi(bindEventTargetPort(port1));
  return {
    calls,
    async stop(): Promise<void> {
      disconnectDashboardApi();
      dispose();
      port1.close();
      port2.close();
      await closed;
    },
  };
}

function splitPath(fullPath: string): { pathname: string; query: URLSearchParams } {
  const qIndex = fullPath.indexOf('?');
  const rawPath = qIndex === -1 ? fullPath : fullPath.slice(0, qIndex);
  const pathname = rawPath.startsWith('/api') ? rawPath.slice('/api'.length) : rawPath;
  const query = new URLSearchParams(qIndex === -1 ? '' : fullPath.slice(qIndex + 1));
  return { pathname, query };
}

interface MountOptions {
  initialEntries?: string[];
  workSettings?: { claudeCode: boolean; defaultPermissionMode: 'ask' | 'auto' | 'bypass' };
  workConversations?: ConversationRow[];
  userSkills?: () => SkillsListResponse;
  projectSkills?: (project: string) => SkillsListResponse;
  marketplaces?: () => MarketplacesResponse;
  extra?: (
    method: string,
    pathname: string,
    query: URLSearchParams,
    call: ApiCall,
    signal?: AbortSignal,
  ) => ApiResponse | Promise<ApiResponse> | null;
  until?: (text: string) => boolean;
}

let page: RenderedPage | undefined;
let harness: SkillsHarness | undefined;

afterEach(async () => {
  page?.unmount();
  page = undefined;
  if (harness !== undefined) {
    await harness.stop();
    harness = undefined;
  }
  document.body.innerHTML = '';
  vi.restoreAllMocks();
});

async function mountCoding(opts: MountOptions = {}): Promise<{ page: RenderedPage; calls: ApiCall[] }> {
  let workSettings = opts.workSettings ?? { claudeCode: true, defaultPermissionMode: 'ask' as const };
  const conversations = opts.workConversations ?? [];

  harness = startSkillsServer(async (call, signal) => {
    const method = call.method.toUpperCase();
    const { pathname, query } = splitPath(call.path);

    if (opts.extra !== undefined) {
      const handled = await opts.extra(method, pathname, query, call, signal);
      if (handled !== null) return handled;
    }

    if (method === 'GET' && pathname === '/health') {
      return ok({ status: 'ok', modelsDir: '', tracesDir: '', runtimeDir: '', homeDir: HOME });
    }
    if (method === 'GET' && pathname === '/chat/work/settings') {
      return ok(workSettings);
    }
    if (method === 'PUT' && pathname === '/chat/work/settings') {
      const body = (call.body ?? {}) as Partial<typeof workSettings>;
      workSettings = { ...workSettings, ...body };
      return ok(workSettings);
    }
    if (method === 'GET' && pathname === '/chat/conversations') {
      return ok({ conversations });
    }
    if (method === 'GET' && pathname === '/skills') {
      const scope = query.get('scope') ?? 'user';
      if (scope === 'project') {
        const project = query.get('project') ?? '';
        return ok(
          opts.projectSkills !== undefined
            ? opts.projectSkills(project)
            : makeListResponse({
                scope: 'project',
                targetDir: `${project}/.mlx-agent/skills`,
                projectTrusted: true,
              }),
        );
      }
      return ok(opts.userSkills !== undefined ? opts.userSkills() : makeListResponse());
    }
    if (method === 'GET' && pathname === '/skills/marketplaces') {
      return ok(opts.marketplaces !== undefined ? opts.marketplaces() : makeMarketplaces());
    }
    return failure('E_NOT_FOUND', `no stub for ${method} ${pathname}`);
  });

  const tree = createElement(
    MemoryRouter,
    { initialEntries: opts.initialEntries ?? ['/settings?section=coding'] },
    createElement(CodingTab),
  );
  const until =
    opts.until ??
    ((text: string) =>
      text.includes('Claude Code in Work') &&
      text.includes(SKILLS.section.title) &&
      text.includes(SKILLS.marketplaces.title));
  page = await renderPage(tree, until);
  return { page, calls: harness.calls };
}

/** Records `mlx:pick-folder` requests and answers each with `answer(purpose)`. */
function stubFolderPicker(
  answer: (purpose: unknown) => string | null,
): Array<{ type: unknown; requestId: unknown; purpose: unknown }> {
  const requests: Array<{ type: unknown; requestId: unknown; purpose: unknown }> = [];
  const onMessage = (event: MessageEvent): void => {
    const data = event.data as { type?: unknown; requestId?: unknown; purpose?: unknown } | null;
    if (data?.type !== PICK_FOLDER_MESSAGE) return;
    requests.push({ type: data.type, requestId: data.requestId, purpose: data.purpose });
    const path = answer(data.purpose);
    window.dispatchEvent(
      new MessageEvent('message', {
        data: { type: FOLDER_PICKED_MESSAGE, requestId: data.requestId, path },
        source: window,
      }),
    );
  };
  window.addEventListener('message', onMessage);
  onTestFinished(() => window.removeEventListener('message', onMessage));
  return requests;
}

async function click(element: Element | null): Promise<void> {
  if (element === null) throw new Error('click: missing element');
  await act(async () => {
    (element as HTMLElement).click();
  });
}

async function typeInto(input: HTMLInputElement | null, value: string): Promise<void> {
  if (input === null) throw new Error('typeInto: missing input');
  await act(async () => {
    Reflect.set(HTMLInputElement.prototype, 'value', value, input);
    input.dispatchEvent(new Event('input', { bubbles: true }));
  });
}

/** Radix Tabs activate on left-button mousedown. */
async function selectTab(scope: ParentNode, label: string): Promise<void> {
  const tab = byRole(scope, 'tab', label);
  if (tab === null) throw new Error(`selectTab: no tab named "${label}"`);
  await act(async () => {
    tab.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, button: 0 }));
  });
}

/** Opens an Arc/Radix `Select` via Enter and picks the option whose trimmed text equals `optionLabel`. */
async function pickSelectOption(scope: ParentNode, label: string, optionLabel: string): Promise<void> {
  const trigger = byLabel(scope, label);
  if (trigger === null) throw new Error(`pickSelectOption: no select labelled "${label}"`);
  await act(async () => {
    trigger.focus();
    trigger.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true }));
  });
  await waitFor(() => document.querySelectorAll('[role="option"]').length > 0);
  const option = [...document.querySelectorAll<HTMLElement>('[role="option"]')].find(
    (node) => (node.textContent ?? '').trim() === optionLabel,
  );
  if (option === undefined) {
    const names = [...document.querySelectorAll<HTMLElement>('[role="option"]')].map((n) =>
      (n.textContent ?? '').trim(),
    );
    throw new Error(`pickSelectOption: no option "${optionLabel}" in [${names.join(', ')}]`);
  }
  await act(async () => {
    option.focus();
    option.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true }));
  });
}

function visibleDialogs(): HTMLElement[] {
  return [...document.querySelectorAll<HTMLElement>('[role="dialog"]')].filter(
    (el) => !el.hasAttribute('inert') && el.closest('[inert]') === null,
  );
}

function dialogContaining(needle: string): HTMLElement | null {
  return visibleDialogs().find((el) => (el.textContent ?? '').includes(needle)) ?? null;
}

function buttonNamed(scope: ParentNode, name: string): HTMLButtonElement {
  const found = allByRole(scope, 'button', name)[0];
  if (found === undefined) {
    const available = allByRole(scope, 'button').map((b) => accessibleName(b));
    throw new Error(`buttonNamed: no button "${name}" in [${available.join(', ')}]`);
  }
  return found as HTMLButtonElement;
}

function skillRowFor(container: HTMLElement, skillName: string): HTMLLIElement {
  const trigger = byRole(container, 'button', `View details for /${skillName}`);
  const row = trigger?.closest('li') ?? null;
  if (row === null) throw new Error(`skillRowFor: no row for /${skillName}`);
  return row;
}

function marketplaceRowFor(container: HTMLElement, name: string): HTMLLIElement {
  const section = byRole(container, 'region', SKILLS.marketplaces.title);
  if (section === null) throw new Error('marketplaceRowFor: no Marketplaces section');
  const row = [...section.querySelectorAll<HTMLLIElement>('li')].find((li) => (li.textContent ?? '').includes(name));
  if (row === undefined) throw new Error(`marketplaceRowFor: no marketplace row for ${name}`);
  return row;
}

function stubClipboard(): ReturnType<typeof vi.fn> {
  const original = Object.getOwnPropertyDescriptor(navigator, 'clipboard');
  const writeText = vi.fn(() => Promise.resolve());
  Object.defineProperty(navigator, 'clipboard', { value: { writeText }, configurable: true });
  onTestFinished(() => {
    if (original === undefined) Reflect.deleteProperty(navigator, 'clipboard');
    else Object.defineProperty(navigator, 'clipboard', original);
  });
  return writeText;
}

describe('Settings → Coding Skills', () => {
  describe('1. Layout, initial load & Claude Code toggle', () => {
    it('renders Work, Skills, and Marketplaces sections with origin and status badges', async () => {
      const skills: SkillListItem[] = [
        makeSkill({
          name: 'gh-review',
          description: 'Review pull requests',
          origin: 'github',
          modifiedLocally: true,
        }),
        makeSkill({
          name: 'mkt-lint',
          description: 'Lint from marketplace',
          origin: 'marketplace',
        }),
        makeSkill({
          name: 'local-deploy',
          description: 'Deploy helper',
          origin: 'local',
          shadowedBy: 'project skill',
        }),
        makeSkill({
          name: 'manual-notes',
          description: 'Hand-written notes',
          origin: 'manual',
          managed: false,
          canRemove: true,
        }),
        makeSkill({
          name: 'claude-compat',
          description: 'Imported from Claude Code',
          origin: 'claude',
          path: `${HOME}/.claude/skills/claude-compat`,
          managed: false,
          canRemove: false,
          disabled: true,
        }),
      ];

      const { page: shown, calls } = await mountCoding({
        userSkills: () =>
          makeListResponse({
            skills,
            policy: { lockedDown: false, requireSha: true, allowlistCount: 2 },
          }),
        marketplaces: () =>
          makeMarketplaces([
            {
              name: 'official',
              kind: 'git',
              url: 'https://github.com/acme/marketplace',
              entryCount: 3,
              installedPluginCount: 0,
            },
          ]),
        until: (text) => text.includes('/gh-review') && text.includes('official'),
      });

      expect(byRole(shown.container, 'region', 'Work')).not.toBeNull();
      expect(byRole(shown.container, 'region', SKILLS.section.title)).not.toBeNull();
      expect(byRole(shown.container, 'region', SKILLS.marketplaces.title)).not.toBeNull();

      expect(calls.some((c) => c.method === 'GET' && c.path === '/api/skills?scope=user')).toBe(true);
      expect(calls.some((c) => c.method === 'GET' && c.path === '/api/skills/marketplaces')).toBe(true);

      const ghRow = skillRowFor(shown.container, 'gh-review');
      expect(ghRow.textContent).toContain(SKILLS.origin.github);
      expect(ghRow.textContent).toContain(SKILLS.status.modified);
      expect(byRole(ghRow, 'button', SKILLS.list.removeButton)).not.toBeNull();

      const mktRow = skillRowFor(shown.container, 'mkt-lint');
      expect(mktRow.textContent).toContain(SKILLS.origin.marketplace);

      const localRow = skillRowFor(shown.container, 'local-deploy');
      expect(localRow.textContent).toContain(SKILLS.origin.local);
      expect(localRow.textContent).toContain(SKILLS.status.shadowed);

      const manualRow = skillRowFor(shown.container, 'manual-notes');
      expect(manualRow.textContent).toContain(SKILLS.origin.manual);
      expect(byRole(manualRow, 'button', SKILLS.list.removeButton)).not.toBeNull();

      const claudeRow = skillRowFor(shown.container, 'claude-compat');
      expect(claudeRow.textContent).toContain(SKILLS.origin.claude);
      expect(claudeRow.textContent).toContain(SKILLS.status.disabled);
      expect(byRole(claudeRow, 'button', SKILLS.list.removeButton)).toBeNull();

      await waitFor(() => shown.text().includes('~/.mlx-agent/skills'));
      expect(shown.text()).toContain(SKILLS.policy.requireSha);
      expect(shown.text()).toContain(SKILLS.policy.allowlist);
    });

    it('reloads GET /api/skills when Claude Code in Work is toggled', async () => {
      let includeClaude = true;
      const { page: shown, calls } = await mountCoding({
        workSettings: { claudeCode: true, defaultPermissionMode: 'ask' },
        userSkills: () =>
          makeListResponse({
            skills: includeClaude
              ? [
                  makeSkill({ name: 'portato-one', origin: 'github' }),
                  makeSkill({
                    name: 'claude-only',
                    origin: 'claude',
                    path: `${HOME}/.claude/skills/claude-only`,
                    managed: false,
                    canRemove: false,
                  }),
                ]
              : [makeSkill({ name: 'portato-one', origin: 'github' })],
          }),
        extra: (method, pathname, _query, call) => {
          if (method === 'PUT' && pathname === '/chat/work/settings') {
            const body = call.body as { claudeCode?: boolean };
            if (body.claudeCode === false) includeClaude = false;
            return ok({ claudeCode: includeClaude, defaultPermissionMode: 'ask' });
          }
          return null;
        },
        until: (text) => text.includes('/claude-only'),
      });

      const beforeGets = calls.filter((c) => c.method === 'GET' && c.path === '/api/skills?scope=user').length;
      const toggle = byRole(shown.container, 'switch', 'Claude Code in Work');
      expect(toggle).not.toBeNull();
      await click(toggle);

      await waitFor(
        () =>
          calls.some(
            (c) =>
              c.method === 'PUT' &&
              c.path === '/api/chat/work/settings' &&
              (c.body as { claudeCode?: boolean } | undefined)?.claudeCode === false,
          ) && calls.filter((c) => c.method === 'GET' && c.path === '/api/skills?scope=user').length > beforeGets,
      );
      await waitFor(() => !shown.text().includes('/claude-only'));
      expect(shown.text()).toContain('/portato-one');
    });
  });

  describe('2. Scope switching, recent Work folders, Choose folder & SearchField filtering', () => {
    it('populates recent Work folders, switches projects, shows untrusted alert, and supports Choose folder…', async () => {
      const folderRequests = stubFolderPicker(() => PROJECT_GAMMA);

      const { page: shown, calls } = await mountCoding({
        workConversations: [
          workConversation('c-old', PROJECT_BETA, 100),
          workConversation('c-new', PROJECT_ALPHA, 200),
          workConversation('c-scratch', `${HOME}/Portato/scratch`, 300, true),
        ],
        userSkills: () => makeListResponse({ skills: [makeSkill({ name: 'user-only' })] }),
        projectSkills: (project) => {
          if (project === PROJECT_ALPHA) {
            return makeListResponse({
              scope: 'project',
              targetDir: `${PROJECT_ALPHA}/.mlx-agent/skills`,
              projectTrusted: false,
              skills: [
                makeSkill({
                  name: 'alpha-skill',
                  scope: 'project',
                  path: `${PROJECT_ALPHA}/.mlx-agent/skills/alpha-skill`,
                }),
              ],
            });
          }
          if (project === PROJECT_BETA) {
            return makeListResponse({
              scope: 'project',
              targetDir: `${PROJECT_BETA}/.mlx-agent/skills`,
              projectTrusted: true,
              skills: [
                makeSkill({
                  name: 'beta-skill',
                  scope: 'project',
                  path: `${PROJECT_BETA}/.mlx-agent/skills/beta-skill`,
                }),
              ],
            });
          }
          return makeListResponse({
            scope: 'project',
            targetDir: `${project}/.mlx-agent/skills`,
            projectTrusted: true,
            skills: [
              makeSkill({ name: 'gamma-skill', scope: 'project', path: `${project}/.mlx-agent/skills/gamma-skill` }),
            ],
          });
        },
        until: (text) => text.includes('/user-only'),
      });

      // Wait for `/health` homeDir and `/chat/conversations?mode=work` to settle before switching scope.
      await waitFor(() => shown.text().includes('~/.mlx-agent/skills'));
      await waitFor(() => calls.some((c) => c.method === 'GET' && c.path === '/api/chat/conversations?mode=work'));

      const scopeGroup = byRole(shown.container, 'group', SKILLS.scope.label);
      await click(buttonNamed(scopeGroup!, SKILLS.scope.project));

      await waitFor(() => shown.text().includes('/alpha-skill'));
      expect(
        calls.some(
          (c) =>
            c.method === 'GET' && c.path === `/api/skills?scope=project&project=${encodeURIComponent(PROJECT_ALPHA)}`,
        ),
      ).toBe(true);

      // Untrusted project info alert shows when `projectTrusted === false`.
      expect(shown.text()).toContain(SKILLS.scope.untrustedTitle);
      expect(shown.text()).toContain(SKILLS.scope.untrustedBody);

      // Pick the second recent Work folder (`~/work/beta`) from the Select dropdown.
      await pickSelectOption(shown.container, SKILLS.scope.selectProjectLabel, '~/work/beta');
      await waitFor(() => shown.text().includes('/beta-skill'));
      expect(
        calls.some(
          (c) =>
            c.method === 'GET' && c.path === `/api/skills?scope=project&project=${encodeURIComponent(PROJECT_BETA)}`,
        ),
      ).toBe(true);
      expect(shown.text()).not.toContain(SKILLS.scope.untrustedTitle);

      // Click `Choose folder…` and verify `mlx:pick-folder` uses `{ purpose: 'work' }`.
      const skillsSection = byRole(shown.container, 'region', SKILLS.section.title)!;
      await click(buttonNamed(skillsSection, SKILLS.scope.chooseFolder));
      await waitFor(() => shown.text().includes('/gamma-skill'));
      expect(folderRequests).toEqual([{ type: PICK_FOLDER_MESSAGE, requestId: expect.any(String), purpose: 'work' }]);
      expect(
        calls.some(
          (c) =>
            c.method === 'GET' && c.path === `/api/skills?scope=project&project=${encodeURIComponent(PROJECT_GAMMA)}`,
        ),
      ).toBe(true);
    });

    it('shows the empty project picker when there are no recent Work folders and loads after choosing one', async () => {
      const folderRequests = stubFolderPicker(() => PROJECT_ALPHA);
      const { page: shown, calls } = await mountCoding({
        workConversations: [],
        userSkills: () => makeListResponse({ skills: [makeSkill({ name: 'user-one' })] }),
        projectSkills: (project) =>
          makeListResponse({
            scope: 'project',
            targetDir: `${project}/.mlx-agent/skills`,
            projectTrusted: true,
            skills: [
              makeSkill({ name: 'fresh-proj', scope: 'project', path: `${project}/.mlx-agent/skills/fresh-proj` }),
            ],
          }),
        until: (text) => text.includes('/user-one'),
      });

      const scopeGroup = byRole(shown.container, 'group', SKILLS.scope.label)!;
      await click(buttonNamed(scopeGroup, SKILLS.scope.project));
      await waitFor(() => shown.text().includes(SKILLS.scope.pickProjectTitle));

      const skillsSection = byRole(shown.container, 'region', SKILLS.section.title)!;
      expect(buttonNamed(skillsSection, SKILLS.section.checkUpdates).disabled).toBe(true);

      await click(buttonNamed(skillsSection, SKILLS.scope.chooseFolder));
      await waitFor(() => shown.text().includes('/fresh-proj'));
      expect(folderRequests).toEqual([{ type: PICK_FOLDER_MESSAGE, requestId: expect.any(String), purpose: 'work' }]);
      expect(
        calls.some(
          (c) =>
            c.method === 'GET' && c.path === `/api/skills?scope=project&project=${encodeURIComponent(PROJECT_ALPHA)}`,
        ),
      ).toBe(true);
    });

    it('filters skills by name, description, and origin via SearchField and clears the filter', async () => {
      const { page: shown } = await mountCoding({
        userSkills: () =>
          makeListResponse({
            skills: [
              makeSkill({ name: 'sql-tune', description: 'Optimize database plans', origin: 'github' }),
              makeSkill({ name: 'release-notes', description: 'Draft changelogs', origin: 'marketplace' }),
              makeSkill({
                name: 'pair-review',
                description: 'Style audit',
                origin: 'claude',
                path: `${HOME}/.claude/skills/pair-review`,
                managed: false,
                canRemove: false,
              }),
            ],
          }),
        until: (text) => text.includes('/sql-tune') && text.includes('/pair-review'),
      });

      const filter = byLabel(shown.container, SKILLS.list.searchLabel) as HTMLInputElement;
      expect(filter).not.toBeNull();

      // Filter by name
      await typeInto(filter, 'release');
      await waitFor(() => !shown.text().includes('/sql-tune'));
      expect(shown.text()).toContain('/release-notes');
      expect(shown.text()).not.toContain('/pair-review');

      // Filter by description
      await typeInto(filter, 'database');
      await waitFor(() => shown.text().includes('/sql-tune'));
      expect(shown.text()).not.toContain('/release-notes');

      // Filter by origin label
      await typeInto(filter, 'Claude Code');
      await waitFor(() => shown.text().includes('/pair-review'));
      expect(shown.text()).not.toContain('/sql-tune');

      // Non-matching query + Clear filter button
      await typeInto(filter, 'nonexistent-xyz');
      await waitFor(() => shown.text().includes(SKILLS.list.noMatchesTitle));
      await click(buttonNamed(shown.container, SKILLS.list.clearFilter));
      await waitFor(() => shown.text().includes('/sql-tune') && shown.text().includes('/release-notes'));
    });
  });

  describe('3. Skill Detail Drawer', () => {
    it('loads GET /api/skills/detail and renders PathText + CopyButton (no Reveal), provenance, Script badge, and truncated SKILL.md', async () => {
      const writeText = stubClipboard();
      const skillPath = `${USER_TARGET}/gh-skill`;
      const ghSkill = makeSkill({
        name: 'gh-skill',
        description: 'Inspect code quality',
        origin: 'github',
        path: skillPath,
        modifiedLocally: true,
        provenance: {
          scope: 'user',
          targetRoot: HOME,
          name: 'gh-skill',
          source: {
            kind: 'git',
            raw: 'acme/skills-repo#skills/gh-skill',
            url: 'https://github.com/acme/skills-repo.git',
            subdir: 'skills/gh-skill',
            sha: FULL_SHA,
          },
          installedAt: Date.now() - 3600_000,
          updatedAt: Date.now() - 1800_000,
          files: { 'SKILL.md': 'aa', 'scripts/run.sh': 'bb' },
          skippedHooksOrMcp: ['hooks.json'],
        },
      });
      const claudeSkill = makeSkill({
        name: 'claude-read-only',
        description: 'Read-only skill',
        origin: 'claude',
        path: `${HOME}/.claude/skills/claude-read-only`,
        managed: false,
        canRemove: false,
      });

      const detailByName: Record<string, SkillDetailResponse> = {
        'gh-skill': {
          skill: ghSkill,
          markdown: '# gh-skill\n\nChecks repository style and tests.',
          truncated: true,
          files: [
            { path: 'SKILL.md', bytes: 1024, isScript: false },
            { path: 'scripts/run.sh', bytes: 256, isScript: true },
          ],
          provenance: ghSkill.provenance!,
          canReveal: false,
        },
        'claude-read-only': {
          skill: claudeSkill,
          markdown: '# claude-read-only\n\nProvided by Claude Code.',
          truncated: false,
          files: [{ path: 'SKILL.md', bytes: 128, isScript: false }],
          provenance: null,
          canReveal: false,
        },
      };

      const { page: shown, calls } = await mountCoding({
        userSkills: () => makeListResponse({ skills: [ghSkill, claudeSkill] }),
        extra: (method, pathname, query) => {
          if (method === 'GET' && pathname === '/skills/detail') {
            const name = query.get('name') ?? '';
            const detail = detailByName[name];
            return detail === undefined ? failure('E_NOT_FOUND', 'not found') : ok(detail);
          }
          return null;
        },
        until: (text) => text.includes('/gh-skill'),
      });

      await click(byRole(shown.container, 'button', 'View details for /gh-skill'));

      await waitFor(() => {
        const drawer = dialogContaining('/gh-skill');
        return drawer !== null && (drawer.textContent ?? '').includes('scripts/run.sh');
      });

      expect(
        calls.some(
          (c) =>
            c.method === 'GET' &&
            c.path ===
              `/api/skills/detail?${new URLSearchParams({ scope: 'user', name: 'gh-skill', path: skillPath }).toString()}`,
        ),
      ).toBe(true);

      const drawer = dialogContaining('/gh-skill')!;

      // Location: PathText + CopyButton, NO Reveal button.
      const pathEl = drawer.querySelector(`[title="${skillPath}"]`);
      expect(pathEl).not.toBeNull();
      expect(pathEl?.textContent).toBe('~/.mlx-agent/skills/gh-skill');
      await click(buttonNamed(drawer, 'Copy Path'));
      expect(writeText).toHaveBeenCalledWith(skillPath);

      const drawerButtonNames = allByRole(drawer, 'button').map((b) => accessibleName(b).toLowerCase());
      expect(drawerButtonNames.some((name) => name.includes('reveal') || name.includes('finder'))).toBe(false);

      // Provenance: source raw, subdir, short 7-char SHA, and copy full SHA + skipped hooks alert.
      expect(drawer.textContent).toContain('acme/skills-repo#skills/gh-skill');
      expect(drawer.textContent).toContain('skills/gh-skill');
      expect(drawer.textContent).toContain(FULL_SHA.slice(0, 7));
      expect(drawer.textContent).toContain(SKILLS.drawer.skippedHooksTitle);
      expect(drawer.textContent).toContain('hooks.json');
      await click(buttonNamed(drawer, 'Copy Commit'));
      expect(writeText).toHaveBeenCalledWith(FULL_SHA);

      // Files list: `Script` badge ONLY on `scripts/run.sh`, plus scripts note.
      const filesSection = byRole(drawer, 'region', SKILLS.drawer.filesTitle)!;
      const fileRows = [...filesSection.querySelectorAll('li')];
      const skillMdRow = fileRows.find((li) => (li.textContent ?? '').includes('SKILL.md'))!;
      const scriptRow = fileRows.find((li) => (li.textContent ?? '').includes('scripts/run.sh'))!;
      expect(skillMdRow.textContent).not.toContain(SKILLS.drawer.scriptBadge);
      expect(scriptRow.textContent).toContain(SKILLS.drawer.scriptBadge);
      expect(filesSection.textContent).toContain(SKILLS.drawer.scriptsNote);

      // SKILL.md preview + truncation note.
      const mdSection = byRole(drawer, 'region', SKILLS.drawer.markdownTitle)!;
      expect(mdSection.textContent).toContain('Checks repository style and tests.');
      expect(mdSection.textContent).toContain(SKILLS.drawer.truncatedNote);

      // Close and open read-only Claude Code skill to verify read-only note and no Update/Remove footer buttons.
      await click(buttonNamed(drawer, 'Close drawer'));
      await waitFor(() => dialogContaining('/gh-skill') === null);

      await click(byRole(shown.container, 'button', 'View details for /claude-read-only'));
      await waitFor(() => {
        const d = dialogContaining('/claude-read-only');
        return d !== null && (d.textContent ?? '').includes('Provided by Claude Code.');
      });
      const claudeDrawer = dialogContaining('/claude-read-only')!;
      expect(claudeDrawer.textContent).toContain(SKILLS.drawer.claudeNote);
      expect(claudeDrawer.textContent).not.toContain(SKILLS.drawer.truncatedNote);
      expect(byRole(claudeDrawer, 'button', SKILLS.list.updateButton)).toBeNull();
      expect(byRole(claudeDrawer, 'button', SKILLS.list.removeButton)).toBeNull();
    });

    it('supports Update (including 409 local-edits confirmation) and Remove from inside the drawer', async () => {
      let skills = [
        makeSkill({
          name: 'drawer-skill',
          description: 'Managed in drawer',
          origin: 'marketplace',
          modifiedLocally: false,
          provenance: {
            scope: 'user',
            targetRoot: HOME,
            name: 'drawer-skill',
            source: {
              kind: 'marketplace',
              marketplace: 'official',
              plugin: 'review-pack',
              sourceUrl: 'https://github.com/acme/review-pack',
              sha: FULL_SHA,
            },
            installedAt: Date.now() - 60_000,
            updatedAt: Date.now() - 60_000,
            files: { 'SKILL.md': 'aa' },
          },
        }),
      ];
      const updateBodies: Array<{ scope: string; name: string; force?: boolean }> = [];

      const { page: shown, calls } = await mountCoding({
        userSkills: () => makeListResponse({ skills }),
        extra: (method, pathname, _query, call) => {
          if (method === 'GET' && pathname === '/skills/detail') {
            const current = skills[0];
            if (current === undefined) return failure('E_NOT_FOUND', 'gone');
            return ok({
              skill: current,
              markdown: '# drawer-skill\n\nBody.',
              truncated: false,
              files: [{ path: 'SKILL.md', bytes: 120, isScript: false }],
              provenance: current.provenance ?? null,
              canReveal: false,
            } satisfies SkillDetailResponse);
          }
          if (method === 'POST' && pathname === '/skills/update') {
            const body = call.body as { scope: string; name: string; force?: boolean };
            updateBodies.push(body);
            if (body.force !== true) {
              return failure('E_CONFLICT', 'Local edits detected.', 'local-edits');
            }
            return ok({
              name: body.name,
              previousSha: FULL_SHA,
              resolvedSha: NEXT_SHA,
              warnings: [],
            } satisfies UpdateSkillResponse);
          }
          if (method === 'DELETE' && pathname === '/skills') {
            skills = [];
            return ok({ removed: 'drawer-skill' });
          }
          return null;
        },
        until: (text) => text.includes('/drawer-skill'),
      });

      await click(byRole(shown.container, 'button', 'View details for /drawer-skill'));
      await waitFor(() => {
        const d = dialogContaining('/drawer-skill');
        return d !== null && (d.textContent ?? '').includes('review-pack');
      });

      const drawer = dialogContaining('/drawer-skill')!;
      expect(drawer.textContent).toContain('official');
      expect(drawer.textContent).toContain('review-pack');

      // Clicking Update inside drawer hits 409 local-edits -> opens ConfirmPopover -> confirms with force: true.
      await click(buttonNamed(drawer, SKILLS.list.updateButton));
      await waitFor(() => dialogContaining('Overwrite local edits to /drawer-skill?') !== null);
      const confirmPop = dialogContaining('Overwrite local edits to /drawer-skill?')!;
      await click(buttonNamed(confirmPop, SKILLS.confirmUpdate.confirmLabel));
      await waitFor(() => updateBodies.length === 2);
      expect(updateBodies).toEqual([
        { scope: 'user', name: 'drawer-skill' },
        { scope: 'user', name: 'drawer-skill', force: true },
      ]);

      // Clicking Remove inside drawer confirms, sends DELETE /api/skills, closes drawer, and refreshes list.
      await click(buttonNamed(drawer, SKILLS.list.removeButton));
      await waitFor(() => dialogContaining('Remove /drawer-skill?') !== null);
      const removePop = dialogContaining('Remove /drawer-skill?')!;
      await click(buttonNamed(removePop, SKILLS.confirmRemove.confirmLabel));
      await waitFor(() => dialogContaining('/drawer-skill') === null);
      await waitFor(() => !shown.text().includes('/drawer-skill'));
      expect(calls.some((c) => c.method === 'DELETE' && c.path === '/api/skills')).toBe(true);
    });

    it('forwards dirName on GET /api/skills/detail and DELETE /api/skills when folder basename differs from SKILL.md name', async () => {
      const userSkillPath = `${USER_TARGET}/legacy-folder-name`;
      const projSkillPath = `${PROJECT_ALPHA}/.mlx-agent/skills/proj-folder-v2`;
      let userSkills: SkillListItem[] = [
        makeSkill({
          name: 'renamed-skill',
          dirName: 'legacy-folder-name',
          origin: 'manual',
          path: userSkillPath,
          managed: false,
          canRemove: true,
        }),
      ];
      let projectSkills: SkillListItem[] = [
        makeSkill({
          name: 'proj-alias',
          dirName: 'proj-folder-v2',
          scope: 'project',
          origin: 'manual',
          path: projSkillPath,
          managed: false,
          canRemove: true,
        }),
      ];

      const { page: shown, calls } = await mountCoding({
        workConversations: [workConversation('w-dir', PROJECT_ALPHA, 500)],
        userSkills: () => makeListResponse({ skills: userSkills }),
        projectSkills: (project) =>
          makeListResponse({
            scope: 'project',
            targetDir: `${project}/.mlx-agent/skills`,
            projectTrusted: true,
            skills: projectSkills,
          }),
        extra: (method, pathname, query, call) => {
          if (method === 'GET' && pathname === '/skills/detail') {
            if (query.get('name') === 'renamed-skill' && query.get('dirName') === 'legacy-folder-name') {
              const current = userSkills[0];
              if (current === undefined) return failure('E_NOT_FOUND', 'gone');
              return ok({
                skill: current,
                markdown: '# renamed-skill\n\nLives in legacy-folder-name.',
                truncated: false,
                files: [{ path: 'SKILL.md', bytes: 96, isScript: false }],
                provenance: null,
                canReveal: false,
              } satisfies SkillDetailResponse);
            }
            return failure('E_NOT_FOUND', 'dirName mismatch');
          }
          if (method === 'DELETE' && pathname === '/skills') {
            const body = call.body as { scope: string; project?: string; name: string; dirName?: string };
            if (body.scope === 'user') {
              userSkills = userSkills.filter((s) => s.dirName !== body.dirName);
            } else {
              projectSkills = projectSkills.filter((s) => s.dirName !== body.dirName);
            }
            return ok({ removed: body.name });
          }
          return null;
        },
        until: (text) => text.includes('/renamed-skill'),
      });

      // Wait for work conversations to settle so Project scope picks PROJECT_ALPHA automatically.
      await waitFor(() => calls.some((c) => c.method === 'GET' && c.path === '/api/chat/conversations?mode=work'));

      // 1) Open SkillDrawer: GET /api/skills/detail includes &dirName=legacy-folder-name.
      await click(byRole(shown.container, 'button', 'View details for /renamed-skill'));
      await waitFor(() => {
        const d = dialogContaining('/renamed-skill');
        return d !== null && (d.textContent ?? '').includes('Lives in legacy-folder-name.');
      });
      expect(
        calls.some(
          (c) =>
            c.method === 'GET' &&
            c.path === '/api/skills/detail?scope=user&name=renamed-skill&dirName=legacy-folder-name',
        ),
      ).toBe(true);

      // 2) Remove from inside SkillDrawer forwards dirName in DELETE /api/skills.
      const drawer = dialogContaining('/renamed-skill')!;
      await click(buttonNamed(drawer, SKILLS.list.removeButton));
      await waitFor(() => dialogContaining('Remove /renamed-skill?') !== null);
      const drawerRemovePop = dialogContaining('Remove /renamed-skill?')!;
      expect(drawerRemovePop.querySelector(`[title="${userSkillPath}"]`)).not.toBeNull();
      await click(buttonNamed(drawerRemovePop, SKILLS.confirmRemove.confirmLabel));
      await waitFor(() => dialogContaining('/renamed-skill') === null);
      await waitFor(() => !shown.text().includes('/renamed-skill'));

      const userDelete = calls.find(
        (c) =>
          c.method === 'DELETE' && c.path === '/api/skills' && (c.body as { name?: string })?.name === 'renamed-skill',
      );
      expect(userDelete?.body).toEqual({
        scope: 'user',
        name: 'renamed-skill',
        dirName: 'legacy-folder-name',
      });

      // 3) Switch to Project scope and remove via row ConfirmPopover: DELETE /api/skills forwards dirName + project.
      const scopeGroup = byRole(shown.container, 'group', SKILLS.scope.label)!;
      await click(buttonNamed(scopeGroup, SKILLS.scope.project));
      await waitFor(() => shown.text().includes('/proj-alias'));

      const projRow = skillRowFor(shown.container, 'proj-alias');
      await click(buttonNamed(projRow, SKILLS.list.removeButton));
      await waitFor(() => dialogContaining('Remove /proj-alias?') !== null);
      const projRemovePop = dialogContaining('Remove /proj-alias?')!;
      expect(projRemovePop.querySelector(`[title="${projSkillPath}"]`)).not.toBeNull();
      await click(buttonNamed(projRemovePop, SKILLS.confirmRemove.confirmLabel));
      await waitFor(() => !shown.text().includes('/proj-alias'));

      const projDelete = calls.find(
        (c) =>
          c.method === 'DELETE' && c.path === '/api/skills' && (c.body as { name?: string })?.name === 'proj-alias',
      );
      expect(projDelete?.body).toEqual({
        scope: 'project',
        project: PROJECT_ALPHA,
        name: 'proj-alias',
        dirName: 'proj-folder-v2',
      });
    });

    it('sends path (not dirName) for an external compat skill sharing a name with a native skill and keeps drawer read-only', async () => {
      const nativePath = `${USER_TARGET}/dup`;
      const externalPath = `${HOME}/.agents/skills/dup`;
      const nativeSkill = makeSkill({
        name: 'dup',
        dirName: 'dup',
        description: 'Native managed dup',
        origin: 'github',
        path: nativePath,
        managed: true,
        canRemove: true,
      });
      const externalSkill = makeSkill({
        name: 'dup',
        dirName: undefined,
        description: 'Agents compat dup',
        origin: 'agents',
        path: externalPath,
        managed: false,
        canRemove: false,
      });

      const { page: shown, calls } = await mountCoding({
        userSkills: () => makeListResponse({ skills: [nativeSkill, externalSkill] }),
        extra: (method, pathname, query) => {
          if (method === 'GET' && pathname === '/skills/detail') {
            const dirName = query.get('dirName');
            const skillPath = query.get('path');
            if (dirName === null && skillPath === externalPath) {
              return ok({
                skill: externalSkill,
                markdown: '# dup\n\nExternal agents markdown body.',
                truncated: false,
                files: [{ path: 'SKILL.md', bytes: 64, isScript: false }],
                provenance: null,
                canReveal: false,
              } satisfies SkillDetailResponse);
            }
            if (dirName === 'dup' && skillPath === null) {
              return ok({
                skill: nativeSkill,
                markdown: '# dup\n\nNative managed markdown body.',
                truncated: false,
                files: [{ path: 'SKILL.md', bytes: 64, isScript: false }],
                provenance: null,
                canReveal: false,
              } satisfies SkillDetailResponse);
            }
            return failure('E_NOT_FOUND', 'unexpected skill detail query');
          }
          return null;
        },
        until: (text) => text.includes('Native managed dup') && text.includes('Agents compat dup'),
      });

      const skillsSection = byRole(shown.container, 'region', SKILLS.section.title)!;
      const rows = [...skillsSection.querySelectorAll<HTMLLIElement>('ul > li')];
      expect(rows).toHaveLength(2);
      const nativeRow = rows.find((li) => (li.textContent ?? '').includes('Native managed dup'))!;
      const externalRow = rows.find((li) => (li.textContent ?? '').includes('Agents compat dup'))!;

      // Click external row: requests detail with `path` and without `dirName`, renders external body/path + read-only notice, no Remove/Update.
      await click(byRole(externalRow, 'button', 'View details for /dup'));
      await waitFor(() => {
        const d = dialogContaining('External agents markdown body.');
        return d !== null;
      });

      const detailCalls = calls.filter((c) => c.method === 'GET' && c.path.startsWith('/api/skills/detail?'));
      expect(detailCalls).toHaveLength(1);
      const extQuery = splitPath(detailCalls[0]!.path).query;
      expect(extQuery.get('scope')).toBe('user');
      expect(extQuery.get('name')).toBe('dup');
      expect(extQuery.get('path')).toBe(externalPath);
      expect(extQuery.get('dirName')).toBeNull();

      const externalDrawer = dialogContaining('External agents markdown body.')!;
      expect(externalDrawer.querySelector(`[title="${externalPath}"]`)).not.toBeNull();
      expect(externalDrawer.textContent).toContain('~/.agents/skills/dup');
      expect(externalDrawer.textContent).toContain(SKILLS.drawer.readOnlyNote);
      expect(byRole(externalDrawer, 'button', SKILLS.list.updateButton)).toBeNull();
      expect(byRole(externalDrawer, 'button', SKILLS.list.removeButton)).toBeNull();

      // Close and open native row to verify native row still sends dirName (and not path) and shows controls.
      await click(buttonNamed(externalDrawer, 'Close drawer'));
      await waitFor(() => dialogContaining('External agents markdown body.') === null);

      await click(byRole(nativeRow, 'button', 'View details for /dup'));
      await waitFor(() => dialogContaining('Native managed markdown body.') !== null);

      const allDetailCalls = calls.filter((c) => c.method === 'GET' && c.path.startsWith('/api/skills/detail?'));
      expect(allDetailCalls).toHaveLength(2);
      const nativeQuery = splitPath(allDetailCalls[1]!.path).query;
      expect(nativeQuery.get('dirName')).toBe('dup');
      expect(nativeQuery.get('path')).toBeNull();

      const nativeDrawer = dialogContaining('Native managed markdown body.')!;
      expect(byRole(nativeDrawer, 'button', SKILLS.list.updateButton)).not.toBeNull();
      expect(byRole(nativeDrawer, 'button', SKILLS.list.removeButton)).not.toBeNull();
    });
  });

  describe('4. Two-step InstallSkillDialog', () => {
    it('GitHub / Git tab: plans owner/repo, previews mixed-plugin warning + scripts notice + checkboxes, and installs selected skills without overwrite', async () => {
      let installedSkills: SkillListItem[] = [];
      const planResponse: SkillPlanResponse = {
        planId: 'plan-git-1',
        expiresAt: Date.now() + 600_000,
        scope: 'user',
        targetDir: USER_TARGET,
        sourceLabel: 'acme/multi-skills',
        resolvedSha: NEXT_SHA,
        skills: [
          makePlannedSkill({
            name: 'alpha-skill',
            description: 'First skill',
            hasScripts: true,
            files: [
              { path: 'SKILL.md', bytes: 400, isScript: false },
              { path: 'scripts/check.sh', bytes: 200, isScript: true },
            ],
            totalBytes: 600,
          }),
          makePlannedSkill({
            name: 'beta-skill',
            description: 'Second skill',
            hasScripts: false,
          }),
        ],
        warnings: [
          { kind: 'skipped-hooks-or-mcp', skipped: ['hooks.json', '.mcp.json'] },
          { kind: 'includes-scripts', skill: 'alpha-skill', files: ['scripts/check.sh'] },
        ],
      };

      const { page: shown, calls } = await mountCoding({
        userSkills: () => makeListResponse({ skills: installedSkills }),
        extra: (method, pathname) => {
          if (method === 'POST' && pathname === '/skills/plan') return ok(planResponse);
          if (method === 'POST' && pathname === '/skills/install') {
            installedSkills = [makeSkill({ name: 'alpha-skill', description: 'First skill' })];
            return ok({ installed: ['alpha-skill'] });
          }
          return null;
        },
        until: (text) => text.includes(SKILLS.list.emptyTitle),
      });

      const skillsSection = byRole(shown.container, 'region', SKILLS.section.title)!;
      await click(buttonNamed(skillsSection, SKILLS.section.install));
      await waitFor(() => dialogContaining(SKILLS.install.titleStep1) !== null);

      const dlg = dialogContaining(SKILLS.install.titleStep1)!;
      const gitInput = byLabel(dlg, SKILLS.install.gitLabel) as HTMLInputElement;
      await typeInto(gitInput, 'acme/multi-skills');
      await click(buttonNamed(dlg, SKILLS.install.inspectSource));

      await waitFor(() => (dlg.textContent ?? '').includes(SKILLS.install.titleStep2));

      const planCall = calls.find((c) => c.method === 'POST' && c.path === '/api/skills/plan');
      expect(planCall?.body).toEqual({
        source: { kind: 'git', input: 'acme/multi-skills' },
        target: { scope: 'user' },
      });

      // Step 2 preview checks: short SHA, skipped-hooks-or-mcp warning, scripts notice, 2 checkboxes.
      expect(dlg.textContent).toContain(NEXT_SHA.slice(0, 7));
      expect(dlg.textContent).toContain(SKILLS.install.skippedHooksTitle);
      expect(dlg.textContent).toContain('hooks.json, .mcp.json');
      expect(dlg.textContent).toContain(SKILLS.install.scriptsPreviewNote);
      expect(dlg.textContent).toContain(SKILLS.install.includesScripts);
      expect(dlg.textContent).toContain('2 of 2 selected');

      // Uncheck `/beta-skill` so only `/alpha-skill` is installed.
      const checkboxes = [...dlg.querySelectorAll<HTMLInputElement>('input[type="checkbox"]')];
      expect(checkboxes).toHaveLength(2);
      const betaBox = checkboxes.find((box) => (box.closest('label')?.textContent ?? '').includes('/beta-skill'))!;
      await click(betaBox);
      await waitFor(() => (dlg.textContent ?? '').includes('1 of 2 selected'));

      // No conflicts: button is `Install skill` (not Overwrite) and payload does NOT set overwrite: true.
      expect(dlg.textContent).not.toContain(SKILLS.install.overwriteTitle);
      await click(buttonNamed(dlg, SKILLS.install.installOne));

      await waitFor(() => dialogContaining(SKILLS.install.titleStep2) === null);
      const installCall = calls.find((c) => c.method === 'POST' && c.path === '/api/skills/install');
      expect(installCall?.body).toEqual({
        planId: 'plan-git-1',
        selectedNames: ['alpha-skill'],
      });
      const installBody = installCall?.body as { overwrite?: boolean; overwriteNames?: string[] } | undefined;
      expect(installBody?.overwrite ?? false).toBe(false);
      expect(installBody?.overwriteNames).toBeUndefined();

      // List refreshes and shows newly installed skill, and no spurious plan DELETE ran after commit.
      await waitFor(() => shown.text().includes('/alpha-skill'));
      expect(calls.some((c) => c.method === 'DELETE' && c.path.startsWith('/api/skills/plan/'))).toBe(false);
    });

    it('requires explicit Overwrite and install confirmation and sends per-skill overwriteNames for only conflicting selected skills', async () => {
      const planResponse: SkillPlanResponse = {
        planId: 'plan-conflict-1',
        expiresAt: Date.now() + 600_000,
        scope: 'user',
        targetDir: USER_TARGET,
        sourceLabel: 'acme/overwrite-pack',
        skills: [
          makePlannedSkill({ name: 'existing-skill', conflict: true, conflictManaged: true }),
          makePlannedSkill({ name: 'fresh-skill', conflict: false }),
        ],
        warnings: [],
      };

      const { page: shown, calls } = await mountCoding({
        userSkills: () => makeListResponse({ skills: [makeSkill({ name: 'existing-skill' })] }),
        extra: (method, pathname) => {
          if (method === 'POST' && pathname === '/skills/plan') return ok(planResponse);
          if (method === 'POST' && pathname === '/skills/install') {
            return ok({ installed: ['existing-skill', 'fresh-skill'] });
          }
          return null;
        },
        until: (text) => text.includes('/existing-skill'),
      });

      const skillsSection = byRole(shown.container, 'region', SKILLS.section.title)!;
      await click(buttonNamed(skillsSection, SKILLS.section.install));
      await waitFor(() => dialogContaining(SKILLS.install.titleStep1) !== null);

      const dlg = dialogContaining(SKILLS.install.titleStep1)!;
      await typeInto(byLabel(dlg, SKILLS.install.gitLabel) as HTMLInputElement, 'acme/overwrite-pack');
      await click(buttonNamed(dlg, SKILLS.install.inspectSource));
      await waitFor(() => (dlg.textContent ?? '').includes(SKILLS.install.overwriteTitle));

      expect(dlg.textContent).toContain(SKILLS.install.willOverwrite);
      expect(dlg.textContent).toContain(SKILLS.install.overwriteNotice);
      expect(byRole(dlg, 'button', 'Overwrite and install 2 skills')).not.toBeNull();

      // Unchecking the conflicting skill clears the overwrite warning & reverts the CTA label.
      const existingBox = [...dlg.querySelectorAll<HTMLInputElement>('input[type="checkbox"]')].find((box) =>
        (box.closest('label')?.textContent ?? '').includes('/existing-skill'),
      )!;
      await click(existingBox);
      await waitFor(() => !(dlg.textContent ?? '').includes(SKILLS.install.overwriteTitle));
      expect(byRole(dlg, 'button', SKILLS.install.installOne)).not.toBeNull();

      // Re-check conflicting skill and explicitly click `Overwrite and install 2 skills`.
      await click(existingBox);
      await waitFor(() => (dlg.textContent ?? '').includes(SKILLS.install.overwriteTitle));
      await click(buttonNamed(dlg, 'Overwrite and install 2 skills'));

      await waitFor(() => dialogContaining(SKILLS.install.titleStep2) === null);
      const installCall = calls.find((c) => c.method === 'POST' && c.path === '/api/skills/install');
      expect(installCall?.body).toEqual({
        planId: 'plan-conflict-1',
        selectedNames: ['existing-skill', 'fresh-skill'],
        overwriteNames: ['existing-skill'],
      });
      expect((installCall?.body as { overwrite?: boolean } | undefined)?.overwrite).toBeUndefined();
    });

    it('surfaces a clear message when a non-conflicting skill conflicts after preview', async () => {
      const planResponse: SkillPlanResponse = {
        planId: 'plan-post-conflict-1',
        expiresAt: Date.now() + 600_000,
        scope: 'user',
        targetDir: USER_TARGET,
        sourceLabel: 'acme/race-pack',
        skills: [makePlannedSkill({ name: 'fresh-skill', conflict: false })],
        warnings: [],
      };

      const { page: shown } = await mountCoding({
        userSkills: () => makeListResponse({ skills: [] }),
        extra: (method, pathname) => {
          if (method === 'POST' && pathname === '/skills/plan') return ok(planResponse);
          if (method === 'POST' && pathname === '/skills/install') {
            return failure('E_CONFLICT', 'Skill "fresh-skill" already exists.', 'conflict');
          }
          return null;
        },
        until: (text) => text.includes(SKILLS.list.emptyTitle),
      });

      const skillsSection = byRole(shown.container, 'region', SKILLS.section.title)!;
      await click(buttonNamed(skillsSection, SKILLS.section.install));
      await waitFor(() => dialogContaining(SKILLS.install.titleStep1) !== null);

      const dlg = dialogContaining(SKILLS.install.titleStep1)!;
      await typeInto(byLabel(dlg, SKILLS.install.gitLabel) as HTMLInputElement, 'acme/race-pack');
      await click(buttonNamed(dlg, SKILLS.install.inspectSource));
      await waitFor(() => (dlg.textContent ?? '').includes(SKILLS.install.titleStep2));

      await click(buttonNamed(dlg, SKILLS.install.installOne));
      await waitFor(() => (dlg.textContent ?? '').includes(SKILLS.install.postPreviewConflict));
      expect(dlg.textContent).toContain(SKILLS.install.installErrorTitle);
    });

    it('Local folder tab: triggers pickFolder("skill"), inspects folder, and installs into Project scope', async () => {
      const localSkillDir = `${HOME}/dev/my-local-skill`;
      const folderRequests = stubFolderPicker((purpose) => (purpose === 'work' ? PROJECT_ALPHA : localSkillDir));

      const planResponse: SkillPlanResponse = {
        planId: 'plan-local-1',
        expiresAt: Date.now() + 600_000,
        scope: 'project',
        targetDir: `${PROJECT_ALPHA}/.mlx-agent/skills`,
        sourceLabel: localSkillDir,
        skills: [
          makePlannedSkill({
            name: 'local-helper',
            description: 'Local helper skill',
            hasScripts: true,
            files: [
              { path: 'SKILL.md', bytes: 300, isScript: false },
              { path: 'scripts/tool.py', bytes: 150, isScript: true },
            ],
            totalBytes: 450,
          }),
        ],
        warnings: [{ kind: 'includes-scripts', skill: 'local-helper', files: ['scripts/tool.py'] }],
      };

      const { page: shown, calls } = await mountCoding({
        workConversations: [],
        userSkills: () => makeListResponse({ skills: [] }),
        projectSkills: (project) =>
          makeListResponse({
            scope: 'project',
            targetDir: `${project}/.mlx-agent/skills`,
            projectTrusted: true,
            skills: [
              makeSkill({
                name: 'local-helper',
                scope: 'project',
                origin: 'local',
                path: `${project}/.mlx-agent/skills/local-helper`,
              }),
            ],
          }),
        extra: (method, pathname) => {
          if (method === 'POST' && pathname === '/skills/plan') return ok(planResponse);
          if (method === 'POST' && pathname === '/skills/install') return ok({ installed: ['local-helper'] });
          return null;
        },
        until: (text) => text.includes(SKILLS.list.emptyTitle),
      });

      const skillsSection = byRole(shown.container, 'region', SKILLS.section.title)!;
      await click(buttonNamed(skillsSection, SKILLS.section.install));
      await waitFor(() => dialogContaining(SKILLS.install.titleStep1) !== null);

      const dlg = dialogContaining(SKILLS.install.titleStep1)!;

      // Switch target inside dialog to Project and pick a Work folder (`purpose: 'work'`).
      const targetGroup = byRole(dlg, 'group', SKILLS.install.targetLabel)!;
      await click(buttonNamed(targetGroup, SKILLS.scope.project));
      await waitFor(() => (dlg.textContent ?? '').includes(SKILLS.install.pickProjectFirst));
      await click(buttonNamed(dlg, SKILLS.scope.chooseFolder));
      await waitFor(() => !(dlg.textContent ?? '').includes(SKILLS.install.pickProjectFirst));

      // Switch to Local folder tab and pick a skill folder (`purpose: 'skill'`).
      await selectTab(dlg, SKILLS.install.tabs.local);
      await waitFor(() => (dlg.textContent ?? '').includes(SKILLS.install.localDescription));
      expect(buttonNamed(dlg, SKILLS.install.localInspect).disabled).toBe(true);

      const localPanel = byRole(dlg, 'tabpanel')!;
      await click(buttonNamed(localPanel, SKILLS.install.localChoose));
      await waitFor(() => (dlg.textContent ?? '').includes(SKILLS.install.localChange));

      expect(folderRequests.map((r) => r.purpose)).toEqual(['work', 'skill']);

      await click(buttonNamed(dlg, SKILLS.install.localInspect));
      await waitFor(() => (dlg.textContent ?? '').includes(SKILLS.install.titleStep2));

      const planCall = calls.find((c) => c.method === 'POST' && c.path === '/api/skills/plan');
      expect(planCall?.body).toEqual({
        source: { kind: 'local', path: localSkillDir },
        target: { scope: 'project', project: PROJECT_ALPHA },
      });

      expect(dlg.textContent).toContain('/local-helper');
      expect(dlg.textContent).toContain('scripts/tool.py');
      expect(dlg.textContent).toContain(SKILLS.drawer.scriptBadge);

      await click(buttonNamed(dlg, SKILLS.install.installOne));
      await waitFor(() => dialogContaining(SKILLS.install.titleStep2) === null);

      // Page switches to Project scope for PROJECT_ALPHA and loads its skills.
      await waitFor(() => shown.text().includes('/local-helper'));
      expect(
        calls.some(
          (c) =>
            c.method === 'GET' && c.path === `/api/skills?scope=project&project=${encodeURIComponent(PROJECT_ALPHA)}`,
        ),
      ).toBe(true);
    });

    it('Marketplace tab: shows No skills disabled entries, Skips hooks/MCP hints, filters by marketplace and search, inspects and installs', async () => {
      const mktData = makeMarketplaces(
        [
          {
            name: 'official',
            kind: 'git',
            url: 'https://github.com/acme/official',
            entryCount: 2,
            installedPluginCount: 0,
          },
          {
            name: 'community',
            kind: 'git',
            url: 'https://github.com/acme/community',
            entryCount: 1,
            installedPluginCount: 0,
          },
        ],
        [
          {
            marketplace: 'official',
            name: 'code-review',
            description: 'Automated PR review toolkit',
            sourceKind: 'local',
            skillCount: 2,
            hasHooks: true,
            hasMcp: true,
            noSkillsKnown: false,
          },
          {
            marketplace: 'official',
            name: 'mcp-only-plugin',
            description: 'Only exposes MCP tools',
            sourceKind: 'local',
            skillCount: 0,
            hasHooks: false,
            hasMcp: true,
            noSkillsKnown: true,
          },
          {
            marketplace: 'community',
            name: 'docs-helper',
            description: 'Write markdown docs',
            sourceKind: 'external-git',
            skillCount: 1,
            hasHooks: false,
            hasMcp: false,
            noSkillsKnown: false,
          },
        ],
      );

      const planResponse: SkillPlanResponse = {
        planId: 'plan-mkt-1',
        expiresAt: Date.now() + 600_000,
        scope: 'user',
        targetDir: USER_TARGET,
        sourceLabel: 'official / code-review',
        skills: [makePlannedSkill({ name: 'review-pr' })],
        warnings: [{ kind: 'skipped-hooks-or-mcp', skipped: ['.mcp.json'] }],
      };

      const { page: shown, calls } = await mountCoding({
        userSkills: () => makeListResponse({ skills: [] }),
        marketplaces: () => mktData,
        extra: (method, pathname) => {
          if (method === 'POST' && pathname === '/skills/plan') return ok(planResponse);
          if (method === 'POST' && pathname === '/skills/install') return ok({ installed: ['review-pr'] });
          return null;
        },
        until: (text) => text.includes('official') && text.includes('community'),
      });

      const skillsSection = byRole(shown.container, 'region', SKILLS.section.title)!;
      await click(buttonNamed(skillsSection, SKILLS.section.install));
      await waitFor(() => dialogContaining(SKILLS.install.titleStep1) !== null);

      const dlg = dialogContaining(SKILLS.install.titleStep1)!;
      await selectTab(dlg, SKILLS.install.tabs.marketplace);
      await waitFor(() => (dlg.textContent ?? '').includes('code-review'));

      // Verify row badges and disabled Inspect button for `noSkillsKnown: true`.
      const rows = [...dlg.querySelectorAll<HTMLLIElement>('li')];
      const reviewRow = rows.find((li) => (li.textContent ?? '').includes('code-review'))!;
      const mcpOnlyRow = rows.find((li) => (li.textContent ?? '').includes('mcp-only-plugin'))!;
      expect(reviewRow.textContent).toContain('2 skills');
      expect(reviewRow.textContent).toContain(SKILLS.install.marketplaceSkipsHooks);
      expect(buttonNamed(reviewRow, SKILLS.install.marketplaceInspect).disabled).toBe(false);

      expect(mcpOnlyRow.textContent).toContain(SKILLS.install.marketplaceNoSkills);
      expect(mcpOnlyRow.textContent).not.toContain(SKILLS.install.marketplaceSkipsHooks);
      expect(buttonNamed(mcpOnlyRow, SKILLS.install.marketplaceInspect).disabled).toBe(true);

      // Filter by marketplace Select dropdown -> community only.
      await pickSelectOption(dlg, SKILLS.install.marketplaceFilterLabel, 'community');
      await waitFor(() => !(dlg.textContent ?? '').includes('code-review'));
      expect(dlg.textContent).toContain('docs-helper');

      // Switch back to All marketplaces and filter by SearchField.
      await pickSelectOption(dlg, SKILLS.install.marketplaceFilterLabel, SKILLS.install.marketplaceAll);
      await waitFor(() => (dlg.textContent ?? '').includes('code-review'));
      await typeInto(byLabel(dlg, SKILLS.install.marketplaceSearchLabel) as HTMLInputElement, 'review');
      await waitFor(() => !(dlg.textContent ?? '').includes('docs-helper'));

      const filteredReviewRow = [...dlg.querySelectorAll<HTMLLIElement>('li')].find((li) =>
        (li.textContent ?? '').includes('code-review'),
      )!;
      await click(buttonNamed(filteredReviewRow, SKILLS.install.marketplaceInspect));
      await waitFor(() => (dlg.textContent ?? '').includes(SKILLS.install.titleStep2));

      const planCall = calls.find((c) => c.method === 'POST' && c.path === '/api/skills/plan');
      expect(planCall?.body).toEqual({
        source: { kind: 'marketplace', marketplace: 'official', plugin: 'code-review' },
        target: { scope: 'user' },
      });

      await click(buttonNamed(dlg, SKILLS.install.installOne));
      await waitFor(() => dialogContaining(SKILLS.install.titleStep2) === null);
      expect(calls.some((c) => c.method === 'POST' && c.path === '/api/skills/install')).toBe(true);
    });

    it('cleans up staged plans via DELETE /api/skills/plan/:planId on Back and Close, and aborts in-flight plan on Cancel', async () => {
      let planCounter = 0;
      let holdNextPlan = false;
      let capturedSignal: AbortSignal | undefined;
      let releaseHeldPlan: (() => void) | undefined;

      const { page: shown, calls } = await mountCoding({
        userSkills: () => makeListResponse({ skills: [] }),
        extra: (method, pathname, _query, _call, signal) => {
          if (method === 'POST' && pathname === '/skills/plan') {
            planCounter += 1;
            const id = `plan-cleanup-${planCounter}`;
            if (holdNextPlan) {
              capturedSignal = signal;
              return new Promise<ApiResponse>((resolve) => {
                const finish = (): void => {
                  resolve(failure('E_BAD_REQUEST', 'Operation cancelled.', 'aborted'));
                };
                releaseHeldPlan = finish;
                if (signal?.aborted === true) {
                  finish();
                  return;
                }
                signal?.addEventListener('abort', finish, { once: true });
              });
            }
            return ok({
              planId: id,
              expiresAt: Date.now() + 600_000,
              scope: 'user',
              targetDir: USER_TARGET,
              sourceLabel: 'acme/repo',
              skills: [makePlannedSkill({ name: 'temp-skill' })],
              warnings: [],
            } satisfies SkillPlanResponse);
          }
          if (method === 'DELETE' && pathname.startsWith('/skills/plan/')) {
            return ok({ cancelled: true });
          }
          return null;
        },
        until: (text) => text.includes(SKILLS.list.emptyTitle),
      });

      const skillsSection = byRole(shown.container, 'region', SKILLS.section.title)!;
      await click(buttonNamed(skillsSection, SKILLS.section.install));
      await waitFor(() => dialogContaining(SKILLS.install.titleStep1) !== null);
      const dlg = dialogContaining(SKILLS.install.titleStep1)!;

      // 1) Back button cancels plan-cleanup-1 via DELETE.
      await typeInto(byLabel(dlg, SKILLS.install.gitLabel) as HTMLInputElement, 'acme/repo');
      await click(buttonNamed(dlg, SKILLS.install.inspectSource));
      await waitFor(() => (dlg.textContent ?? '').includes(SKILLS.install.titleStep2));

      await click(buttonNamed(dlg, SKILLS.install.back));
      await waitFor(() => (dlg.textContent ?? '').includes(SKILLS.install.titleStep1));
      await waitFor(() => calls.some((c) => c.method === 'DELETE' && c.path === '/api/skills/plan/plan-cleanup-1'));

      // 2) Close dialog button cancels plan-cleanup-2 via DELETE.
      await click(buttonNamed(dlg, SKILLS.install.inspectSource));
      await waitFor(() => (dlg.textContent ?? '').includes(SKILLS.install.titleStep2));
      await click(buttonNamed(dlg, 'Close dialog'));
      await waitFor(() => dialogContaining(SKILLS.install.titleStep2) === null);
      await waitFor(() => calls.some((c) => c.method === 'DELETE' && c.path === '/api/skills/plan/plan-cleanup-2'));

      // 3) Cancel while POST /api/skills/plan is in flight aborts the host RPC AbortSignal cleanly.
      holdNextPlan = true;
      await click(buttonNamed(skillsSection, SKILLS.section.install));
      await waitFor(() => dialogContaining(SKILLS.install.titleStep1) !== null);
      const dlg2 = dialogContaining(SKILLS.install.titleStep1)!;
      await typeInto(byLabel(dlg2, SKILLS.install.gitLabel) as HTMLInputElement, 'acme/slow-repo');
      await click(buttonNamed(dlg2, SKILLS.install.inspectSource));

      await waitFor(() => (dlg2.textContent ?? '').includes(SKILLS.install.checkingLabel));
      expect(capturedSignal).toBeDefined();
      expect(capturedSignal?.aborted).toBe(false);

      await click(buttonNamed(dlg2, SKILLS.install.cancelCheck));
      await waitFor(() => capturedSignal?.aborted === true);
      await waitFor(() => !(dlg2.textContent ?? '').includes(SKILLS.install.checkingLabel));
      // Cancelled plan must stay on Step 1 without showing an error alert.
      expect(dlg2.querySelector('[role="alert"]')).toBeNull();
      releaseHeldPlan?.();
    });

    it('cleans up a raced late plan response after Cancel, supports ?install=skill deep link, and warns when git is unavailable', async () => {
      let resolveLatePlan: ((res: ApiResponse) => void) | undefined;

      const { calls } = await mountCoding({
        initialEntries: ['/settings?section=coding&install=skill'],
        userSkills: () => makeListResponse({ gitAvailable: false, skills: [] }),
        extra: (method, pathname) => {
          if (method === 'POST' && pathname === '/skills/plan') {
            return new Promise<ApiResponse>((resolve) => {
              resolveLatePlan = resolve;
            });
          }
          if (method === 'DELETE' && pathname.startsWith('/skills/plan/')) {
            return ok({ cancelled: true });
          }
          return null;
        },
        until: (text) => text.includes(SKILLS.list.emptyTitle),
      });

      // Deep link `?section=coding&install=skill` opens InstallSkillDialog automatically.
      await waitFor(() => dialogContaining(SKILLS.install.titleStep1) !== null);
      const dlg = dialogContaining(SKILLS.install.titleStep1)!;

      // When `gitAvailable: false`, shows Git not found warning and disables Check source even with input.
      await waitFor(() => (dlg.textContent ?? '').includes(SKILLS.install.gitMissingTitle));
      await typeInto(byLabel(dlg, SKILLS.install.gitLabel) as HTMLInputElement, 'acme/repo');
      expect(buttonNamed(dlg, SKILLS.install.inspectSource).disabled).toBe(true);

      // Local tab still works; simulate a raced backend plan response that arrives after Cancel.
      stubFolderPicker(() => `${HOME}/dev/raced-skill`);
      await selectTab(dlg, SKILLS.install.tabs.local);
      await waitFor(() => (dlg.textContent ?? '').includes(SKILLS.install.localDescription));
      await click(buttonNamed(byRole(dlg, 'tabpanel')!, SKILLS.install.localChoose));
      await waitFor(() => (dlg.textContent ?? '').includes(SKILLS.install.localChange));
      await click(buttonNamed(dlg, SKILLS.install.localInspect));

      await waitFor(() => (dlg.textContent ?? '').includes(SKILLS.install.checkingLabel));
      await click(buttonNamed(dlg, SKILLS.install.cancelCheck));
      await waitFor(() => !(dlg.textContent ?? '').includes(SKILLS.install.checkingLabel));

      // Backend finishes late with a staged plan despite abort: dialog must stay on Step 1 and DELETE it.
      resolveLatePlan?.(
        ok({
          planId: 'plan-raced-99',
          expiresAt: Date.now() + 600_000,
          scope: 'user',
          targetDir: USER_TARGET,
          sourceLabel: `${HOME}/dev/raced-skill`,
          skills: [makePlannedSkill({ name: 'raced' })],
          warnings: [],
        } satisfies SkillPlanResponse),
      );
      await waitFor(() => calls.some((c) => c.method === 'DELETE' && c.path === '/api/skills/plan/plan-raced-99'));
      expect(dlg.textContent).toContain(SKILLS.install.titleStep1);
      expect(dlg.textContent).not.toContain(SKILLS.install.titleStep2);
    });
  });

  describe('5. Check updates, dirty-edit Update guard & Remove', () => {
    it('Check updates marks outdated skills and updates a clean skill directly without force', async () => {
      let cleanUpdated = false;
      const { page: shown, calls } = await mountCoding({
        userSkills: () =>
          makeListResponse({
            skills: [
              makeSkill({ name: 'clean-skill', modifiedLocally: false }),
              makeSkill({ name: 'up-to-date', modifiedLocally: false }),
            ],
          }),
        extra: (method, pathname) => {
          if (method === 'POST' && pathname === '/skills/check-updates') {
            return ok({
              scope: 'user',
              targetDir: USER_TARGET,
              updates: [
                {
                  name: 'clean-skill',
                  origin: 'github',
                  currentSha: FULL_SHA,
                  latestSha: NEXT_SHA,
                  hasUpdate: true,
                  modifiedLocally: false,
                },
                {
                  name: 'up-to-date',
                  origin: 'github',
                  currentSha: NEXT_SHA,
                  latestSha: NEXT_SHA,
                  hasUpdate: false,
                  modifiedLocally: false,
                },
              ],
            } satisfies CheckUpdatesResponse);
          }
          if (method === 'POST' && pathname === '/skills/update') {
            cleanUpdated = true;
            return ok({
              name: 'clean-skill',
              previousSha: FULL_SHA,
              resolvedSha: NEXT_SHA,
              warnings: [],
            } satisfies UpdateSkillResponse);
          }
          return null;
        },
        until: (text) => text.includes('/clean-skill'),
      });

      const skillsSection = byRole(shown.container, 'region', SKILLS.section.title)!;
      await click(buttonNamed(skillsSection, SKILLS.section.checkUpdates));

      const cleanRow = skillRowFor(shown.container, 'clean-skill');
      await waitFor(() => byRole(cleanRow, 'button', SKILLS.list.updateButton) !== null);
      expect(cleanRow.textContent).toContain(SKILLS.status.update);
      expect(byRole(skillRowFor(shown.container, 'up-to-date'), 'button', SKILLS.list.updateButton)).toBeNull();

      const checkCall = calls.find((c) => c.method === 'POST' && c.path === '/api/skills/check-updates');
      expect(checkCall?.body).toEqual({ scope: 'user' });

      const getsBefore = calls.filter((c) => c.method === 'GET' && c.path === '/api/skills?scope=user').length;
      await click(buttonNamed(cleanRow, SKILLS.list.updateButton));

      await waitFor(() => cleanUpdated && byRole(cleanRow, 'button', SKILLS.list.updateButton) === null);
      const updateCall = calls.find((c) => c.method === 'POST' && c.path === '/api/skills/update');
      expect(updateCall?.body).toEqual({ scope: 'user', name: 'clean-skill' });
      await waitFor(
        () => calls.filter((c) => c.method === 'GET' && c.path === '/api/skills?scope=user').length > getsBefore,
      );
    });

    it('confirms before sending force: true for both modifiedLocally skills and 409 local-edits refusals', async () => {
      const updateBodies: Array<{ scope: string; name: string; force?: boolean }> = [];

      const { page: shown } = await mountCoding({
        userSkills: () =>
          makeListResponse({
            skills: [
              makeSkill({ name: 'dirty-skill', modifiedLocally: true }),
              makeSkill({ name: 'race-dirty', modifiedLocally: false }),
            ],
          }),
        extra: (method, pathname, _query, call) => {
          if (method === 'POST' && pathname === '/skills/check-updates') {
            return ok({
              scope: 'user',
              targetDir: USER_TARGET,
              updates: [
                {
                  name: 'dirty-skill',
                  origin: 'github',
                  currentSha: FULL_SHA,
                  latestSha: NEXT_SHA,
                  hasUpdate: true,
                  modifiedLocally: true,
                },
                {
                  name: 'race-dirty',
                  origin: 'github',
                  currentSha: FULL_SHA,
                  latestSha: NEXT_SHA,
                  hasUpdate: true,
                  modifiedLocally: false,
                },
              ],
            } satisfies CheckUpdatesResponse);
          }
          if (method === 'POST' && pathname === '/skills/update') {
            const body = call.body as { scope: string; name: string; force?: boolean };
            updateBodies.push(body);
            if (body.name === 'race-dirty' && body.force !== true) {
              return failure('E_CONFLICT', 'Local edits detected on disk.', 'local-edits');
            }
            return ok({
              name: body.name,
              previousSha: FULL_SHA,
              resolvedSha: NEXT_SHA,
              warnings: [],
            } satisfies UpdateSkillResponse);
          }
          return null;
        },
        until: (text) => text.includes('/dirty-skill') && text.includes('/race-dirty'),
      });

      const skillsSection = byRole(shown.container, 'region', SKILLS.section.title)!;
      await click(buttonNamed(skillsSection, SKILLS.section.checkUpdates));

      const dirtyRow = skillRowFor(shown.container, 'dirty-skill');
      const raceRow = skillRowFor(shown.container, 'race-dirty');
      await waitFor(() => byRole(dirtyRow, 'button', SKILLS.list.updateButton) !== null);

      // Case A: pre-flagged `modifiedLocally: true` opens ConfirmPopover without sending POST /skills/update yet.
      await click(buttonNamed(dirtyRow, SKILLS.list.updateButton));
      await waitFor(() => dialogContaining('Overwrite local edits to /dirty-skill?') !== null);
      expect(updateBodies).toEqual([]);

      const dirtyPopover = dialogContaining('Overwrite local edits to /dirty-skill?')!;
      await click(buttonNamed(dirtyPopover, SKILLS.confirmUpdate.confirmLabel));
      await waitFor(() => byRole(dirtyRow, 'button', SKILLS.list.updateButton) === null);
      expect(updateBodies).toEqual([{ scope: 'user', name: 'dirty-skill', force: true }]);

      // Case B: `modifiedLocally: false` receives 409 `local-edits` and opens ConfirmPopover before sending `force: true`.
      await click(buttonNamed(raceRow, SKILLS.list.updateButton));
      await waitFor(() => dialogContaining('Overwrite local edits to /race-dirty?') !== null);
      expect(updateBodies).toEqual([
        { scope: 'user', name: 'dirty-skill', force: true },
        { scope: 'user', name: 'race-dirty' },
      ]);

      const racePopover = dialogContaining('Overwrite local edits to /race-dirty?')!;
      await click(buttonNamed(racePopover, SKILLS.confirmUpdate.confirmLabel));
      await waitFor(() => byRole(raceRow, 'button', SKILLS.list.updateButton) === null);
      expect(updateBodies).toEqual([
        { scope: 'user', name: 'dirty-skill', force: true },
        { scope: 'user', name: 'race-dirty' },
        { scope: 'user', name: 'race-dirty', force: true },
      ]);
    });

    it('Remove opens ConfirmPopover, calls DELETE /api/skills with scope/project/name, and refreshes the list', async () => {
      let userList: SkillListItem[] = [
        makeSkill({ name: 'manual-one', origin: 'manual', managed: false, canRemove: true }),
      ];
      let projectList: SkillListItem[] = [
        makeSkill({
          name: 'proj-one',
          scope: 'project',
          path: `${PROJECT_ALPHA}/.mlx-agent/skills/proj-one`,
        }),
      ];

      const { page: shown, calls } = await mountCoding({
        workConversations: [workConversation('w1', PROJECT_ALPHA, 500)],
        userSkills: () => makeListResponse({ skills: userList }),
        projectSkills: (project) =>
          makeListResponse({
            scope: 'project',
            targetDir: `${project}/.mlx-agent/skills`,
            projectTrusted: true,
            skills: projectList,
          }),
        extra: (method, pathname, _query, call) => {
          if (method === 'DELETE' && pathname === '/skills') {
            const body = call.body as { scope: string; project?: string; name: string };
            if (body.scope === 'user') userList = userList.filter((s) => s.name !== body.name);
            else projectList = projectList.filter((s) => s.name !== body.name);
            return ok({ removed: body.name });
          }
          return null;
        },
        until: (text) => text.includes('/manual-one'),
      });

      // Remove a manual skill in User scope (also verifies manual-skill recovery notice).
      const manualRow = skillRowFor(shown.container, 'manual-one');
      await click(buttonNamed(manualRow, SKILLS.list.removeButton));
      await waitFor(() => dialogContaining('Remove /manual-one?') !== null);
      const userPopover = dialogContaining('Remove /manual-one?')!;
      expect(userPopover.textContent).toContain(SKILLS.confirmRemove.manualNotice);

      await click(buttonNamed(userPopover, SKILLS.confirmRemove.confirmLabel));
      await waitFor(() => !shown.text().includes('/manual-one'));

      const userDelete = calls.find(
        (c) =>
          c.method === 'DELETE' && c.path === '/api/skills' && (c.body as { name?: string })?.name === 'manual-one',
      );
      expect(userDelete?.body).toEqual({ scope: 'user', name: 'manual-one' });

      // Switch to Project scope and remove a project skill with `{ scope: 'project', project, name }`.
      const scopeGroup = byRole(shown.container, 'group', SKILLS.scope.label)!;
      await click(buttonNamed(scopeGroup, SKILLS.scope.project));
      await waitFor(() => shown.text().includes('/proj-one'));

      const projRow = skillRowFor(shown.container, 'proj-one');
      await click(buttonNamed(projRow, SKILLS.list.removeButton));
      await waitFor(() => dialogContaining('Remove /proj-one?') !== null);
      const projPopover = dialogContaining('Remove /proj-one?')!;
      await click(buttonNamed(projPopover, SKILLS.confirmRemove.confirmLabel));
      await waitFor(() => !shown.text().includes('/proj-one'));

      const projDelete = calls.find(
        (c) => c.method === 'DELETE' && c.path === '/api/skills' && (c.body as { name?: string })?.name === 'proj-one',
      );
      expect(projDelete?.body).toEqual({ scope: 'project', project: PROJECT_ALPHA, name: 'proj-one' });
    });

    it('shows Check failed badge and warning toast instead of up-to-date when update checks fail, and clears errors on a clean re-check', async () => {
      const infoSpy = vi.spyOn(toast, 'info');
      const warningSpy = vi.spyOn(toast, 'warning');
      const successSpy = vi.spyOn(toast, 'success');
      const errorSpy = vi.spyOn(toast, 'error');
      let checkRound = 0;

      const { page: shown } = await mountCoding({
        userSkills: () =>
          makeListResponse({
            skills: [makeSkill({ name: 'a', modifiedLocally: false })],
          }),
        extra: (method, pathname) => {
          if (method === 'POST' && pathname === '/skills/check-updates') {
            checkRound += 1;
            if (checkRound === 1) {
              return ok({
                scope: 'user',
                targetDir: USER_TARGET,
                updates: [
                  {
                    name: 'a',
                    origin: 'github',
                    currentSha: FULL_SHA,
                    latestSha: null,
                    hasUpdate: false,
                    modifiedLocally: false,
                    checkError: 'Git timed out',
                  },
                ],
              } satisfies CheckUpdatesResponse);
            }
            return ok({
              scope: 'user',
              targetDir: USER_TARGET,
              updates: [
                {
                  name: 'a',
                  origin: 'github',
                  currentSha: FULL_SHA,
                  latestSha: FULL_SHA,
                  hasUpdate: false,
                  modifiedLocally: false,
                },
              ],
            } satisfies CheckUpdatesResponse);
          }
          return null;
        },
        until: (text) => text.includes('/a'),
      });

      const skillsSection = byRole(shown.container, 'region', SKILLS.section.title)!;
      await click(buttonNamed(skillsSection, SKILLS.section.checkUpdates));

      const row = skillRowFor(shown.container, 'a');
      await waitFor(() => (row.textContent ?? '').includes(SKILLS.list.checkErrorBadge));
      await waitFor(() => warningSpy.mock.calls.length === 1);

      const errorBadge = row.querySelector('[title="Git timed out"]');
      expect(errorBadge).not.toBeNull();
      expect(errorBadge?.textContent).toContain(SKILLS.list.checkErrorBadge);
      expect(byRole(row, 'button', SKILLS.list.updateButton)).toBeNull();

      expect(warningSpy).toHaveBeenCalledWith(SKILLS.list.checkFailedOne);
      expect(infoSpy).not.toHaveBeenCalled();
      expect(successSpy).not.toHaveBeenCalled();
      expect(errorSpy).not.toHaveBeenCalled();

      // Re-checking cleanly clears the Check failed badge and reports up to date.
      await click(buttonNamed(skillsSection, SKILLS.section.checkUpdates));
      await waitFor(() => infoSpy.mock.calls.length === 1);
      await waitFor(() => !(row.textContent ?? '').includes(SKILLS.list.checkErrorBadge));
      expect(infoSpy).toHaveBeenCalledWith(SKILLS.list.upToDateToast);
    });

    it('shows Update button on outdated skills, Check failed badge on failed skills, and partial warning toast on mixed results', async () => {
      const infoSpy = vi.spyOn(toast, 'info');
      const warningSpy = vi.spyOn(toast, 'warning');
      const successSpy = vi.spyOn(toast, 'success');
      const errorSpy = vi.spyOn(toast, 'error');
      let checkRound = 0;

      const { page: shown } = await mountCoding({
        userSkills: () =>
          makeListResponse({
            skills: [
              makeSkill({ name: 'outdated-one', modifiedLocally: false }),
              makeSkill({ name: 'outdated-two', modifiedLocally: false }),
              makeSkill({ name: 'broken-skill', modifiedLocally: false }),
            ],
          }),
        extra: (method, pathname) => {
          if (method === 'POST' && pathname === '/skills/check-updates') {
            checkRound += 1;
            if (checkRound === 1) {
              return ok({
                scope: 'user',
                targetDir: USER_TARGET,
                updates: [
                  {
                    name: 'outdated-one',
                    origin: 'github',
                    currentSha: FULL_SHA,
                    latestSha: NEXT_SHA,
                    hasUpdate: true,
                    modifiedLocally: false,
                  },
                  {
                    name: 'outdated-two',
                    origin: 'github',
                    currentSha: FULL_SHA,
                    latestSha: FULL_SHA,
                    hasUpdate: false,
                    modifiedLocally: false,
                  },
                  {
                    name: 'broken-skill',
                    origin: 'github',
                    currentSha: FULL_SHA,
                    latestSha: null,
                    hasUpdate: false,
                    modifiedLocally: false,
                    checkError: 'fetch-failed',
                  },
                ],
              } satisfies CheckUpdatesResponse);
            }
            if (checkRound === 2) {
              return ok({
                scope: 'user',
                targetDir: USER_TARGET,
                updates: [
                  {
                    name: 'outdated-one',
                    origin: 'github',
                    currentSha: FULL_SHA,
                    latestSha: NEXT_SHA,
                    hasUpdate: true,
                    modifiedLocally: false,
                  },
                  {
                    name: 'outdated-two',
                    origin: 'github',
                    currentSha: FULL_SHA,
                    latestSha: NEXT_SHA,
                    hasUpdate: true,
                    modifiedLocally: false,
                  },
                  {
                    name: 'broken-skill',
                    origin: 'github',
                    currentSha: FULL_SHA,
                    latestSha: null,
                    hasUpdate: false,
                    modifiedLocally: false,
                    checkError: 'fetch-failed',
                  },
                ],
              } satisfies CheckUpdatesResponse);
            }
            return ok({
              scope: 'user',
              targetDir: USER_TARGET,
              updates: [
                {
                  name: 'outdated-one',
                  origin: 'github',
                  currentSha: FULL_SHA,
                  latestSha: null,
                  hasUpdate: false,
                  modifiedLocally: false,
                  checkError: 'Git timed out',
                },
                {
                  name: 'broken-skill',
                  origin: 'github',
                  currentSha: FULL_SHA,
                  latestSha: null,
                  hasUpdate: false,
                  modifiedLocally: false,
                  checkError: 'fetch-failed',
                },
              ],
            } satisfies CheckUpdatesResponse);
          }
          return null;
        },
        until: (text) =>
          text.includes('/outdated-one') && text.includes('/outdated-two') && text.includes('/broken-skill'),
      });

      const skillsSection = byRole(shown.container, 'region', SKILLS.section.title)!;
      await click(buttonNamed(skillsSection, SKILLS.section.checkUpdates));

      const outdatedOneRow = skillRowFor(shown.container, 'outdated-one');
      const outdatedTwoRow = skillRowFor(shown.container, 'outdated-two');
      const brokenRow = skillRowFor(shown.container, 'broken-skill');
      await waitFor(
        () =>
          byRole(outdatedOneRow, 'button', SKILLS.list.updateButton) !== null &&
          (brokenRow.textContent ?? '').includes(SKILLS.list.checkErrorBadge),
      );
      await waitFor(() => warningSpy.mock.calls.length === 1);

      expect(outdatedOneRow.textContent).toContain(SKILLS.status.update);
      expect(outdatedOneRow.textContent).not.toContain(SKILLS.list.checkErrorBadge);
      expect(byRole(outdatedTwoRow, 'button', SKILLS.list.updateButton)).toBeNull();
      expect(outdatedTwoRow.textContent).not.toContain(SKILLS.list.checkErrorBadge);
      expect(byRole(brokenRow, 'button', SKILLS.list.updateButton)).toBeNull();

      const expectedTooltip = SKILLS.refusals['fetch-failed'];
      const brokenBadge = brokenRow.querySelector(`[title="${expectedTooltip}"]`);
      expect(brokenBadge).not.toBeNull();
      expect(brokenBadge?.textContent).toContain(SKILLS.list.checkErrorBadge);

      expect(warningSpy).toHaveBeenLastCalledWith('1 skill update available; could not check 1.');
      expect(infoSpy).not.toHaveBeenCalled();
      expect(successSpy).not.toHaveBeenCalled();
      expect(errorSpy).not.toHaveBeenCalled();

      // Round 2: 2 updates + 1 failed shows plural partial warning toast.
      await click(buttonNamed(skillsSection, SKILLS.section.checkUpdates));
      await waitFor(() => warningSpy.mock.calls.length === 2);
      await waitFor(() => byRole(outdatedTwoRow, 'button', SKILLS.list.updateButton) !== null);
      expect(warningSpy).toHaveBeenLastCalledWith('2 skill updates available; could not check 1.');

      // Round 3: 0 updates + 2 failed shows plural failure warning toast and clears stale Update buttons.
      await click(buttonNamed(skillsSection, SKILLS.section.checkUpdates));
      await waitFor(() => warningSpy.mock.calls.length === 3);
      await waitFor(() => (outdatedOneRow.textContent ?? '').includes(SKILLS.list.checkErrorBadge));
      expect(byRole(outdatedOneRow, 'button', SKILLS.list.updateButton)).toBeNull();
      expect(byRole(outdatedTwoRow, 'button', SKILLS.list.updateButton)).toBeNull();
      expect(warningSpy).toHaveBeenLastCalledWith('Could not check 2 skills for updates.');
      expect(infoSpy).not.toHaveBeenCalled();
    });

    it('matches updates and force-updates by managed folder dirName when SKILL.md frontmatter name collides with another skill', async () => {
      const successSpy = vi.spyOn(toast, 'success');
      const alphaSkill = makeSkill({
        name: 'beta',
        dirName: 'alpha',
        description: 'Alpha folder with edited frontmatter name',
        path: `${USER_TARGET}/alpha`,
        managed: true,
        modifiedLocally: true,
        provenance: {
          scope: 'user',
          targetRoot: HOME,
          name: 'alpha',
          source: {
            kind: 'git',
            raw: 'acme/alpha',
            url: 'https://github.com/acme/alpha.git',
            sha: FULL_SHA,
          },
          installedAt: Date.now() - 60_000,
          updatedAt: Date.now() - 60_000,
          files: { 'SKILL.md': 'aa' },
        },
      });
      const betaSkill = makeSkill({
        name: 'beta',
        dirName: 'beta',
        description: 'Actual beta skill',
        path: `${USER_TARGET}/beta`,
        managed: true,
        modifiedLocally: false,
        provenance: {
          scope: 'user',
          targetRoot: HOME,
          name: 'beta',
          source: {
            kind: 'git',
            raw: 'acme/beta',
            url: 'https://github.com/acme/beta.git',
            sha: NEXT_SHA,
          },
          installedAt: Date.now() - 60_000,
          updatedAt: Date.now() - 60_000,
          files: { 'SKILL.md': 'bb' },
        },
      });

      const updateBodies: Array<{ scope: string; name: string; dirName?: string; force?: boolean }> = [];

      const { page: shown, calls } = await mountCoding({
        userSkills: () => makeListResponse({ skills: [alphaSkill, betaSkill] }),
        extra: (method, pathname, query, call) => {
          if (method === 'POST' && pathname === '/skills/check-updates') {
            return ok({
              scope: 'user',
              targetDir: USER_TARGET,
              updates: [
                {
                  name: 'alpha',
                  origin: 'github',
                  currentSha: FULL_SHA,
                  latestSha: NEXT_SHA,
                  hasUpdate: true,
                  modifiedLocally: true,
                },
                {
                  name: 'beta',
                  origin: 'github',
                  currentSha: NEXT_SHA,
                  latestSha: NEXT_SHA,
                  hasUpdate: false,
                  modifiedLocally: false,
                },
              ],
            } satisfies CheckUpdatesResponse);
          }
          if (method === 'GET' && pathname === '/skills/detail') {
            const dirName = query.get('dirName');
            const target = dirName === 'alpha' ? alphaSkill : dirName === 'beta' ? betaSkill : undefined;
            if (target === undefined) return failure('E_NOT_FOUND', 'dirName mismatch');
            return ok({
              skill: target,
              markdown: `# ${target.name}\n\nLives in ${target.dirName}.`,
              truncated: false,
              files: [{ path: 'SKILL.md', bytes: 120, isScript: false }],
              provenance: target.provenance ?? null,
              canReveal: false,
            } satisfies SkillDetailResponse);
          }
          if (method === 'POST' && pathname === '/skills/update') {
            const body = call.body as { scope: string; name: string; dirName?: string; force?: boolean };
            updateBodies.push(body);
            return ok({
              name: body.name,
              previousSha: FULL_SHA,
              resolvedSha: NEXT_SHA,
              warnings: [],
            } satisfies UpdateSkillResponse);
          }
          return null;
        },
        until: (text) =>
          text.includes('Alpha folder with edited frontmatter name') && text.includes('Actual beta skill'),
      });

      const skillsSection = byRole(shown.container, 'region', SKILLS.section.title)!;
      const rows = [...skillsSection.querySelectorAll<HTMLLIElement>('ul > li')];
      expect(rows).toHaveLength(2);
      const alphaRow = rows.find((li) => (li.textContent ?? '').includes('Alpha folder with edited frontmatter name'))!;
      const betaRow = rows.find((li) => (li.textContent ?? '').includes('Actual beta skill'))!;

      // 1) Check updates attaches alpha's update ONLY to alphaRow (never betaRow).
      await click(buttonNamed(skillsSection, SKILLS.section.checkUpdates));
      await waitFor(() => byRole(alphaRow, 'button', SKILLS.list.updateButton) !== null);

      expect(alphaRow.textContent).toContain(SKILLS.status.update);
      expect(betaRow.textContent).not.toContain(SKILLS.status.update);
      expect(byRole(betaRow, 'button', SKILLS.list.updateButton)).toBeNull();

      // 2) Verify beta's drawer does NOT show alpha's update candidate.
      await click(byRole(betaRow, 'button', 'View details for /beta'));
      await waitFor(() => {
        const d = dialogContaining('Actual beta skill');
        return d !== null && (d.textContent ?? '').includes('Lives in beta.');
      });
      const betaDrawer = dialogContaining('Actual beta skill')!;
      expect(betaDrawer.textContent).toContain(SKILLS.status.upToDate);
      expect(betaDrawer.textContent).not.toContain(SKILLS.status.updateAvailable);
      await click(buttonNamed(betaDrawer, 'Close drawer'));
      await waitFor(() => dialogContaining('Actual beta skill') === null);

      // 3) Force-update from alphaRow sends name: 'alpha' and dirName: 'alpha' (never 'beta').
      await click(buttonNamed(alphaRow, SKILLS.list.updateButton));
      await waitFor(() => dialogContaining('Overwrite local edits to /alpha?') !== null);
      expect(dialogContaining('Overwrite local edits to /beta?')).toBeNull();
      expect(updateBodies).toEqual([]);

      const rowPopover = dialogContaining('Overwrite local edits to /alpha?')!;
      await click(buttonNamed(rowPopover, SKILLS.confirmUpdate.confirmLabel));
      await waitFor(() => updateBodies.length === 1);
      await waitFor(() => byRole(alphaRow, 'button', SKILLS.list.updateButton) === null);
      expect(updateBodies[0]).toEqual({ scope: 'user', name: 'alpha', dirName: 'alpha', force: true });
      expect(successSpy).toHaveBeenLastCalledWith('Updated /alpha');

      // 4) Re-check updates, open alpha's SkillDrawer, and force-update from inside the drawer.
      await click(buttonNamed(skillsSection, SKILLS.section.checkUpdates));
      await waitFor(() => byRole(alphaRow, 'button', SKILLS.list.updateButton) !== null);

      await click(byRole(alphaRow, 'button', 'View details for /beta'));
      await waitFor(() => {
        const d = dialogContaining('Alpha folder with edited frontmatter name');
        return d !== null && (d.textContent ?? '').includes('Lives in alpha.');
      });
      expect(
        calls.some((c) => c.method === 'GET' && c.path === '/api/skills/detail?scope=user&name=beta&dirName=alpha'),
      ).toBe(true);

      const alphaDrawer = dialogContaining('Alpha folder with edited frontmatter name')!;
      expect(alphaDrawer.textContent).toContain(SKILLS.status.updateAvailable);

      await click(buttonNamed(alphaDrawer, SKILLS.list.updateButton));
      await waitFor(() => dialogContaining('Overwrite local edits to /alpha?') !== null);
      expect(dialogContaining('Overwrite local edits to /beta?')).toBeNull();

      const drawerPopover = dialogContaining('Overwrite local edits to /alpha?')!;
      await click(buttonNamed(drawerPopover, SKILLS.confirmUpdate.confirmLabel));
      await waitFor(() => updateBodies.length === 2);
      await waitFor(() => byRole(alphaRow, 'button', SKILLS.list.updateButton) === null);

      expect(updateBodies).toEqual([
        { scope: 'user', name: 'alpha', dirName: 'alpha', force: true },
        { scope: 'user', name: 'alpha', dirName: 'alpha', force: true },
      ]);
      expect(successSpy).toHaveBeenLastCalledWith('Updated /alpha');
    });
  });

  describe('6. Marketplaces management', () => {
    it('adds a marketplace via local folder (pickFolder("skill")) and via repo slug via POST /api/skills/marketplaces', async () => {
      const localMktDir = `${HOME}/dev/local-marketplace`;
      const folderRequests = stubFolderPicker(() => localMktDir);
      let state = makeMarketplaces([], []);

      const { page: shown, calls } = await mountCoding({
        userSkills: () => makeListResponse({ skills: [] }),
        marketplaces: () => state,
        extra: (method, pathname, _query, call) => {
          if (method === 'POST' && pathname === '/skills/marketplaces') {
            const { source } = call.body as { source: string };
            const nextSource: MarketplaceSourceInfo = source.startsWith('/')
              ? { name: 'local-mkt', kind: 'local', path: source, entryCount: 1, installedPluginCount: 0 }
              : {
                  name: 'acme-mkt',
                  kind: 'git',
                  url: `https://github.com/${source}`,
                  entryCount: 4,
                  installedPluginCount: 0,
                };
            state = makeMarketplaces([...state.sources, nextSource], state.entries);
            return ok(state);
          }
          return null;
        },
        until: (text) => text.includes(SKILLS.marketplaces.emptyTitle),
      });

      const section = byRole(shown.container, 'region', SKILLS.marketplaces.title)!;

      // 1) Add local folder marketplace using `Choose folder…` (`purpose: 'skill'`).
      await click(buttonNamed(section, SKILLS.marketplaces.addButton));
      await waitFor(() => dialogContaining(SKILLS.marketplaces.addDialogTitle) !== null);
      const addDlg1 = dialogContaining(SKILLS.marketplaces.addDialogTitle)!;

      await click(buttonNamed(addDlg1, SKILLS.marketplaces.addChooseFolder));
      await waitFor(
        () => (byLabel(addDlg1, SKILLS.marketplaces.addInputLabel) as HTMLInputElement).value === localMktDir,
      );
      expect(folderRequests).toEqual([{ type: PICK_FOLDER_MESSAGE, requestId: expect.any(String), purpose: 'skill' }]);

      await click(buttonNamed(addDlg1, SKILLS.marketplaces.addConfirm));
      await waitFor(() => dialogContaining(SKILLS.marketplaces.addDialogTitle) === null);
      await waitFor(() => shown.text().includes('local-mkt'));

      // 2) Add git repo marketplace by typing `acme/marketplace`.
      await click(buttonNamed(section, SKILLS.marketplaces.addButton));
      await waitFor(() => dialogContaining(SKILLS.marketplaces.addDialogTitle) !== null);
      const addDlg2 = dialogContaining(SKILLS.marketplaces.addDialogTitle)!;
      await typeInto(byLabel(addDlg2, SKILLS.marketplaces.addInputLabel) as HTMLInputElement, 'acme/marketplace');
      await click(buttonNamed(addDlg2, SKILLS.marketplaces.addConfirm));
      await waitFor(() => dialogContaining(SKILLS.marketplaces.addDialogTitle) === null);
      await waitFor(() => shown.text().includes('acme-mkt'));

      const postBodies = calls
        .filter((c) => c.method === 'POST' && c.path === '/api/skills/marketplaces')
        .map((c) => c.body);
      expect(postBodies).toEqual([{ source: localMktDir }, { source: 'acme/marketplace' }]);
    });

    it('Browse opens InstallSkillDialog pre-filtered to that marketplace, Refresh calls POST .../refresh, and Remove calls DELETE .../:name', async () => {
      let mktState = makeMarketplaces(
        [
          {
            name: 'official',
            kind: 'git',
            url: 'https://github.com/acme/official',
            syncedAt: Date.now() - 60_000,
            entryCount: 1,
            installedPluginCount: 2,
          },
          {
            name: 'community',
            kind: 'git',
            url: 'https://github.com/acme/community',
            entryCount: 1,
            installedPluginCount: 0,
          },
        ],
        [
          {
            marketplace: 'official',
            name: 'official-plugin',
            description: 'From official',
            sourceKind: 'local',
            skillCount: 1,
            hasHooks: false,
            hasMcp: false,
            noSkillsKnown: false,
          },
          {
            marketplace: 'community',
            name: 'community-plugin',
            description: 'From community',
            sourceKind: 'local',
            skillCount: 1,
            hasHooks: false,
            hasMcp: false,
            noSkillsKnown: false,
          },
        ],
      );

      const { page: shown, calls } = await mountCoding({
        userSkills: () => makeListResponse({ skills: [] }),
        marketplaces: () => mktState,
        extra: (method, pathname) => {
          if (method === 'POST' && pathname === '/skills/marketplaces/official/refresh') {
            mktState = makeMarketplaces(
              mktState.sources.map((s) => (s.name === 'official' ? { ...s, entryCount: 5 } : s)),
              mktState.entries,
            );
            return ok(mktState);
          }
          if (method === 'DELETE' && pathname === '/skills/marketplaces/official') {
            mktState = makeMarketplaces(
              mktState.sources.filter((s) => s.name !== 'official'),
              mktState.entries.filter((e) => e.marketplace !== 'official'),
            );
            return ok(mktState);
          }
          return null;
        },
        until: (text) => text.includes('official') && text.includes('community'),
      });

      // Browse on `community` opens InstallSkillDialog on the Marketplace tab filtered to `community`.
      const communityRow = marketplaceRowFor(shown.container, 'community');
      await click(buttonNamed(communityRow, SKILLS.marketplaces.browseButton));
      await waitFor(() => dialogContaining(SKILLS.install.titleStep1) !== null);

      const installDlg = dialogContaining(SKILLS.install.titleStep1)!;
      const mktTab = byRole(installDlg, 'tab', SKILLS.install.tabs.marketplace);
      expect(mktTab?.getAttribute('aria-selected')).toBe('true');
      expect(installDlg.textContent).toContain('community-plugin');
      expect(installDlg.textContent).not.toContain('official-plugin');

      await click(buttonNamed(installDlg, 'Close dialog'));
      await waitFor(() => dialogContaining(SKILLS.install.titleStep1) === null);

      // Refresh on `official` calls POST /api/skills/marketplaces/official/refresh and updates entry count.
      const officialRow = marketplaceRowFor(shown.container, 'official');
      await click(buttonNamed(officialRow, 'Refresh official'));
      await waitFor(() => (marketplaceRowFor(shown.container, 'official').textContent ?? '').includes('5 plugins'));
      expect(calls.some((c) => c.method === 'POST' && c.path === '/api/skills/marketplaces/official/refresh')).toBe(
        true,
      );

      // Remove on `official` opens ConfirmPopover with installed-plugins notice and calls DELETE /api/skills/marketplaces/official.
      await click(buttonNamed(marketplaceRowFor(shown.container, 'official'), SKILLS.marketplaces.removeButton));
      await waitFor(() => dialogContaining('Remove official?') !== null);
      const removePopover = dialogContaining('Remove official?')!;
      expect(removePopover.textContent).toContain(
        '2 CLI-installed plugin(s) from this marketplace will also be removed.',
      );

      await click(buttonNamed(removePopover, SKILLS.marketplaces.confirmRemoveLabel));
      await waitFor(() => !shown.text().includes('https://github.com/acme/official'));
      expect(calls.some((c) => c.method === 'DELETE' && c.path === '/api/skills/marketplaces/official')).toBe(true);
      expect(shown.text()).toContain('community');
    });

    it('shows the unknown-plugins warning notice when installedPluginCount is null', async () => {
      let mktState = makeMarketplaces(
        [
          {
            name: 'uncertain-mkt',
            kind: 'git',
            url: 'https://github.com/acme/uncertain-mkt',
            entryCount: 1,
            installedPluginCount: null,
          },
        ],
        [],
      );

      const { page: shown, calls } = await mountCoding({
        userSkills: () => makeListResponse({ skills: [] }),
        marketplaces: () => mktState,
        extra: (method, pathname) => {
          if (method === 'DELETE' && pathname === '/skills/marketplaces/uncertain-mkt') {
            mktState = makeMarketplaces([], []);
            return ok(mktState);
          }
          return null;
        },
        until: (text) => text.includes('uncertain-mkt'),
      });

      const row = marketplaceRowFor(shown.container, 'uncertain-mkt');
      await click(buttonNamed(row, SKILLS.marketplaces.removeButton));
      await waitFor(() => dialogContaining('Remove uncertain-mkt?') !== null);
      const removePopover = dialogContaining('Remove uncertain-mkt?')!;
      expect(removePopover.textContent).toContain(SKILLS.marketplaces.removePluginsUnknown);
      expect(removePopover.textContent).toContain('Could not check installed CLI plugins');

      await click(buttonNamed(removePopover, SKILLS.marketplaces.confirmRemoveLabel));
      await waitFor(() => !shown.text().includes('https://github.com/acme/uncertain-mkt'));
      expect(calls.some((c) => c.method === 'DELETE' && c.path === '/api/skills/marketplaces/uncertain-mkt')).toBe(
        true,
      );
    });

    it('disables marketplace actions and explains why when agentAvailable is false', async () => {
      const { page: shown } = await mountCoding({
        userSkills: () => makeListResponse({ skills: [] }),
        marketplaces: () => makeMarketplaces([], [], false),
        until: (text) => text.includes(SKILLS.marketplaces.agentUnavailable),
      });

      const section = byRole(shown.container, 'region', SKILLS.marketplaces.title)!;
      expect(buttonNamed(section, SKILLS.marketplaces.addButton).disabled).toBe(true);
      expect(section.textContent).toContain(SKILLS.marketplaces.agentUnavailable);
    });

    it('closes an open SkillDrawer and Remove confirmation on Remote Control host switch without deleting on the new host', async () => {
      const host1Skill = makeSkill({
        name: 'shared-name',
        dirName: 'shared-name',
        description: 'Host 1 copy',
      });
      const host2Skill = makeSkill({
        name: 'shared-name',
        dirName: 'shared-name',
        description: 'Host 2 copy',
      });

      const { page: shown } = await mountCoding({
        userSkills: () => makeListResponse({ skills: [host1Skill] }),
        extra: (method, pathname) => {
          if (method === 'GET' && pathname === '/skills/detail') {
            return ok({
              skill: host1Skill,
              markdown: '# Host 1 skill',
              truncated: false,
              files: [{ path: 'SKILL.md', bytes: 14, isScript: false }],
              provenance: null,
              canReveal: false,
            } satisfies SkillDetailResponse);
          }
          return null;
        },
        until: (text) => text.includes('Host 1 copy'),
      });

      // Open SkillDrawer and its Remove ConfirmPopover on Host 1.
      const trigger = shown.container.querySelector(
        'button[aria-label="View details for /shared-name"]',
      ) as HTMLButtonElement;
      expect(trigger).not.toBeNull();
      await click(trigger);
      await waitFor(() => dialogContaining('Host 1 skill') !== null);
      const drawer = dialogContaining('Host 1 skill')!;
      await click(buttonNamed(drawer, SKILLS.list.removeButton));
      await waitFor(() => dialogContaining('Remove /shared-name?') !== null);

      // Switch to Host 2 (new RPC connection generation).
      let host2Server!: SkillsHarness;
      await act(async () => {
        host2Server = startSkillsServer(async (call) => {
          const method = call.method.toUpperCase();
          const { pathname } = splitPath(call.path);
          if (method === 'GET' && pathname === '/health') {
            return ok({ status: 'ok', modelsDir: '', tracesDir: '', runtimeDir: '', homeDir: HOME });
          }
          if (method === 'GET' && pathname === '/chat/work/settings') {
            return ok({ claudeCode: true, defaultPermissionMode: 'ask' });
          }
          if (method === 'GET' && pathname === '/chat/conversations') {
            return ok({ conversations: [] });
          }
          if (method === 'GET' && pathname === '/skills') {
            return ok(makeListResponse({ skills: [host2Skill] }));
          }
          if (method === 'GET' && pathname === '/skills/marketplaces') {
            return ok(makeMarketplaces());
          }
          return failure('E_NOT_FOUND', `unexpected ${method} ${pathname}`);
        });
      });
      onTestFinished(async () => {
        await host2Server.stop();
      });

      // Drawer and confirmation must close and Host 2's skills load with zero DELETE calls sent to Host 2.
      await waitFor(() => shown.text().includes('Host 2 copy'));
      expect(dialogContaining('Remove /shared-name?')).toBeNull();
      expect(dialogContaining('Host 1 skill')).toBeNull();
      expect(host2Server.calls.some((c) => c.method === 'DELETE' && c.path.includes('/skills'))).toBe(false);
    });
  });
});
