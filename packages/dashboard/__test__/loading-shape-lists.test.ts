/**
 * @vitest-environment happy-dom
 */

/**
 * Shape guards for the LOADING tree of the Models and Sessions list pages.
 *
 * The page used to answer `loading` with a bare stack of grey bars and then
 * swap in a `<Table>` that carries a `<TableHeader>` the bars never reserved:
 * the header appeared out of nowhere, pushed every row down by its own height,
 * and the column grid re-solved underneath. That reads as a flash of movement on
 * every navigation, and no assertion in `pages.test.ts` could see it — every
 * test there waits for the loaded tree precisely so it never reads a skeleton.
 *
 * So these tests read the tree the others skip. `renderPage` commits the first
 * render before any reply can reach it, so the page it hands back for a `() =>
 * true` condition is the loading one; the page is then walked forward on the
 * same root and the two trees compared.
 *
 * happy-dom performs no layout — `getBoundingClientRect()` answers 0 for
 * everything — so a pixel assertion here would be worth nothing. Structure is
 * what these check: the same column headers, the same cells per row, the same
 * panels. That is what a box you cannot measure is made of.
 *
 * `happy-dom` is scoped to this file by the docblock above; the repo default
 * environment stays `node`.
 */

import type {
  CatalogItem,
  CatalogResponse,
  DownloadsResponse,
  LocalModel,
  ModelsResponse,
  SessionListResponse,
  SessionRow,
} from '@/lib/types';
import Models from '@/pages/models';
import Sessions from '@/pages/sessions';
import { act, createElement, type ReactElement } from 'react';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, describe, expect, it } from 'vite-plus/test';

import { allByRole, byRole, deferred, renderPage, type RenderedPage, stubApi } from './render.js';

let mounted: RenderedPage | undefined;
let restoreApi: (() => void) | undefined;

afterEach(() => {
  mounted?.unmount();
  mounted = undefined;
  restoreApi?.();
  restoreApi = undefined;
});

/** How long {@link walkToLoaded} waits before failing with what it did render. */
const SETTLE_TIMEOUT_MS = 2_000;

/**
 * Drive an already-mounted page forward until `loadedWhen` appears in its text.
 *
 * `renderPage` hands back exactly one tree and these tests need two, so the
 * first comes from the mount itself and the walk to the second happens here, on
 * the same root — the container is mutated in place, which is why every
 * comparison below is taken as plain strings and counts rather than as node
 * references that would silently follow the DOM forward.
 */
async function walkToLoaded(page: RenderedPage, loadedWhen: (text: string) => boolean): Promise<void> {
  const deadline = Date.now() + SETTLE_TIMEOUT_MS;
  while (!loadedWhen(page.text())) {
    if (Date.now() > deadline) {
      throw new Error(`page did not reach its loaded state.\nLast rendered text: ${page.text() || '(empty)'}`);
    }
    // A macrotask turn: the stub answers over a real MessagePort, so the reply
    // lands on the task queue and a microtask drain alone would spin forever.
    await act(async () => {
      await new Promise((resolve) => {
        setTimeout(resolve, 0);
      });
    });
  }
}

/**
 * Mount `element` against `routes` and take a shape snapshot either side of the
 * response.
 *
 * The `() => true` settle condition is deliberate, and the one place in the
 * suite where `renderPage`'s "name a string only the loaded page renders" rule
 * is inverted on purpose: the tree wanted here is the one committed BEFORE the
 * reply, and no positive string can name it (a skeleton renders no text at all).
 * What replaces that safety is the caller's own check that the snapshot really
 * is a loading one — {@link ShapeSnapshot.skeletons} is asserted non-zero by
 * every test below, so a mount that had already settled fails instead of quietly
 * comparing the loaded tree against itself.
 */
async function shapesAcrossLoad(
  element: ReactElement,
  routes: Record<string, unknown>,
  loadedWhen: (text: string) => boolean,
): Promise<{ loading: ShapeSnapshot; loaded: ShapeSnapshot }> {
  restoreApi = stubApi(routes);
  mounted = await renderPage(element, () => true);
  const loading = shapeOf(mounted.container);
  await walkToLoaded(mounted, loadedWhen);
  return { loading, loaded: shapeOf(mounted.container) };
}

/** Everything about a rendered list that survives having no layout engine. */
interface ShapeSnapshot {
  /** Column header texts, in document order — `''` for an unlabelled column. */
  heads: string[];
  /** Cells per body row: one entry per row, so a short row is visible. */
  rowWidths: number[];
  /** Placeholders per body cell, row by row. */
  cellPlaceholders: number[][];
  /** The table's `aria-busy`. */
  busy: string | null;
  /** Panels inside the recommended-models section; `-1` when the section is absent. */
  catalogCards: number;
  /** Placeholders on the page — zero means this is not a loading tree. */
  skeletons: number;
}

function shapeOf(container: HTMLElement): ShapeSnapshot {
  const rows = [...container.querySelectorAll('tbody tr')];
  return {
    heads: [...container.querySelectorAll('thead th')].map((th) => (th.textContent ?? '').trim()),
    rowWidths: rows.map((tr) => tr.querySelectorAll('td').length),
    cellPlaceholders: rows.map((tr) =>
      [...tr.querySelectorAll('td')].map((td) => td.querySelectorAll('[data-placeholder]').length),
    ),
    busy: container.querySelector('table')?.getAttribute('aria-busy') ?? null,
    catalogCards: catalogCardCount(container),
    skeletons: container.querySelectorAll('[data-placeholder]').length,
  };
}

/**
 * Panels in the recommended-models section. `-1` rather than `0` when the section is missing: two zeroes compare
 * equal, and a section that stopped rendering would then read as a match.
 */
function catalogCardCount(container: HTMLElement): number {
  const section = byRole(container, 'region', 'Recommended models');
  return section === null ? -1 : allByRole(section, 'region').length;
}

function localModel(overrides: Partial<LocalModel>): LocalModel {
  return {
    name: 'qwen3-8b',
    path: '/models/qwen3-8b',
    modelType: 'qwen3',
    quant: '4bit',
    contextWindow: 262_144,
    sizeBytes: 4_800_000_000,
    fileCount: 7,
    servedIds: [],
    located: null,
    link: false,
    ...overrides,
  };
}

/** A catalog entry of one build that is not on disk. */
function catalogItem(
  label: string,
  description: string,
  hfRepo: string,
  sizeGb: number,
  isDefault?: true,
): CatalogItem {
  return {
    label,
    description,
    ...(isDefault === undefined ? {} : { isDefault }),
    builds: [
      {
        id: 'UD-Q4_K_XL',
        hfRepo,
        sizeGb,
        source: 'GGUF',
        slug: hfRepo.slice(hfRepo.indexOf('/') + 1).toLowerCase(),
        installed: false,
        present: false,
        heldBy: null,
        blockedByForeignDir: false,
        blocker: null,
        localRevision: null,
        localAssetsRepo: null,
        localAssetsRevision: null,
        located: null,
        listed: false,
      },
    ],
  };
}

/** The three routes the Models page reads, with a two-model directory. */
function modelsRoutes(): Record<string, unknown> {
  const models: ModelsResponse = {
    models: [localModel({}), localModel({ name: 'gemma-4-12b', modelType: 'gemma4', quant: null })],
    warnings: [],
    dir: '/models',
  };
  // As served below 96 GiB: two chat entries, one of them the default, and a System One entry in its own section.
  const catalog: CatalogResponse = {
    items: [
      catalogItem('Qwen3.8-27B', 'Best tool use — recommended default', 'unsloth/Qwen3.8-27B-GGUF', 17.7, true),
      catalogItem('Inkling-2-Mini', 'Vision MoE, fast decode', 'unsloth/Inkling-2-Mini-GGUF', 18.7),
      {
        ...catalogItem('Clairic Flash (9B)', 'Structured extraction', 'Brooooooklyn/Clairic-Flash-GGUF', 7.6),
        category: 'systemone',
      },
    ],
  };
  const downloads: DownloadsResponse = { jobs: [] };
  return {
    '/models': models,
    '/host': { totalMemBytes: 64 * 1024 ** 3, diskFreeBytes: null },
    '/catalog': catalog,
    '/catalog/updates': { items: [] },
    '/downloads': downloads,
  };
}

const MODEL_HEADS = ['Model', 'Family', 'Quant', 'Context', 'Size', 'Activity (30 d)', 'Decode', 'Last used', ''];

describe('Models page — the loading tree holds the loaded page’s box', () => {
  function page(): ReactElement {
    return createElement(MemoryRouter, null, createElement(Models));
  }

  /**
   * The regression guard for the whole class. A header rendered by only one of
   * the two branches is 40px that appears the instant the request lands, and it
   * takes every row below it along.
   */
  it('renders the same column headers while loading as it does when loaded', async () => {
    const { loading, loaded } = await shapesAcrossLoad(page(), modelsRoutes(), (text) => text.includes('qwen3-8b'));
    expect(loading.skeletons).toBeGreaterThan(0);
    expect(loaded.heads).toEqual(MODEL_HEADS);
    expect(loading.heads).toEqual(loaded.heads);
  });

  it('gives every placeholder row the cells a real row has, one placeholder each, under a busy table', async () => {
    const { loading, loaded } = await shapesAcrossLoad(page(), modelsRoutes(), (text) => text.includes('qwen3-8b'));
    expect(loading.busy).toBe('true');
    expect(loaded.busy).not.toBe('true');
    expect(new Set(loaded.rowWidths)).toEqual(new Set([MODEL_HEADS.length]));
    expect(new Set(loading.rowWidths)).toEqual(new Set(loaded.rowWidths));
    expect(new Set(loading.cellPlaceholders.flat())).toEqual(new Set([1]));
  });

  it('builds the recommended-models placeholders out of the same panels', async () => {
    const { loading, loaded } = await shapesAcrossLoad(page(), modelsRoutes(), (text) =>
      text.includes('Clairic Flash (9B)'),
    );
    expect(loading.skeletons).toBeGreaterThan(0);
    expect(loaded.catalogCards).toBe(2);
    expect(loading.catalogCards).toBe(loaded.catalogCards);
  });

  it('marks the Local models panel busy with a Scanning models indicator until /models settles', async () => {
    const routes = modelsRoutes();
    const pendingModels = deferred(routes['/models']);
    restoreApi = stubApi({ ...routes, '/models': pendingModels.body });
    mounted = await renderPage(page(), (text) => text.includes('Scanning models'));
    const panel = byRole(mounted.container, 'region', 'Local models');
    expect(panel?.getAttribute('aria-busy')).toBe('true');
    expect(panel?.textContent).toContain('Scanning models');

    await act(async () => pendingModels.release());
    await walkToLoaded(mounted, (text) => text.includes('qwen3-8b'));
    expect(panel?.getAttribute('aria-busy')).toBeNull();
    expect(panel?.textContent).not.toContain('Scanning models');
  });
});

function sessionRow(overrides: Partial<SessionRow>): SessionRow {
  return {
    id: '019a0000-0000-7000-8000-000000000001',
    origin: 'agent',
    title: 'Refactor the planner',
    cwd: '/work/mlx-node',
    model: 'qwen3.8-27b',
    branch: 'main',
    createdAt: '2026-10-20T09:30:00.000Z',
    lastActiveAt: '2026-10-20T11:00:00.000Z',
    messageCount: 42,
    live: false,
    kind: null,
    parentId: null,
    subagentCount: 0,
    tokens: { input: 1_000, output: 2_000, cached: 0 },
    ...overrides,
  };
}

function sessionsRoutes(): Record<string, unknown> {
  const sessions: SessionListResponse = {
    sessions: [
      sessionRow({}),
      sessionRow({ id: '019a0000-0000-7000-8000-000000000002', title: 'Bump MLX', live: true, tokens: null }),
    ],
    total: 2,
    cwds: ['/work/mlx-node'],
  };
  return { '/sessions': sessions };
}

describe('Sessions page — the loading tree holds the loaded page’s box', () => {
  function page(): ReactElement {
    return createElement(MemoryRouter, null, createElement(Sessions));
  }

  it('renders the same column headers while loading as it does when loaded', async () => {
    const { loading, loaded } = await shapesAcrossLoad(page(), sessionsRoutes(), (text) =>
      text.includes('Refactor the planner'),
    );
    expect(loading.skeletons).toBeGreaterThan(0);
    expect(loaded.heads).toEqual(['Session', 'Directory', 'Model', 'Branch', 'Last active', 'Messages', 'Tokens', '']);
    expect(loading.heads).toEqual(loaded.heads);
  });

  it('gives every placeholder row the cells a real row has, one placeholder each, under a busy table', async () => {
    const { loading, loaded } = await shapesAcrossLoad(page(), sessionsRoutes(), (text) =>
      text.includes('Refactor the planner'),
    );
    expect(loading.busy).toBe('true');
    expect(loaded.busy).not.toBe('true');
    expect(new Set(loaded.rowWidths)).toEqual(new Set([8]));
    expect(new Set(loading.rowWidths)).toEqual(new Set(loaded.rowWidths));
    expect(new Set(loading.cellPlaceholders.flat())).toEqual(new Set([1]));
  });
});
