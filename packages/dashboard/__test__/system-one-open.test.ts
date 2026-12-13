/**
 * @vitest-environment happy-dom
 */

/**
 * "Open" on a System One card of the Models page: the link names the card's folder, and the System One page selects
 * the model in that folder and the mode of its kind.
 */

import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join } from 'node:path';

import { MediaDropzone } from '@/components/arc-x/media-dropzone/media-dropzone';
import { useHost } from '@/lib/host';
import { createBatchRow, DEFAULT_DECISION_POLICY, type MediaAttachment, requestedModel } from '@/lib/system-one';
import type {
  CatalogResponse,
  CatalogUpdatesResponse,
  ModelsResponse,
  SystemOneModelInfo,
  SystemOneState,
} from '@/lib/types';
import { useJson } from '@/lib/use-api';
import Models from '@/pages/models';
import { useModelDownloads } from '@/pages/models/use-model-downloads';
import SystemOne from '@/pages/system-one';
import { BatchView } from '@/pages/system-one/batch-view';
import { forgetKeptState } from '@/pages/system-one/kept-state';
import { systemOneModelBases } from '@/pages/system-one/model-options';
import { SystemOneModelsDrawer } from '@/pages/system-one/models-drawer';
import { act, createElement, type ReactNode, useState } from 'react';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, beforeEach, describe, expect, it } from 'vite-plus/test';

import { catalogWithState } from '../src/catalog.js';
import { DOWNLOAD_COMPLETE_MARKER, discoverLocalModels } from '../src/models.js';
import { ggufHeader } from './helpers/configless-gguf-fixtures.js';
import { byRole, deferred, renderPage, type RenderedPage, stubApi, waitFor } from './render.js';

let root: string;
let modelsDir: string;
let mounted: RenderedPage | undefined;
let restoreApi: (() => void) | undefined;

beforeEach(() => {
  root = mkdtempSync(join(tmpdir(), 'dash-system-one-open-'));
  modelsDir = join(root, 'models');
  mkdirSync(modelsDir);
});

afterEach(() => {
  mounted?.unmount();
  mounted = undefined;
  forgetKeptState();
  restoreApi?.();
  restoreApi = undefined;
  rmSync(root, { recursive: true, force: true });
});

const VALID_PNG_BASE64 =
  'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==';

const CLEF2_SIDECARS: Record<string, string> = {
  'config.json': JSON.stringify({
    model_type: 'qwen4_moe',
    text_config: { hidden_size: 2048 },
    vision_config: { hidden_size: 1152 },
  }),
  'mmproj-BF16.gguf': 'proj',
  'joint_head_config.json': '{}',
  'joint_head.safetensors': 'w',
  'tokenizer_config.json': '{}',
  'tiktoken.model': 'ranks',
  'preprocessor_config.json': '{}',
  'processor_config.json': '{}',
  'video_preprocessor_config.json': '{}',
};

const clef2Split = (folder: string, variant: string): SystemOneModelInfo => ({
  ...systemOneModel(join(modelsDir, folder, variant), `Clef-2-${variant}-00001-of-00002.gguf`, variant, 'clef'),
  id: `Clef-2-${variant}`,
  name: `Clef-2-${variant}`,
  supportsImages: true,
});

const clef2Mlx = (): SystemOneModelInfo => ({
  ...systemOneModel(modelsDir, 'clef-2.gguf', 'BF16', 'clef'),
  path: join(modelsDir, 'clef-2'),
  format: 'mlx',
  supportsImages: true,
});

const clef2Shards = (variant: string): Record<string, string> => ({
  [`${variant}/Clef-2-${variant}-00001-of-00002.gguf`]: 's1',
  [`${variant}/Clef-2-${variant}-00002-of-00002.gguf`]: 's2',
});

/** The System One models the core lists for the catalog folders: GGUF ids are file names. */
function systemOneModels(): SystemOneModelInfo[] {
  return [
    systemOneModel(join(modelsDir, 'clairic-flash-gguf'), 'Clairic-Flash-UD-Q4_K_XL.gguf', 'UD-Q4_K_XL', 'clairic'),
    systemOneModel(join(modelsDir, 'clairic-gguf'), 'Clairic-UD-Q4_K_XL.gguf', 'UD-Q4_K_XL', 'clairic'),
    clef2Split('clef-2-gguf-ud-q6_k', 'UD-Q6_K'),
    clef2Split('clef-2-gguf', 'UD-Q4_K_XL'),
    // A CLI folder with two builds of CLEF Flash.
    systemOneModel(join(modelsDir, 'clef-flash-gguf'), 'Clef-Flash-Q4_K_M.gguf', 'Q4_K_M', 'clef'),
    systemOneModel(join(modelsDir, 'clef-flash-gguf'), 'Clef-Flash-Q8_0.gguf', 'Q8_0', 'clef'),
    systemOneModel(join(modelsDir, 'clef-gguf-q4_k_m'), 'Clef-Q4_K_M.gguf', 'Q4_K_M', 'clef'),
  ];
}

function systemOneModel(
  folder: string,
  file: string,
  variant: string,
  modelType: 'clairic' | 'clef' = 'clef',
): SystemOneModelInfo {
  return {
    id: file.slice(0, -'.gguf'.length),
    name: file.slice(0, -'.gguf'.length),
    modelType,
    format: 'gguf',
    variant,
    supportsImages: modelType === 'clairic',
    contextWindow: modelType === 'clairic' ? 65536 : 16384,
    resident: false,
    path: join(folder, file),
  };
}

function routes(): Record<string, unknown> {
  const state: SystemOneState = { sidecarRunning: false, models: systemOneModels(), activeJobId: null, history: [] };
  return {
    '/systemone/state': state,
    '/models': { ...discoverLocalModels(modelsDir), dir: modelsDir },
    '/host': { totalMemBytes: 128 * 1024 ** 3, diskFreeBytes: null, platform: 'darwin' },
    '/catalog': { items: catalogWithState(modelsDir) },
    '/catalog/updates': { items: [] },
    '/downloads': { jobs: [] },
  };
}

/** The `href` of the Open link on the System One card of `slug`'s entry, as the Models page renders it. */
async function openLink(slug: string, chosen: string): Promise<string> {
  restoreApi = stubApi(routes());
  mounted = await renderPage(createElement(MemoryRouter, null, createElement(Models)), (text) =>
    text.includes('System One models'),
  );
  await waitFor(() => mounted!.container.querySelector(`#system-one-models [data-model="${slug}"]`) !== null, 3000);
  const card = mounted.container.querySelector<HTMLElement>(`#system-one-models [data-model="${slug}"]`)!;
  if (chosen !== slug) {
    click(card.querySelector<HTMLButtonElement>(`[data-value="${chosen}"]`));
    await waitFor(() => card.getAttribute('data-build') === chosen);
  }
  await waitFor(() => card.querySelector('a[href^="/system-one"]') !== null);
  const href = card.querySelector('a[href^="/system-one"]')!.getAttribute('href')!;
  mounted.unmount();
  mounted = undefined;
  restoreApi();
  restoreApi = undefined;
  return href;
}

/** The System One page opened at `href`: the pressed mode and the id of the model the picker shows. */
async function openAt(href: string): Promise<{ mode: string | null; model: string | null }> {
  restoreApi = stubApi(routes());
  mounted = await renderPage(
    createElement(MemoryRouter, { initialEntries: [href] }, createElement(SystemOne)),
    (text) => text.includes('Try an example'),
  );
  const picked = (): string | null =>
    mounted!.container.querySelector('button[aria-haspopup="menu"]')?.getAttribute('title') ?? null;
  await waitFor(() => picked() !== null);
  const mode = mounted.container
    .querySelector('[aria-label="System One mode"] [aria-pressed="true"]')
    ?.getAttribute('data-value');
  return { mode: mode ?? null, model: picked() };
}

function plant(folder: string, files: Record<string, Buffer | string>): void {
  mkdirSync(join(modelsDir, folder), { recursive: true });
  for (const [name, bytes] of Object.entries(files)) {
    const dest = join(modelsDir, folder, name);
    mkdirSync(dirname(dest), { recursive: true });
    writeFileSync(dest, bytes);
  }
}

const click = (el: HTMLElement | null | undefined): void => {
  act(() => el!.click());
};

const setTextarea = (el: HTMLTextAreaElement, value: string): void => {
  act(() => {
    Reflect.set(HTMLTextAreaElement.prototype, 'value', value, el);
    el.dispatchEvent(new Event('input', { bubbles: true }));
  });
};

const selectFile = (input: HTMLInputElement, name: string, type = 'image/png', body = 'bytes'): void => {
  Object.defineProperty(input, 'files', { value: [new File([body], name, { type })], configurable: true });
  act(() => void input.dispatchEvent(new Event('change', { bubbles: true })));
};

const sampleImage = (id: string, name: string): MediaAttachment => ({
  id,
  name,
  contentType: 'image/png',
  sizeBytes: 3,
  base64: 'AAAA',
  dataUrl: 'data:image/png;base64,AAAA',
  rotation: 0,
  kind: 'image',
});

const resetMount = (): void => {
  mounted?.unmount();
  mounted = undefined;
  restoreApi?.();
  restoreApi = undefined;
};

async function openSystemOne(opts: {
  model: string;
  models: SystemOneModelInfo[];
  history?: SystemOneState['history'];
  jsonView?: boolean;
}) {
  const calls: Array<{ method: string; path: string; body?: unknown }> = [];
  restoreApi = stubApi(
    {
      ...routes(),
      '/systemone/state': { sidecarRunning: true, models: opts.models, activeJobId: null, history: opts.history ?? [] },
      'POST /systemone/run': { jobId: 'job-1' },
    },
    { onCall: (c) => calls.push({ method: c.method, path: c.path, body: c.body }) },
  );
  mounted = await renderPage(
    createElement(MemoryRouter, { initialEntries: [`/system-one?model=${opts.model}`] }, createElement(SystemOne)),
    (t) => t.includes('Try an example'),
  );
  const rootEl = mounted.container;
  await waitFor(() => rootEl.querySelector('button[aria-haspopup="menu"]')?.getAttribute('title') === opts.model);
  const textarea = () => rootEl.querySelector<HTMLTextAreaElement>('textarea[aria-label="Raw JSON request payload"]')!;
  if (opts.jsonView) {
    click(rootEl.querySelector<HTMLButtonElement>('[aria-label="Answer view"] [data-value="request"]'));
    await waitFor(() => textarea() !== null);
  }
  return {
    rootEl,
    textarea,
    runCalls: () => calls.filter((c) => c.method === 'POST' && c.path.endsWith('/systemone/run')),
  };
}

const noop = (): void => {};
const BATCH_BASE = {
  mode: 'decide' as const,
  fields: [],
  clefQuestions: [],
  fieldWarnings: {},
  clefWarnings: {},
  policy: DEFAULT_DECISION_POLICY,
  onPolicyChange: noop,
  primaryColumn: '',
  onPrimaryColumnChange: noop,
  running: false,
  runningRowId: null,
  canRun: true,
  runTooltip: 'Run',
  onRunAll: noop,
  onRunRow: noop,
  onCancel: noop,
  onLoadSample: noop,
  onFieldsChange: noop,
  onClefQuestionsChange: noop,
};

async function renderBatchView(
  rows: ReturnType<typeof createBatchRow>[],
  supportsDecisionImages: boolean,
  ready: (t: string) => boolean,
): Promise<HTMLElement> {
  function Harness(): ReactNode {
    const [state, setState] = useState(rows);
    return createElement(BatchView, {
      ...BATCH_BASE,
      supportsDecisionImages,
      modelName: supportsDecisionImages ? 'clef-2' : 'Clef-Flash-Q8_0',
      rows: state,
      onRowsChange: setState,
    });
  }
  mounted = await renderPage(createElement(Harness), ready);
  return mounted.container;
}

describe('Open on a System One card', () => {
  // With no match the page keeps the first Clairic model in Extract.
  it.each<[string, string, string, string, string, 'extract' | 'decide']>([
    ['Clairic (27B)', 'clairic-gguf', 'clairic-gguf', 'UD-Q4_K_XL', 'Clairic-UD-Q4_K_XL', 'extract'],
    // The folder holds two builds: the card's build picks its file.
    ['CLEF Flash (9B)', 'clef-flash-gguf', 'clef-flash-gguf', 'Q8_0', 'Clef-Flash-Q8_0', 'decide'],
    ['Clef-2 (35B-A3B) UD-Q6_K', 'clef-2-gguf-ud-q6_k', 'clef-2-gguf-ud-q6_k', 'UD-Q6_K', 'Clef-2-UD-Q6_K', 'decide'],
    ['Clef-2 (35B-A3B) UD-Q4_K_XL', 'clef-2-gguf-ud-q6_k', 'clef-2-gguf', 'UD-Q4_K_XL', 'Clef-2-UD-Q4_K_XL', 'decide'],
    // The second build of a CLEF entry, in the folder with the suffix.
    ['CLEF (27B)', 'clef-gguf', 'clef-gguf-q4_k_m', 'Q4_K_M', 'Clef-Q4_K_M', 'decide'],
  ])('%s opens its model in its mode', async (_label, entrySlug, buildSlug, build, id, mode) => {
    plant('clairic-flash-gguf', { 'config.json': '{}', 'Clairic-Flash-UD-Q4_K_XL.gguf': 'w' });
    plant('clairic-gguf', { 'config.json': '{}', 'Clairic-UD-Q4_K_XL.gguf': 'w' });
    plant('clef-flash-gguf', {
      'Clef-Flash-Q4_K_M.gguf': ggufHeader('clef'),
      'Clef-Flash-Q8_0.gguf': ggufHeader('clef'),
    });
    plant('clef-gguf-q4_k_m', { 'Clef-Q4_K_M.gguf': ggufHeader('clef') });
    plant('clef-2-gguf-ud-q6_k', { ...CLEF2_SIDECARS, ...clef2Shards('UD-Q6_K') });
    plant('clef-2-gguf', { ...CLEF2_SIDECARS, ...clef2Shards('UD-Q4_K_XL') });
    const href = await openLink(entrySlug, buildSlug);
    expect(href).toBe(`/system-one?model=${buildSlug}&build=${build}`);
    expect(await openAt(href)).toEqual({ mode, model: id });
  });

  it('offers image inputs for Clef-2 in Single and Batch without offering PDFs', async () => {
    expect(await openAt('/system-one?model=clef-2-gguf-ud-q6_k&build=UD-Q6_K')).toEqual({
      mode: 'decide',
      model: 'Clef-2-UD-Q6_K',
    });
    const rootEl = mounted!.container;
    const accepted = 'image/png,image/jpeg,image/webp';
    expect(rootEl.querySelector('input[aria-label="Attach images"]')?.getAttribute('accept')).toBe(accepted);
    click(rootEl.querySelector<HTMLButtonElement>('[aria-label="Workspace mode"] [data-value="batch"]'));
    await waitFor(() => byRole(rootEl, 'button', 'Import') !== null);
    click(byRole(rootEl, 'button', 'Import'));
    const media = () => rootEl.querySelector('input[aria-label="Upload images as batch cases"]');
    await waitFor(() => media() !== null);
    expect(media()?.getAttribute('accept')).toBe(accepted);
  });

  it('matches a model id before a folder name, and a folder only with the build of its file', () => {
    const models = [
      systemOneModel('/m/Clef-Q4_K_M', 'A-model.gguf', 'Q4_K_M'),
      systemOneModel('/m/clef-gguf-q4_k_m', 'Clef-Q4_K_M.gguf', 'Q4_K_M'),
      systemOneModel('/m/clef-flash-gguf', 'Clef-Flash-BF16.gguf', 'BF16'),
      systemOneModel('/m/clef-flash-gguf', 'Clef-Flash-Q8_0.gguf', 'Q8_0'),
      { ...systemOneModel('/m', 'Clairic-Flash-4bit.gguf', '4bit', 'clairic'), path: '/m/clairic-flash' },
    ];
    const pick = (model: string, build: string | null): string | undefined => requestedModel(models, model, build)?.id;
    expect(pick('Clef-Q4_K_M', 'Q4_K_M')).toBe('Clef-Q4_K_M');
    expect(pick('Clef-Q4_K_M', null)).toBe('Clef-Q4_K_M');
    expect(pick('clef-flash-gguf', 'Q8_0')).toBe('Clef-Flash-Q8_0');
    expect(pick('clef-flash-gguf', 'BF16')).toBe('Clef-Flash-BF16');
    expect(pick('clef-flash-gguf', 'Q4_K_M')).toBeUndefined();
    expect(pick('clef-flash-gguf', null)).toBeUndefined();
    // A folder model's path is the folder.
    expect(pick('clairic-flash', '4bit')).toBe('Clairic-Flash-4bit');
  });
});

describe('the System One drawer while it loads', () => {
  function Drawer(): ReactNode {
    const models = useJson<ModelsResponse>('/models');
    const catalog = useJson<CatalogResponse>('/catalog');
    const host = useHost();
    const updates = useJson<CatalogUpdatesResponse>('/catalog/updates');
    const downloads = useModelDownloads(models, catalog, updates, host);
    // The drawer renders in a portal; the text in the container tells renderPage the tree mounted.
    return createElement(
      'div',
      null,
      'drawer harness',
      createElement(SystemOneModelsDrawer, { open: true, onOpenChange: () => {}, catalog, host, updates, downloads }),
    );
  }

  function placeholders(): number {
    return document.querySelectorAll('[aria-label="Loading recommended model"]').length;
  }

  it('shows one placeholder per System One entry once the catalog is there, then the entries in order', async () => {
    const held = deferred({ totalMemBytes: 128 * 1024 ** 3, diskFreeBytes: null, platform: 'darwin' });
    restoreApi = stubApi({ ...routes(), '/host': held.body });
    mounted = await renderPage(createElement(MemoryRouter, null, createElement(Drawer)), (text) =>
      text.includes('drawer harness'),
    );
    expect(document.body.textContent ?? '').toContain(
      'Download Clairic models for extraction and CLEF models for decisions to this Mac.',
    );
    await waitFor(() => placeholders() === 5);
    held.release();
    await waitFor(() => document.querySelectorAll('[data-model]').length === 5);
    expect([...document.querySelectorAll('[data-model]')].map((card) => card.getAttribute('data-model'))).toEqual([
      'clairic-flash-gguf',
      'clairic-gguf',
      'clef-flash-gguf',
      'clef-gguf',
      'clef-2-gguf-ud-q6_k',
    ]);
  });

  it('shows two placeholders before the catalog answers', async () => {
    const held = deferred({ items: catalogWithState(modelsDir) });
    restoreApi = stubApi({ ...routes(), '/catalog': held.body });
    mounted = await renderPage(createElement(MemoryRouter, null, createElement(Drawer)), (text) =>
      text.includes('drawer harness'),
    );
    expect(document.body.textContent ?? '').toContain(
      'Download Clairic models for extraction and CLEF models for decisions to this Mac.',
    );
    expect(placeholders()).toBe(2);
    held.release();
    await waitFor(() => document.querySelectorAll('[data-model]').length === 5);
  });
});

describe('systemOneModelBases catalog slug matching', () => {
  it('groups both GGUF Clef-2 builds with a local BF16 checkpoint and selects the requested variant', () => {
    const group = systemOneModelBases(
      [...systemOneModels(), clef2Mlx()],
      'Clef-2-UD-Q6_K',
      false,
      catalogWithState(modelsDir),
    ).find((b) => b.base === 'Clef-2');
    expect(group?.variants.map((v) => v.label)).toEqual(['BF16', 'UD-Q4_K_XL', 'UD-Q6_K']);
    expect(group?.facts).toContain('Vision');
    expect(group?.preselect).toBe('Clef-2-UD-Q6_K');
    expect(group?.recommended).toBe(true);
  });

  it('matches System One catalog metadata via parent and grandparent GGUF directory slugs from model.path', () => {
    const catalog = catalogWithState(modelsDir);
    const models: SystemOneModelInfo[] = [
      // 1-level GGUF folder slug (id/name do not match catalog label or slug).
      {
        id: 'alias-clef-q4',
        name: 'AliasOne',
        modelType: 'clef',
        format: 'gguf',
        variant: 'Q4_K_M',
        supportsImages: false,
        contextWindow: 16384,
        resident: false,
        path: '/models/clef-gguf-q4_k_m/alias-clef-q4.gguf',
      },
      // 2-level nested GGUF folder slug (Windows-style backslashes).
      {
        id: 'alias-clairic-split',
        name: 'AliasTwo',
        modelType: 'clairic',
        format: 'gguf',
        variant: 'UD-Q4_K_XL',
        supportsImages: true,
        contextWindow: 65536,
        resident: false,
        path: 'C:\\models\\clairic-gguf\\UD-Q4_K_XL\\alias-00001-of-00002.gguf',
      },
      // Non-catalog local model should remain non-recommended.
      {
        id: 'custom-local',
        name: 'CustomLocal',
        modelType: 'clef',
        format: 'gguf',
        variant: 'Q4_K_M',
        supportsImages: false,
        contextWindow: 16384,
        resident: false,
        path: '/models/custom-lab/custom-local.gguf',
      },
    ];

    const bases = systemOneModelBases(models, null, false, catalog);
    const byBase = new Map(bases.map((b) => [b.base, b]));

    expect(byBase.get('AliasOne')?.recommended).toBe(true);
    expect(byBase.get('AliasOne')?.note).toBeTruthy();
    expect(byBase.get('AliasTwo')?.recommended).toBe(true);
    expect(byBase.get('AliasTwo')?.note).toBeTruthy();
    expect(byBase.get('CustomLocal')?.recommended).toBeUndefined();
    expect(byBase.get('CustomLocal')?.note).toBeUndefined();
  });
});

describe('lacksNamedFile hides Open on Models card and Open in System One in ModelDrawer', () => {
  it('hides Open and Open in System One when Clef-2 lacks tiktoken.model and restores them once repaired', async () => {
    const slug = 'clef-2-gguf-ud-q6_k';
    const { 'tiktoken.model': _omitted, ...withoutTiktoken } = CLEF2_SIDECARS;
    const files: Record<string, string> = { ...withoutTiktoken, ...clef2Shards('UD-Q6_K') };
    plant(slug, {
      ...files,
      [DOWNLOAD_COMPLETE_MARKER]: JSON.stringify({
        repo: 'Brooooooklyn/Clef-2-GGUF',
        revision: 'a'.repeat(40),
        files: Object.keys(files),
        scope: 'full',
        completedAt: '2026-01-01T00:00:00.000Z',
      }),
    });
    const mountModels = async (entry: string): Promise<HTMLElement> => {
      restoreApi = stubApi({
        ...routes(),
        '/metrics/summary': { totals: { turns: 0, ok: 0, error: 0, cancelled: 0 }, byModel: [], latency: null },
        '/metrics/timeseries': { points: [] },
        '/metrics/speculative': { models: [] },
        '/metrics/turns': { rows: [] },
      });
      mounted = await renderPage(createElement(MemoryRouter, { initialEntries: [entry] }, createElement(Models)), (t) =>
        t.includes('System One models'),
      );
      return mounted.container;
    };

    const page1 = await mountModels('/models');
    const cardSel = `#system-one-models [data-model="${slug}"]`;
    await waitFor(() => page1.querySelector(cardSel) !== null, 3000);
    const card = page1.querySelector<HTMLElement>(cardSel)!;
    await waitFor(() => byRole(card, 'button', 'Update') !== null);
    expect(card.querySelector('a[href^="/system-one"]')).toBeNull();
    click(card.querySelector<HTMLAnchorElement>(`a[href="/models?focus=${slug}"]`));
    await waitFor(() => document.body.textContent?.includes('On disk') === true);
    expect(byRole(document.body, 'button', 'Open in System One')).toBeNull();
    resetMount();

    writeFileSync(join(modelsDir, slug, 'tiktoken.model'), 'ranks');
    const page2 = await mountModels(`/models?focus=${slug}`);
    await waitFor(() => page2.querySelector(`${cardSel} a[href^="/system-one"]`) !== null, 3000);
    await waitFor(() => byRole(document.body, 'button', 'Open in System One') !== null);
  });
});

describe('Decide JSON view + text-only model guard and PDF filtering', () => {
  it('blocks text-only images, ignores PDFs, preserves decisionImages on text edits, and handles Remove images for invalid and typed JSON', async () => {
    const { rootEl, textarea, runCalls } = await openSystemOne({
      model: 'Clef-Flash-Q8_0',
      models: [systemOneModel(join(modelsDir, 'clef-flash-gguf'), 'Clef-Flash-Q8_0.gguf', 'Q8_0'), clef2Mlx()],
      jsonView: true,
    });
    const text = () => rootEl.textContent ?? '';
    const expectBlocked = async () => {
      click(byRole(rootEl, 'button', 'Run'));
      await new Promise((r) => setTimeout(r, 25));
      expect(runCalls()).toEqual([]);
    };

    // 1. Image + PDF: PDF ignored, image shows warning and blocks Run; text-only edit preserves decisionImages.
    setTextarea(
      textarea(),
      JSON.stringify({
        state: 'Inspect this',
        questions: { ok: { type: 'noul' } },
        images: [{ content_type: 'image/png', base64: 'AAAA' }],
        documents: [{ content_type: 'application/pdf', base64: 'JVBERi0=' }],
      }),
    );
    await waitFor(() => text().includes('Images require Clef-2'));
    await expectBlocked();
    setTextarea(textarea(), JSON.stringify({ state: 'Edited text only', questions: { ok: { type: 'noul' } } }));
    await waitFor(() => textarea().value.includes('Edited text only'));
    expect(text()).toContain('Images require Clef-2');

    // 2. Syntax error keeps warning; Remove images clears decisionImages without destroying invalid JSON.
    const broken = '{"state": "work in progress", "questions": { "severity": { "criteria": [0, 1, 2]';
    setTextarea(textarea(), broken);
    await waitFor(() => text().includes('Invalid JSON:'));
    expect(text()).toContain('Images require Clef-2');
    click(byRole(rootEl, 'button', 'Remove images'));
    await waitFor(() => !text().includes('Images require Clef-2'));
    expect(textarea().value).toBe(broken);
    expect(text()).toContain('Invalid JSON:');
    await expectBlocked();

    // 3. Valid typed JSON with image: Remove images strips only `images`, keeps numeric criteria, and unblocks Run.
    const typed = {
      state: { ticket_id: 42, urgent: true },
      questions: {
        severity: { type: 'score', criteria: [0, 1, 2] },
        escalate: { type: 'noul', criteria: { true: true, false: false } },
      },
    };
    setTextarea(textarea(), JSON.stringify({ ...typed, images: ['data:image/png;base64,AAAA'] }, null, 2));
    await waitFor(() => text().includes('Images require Clef-2'));
    click(byRole(rootEl, 'button', 'Remove images'));
    await waitFor(() => !text().includes('Images require Clef-2'));
    const afterRemove = JSON.parse(textarea().value) as Record<string, unknown>;
    expect(Object.hasOwn(afterRemove, 'images')).toBe(false);
    expect(afterRemove).toEqual(typed);
    expect(
      (afterRemove.questions as Record<string, { criteria: unknown[] }>).severity!.criteria.every(
        (v) => typeof v === 'number',
      ),
    ).toBe(true);
    click(byRole(rootEl, 'button', 'Run'));
    await waitFor(() => runCalls().length === 1);
    expect(runCalls()[0]!.body).toEqual({ model: 'Clef-Flash-Q8_0', payload: typed, mode: 'decide' });
  });

  it('preserves uppercase data URI images across JSON -> Visual switch and submits identical base64 bytes on Clef-2', async () => {
    const { rootEl, textarea, runCalls } = await openSystemOne({
      model: 'clef-2',
      models: [clef2Mlx()],
      jsonView: true,
    });
    const req = { state: 'Inspect attached screenshot', questions: { approved: { type: 'noul' } } };
    setTextarea(textarea(), JSON.stringify({ ...req, images: [`DATA:IMAGE/PNG;BASE64,${VALID_PNG_BASE64}`] }));
    await waitFor(() => textarea().value.includes('DATA:IMAGE/PNG;BASE64,'));
    click(rootEl.querySelector<HTMLButtonElement>('[aria-label="Answer view"] [data-value="fields"]'));
    await waitFor(() => rootEl.querySelector('img[src^="data:image/png;base64,"]') !== null);
    expect(rootEl.querySelector('img[src^="data:image/png;base64,"]')?.getAttribute('src')).toBe(
      `data:image/png;base64,${VALID_PNG_BASE64}`,
    );
    click(byRole(rootEl, 'button', 'Run'));
    await waitFor(() => runCalls().length === 1);
    expect(runCalls()[0]!.body).toEqual({
      model: 'clef-2',
      payload: { ...req, images: [{ content_type: 'image/png', base64: VALID_PNG_BASE64 }] },
      mode: 'decide',
    });
  });
});

describe('BatchView Decide text-only image recovery and Decide error copy', () => {
  it('shows warning banner with removable inspector chips, bulk Remove images, and image-only upload error copy', async () => {
    const rootEl = await renderBatchView(
      [
        createBatchRow({
          label: 'Image Case',
          stateText: 'Check receipt',
          attachments: [sampleImage('a1', 'receipt.png')],
        }),
        createBatchRow({ label: 'Case B', stateText: 'b', attachments: [sampleImage('b1', 'b.png')] }),
      ],
      false,
      (t) => t.includes('Images require Clef-2'),
    );
    click(byRole(rootEl, 'button', 'Inspect case 1'));
    await waitFor(() => byRole(document.body, 'button', 'Remove receipt.png') !== null);
    expect(document.body.querySelector('input[type="file"][aria-label*="Attach"]')).toBeNull();
    click(byRole(document.body, 'button', 'Remove receipt.png'));
    await waitFor(() => byRole(document.body, 'button', 'Remove receipt.png') === null);
    expect(rootEl.textContent ?? '').toContain('Images require Clef-2');

    click(byRole(document.body, 'button', 'Close drawer'));
    await waitFor(() => byRole(rootEl, 'button', 'Remove images') !== null);
    click(byRole(rootEl, 'button', 'Remove images'));
    await waitFor(() => !(rootEl.textContent ?? '').includes('Images require Clef-2'));
    resetMount();

    const visionRoot = await renderBatchView([createBatchRow({ label: 'Case 1', stateText: 'hi' })], true, (t) =>
      t.includes('Import'),
    );
    click(byRole(visionRoot, 'button', 'Import'));
    const mediaInput = () =>
      visionRoot.querySelector<HTMLInputElement>('input[aria-label="Upload images as batch cases"]');
    await waitFor(() => mediaInput() !== null);
    selectFile(mediaInput()!, 'loop.gif', 'image/gif', 'gif');
    await waitFor(() => (visionRoot.textContent ?? '').includes('loop.gif'));
    expect(visionRoot.textContent).toContain('PNG, JPEG, or WebP image');
    expect(visionRoot.textContent).not.toContain('or PDF');
  });
});

describe('MediaDropzone async race, sticky error reset, non-composer allowMedia, and Decide copy', () => {
  const OriginalFileReader = globalThis.FileReader;
  afterEach(() => {
    globalThis.FileReader = OriginalFileReader;
  });

  function stubDeferredFileReader() {
    const pending: Array<(dataUrl: string) => void> = [];
    class DeferredFileReader {
      result: string | null = null;
      error: Error | null = null;
      onload: (() => void) | null = null;
      onerror: (() => void) | null = null;
      readAsDataURL(): void {
        pending.push((dataUrl) => {
          this.result = dataUrl;
          this.onload?.();
        });
      }
    }
    globalThis.FileReader = DeferredFileReader as unknown as typeof FileReader;
    return {
      pending,
      finish: (i: number, dataUrl: string) => act(async () => (pending[i]!(dataUrl), await Promise.resolve())),
    };
  }

  async function mountDropzone(
    ready: (t: string) => boolean,
    opts?: { composer?: boolean; initial?: MediaAttachment[] },
  ) {
    let latest: MediaAttachment[] = [];
    let setAM!: (v: boolean) => void;
    let setAP!: (v: boolean) => void;
    function Harness(): ReactNode {
      const [attachments, setAttachments] = useState(opts?.initial ?? []);
      const [text, setText] = useState('');
      const [allowMedia, _setAM] = useState(true);
      const [allowPdf, _setAP] = useState(false);
      latest = attachments;
      setAM = _setAM;
      setAP = _setAP;
      const composer = opts?.composer
        ? { textId: 'dz-test', text, onTextChange: setText, onClear: () => (setText(''), setAttachments([])) }
        : {};
      return createElement(MediaDropzone, { attachments, onChange: setAttachments, allowMedia, allowPdf, ...composer });
    }
    mounted = await renderPage(createElement(Harness), ready);
    return {
      el: mounted.container,
      input: () => mounted!.container.querySelector<HTMLInputElement>('input[type="file"]'),
      attachments: () => latest,
      setAllowMedia: (v: boolean) => act(() => setAM(v)),
      setAllowPdf: (v: boolean) => act(() => setAP(v)),
    };
  }

  it('prevents FileReader resurrection, cancels reads on Clear/allowMedia change, uses image-only copy, resets sticky errors, and guards non-composer allowMedia', async () => {
    const reader = stubDeferredFileReader();
    const dz = await mountDropzone((t) => t.includes('first.png'), {
      composer: true,
      initial: [sampleImage('existing-1', 'first.png')],
    });
    selectFile(dz.input()!, 'second.png', 'image/png', 'bbb');
    await waitFor(() => reader.pending.length === 1);
    click(byRole(dz.el, 'button', 'Remove first.png'));
    expect(dz.attachments()).toEqual([]);
    await reader.finish(0, 'data:image/png;base64,QkJC');
    expect(dz.attachments().map((a) => a.name)).toEqual(['second.png']);

    selectFile(dz.input()!, 'cleared.png', 'image/png', 'ccc');
    await waitFor(() => reader.pending.length === 2);
    click(byRole(dz.el, 'button', 'Clear'));
    await reader.finish(1, 'data:image/png;base64,Q0ND');
    expect(dz.attachments()).toEqual([]);

    selectFile(dz.input()!, 'stale.png', 'image/png', 'ddd');
    await waitFor(() => reader.pending.length === 3);
    dz.setAllowMedia(false);
    await reader.finish(2, 'data:image/png;base64,RERE');
    expect(dz.attachments()).toEqual([]);
    resetMount();

    const bar = await mountDropzone((t) => t.includes('Drop images (up to 4, 8 MB max)'));
    selectFile(bar.input()!, 'anim.gif', 'image/gif', 'g');
    await waitFor(() => (bar.el.textContent ?? '').includes('anim.gif'));
    expect(bar.el.textContent).toContain('PNG, JPEG, or WebP image');
    expect(bar.el.textContent).not.toContain('PDF');
    bar.setAllowPdf(true);
    await waitFor(() => !(bar.el.textContent ?? '').includes('anim.gif'));
    bar.setAllowMedia(false);
    await waitFor(() => bar.input() === null);
    expect(byRole(bar.el, 'button', 'Attach')).toBeNull();
  });

  it('discards pending Clef-2 image reads when clicking a Decide preset or restoring Decide history in the same mode', async () => {
    const reader = stubDeferredFileReader();
    const { rootEl } = await openSystemOne({
      model: 'clef-2',
      models: [clef2Mlx()],
      history: [
        {
          id: 'hist-decide-1',
          model: 'clef-2',
          mode: 'decide',
          createdAt: Date.now() - 60_000,
          elapsedMs: 120,
          status: 'done',
          fieldCount: 1,
          inputTokens: 16,
          outputTokens: 8,
          request: {
            state: 'Restored history case',
            questions: { ok: { type: 'noul' } },
            images: [{ content_type: 'image/png', base64: VALID_PNG_BASE64 }],
          },
          result: { answers: { ok: { type: 'noul', noul: 0.9 } } },
        },
      ],
    });
    const fileInput = () => rootEl.querySelector<HTMLInputElement>('input[aria-label="Attach images"]')!;
    const stateValue = () => rootEl.querySelector<HTMLTextAreaElement>('#system-one-state')?.value ?? '';
    const attached = () => rootEl.querySelectorAll('[role="list"][aria-label="Attached media"] [role="listitem"]');

    // 1. Decide preset click in the same mode discards pending reads.
    selectFile(fileInput(), 'stale-preset.png', 'image/png', 'old-preset');
    await waitFor(() => reader.pending.length === 1);
    const presetBtn = Array.from(rootEl.querySelectorAll('button')).find((el) =>
      (el.textContent ?? '').includes('Score a hiring decision'),
    );
    expect(presetBtn).toBeDefined();
    click(presetBtn);
    await waitFor(() => stateValue().includes('Avery Chen'));
    await reader.finish(0, 'data:image/png;base64,T0xE');
    expect(rootEl.querySelector('[role="list"][aria-label="Attached media"]')).toBeNull();
    expect(rootEl.textContent ?? '').not.toContain('stale-preset.png');

    // 2. Decide history restore in the same mode discards pending reads.
    selectFile(fileInput(), 'stale-history.png', 'image/png', 'old-history');
    await waitFor(() => reader.pending.length === 2);
    click(rootEl.querySelector<HTMLButtonElement>('button[aria-label^="History & compare"]'));
    await waitFor(() => byRole(document.body, 'button', 'Restore this run') !== null);
    click(byRole(document.body, 'button', 'Restore this run'));
    // A restored run shows what it read; the stale read lands while the input is not on screen.
    await waitFor(() => (rootEl.textContent ?? '').includes('Restored history case'));
    expect(rootEl.querySelector('#system-one-state')).toBeNull();
    await reader.finish(1, 'data:image/png;base64,T0xEMg==');
    click(byRole(rootEl, 'button', 'Edit'));
    await waitFor(() => stateValue() === 'Restored history case');
    expect(attached()).toHaveLength(1);
    expect(rootEl.textContent ?? '').not.toContain('stale-history.png');
    expect(rootEl.querySelector('img[src^="data:image/png;base64,"]')?.getAttribute('src')).toBe(
      `data:image/png;base64,${VALID_PNG_BASE64}`,
    );
  });
});
