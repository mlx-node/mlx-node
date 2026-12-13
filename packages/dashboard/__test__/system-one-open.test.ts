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
import { systemOneModelBases } from '@/pages/system-one/model-options';
import { NoSystemOneModelsCard, SystemOneModelsDrawer } from '@/pages/system-one/models-drawer';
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
  restoreApi?.();
  restoreApi = undefined;
  rmSync(root, { recursive: true, force: true });
});

/** The System One models the core lists for the catalog folders: GGUF ids are file names. */
function systemOneModels(): SystemOneModelInfo[] {
  return [
    systemOneModel(join(modelsDir, 'clairic-flash-gguf'), 'Clairic-Flash-UD-Q4_K_XL.gguf', 'UD-Q4_K_XL', 'clairic'),
    systemOneModel(join(modelsDir, 'clairic-gguf'), 'Clairic-UD-Q4_K_XL.gguf', 'UD-Q4_K_XL', 'clairic'),
    {
      id: 'Clef-2-UD-Q6_K',
      name: 'Clef-2-UD-Q6_K',
      path: join(modelsDir, 'clef-2-gguf-ud-q6_k', 'UD-Q6_K', 'Clef-2-UD-Q6_K-00001-of-00002.gguf'),
      modelType: 'clef',
      format: 'gguf',
      variant: 'UD-Q6_K',
      supportsImages: true,
      contextWindow: 16384,
      resident: false,
    },
    {
      id: 'Clef-2-UD-Q4_K_XL',
      name: 'Clef-2-UD-Q4_K_XL',
      path: join(modelsDir, 'clef-2-gguf', 'UD-Q4_K_XL', 'Clef-2-UD-Q4_K_XL-00001-of-00002.gguf'),
      modelType: 'clef',
      format: 'gguf',
      variant: 'UD-Q4_K_XL',
      supportsImages: true,
      contextWindow: 16384,
      resident: false,
    },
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
    const option = card.querySelector<HTMLButtonElement>(`[data-value="${chosen}"]`)!;
    option.click();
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
    const clef2Config = JSON.stringify({
      model_type: 'qwen4_moe',
      text_config: { hidden_size: 2048 },
      vision_config: { hidden_size: 1152 },
    });
    const clef2Sidecars = {
      'config.json': clef2Config,
      'mmproj-BF16.gguf': 'proj',
      'joint_head_config.json': '{}',
      'joint_head.safetensors': 'w',
      'tokenizer_config.json': '{}',
      'tiktoken.model': 'ranks',
      'preprocessor_config.json': '{}',
      'processor_config.json': '{}',
      'video_preprocessor_config.json': '{}',
    };
    plant('clairic-flash-gguf', { 'config.json': '{}', 'Clairic-Flash-UD-Q4_K_XL.gguf': 'w' });
    plant('clairic-gguf', { 'config.json': '{}', 'Clairic-UD-Q4_K_XL.gguf': 'w' });
    plant('clef-flash-gguf', {
      'Clef-Flash-Q4_K_M.gguf': ggufHeader('clef'),
      'Clef-Flash-Q8_0.gguf': ggufHeader('clef'),
    });
    plant('clef-gguf-q4_k_m', { 'Clef-Q4_K_M.gguf': ggufHeader('clef') });
    plant('clef-2-gguf-ud-q6_k', {
      ...clef2Sidecars,
      'UD-Q6_K/Clef-2-UD-Q6_K-00001-of-00002.gguf': 's1',
      'UD-Q6_K/Clef-2-UD-Q6_K-00002-of-00002.gguf': 's2',
    });
    plant('clef-2-gguf', {
      ...clef2Sidecars,
      'UD-Q4_K_XL/Clef-2-UD-Q4_K_XL-00001-of-00002.gguf': 's1',
      'UD-Q4_K_XL/Clef-2-UD-Q4_K_XL-00002-of-00002.gguf': 's2',
    });
    const href = await openLink(entrySlug, buildSlug);
    expect(href).toBe(`/system-one?model=${buildSlug}&build=${build}`);
    expect(await openAt(href)).toEqual({ mode, model: id });
  });

  it('offers image inputs for Clef-2 in Single and Batch without offering PDFs', async () => {
    expect(await openAt('/system-one?model=clef-2-gguf-ud-q6_k&build=UD-Q6_K')).toEqual({
      mode: 'decide',
      model: 'Clef-2-UD-Q6_K',
    });
    const root = mounted!.container;
    const accepted = 'image/png,image/jpeg,image/webp';
    expect(root.querySelector('input[aria-label="Attach images"]')?.getAttribute('accept')).toBe(accepted);
    root.querySelector<HTMLButtonElement>('[aria-label="Workspace mode"] [data-value="batch"]')!.click();
    const importButton = () =>
      Array.from(root.querySelectorAll('button')).find((el) => el.textContent?.trim() === 'Import');
    await waitFor(() => importButton() !== undefined);
    importButton()!.click();
    const media = () => root.querySelector('input[aria-label="Upload images as batch cases"]');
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

describe('the System One drawer and the empty card while they load', () => {
  function Both(): ReactNode {
    const models = useJson<ModelsResponse>('/models');
    const catalog = useJson<CatalogResponse>('/catalog');
    const host = useHost();
    const updates = useJson<CatalogUpdatesResponse>('/catalog/updates');
    const downloads = useModelDownloads(models, catalog, updates, host);
    return createElement(
      'div',
      null,
      createElement('div', { id: 'empty-card' }, createElement(NoSystemOneModelsCard, { catalog, host, downloads })),
      createElement(SystemOneModelsDrawer, { open: true, onOpenChange: () => {}, catalog, host, updates, downloads }),
    );
  }

  function placeholders(): { card: number; drawer: number } {
    const card = document.querySelectorAll('#empty-card [aria-label="Loading recommended model"]').length;
    return { card, drawer: document.querySelectorAll('[aria-label="Loading recommended model"]').length - card };
  }

  it('shows one placeholder per System One entry once the catalog is there, and names both kinds', async () => {
    const held = deferred({ totalMemBytes: 128 * 1024 ** 3, diskFreeBytes: null, platform: 'darwin' });
    restoreApi = stubApi({ ...routes(), '/host': held.body });
    mounted = await renderPage(createElement(MemoryRouter, null, createElement(Both)), (text) =>
      text.includes('Install a System One model to get started'),
    );
    await waitFor(() => placeholders().card === 5);
    expect(placeholders()).toEqual({ card: 5, drawer: 5 });
    const text = document.body.textContent ?? '';
    expect(text).toContain('Download Clairic models for extraction and CLEF models for decisions to this Mac.');
    expect(text).toContain('CLEF models answer yes/no, choice and score questions.');
    held.release();
    await waitFor(() => document.querySelectorAll('#empty-card [data-model]').length === 5);
    expect(
      [...document.querySelectorAll('#empty-card [data-model]')].map((card) => card.getAttribute('data-model')),
    ).toEqual(['clairic-flash-gguf', 'clairic-gguf', 'clef-flash-gguf', 'clef-gguf', 'clef-2-gguf-ud-q6_k']);
  });

  it('shows two placeholders before the catalog answers', async () => {
    const held = deferred({ items: catalogWithState(modelsDir) });
    restoreApi = stubApi({ ...routes(), '/catalog': held.body });
    mounted = await renderPage(createElement(MemoryRouter, null, createElement(Both)), (text) =>
      text.includes('Install a System One model to get started'),
    );
    expect(placeholders()).toEqual({ card: 2, drawer: 2 });
    held.release();
    await waitFor(() => document.querySelectorAll('#empty-card [data-model]').length === 5);
  });
});

describe('systemOneModelBases catalog slug matching', () => {
  it('groups both GGUF Clef-2 builds with a local BF16 checkpoint and selects the requested variant', () => {
    const models = systemOneModels();
    models.push({
      id: 'clef-2',
      name: 'clef-2',
      path: join(modelsDir, 'clef-2'),
      modelType: 'clef',
      format: 'mlx',
      variant: 'BF16',
      supportsImages: true,
      contextWindow: 16384,
      resident: false,
    });
    const group = systemOneModelBases(models, 'Clef-2-UD-Q6_K', false, catalogWithState(modelsDir)).find(
      (b) => b.base === 'Clef-2',
    );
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

function sampleImage(id = 'img-1', name = 'photo.png'): MediaAttachment {
  return {
    id,
    name,
    contentType: 'image/png',
    sizeBytes: 3,
    base64: 'AAAA',
    dataUrl: 'data:image/png;base64,AAAA',
    rotation: 0,
    kind: 'image',
  };
}

function setNativeTextareaValue(textarea: HTMLTextAreaElement, value: string): void {
  Reflect.set(HTMLTextAreaElement.prototype, 'value', value, textarea);
  textarea.dispatchEvent(new Event('input', { bubbles: true }));
}

describe('lacksNamedFile hides Open on Models card and Open in System One in ModelDrawer', () => {
  it('hides Open and Open in System One when Clef-2 lacks tiktoken.model and restores them once repaired', async () => {
    const slug = 'clef-2-gguf-ud-q6_k';
    const files: Record<string, string> = {
      'config.json': JSON.stringify({
        model_type: 'qwen4_moe',
        text_config: { hidden_size: 2048 },
        vision_config: { hidden_size: 1152 },
      }),
      'UD-Q6_K/Clef-2-UD-Q6_K-00001-of-00002.gguf': 's1',
      'UD-Q6_K/Clef-2-UD-Q6_K-00002-of-00002.gguf': 's2',
      'mmproj-BF16.gguf': 'proj',
      'joint_head_config.json': '{}',
      'joint_head.safetensors': 'h',
      'tokenizer_config.json': '{}',
      'preprocessor_config.json': '{}',
      'processor_config.json': '{}',
      'video_preprocessor_config.json': '{}',
    };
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

    const metricRoutes = {
      '/metrics/summary': { totals: { turns: 0, ok: 0, error: 0, cancelled: 0 }, byModel: [], latency: null },
      '/metrics/timeseries': { points: [] },
      '/metrics/speculative': { models: [] },
      '/metrics/turns': { rows: [] },
    };
    restoreApi = stubApi({ ...routes(), ...metricRoutes });
    mounted = await renderPage(
      createElement(MemoryRouter, { initialEntries: ['/models'] }, createElement(Models)),
      (text) => text.includes('System One models'),
    );
    await waitFor(() => mounted!.container.querySelector(`#system-one-models [data-model="${slug}"]`) !== null, 3000);
    const card = mounted.container.querySelector<HTMLElement>(`#system-one-models [data-model="${slug}"]`)!;
    await waitFor(() => byRole(card, 'button', 'Update') !== null);
    expect(card.querySelector('a[href^="/system-one"]')).toBeNull();
    // Open the ModelDrawer via Details link (or URL focus): Open in System One must be hidden while lacksNamedFile is true.
    act(() => {
      card.querySelector<HTMLAnchorElement>(`a[href="/models?focus=${slug}"]`)!.click();
    });
    await waitFor(() => document.body.textContent?.includes('On disk') === true);
    expect(byRole(document.body, 'button', 'Open in System One')).toBeNull();
    mounted.unmount();
    mounted = undefined;
    restoreApi();
    restoreApi = undefined;

    // Adding tiktoken.model clears lacksNamedFile and enables both Open affordances.
    writeFileSync(join(modelsDir, slug, 'tiktoken.model'), 'ranks');
    restoreApi = stubApi({ ...routes(), ...metricRoutes });
    mounted = await renderPage(
      createElement(MemoryRouter, { initialEntries: [`/models?focus=${slug}`] }, createElement(Models)),
      (text) => text.includes('System One models'),
    );
    await waitFor(
      () =>
        mounted!.container.querySelector(`#system-one-models [data-model="${slug}"] a[href^="/system-one"]`) !== null,
      3000,
    );
    await waitFor(() => byRole(document.body, 'button', 'Open in System One') !== null);
  });
});

describe('Decide JSON view + text-only model guard and PDF filtering', () => {
  it('blocks raw JSON images on text-only CLEF, shows the warning in JSON view, preserves decisionImages on text edits, and ignores PDFs', async () => {
    const calls: Array<{ method: string; path: string; body?: unknown }> = [];
    const textOnlyState: SystemOneState = {
      sidecarRunning: true,
      models: [
        {
          id: 'Clef-Flash-Q8_0',
          name: 'Clef-Flash-Q8_0',
          modelType: 'clef',
          format: 'gguf',
          variant: 'Q8_0',
          supportsImages: false,
          contextWindow: 16384,
          resident: false,
          path: join(modelsDir, 'clef-flash-gguf', 'Clef-Flash-Q8_0.gguf'),
        },
        {
          id: 'clef-2',
          name: 'clef-2',
          modelType: 'clef',
          format: 'mlx',
          variant: 'BF16',
          supportsImages: true,
          contextWindow: 16384,
          resident: false,
          path: join(modelsDir, 'clef-2'),
        },
      ],
      activeJobId: null,
      history: [],
    };
    restoreApi = stubApi(
      {
        ...routes(),
        '/systemone/state': textOnlyState,
        'POST /systemone/run': { jobId: 'job-1' },
      },
      { onCall: (call) => calls.push({ method: call.method, path: call.path, body: call.body }) },
    );

    mounted = await renderPage(
      createElement(MemoryRouter, { initialEntries: ['/system-one?model=Clef-Flash-Q8_0'] }, createElement(SystemOne)),
      (text) => text.includes('Try an example'),
    );
    const rootEl = mounted.container;
    await waitFor(
      () => rootEl.querySelector('button[aria-haspopup="menu"]')?.getAttribute('title') === 'Clef-Flash-Q8_0',
    );

    // Switch left pane to JSON view.
    act(() => {
      rootEl.querySelector<HTMLButtonElement>('[aria-label="Input view"] [data-value="json"]')!.click();
    });
    const textarea = () => rootEl.querySelector<HTMLTextAreaElement>('textarea[aria-label="Raw JSON request payload"]');
    await waitFor(() => textarea() !== null);

    // Paste Decide JSON with an image AND a PDF document: PDF must be ignored, image triggers warning & blocks Run.
    const rawWithImageAndPdf = JSON.stringify({
      state: 'Inspect this',
      questions: { ok: { type: 'noul' } },
      images: [{ content_type: 'image/png', base64: 'AAAA' }],
      documents: [{ content_type: 'application/pdf', base64: 'JVBERi0=' }],
    });
    act(() => {
      setNativeTextareaValue(textarea()!, rawWithImageAndPdf);
    });
    await waitFor(() => (rootEl.textContent ?? '').includes('Images require Clef-2'));

    // Clicking Run must be blocked — no POST /systemone/run call.
    const runBtn = byRole(rootEl, 'button', 'Run')!;
    act(() => {
      runBtn.click();
    });
    await new Promise((resolve) => setTimeout(resolve, 25));
    expect(calls.filter((c) => c.path.includes('/systemone/run'))).toEqual([]);

    // Editing raw JSON WITHOUT an `images` key on a text-only model must NOT wipe `decisionImages`:
    // the warning banner stays visible and switching to Visual still remembers the image.
    const rawWithoutImages = JSON.stringify({
      state: 'Edited text only',
      questions: { ok: { type: 'noul' } },
    });
    act(() => {
      setNativeTextareaValue(textarea()!, rawWithoutImages);
    });
    await waitFor(() => textarea()!.value.includes('Edited text only'));
    expect(rootEl.textContent ?? '').toContain('Images require Clef-2');

    // Clicking Remove images clears the warning banner.
    act(() => {
      byRole(rootEl, 'button', 'Remove images')!.click();
    });
    await waitFor(() => !(rootEl.textContent ?? '').includes('Images require Clef-2'));
  });

  it('removes only images from a valid JSON draft while preserving typed criteria and unblocking Run', async () => {
    const calls: Array<{ method: string; path: string; body?: unknown }> = [];
    const textOnlyState: SystemOneState = {
      sidecarRunning: true,
      models: [
        {
          id: 'Clef-Flash-Q8_0',
          name: 'Clef-Flash-Q8_0',
          modelType: 'clef',
          format: 'gguf',
          variant: 'Q8_0',
          supportsImages: false,
          contextWindow: 16384,
          resident: false,
          path: join(modelsDir, 'clef-flash-gguf', 'Clef-Flash-Q8_0.gguf'),
        },
        {
          id: 'clef-2',
          name: 'clef-2',
          modelType: 'clef',
          format: 'mlx',
          variant: 'BF16',
          supportsImages: true,
          contextWindow: 16384,
          resident: false,
          path: join(modelsDir, 'clef-2'),
        },
      ],
      activeJobId: null,
      history: [],
    };
    restoreApi = stubApi(
      {
        ...routes(),
        '/systemone/state': textOnlyState,
        'POST /systemone/run': { jobId: 'job-typed' },
      },
      { onCall: (call) => calls.push({ method: call.method, path: call.path, body: call.body }) },
    );

    mounted = await renderPage(
      createElement(MemoryRouter, { initialEntries: ['/system-one?model=Clef-Flash-Q8_0'] }, createElement(SystemOne)),
      (text) => text.includes('Try an example'),
    );
    const rootEl = mounted.container;
    await waitFor(
      () => rootEl.querySelector('button[aria-haspopup="menu"]')?.getAttribute('title') === 'Clef-Flash-Q8_0',
    );

    act(() => {
      rootEl.querySelector<HTMLButtonElement>('[aria-label="Input view"] [data-value="json"]')!.click();
    });
    const textarea = () => rootEl.querySelector<HTMLTextAreaElement>('textarea[aria-label="Raw JSON request payload"]');
    await waitFor(() => textarea() !== null);

    const typedPayloadWithoutImages = {
      state: { ticket_id: 42, urgent: true },
      questions: {
        severity: { type: 'score', criteria: [0, 1, 2] },
        escalate: { type: 'noul', criteria: { true: true, false: false } },
      },
    };
    const rawWithTypedCriteriaAndImage = JSON.stringify(
      {
        ...typedPayloadWithoutImages,
        images: ['data:image/png;base64,AAAA'],
      },
      null,
      2,
    );
    act(() => {
      setNativeTextareaValue(textarea()!, rawWithTypedCriteriaAndImage);
    });
    await waitFor(() => (rootEl.textContent ?? '').includes('Images require Clef-2'));

    act(() => {
      byRole(rootEl, 'button', 'Remove images')!.click();
    });
    await waitFor(() => !(rootEl.textContent ?? '').includes('Images require Clef-2'));

    const afterRemove = JSON.parse(textarea()!.value) as Record<string, unknown>;
    expect(Object.hasOwn(afterRemove, 'images')).toBe(false);
    expect(afterRemove).toEqual(typedPayloadWithoutImages);
    const severity = (afterRemove.questions as Record<string, { criteria: unknown[] }>).severity!;
    expect(severity.criteria).toEqual([0, 1, 2]);
    expect(severity.criteria.every((v) => typeof v === 'number')).toBe(true);

    // Run is now unblocked and submits the exact typed JSON payload without images.
    act(() => {
      byRole(rootEl, 'button', 'Run')!.click();
    });
    await waitFor(() => calls.some((c) => c.method === 'POST' && c.path.endsWith('/systemone/run')));
    const runCall = calls.find((c) => c.method === 'POST' && c.path.endsWith('/systemone/run'));
    expect(runCall?.body).toEqual({
      model: 'Clef-Flash-Q8_0',
      payload: typedPayloadWithoutImages,
      mode: 'decide',
    });
  });

  it('clears decisionImages without destroying an invalid raw JSON draft on Remove images', async () => {
    const calls: Array<{ method: string; path: string; body?: unknown }> = [];
    const textOnlyState: SystemOneState = {
      sidecarRunning: true,
      models: [
        {
          id: 'Clef-Flash-Q8_0',
          name: 'Clef-Flash-Q8_0',
          modelType: 'clef',
          format: 'gguf',
          variant: 'Q8_0',
          supportsImages: false,
          contextWindow: 16384,
          resident: false,
          path: join(modelsDir, 'clef-flash-gguf', 'Clef-Flash-Q8_0.gguf'),
        },
        {
          id: 'clef-2',
          name: 'clef-2',
          modelType: 'clef',
          format: 'mlx',
          variant: 'BF16',
          supportsImages: true,
          contextWindow: 16384,
          resident: false,
          path: join(modelsDir, 'clef-2'),
        },
      ],
      activeJobId: null,
      history: [],
    };
    restoreApi = stubApi(
      {
        ...routes(),
        '/systemone/state': textOnlyState,
        'POST /systemone/run': { jobId: 'job-invalid' },
      },
      { onCall: (call) => calls.push({ method: call.method, path: call.path, body: call.body }) },
    );

    mounted = await renderPage(
      createElement(MemoryRouter, { initialEntries: ['/system-one?model=Clef-Flash-Q8_0'] }, createElement(SystemOne)),
      (text) => text.includes('Try an example'),
    );
    const rootEl = mounted.container;
    await waitFor(
      () => rootEl.querySelector('button[aria-haspopup="menu"]')?.getAttribute('title') === 'Clef-Flash-Q8_0',
    );

    act(() => {
      rootEl.querySelector<HTMLButtonElement>('[aria-label="Input view"] [data-value="json"]')!.click();
    });
    const textarea = () => rootEl.querySelector<HTMLTextAreaElement>('textarea[aria-label="Raw JSON request payload"]');
    await waitFor(() => textarea() !== null);

    // Seed decisionImages via a valid payload with an image.
    const rawWithImage = JSON.stringify({
      state: 'Initial state',
      questions: { severity: { type: 'score', criteria: [0, 1, 2] } },
      images: ['data:image/png;base64,AAAA'],
    });
    act(() => {
      setNativeTextareaValue(textarea()!, rawWithImage);
    });
    await waitFor(() => (rootEl.textContent ?? '').includes('Images require Clef-2'));

    // Introduce a syntax error while editing: decisionImages remains non-empty so the banner stays up.
    const brokenDraft = '{"state": "work in progress", "questions": { "severity": { "criteria": [0, 1, 2]';
    act(() => {
      setNativeTextareaValue(textarea()!, brokenDraft);
    });
    await waitFor(() => (rootEl.textContent ?? '').includes('Invalid JSON:'));
    expect(rootEl.textContent ?? '').toContain('Images require Clef-2');

    // Clicking Remove images clears decisionImages and dismisses the image warning, but keeps the user's draft text.
    act(() => {
      byRole(rootEl, 'button', 'Remove images')!.click();
    });
    await waitFor(() => !(rootEl.textContent ?? '').includes('Images require Clef-2'));
    expect(textarea()!.value).toBe(brokenDraft);
    expect(rootEl.textContent ?? '').toContain('Invalid JSON:');

    // Run stays blocked because the JSON syntax error is still present.
    act(() => {
      byRole(rootEl, 'button', 'Run')!.click();
    });
    await new Promise((resolve) => setTimeout(resolve, 25));
    expect(calls.filter((c) => c.path.includes('/systemone/run'))).toEqual([]);
  });

  it('preserves uppercase data URI images across JSON -> Visual switch and submits identical base64 bytes on Clef-2', async () => {
    const calls: Array<{ method: string; path: string; body?: unknown }> = [];
    const validPngBase64 =
      'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==';
    const clef2State: SystemOneState = {
      sidecarRunning: true,
      models: [
        {
          id: 'clef-2',
          name: 'clef-2',
          modelType: 'clef',
          format: 'mlx',
          variant: 'BF16',
          supportsImages: true,
          contextWindow: 16384,
          resident: false,
          path: join(modelsDir, 'clef-2'),
        },
      ],
      activeJobId: null,
      history: [],
    };
    restoreApi = stubApi(
      {
        ...routes(),
        '/systemone/state': clef2State,
        'POST /systemone/run': { jobId: 'job-uppercase-uri' },
      },
      { onCall: (call) => calls.push({ method: call.method, path: call.path, body: call.body }) },
    );

    mounted = await renderPage(
      createElement(MemoryRouter, { initialEntries: ['/system-one?model=clef-2'] }, createElement(SystemOne)),
      (text) => text.includes('Try an example'),
    );
    const rootEl = mounted.container;
    await waitFor(() => rootEl.querySelector('button[aria-haspopup="menu"]')?.getAttribute('title') === 'clef-2');

    // Switch to JSON view and paste a valid Decide payload with an uppercase data URI image.
    act(() => {
      rootEl.querySelector<HTMLButtonElement>('[aria-label="Input view"] [data-value="json"]')!.click();
    });
    const textarea = () => rootEl.querySelector<HTMLTextAreaElement>('textarea[aria-label="Raw JSON request payload"]');
    await waitFor(() => textarea() !== null);

    const rawPayload = JSON.stringify({
      state: 'Inspect attached screenshot',
      questions: { approved: { type: 'noul' } },
      images: [`DATA:IMAGE/PNG;BASE64,${validPngBase64}`],
    });
    act(() => {
      setNativeTextareaValue(textarea()!, rawPayload);
    });
    await waitFor(() => textarea()!.value.includes('DATA:IMAGE/PNG;BASE64,'));

    // Switch back to Visual view: canonical data URL thumbnail renders and image is retained.
    act(() => {
      rootEl.querySelector<HTMLButtonElement>('[aria-label="Input view"] [data-value="visual"]')!.click();
    });
    await waitFor(() => rootEl.querySelector('img[src^="data:image/png;base64,"]') !== null);
    const previewImg = rootEl.querySelector<HTMLImageElement>('img[src^="data:image/png;base64,"]');
    expect(previewImg?.getAttribute('src')).toBe(`data:image/png;base64,${validPngBase64}`);

    // Click Run and verify POST /api/systemone/run preserves the image and exact base64 bytes.
    act(() => {
      byRole(rootEl, 'button', 'Run')!.click();
    });
    await waitFor(() => calls.some((c) => c.method === 'POST' && c.path.endsWith('/systemone/run')));
    const runCall = calls.find((c) => c.method === 'POST' && c.path.endsWith('/systemone/run'));
    expect(runCall?.body).toEqual({
      model: 'clef-2',
      payload: {
        state: 'Inspect attached screenshot',
        questions: { approved: { type: 'noul' } },
        images: [{ content_type: 'image/png', base64: validPngBase64 }],
      },
      mode: 'decide',
    });
  });
});

describe('BatchView Decide text-only image recovery and Decide error copy', () => {
  it('shows warning banner with Remove images, keeps chips removable in Case Inspector, and omits PDF from Decide errors', async () => {
    const initialRow = createBatchRow({
      label: 'Image Case',
      stateText: 'Check receipt',
      attachments: [sampleImage('img-batch-1', 'receipt.png')],
    });
    function Harness(): ReactNode {
      const [rows, setRows] = useState([initialRow]);
      return createElement(BatchView, {
        mode: 'decide',
        supportsDecisionImages: false,
        modelName: 'Clef-Flash-Q8_0',
        fields: [],
        clefQuestions: [],
        fieldWarnings: {},
        clefWarnings: {},
        policy: DEFAULT_DECISION_POLICY,
        onPolicyChange: () => {},
        rows,
        onRowsChange: setRows,
        primaryColumn: '',
        onPrimaryColumnChange: () => {},
        running: false,
        runningRowId: null,
        canRun: true,
        runTooltip: 'Run',
        onRunAll: () => {},
        onRunRow: () => {},
        onCancel: () => {},
        onLoadSample: () => {},
        onFieldsChange: () => {},
        onClefQuestionsChange: () => {},
      });
    }

    mounted = await renderPage(createElement(Harness), (text) => text.includes('Images require Clef-2'));
    const rootEl = mounted.container;

    // Open Case Inspector while !allowMedia: attachment chip + Remove button are visible, no Attach input.
    act(() => {
      byRole(rootEl, 'button', 'Inspect case 1')!.click();
    });
    await waitFor(() => byRole(document.body, 'button', 'Remove receipt.png') !== null);
    expect(document.body.querySelector('input[type="file"][aria-label*="Attach"]')).toBeNull();

    // Remove via the chip's Remove button clears the warning banner too.
    act(() => {
      byRole(document.body, 'button', 'Remove receipt.png')!.click();
    });
    await waitFor(() => !(rootEl.textContent ?? '').includes('Images require Clef-2'));
  });

  it('clears all batch row images via the top banner Remove images button', async () => {
    const rowA = createBatchRow({ label: 'Case A', stateText: 'a', attachments: [sampleImage('a1', 'a.png')] });
    const rowB = createBatchRow({ label: 'Case B', stateText: 'b', attachments: [sampleImage('b1', 'b.png')] });
    function Harness(): ReactNode {
      const [rows, setRows] = useState([rowA, rowB]);
      return createElement(BatchView, {
        mode: 'decide',
        supportsDecisionImages: false,
        modelName: 'Clef-Flash-Q8_0',
        fields: [],
        clefQuestions: [],
        fieldWarnings: {},
        clefWarnings: {},
        policy: DEFAULT_DECISION_POLICY,
        onPolicyChange: () => {},
        rows,
        onRowsChange: setRows,
        primaryColumn: '',
        onPrimaryColumnChange: () => {},
        running: false,
        runningRowId: null,
        canRun: true,
        runTooltip: 'Run',
        onRunAll: () => {},
        onRunRow: () => {},
        onCancel: () => {},
        onLoadSample: () => {},
        onFieldsChange: () => {},
        onClefQuestionsChange: () => {},
      });
    }

    mounted = await renderPage(createElement(Harness), (text) => text.includes('Images require Clef-2'));
    act(() => {
      byRole(mounted!.container, 'button', 'Remove images')!.click();
    });
    await waitFor(() => !(mounted!.container.textContent ?? '').includes('Images require Clef-2'));
  });

  it('reports image-only error copy when uploading unsupported files in Batch Decide mode', async () => {
    function Harness(): ReactNode {
      const [rows, setRows] = useState(() => [createBatchRow({ label: 'Case 1', stateText: 'hi' })]);
      return createElement(BatchView, {
        mode: 'decide',
        supportsDecisionImages: true,
        modelName: 'clef-2',
        fields: [],
        clefQuestions: [],
        fieldWarnings: {},
        clefWarnings: {},
        policy: DEFAULT_DECISION_POLICY,
        onPolicyChange: () => {},
        rows,
        onRowsChange: setRows,
        primaryColumn: '',
        onPrimaryColumnChange: () => {},
        running: false,
        runningRowId: null,
        canRun: true,
        runTooltip: 'Run',
        onRunAll: () => {},
        onRunRow: () => {},
        onCancel: () => {},
        onLoadSample: () => {},
        onFieldsChange: () => {},
        onClefQuestionsChange: () => {},
      });
    }

    mounted = await renderPage(createElement(Harness), (text) => text.includes('Import'));
    act(() => {
      byRole(mounted!.container, 'button', 'Import')!.click();
    });
    const mediaInput = () =>
      mounted!.container.querySelector<HTMLInputElement>('input[aria-label="Upload images as batch cases"]');
    await waitFor(() => mediaInput() !== null);

    const gif = new File(['gif'], 'loop.gif', { type: 'image/gif' });
    Object.defineProperty(mediaInput()!, 'files', { value: [gif], configurable: true });
    act(() => {
      mediaInput()!.dispatchEvent(new Event('change', { bubbles: true }));
    });
    await waitFor(() => (mounted!.container.textContent ?? '').includes('loop.gif'));
    expect(mounted.container.textContent).toContain('PNG, JPEG, or WebP image');
    expect(mounted.container.textContent).not.toContain('or PDF');
  });
});

describe('MediaDropzone async race, sticky error reset, non-composer allowMedia, and Decide copy', () => {
  const OriginalFileReader = globalThis.FileReader;

  afterEach(() => {
    globalThis.FileReader = OriginalFileReader;
  });

  it('does not resurrect removed attachments when an in-flight FileReader completes, and cancels reads on Clear / mode change', async () => {
    const pendingReads: Array<{ finish: (dataUrl: string) => void }> = [];
    class DeferredFileReader {
      result: string | null = null;
      error: Error | null = null;
      onload: (() => void) | null = null;
      onerror: (() => void) | null = null;
      readAsDataURL(): void {
        pendingReads.push({
          finish: (dataUrl: string) => {
            this.result = dataUrl;
            this.onload?.();
          },
        });
      }
    }
    globalThis.FileReader = DeferredFileReader as unknown as typeof FileReader;

    let latestAttachments: MediaAttachment[] = [];
    let setAllowMediaExternal!: (v: boolean) => void;
    function Harness(): ReactNode {
      const [attachments, setAttachments] = useState<MediaAttachment[]>([sampleImage('existing-1', 'first.png')]);
      const [text, setText] = useState('');
      const [allowMedia, setAllowMedia] = useState(true);
      latestAttachments = attachments;
      setAllowMediaExternal = setAllowMedia;
      return createElement(MediaDropzone, {
        textId: 'dz-test',
        text,
        onTextChange: setText,
        attachments,
        onChange: setAttachments,
        allowMedia,
        allowPdf: false,
        onClear: () => {
          setText('');
          setAttachments([]);
        },
      });
    }

    mounted = await renderPage(createElement(Harness), (text) => text.includes('first.png'));
    const input = mounted.container.querySelector<HTMLInputElement>('input[type="file"]')!;
    const fileB = new File(['bbb'], 'second.png', { type: 'image/png' });
    Object.defineProperty(input, 'files', { value: [fileB], configurable: true });
    act(() => {
      input.dispatchEvent(new Event('change', { bubbles: true }));
    });
    await waitFor(() => pendingReads.length === 1);

    // Concurrently remove `first.png` before `second.png` finishes reading.
    act(() => {
      byRole(mounted!.container, 'button', 'Remove first.png')!.click();
    });
    expect(latestAttachments).toEqual([]);

    // Now finish reading `second.png`: `first.png` must NOT be resurrected!
    await act(async () => {
      pendingReads[0]!.finish('data:image/png;base64,QkJC');
      await Promise.resolve();
    });
    expect(latestAttachments.map((a) => a.name)).toEqual(['second.png']);

    // Start another read, then flip allowMedia=false before it resolves: stale read must be ignored.
    const fileC = new File(['ccc'], 'third.png', { type: 'image/png' });
    Object.defineProperty(input, 'files', { value: [fileC], configurable: true });
    act(() => {
      input.dispatchEvent(new Event('change', { bubbles: true }));
    });
    await waitFor(() => pendingReads.length === 2);

    act(() => {
      setAllowMediaExternal(false);
    });
    await act(async () => {
      pendingReads[1]!.finish('data:image/png;base64,Q0ND');
      await Promise.resolve();
    });
    expect(latestAttachments.map((a) => a.name)).toEqual(['second.png']);
  });

  it('uses image-only error copy when allowPdf=false, resets error on prop changes, and guards non-composer allowMedia', async () => {
    let setAllowPdfExternal!: (v: boolean) => void;
    let setAllowMediaExternal!: (v: boolean) => void;
    function Harness(): ReactNode {
      const [attachments, setAttachments] = useState<MediaAttachment[]>([]);
      const [allowPdf, setAllowPdf] = useState(false);
      const [allowMedia, setAllowMedia] = useState(true);
      setAllowPdfExternal = setAllowPdf;
      setAllowMediaExternal = setAllowMedia;
      return createElement(MediaDropzone, {
        attachments,
        onChange: setAttachments,
        allowMedia,
        allowPdf,
      });
    }

    mounted = await renderPage(createElement(Harness), (text) => text.includes('Drop images (up to 4, 8 MB max)'));
    const input = mounted.container.querySelector<HTMLInputElement>('input[type="file"]')!;
    const badFile = new File(['gif'], 'anim.gif', { type: 'image/gif' });
    Object.defineProperty(input, 'files', { value: [badFile], configurable: true });
    act(() => {
      input.dispatchEvent(new Event('change', { bubbles: true }));
    });
    await waitFor(() => (mounted!.container.textContent ?? '').includes('anim.gif'));
    expect(mounted.container.textContent).toContain('PNG, JPEG, or WebP image');
    expect(mounted.container.textContent).not.toContain('PDF');

    // Flipping allowPdf resets the sticky error.
    act(() => {
      setAllowPdfExternal(true);
    });
    await waitFor(() => !(mounted!.container.textContent ?? '').includes('anim.gif'));

    // Flipping allowMedia=false in non-composer mode removes file input and Attach button.
    act(() => {
      setAllowMediaExternal(false);
    });
    await waitFor(() => mounted!.container.querySelector('input[type="file"]') === null);
    expect(byRole(mounted.container, 'button', 'Attach')).toBeNull();
  });

  it('discards pending Clef-2 image reads when clicking a Decide preset or restoring Decide history in the same mode', async () => {
    const pendingReads: Array<{ finish: (dataUrl: string) => void }> = [];
    class DeferredFileReader {
      result: string | null = null;
      error: Error | null = null;
      onload: (() => void) | null = null;
      onerror: (() => void) | null = null;
      readAsDataURL(): void {
        pendingReads.push({
          finish: (dataUrl: string) => {
            this.result = dataUrl;
            this.onload?.();
          },
        });
      }
    }
    globalThis.FileReader = DeferredFileReader as unknown as typeof FileReader;

    const historyPng =
      'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==';
    const clef2State: SystemOneState = {
      sidecarRunning: true,
      models: [
        {
          id: 'clef-2',
          name: 'clef-2',
          modelType: 'clef',
          format: 'mlx',
          variant: 'BF16',
          supportsImages: true,
          contextWindow: 16384,
          resident: false,
          path: join(modelsDir, 'clef-2'),
        },
      ],
      activeJobId: null,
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
            images: [{ content_type: 'image/png', base64: historyPng }],
          },
          result: { answers: { ok: { type: 'noul', noul: 0.9 } } },
        },
      ],
    };
    restoreApi = stubApi({ ...routes(), '/systemone/state': clef2State });
    mounted = await renderPage(
      createElement(MemoryRouter, { initialEntries: ['/system-one?model=clef-2'] }, createElement(SystemOne)),
      (text) => text.includes('Try an example'),
    );
    const rootEl = mounted.container;
    await waitFor(() => rootEl.querySelector('button[aria-haspopup="menu"]')?.getAttribute('title') === 'clef-2');

    // 1. Start attaching an image on Clef-2, then click a Decide preset in the same mode before the read resolves.
    const fileInput = () => rootEl.querySelector<HTMLInputElement>('input[aria-label="Attach images"]')!;
    const staleForPreset = new File(['old-preset'], 'stale-preset.png', { type: 'image/png' });
    Object.defineProperty(fileInput(), 'files', { value: [staleForPreset], configurable: true });
    act(() => {
      fileInput().dispatchEvent(new Event('change', { bubbles: true }));
    });
    await waitFor(() => pendingReads.length === 1);

    const presetBtn = Array.from(rootEl.querySelectorAll('button')).find((el) =>
      (el.textContent ?? '').includes('Score a hiring decision'),
    );
    expect(presetBtn).toBeDefined();
    act(() => {
      presetBtn!.click();
    });
    await waitFor(() =>
      (rootEl.querySelector<HTMLTextAreaElement>('#system-one-state')?.value ?? '').includes('Avery Chen'),
    );

    await act(async () => {
      pendingReads[0]!.finish('data:image/png;base64,T0xE');
      await Promise.resolve();
    });
    expect(rootEl.querySelector('[role="list"][aria-label="Attached media"]')).toBeNull();
    expect(rootEl.textContent ?? '').not.toContain('stale-preset.png');

    // 2. Start attaching another image, then restore a Decide history entry in the same mode before the read resolves.
    const staleForHistory = new File(['old-history'], 'stale-history.png', { type: 'image/png' });
    Object.defineProperty(fileInput(), 'files', { value: [staleForHistory], configurable: true });
    act(() => {
      fileInput().dispatchEvent(new Event('change', { bubbles: true }));
    });
    await waitFor(() => pendingReads.length === 2);

    const historyBtn = rootEl.querySelector<HTMLButtonElement>('button[aria-label^="History & compare"]');
    expect(historyBtn).not.toBeNull();
    act(() => {
      historyBtn!.click();
    });
    await waitFor(() => byRole(document.body, 'button', 'Restore this run') !== null);
    act(() => {
      byRole(document.body, 'button', 'Restore this run')!.click();
    });
    await waitFor(
      () => rootEl.querySelector<HTMLTextAreaElement>('#system-one-state')?.value === 'Restored history case',
    );
    await waitFor(
      () => rootEl.querySelectorAll('[role="list"][aria-label="Attached media"] [role="listitem"]').length === 1,
    );

    await act(async () => {
      pendingReads[1]!.finish('data:image/png;base64,T0xEMg==');
      await Promise.resolve();
    });
    const attachedItems = rootEl.querySelectorAll('[role="list"][aria-label="Attached media"] [role="listitem"]');
    expect(attachedItems).toHaveLength(1);
    expect(rootEl.textContent ?? '').not.toContain('stale-history.png');
    expect(rootEl.querySelector<HTMLImageElement>('img[src^="data:image/png;base64,"]')?.getAttribute('src')).toBe(
      `data:image/png;base64,${historyPng}`,
    );
  });
});
