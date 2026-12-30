/** @vitest-environment happy-dom */

import App from '@/App';
import { CHANGELOG } from '@/lib/changelog';
import type { CatalogBuildItem, CatalogItem } from '@/lib/types';
import Models from '@/pages/models';
import { openWhatsNew } from '@/shell/whats-new';
import { Storage } from 'happy-dom';
import { act, createElement } from 'react';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vite-plus/test';

import {
  catalogBuildRepo,
  catalogBuildSlug,
  catalogSupportedOnPlatform,
  MODEL_CATALOG,
} from '../../agent/src/catalog.js';
import type { DownloadEvent } from '../src/download.js';
import type { ApiCall } from '../src/runtime.js';
import { splitWhitespace } from '../ui/src/lib/text-scan.js';
import {
  byRole,
  deferred,
  renderPage,
  type RenderedPage,
  sequence,
  STUB_FAILURE,
  stubApi,
  stubError,
} from './render.js';

/** The app ships one What's new entry: the window opens only on its version. */
const NEWEST = CHANGELOG[0]!.version;

function catalogItemsFor(platform: NodeJS.Platform): CatalogItem[] {
  return MODEL_CATALOG.flatMap((item) => {
    if (!catalogSupportedOnPlatform(item, platform)) return [];
    const builds = item.builds
      .filter((build) => catalogSupportedOnPlatform(build, platform))
      .map((build): CatalogBuildItem & { platforms?: readonly string[] } => ({
        id: build.id,
        hfRepo: catalogBuildRepo(build, platform),
        sizeGb: build.sizeGb,
        source: build.source,
        ...(build.note !== undefined ? { note: build.note } : {}),
        ...(build.included !== undefined ? { included: build.included } : {}),
        ...(build.minMemoryGb !== undefined ? { minMemoryGb: build.minMemoryGb } : {}),
        ...(build.minGpuMemoryGb !== undefined ? { minGpuMemoryGb: build.minGpuMemoryGb } : {}),
        ...(build.preferOnUnifiedCuda ? { preferOnUnifiedCuda: true } : {}),
        ...(build.platforms !== undefined ? { platforms: build.platforms } : {}),
        slug: catalogBuildSlug(build, platform),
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
      }));
    if (builds.length === 0) return [];
    return [{ ...item, draft: undefined, builds }];
  });
}

const items: CatalogItem[] = catalogItemsFor('darwin');

/** The folder of the build every surface chooses first. */
function slugOf(item: CatalogItem): string {
  return item.builds[0].slug;
}

/** `item` with its first build on disk or not. */
function withPresent(item: CatalogItem, present: boolean): CatalogItem {
  const [first, ...rest] = item.builds;
  return { ...item, builds: [{ ...first, present }, ...rest] };
}
const visible = items.filter((item) => !item.hidden && item.category !== 'systemone');
/** The choices on the 64 GiB Mac of {@link routes}: entries whose memory floor is <= 64 GiB. */
const offeredAt64 = visible.filter((item) => item.minMemoryGb === undefined || item.minMemoryGb <= 64);
let page: RenderedPage | undefined;
let dispose: (() => void) | undefined;

beforeEach(() => {
  // Node 25 also exposes localStorage; use browser storage for these UI tests.
  vi.stubGlobal('localStorage', new Storage());
});

afterEach(() => {
  page?.unmount();
  page = undefined;
  dispose?.();
  dispose = undefined;
  window.history.replaceState({}, '', '/');
  vi.unstubAllGlobals();
});

function routes(dir = '/test/onboarding') {
  return {
    '/models': {
      models: [],
      companions: [],
      warnings: [],
      dir,
    },
    '/host': { totalMemBytes: 64 * 1024 ** 3, diskFreeBytes: null, platform: 'darwin' },
    '/catalog': { items },
    '/catalog/updates': { items: [] },
    '/downloads': { jobs: [] },
  };
}

async function mount() {
  page = await renderPage(createElement(MemoryRouter, null, createElement(Models, { onboarding: true })), (text) =>
    text.includes('Download model'),
  );
}

function button(label: string): HTMLButtonElement {
  const found = [...page!.container.querySelectorAll('button')].find((el) => el.textContent?.trim() === label);
  if (!found) throw new Error(`Missing button ${label}: ${page!.text()}`);
  return found;
}

async function waitFor(check: () => void) {
  await vi.waitFor(async () => {
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 0));
    });
    check();
  });
}

describe('first model onboarding', () => {
  it('routes an empty first-run library into onboarding without downloading anything', async () => {
    const calls: ApiCall[] = [];
    dispose = stubApi(routes('/test/first-run'), { onCall: (call) => calls.push(call) });
    page = await renderPage(createElement(App), (text) => text.includes('Download model'));
    expect(window.location.pathname).toBe('/welcome');
    expect(page.container.querySelector('aside')).toBeNull();
    expect(calls.some((call) => call.method === 'POST')).toBe(false);
    expect(page.container.querySelectorAll('input[type=radio]')).toHaveLength(offeredAt64.length);
    const selected = page.container.querySelector<HTMLInputElement>('input:checked');
    expect(selected?.value).toBe(visible.find((item) => item.isDefault)!.label);
    for (const item of items.filter((item) => item.hidden)) expect(page.text()).not.toContain(item.label);
  });

  it.each([
    [16, ['Inkling-2-Mini', 'Qwen3.8-27B'], 'Inkling-2-Mini'],
    [24, ['Inkling-2-Mini', 'Qwen3.8-27B'], 'Inkling-2-Mini'],
    [32, ['Muse-Glimmer-1.5-30B', 'Qwen4-35B-A3B', 'Inkling-2-Mini', 'Qwen3.8-27B'], 'Qwen4-35B-A3B'],
    [36, ['Muse-Glimmer-1.5-30B', 'Qwen4-35B-A3B', 'Inkling-2-Mini', 'Qwen3.8-27B'], 'Qwen4-35B-A3B'],
    [48, ['Muse-Glimmer-1.5-30B', 'Qwen4-35B-A3B', 'Inkling-2-Mini', 'Qwen3.8-27B'], 'Qwen4-35B-A3B'],
    [64, ['Muse-Glimmer-1.5-30B', 'Qwen4-35B-A3B', 'Inkling-2-Mini', 'Qwen3.8-27B'], 'Qwen4-35B-A3B'],
    [
      96,
      ['Muse-Glimmer-1.5-30B', 'Qwen4-35B-A3B', 'Inkling-2-Mini', 'Qwen3.8-27B', 'Qwen3.8-Flash-Next', 'Hy4.1-flash'],
      'Qwen4-35B-A3B',
    ],
    [
      128,
      ['Muse-Glimmer-1.5-30B', 'Qwen4-35B-A3B', 'Inkling-2-Mini', 'Qwen3.8-27B', 'Qwen3.8-Flash-Next', 'Hy4.1-flash'],
      'Qwen4-35B-A3B',
    ],
  ])('on a %i GiB Mac offers the models whose memory floor is met', async (gib, expectedLabels, expectedDefault) => {
    const floored = visible.filter((item) => item.minMemoryGb !== undefined);
    expect(floored.map((item) => item.label).sort()).toEqual([
      'Hy4.1-flash',
      'Muse-Glimmer-1.5-30B',
      'Qwen3.8-Flash-Next',
      'Qwen4-35B-A3B',
    ]);
    const mac = routes(`/test/mac-${gib}`);
    dispose = stubApi({
      ...mac,
      '/host': { totalMemBytes: gib * 1024 ** 3, diskFreeBytes: null, platform: 'darwin' },
    });
    page = await renderPage(createElement(App), (text) => text.includes('Download model'));
    const offered = [...page.container.querySelectorAll<HTMLInputElement>('input[type=radio]')].map((el) => el.value);
    expect(offered).toEqual(expectedLabels);
    const checked = page.container.querySelector<HTMLInputElement>('input:checked');
    expect(checked?.value).toBe(expectedDefault);
    expect(checked?.closest('label')?.textContent).toContain('Recommended');
    if (gib >= 64) {
      expect(page.text()).toContain('About 51.9 GB to download.');
      expect(page.text()).toContain('Build UD-Q6_K. More builds are on the Models page.');
    } else if (gib >= 32) {
      expect(page.text()).toContain('About 47.8 GB to download.');
      expect(page.text()).not.toContain('More builds are on the Models page.');
    }
    if (gib >= 32) expect(page.text()).not.toContain("larger than this computer's memory");
  });

  it.each([
    ['linux', 128],
    ['win32', 102],
  ] as const)(
    'offers Qwen4-35B-A3B as default (NVFP4-MXFP8 on Spark, UD-Q6_K at >=64 GiB / UD-Q4_K_XL at 32-63 GiB on discrete CUDA) and promotes Inkling-2-Mini on CPU-only %s (%i GiB CUDA) hosts during onboarding',
    async (platform, gpuGib) => {
      const spark = routes(`/test/spark-${platform}`);
      const platformItems = catalogItemsFor(platform);
      dispose = stubApi({
        ...spark,
        '/catalog': { items: platformItems },
        '/host': {
          totalMemBytes: 128 * 1024 ** 3,
          diskFreeBytes: null,
          platform,
          gpu: { backend: 'cuda', totalMemoryBytes: gpuGib * 1024 ** 3, isUnifiedMemory: true },
        },
      });
      page = await renderPage(createElement(App), (text) => text.includes('Download model'));
      const offered = [...page.container.querySelectorAll<HTMLInputElement>('input[type=radio]')].map((el) => el.value);
      expect(offered).toContain('Qwen4-35B-A3B');
      expect(offered).toContain('Hy4.1-flash');
      const sparkChecked = page.container.querySelector<HTMLInputElement>('input:checked');
      expect(sparkChecked?.value).toBe('Qwen4-35B-A3B');
      expect(sparkChecked?.closest('label')?.textContent).toContain('Recommended');
      expect(page.text()).toContain('Build NVFP4-MXFP8. More builds are on the Models page.');
      expect(page.text()).toContain('About 45.1 GB to download.');

      page.unmount();
      page = undefined;
      dispose();
      dispose = stubApi({
        ...spark,
        '/catalog': { items: platformItems },
        '/host': {
          totalMemBytes: 128 * 1024 ** 3,
          diskFreeBytes: null,
          platform,
          gpu: { backend: 'cuda', totalMemoryBytes: 48 * 1024 ** 3, isUnifiedMemory: false },
        },
      });
      page = await renderPage(createElement(App), (text) => text.includes('Download model'));
      expect(page.container.querySelector<HTMLInputElement>('input:checked')?.value).toBe('Qwen4-35B-A3B');
      expect(page.text()).toContain('Build UD-Q6_K. More builds are on the Models page.');
      expect(page.text()).toContain('About 51.9 GB to download.');

      page.unmount();
      page = undefined;
      dispose();
      dispose = stubApi({
        ...spark,
        '/catalog': { items: platformItems },
        '/host': {
          totalMemBytes: 48 * 1024 ** 3,
          diskFreeBytes: null,
          platform,
          gpu: { backend: 'cuda', totalMemoryBytes: 48 * 1024 ** 3, isUnifiedMemory: false },
        },
      });
      page = await renderPage(createElement(App), (text) => text.includes('Download model'));
      expect(page.container.querySelector<HTMLInputElement>('input:checked')?.value).toBe('Qwen4-35B-A3B');
      expect(page.text()).toContain('Build UD-Q4_K_XL. More builds are on the Models page.');
      expect(page.text()).toContain('About 47.8 GB to download.');

      page.unmount();
      page = undefined;
      dispose();
      dispose = stubApi({
        ...spark,
        '/catalog': { items: platformItems },
        '/host': {
          totalMemBytes: 128 * 1024 ** 3,
          diskFreeBytes: null,
          platform,
          gpu: { backend: 'cpu', totalMemoryBytes: 128 * 1024 ** 3 },
        },
      });
      page = await renderPage(createElement(App), (text) => text.includes('Download model'));
      const cpuOffered = [...page.container.querySelectorAll<HTMLInputElement>('input[type=radio]')].map(
        (el) => el.value,
      );
      expect(cpuOffered).not.toContain('Qwen4-35B-A3B');
      expect(cpuOffered).not.toContain('Hy4.1-flash');
      const cpuChecked = page.container.querySelector<HTMLInputElement>('input:checked');
      expect(cpuChecked?.value).toBe('Inkling-2-Mini');
      expect(cpuChecked?.closest('label')?.textContent).toContain('Recommended');
    },
  );

  it('opens the Models page, not onboarding, when the models folder is a link to a missing disk', async () => {
    const sentence =
      'The models folder /Users/x/.mlx-node/models is a link to /Volumes/Disk/models, which is not available. Connect that disk, or change the link, then try again.';
    dispose = stubApi({
      ...routes(),
      '/models': stubError('E_UNAVAILABLE', sentence, 'models-dir-unavailable'),
    });
    page = await renderPage(createElement(App), (text) => text.includes(sentence));
    // Mutation: drop the reason branch from the gate → it stays on the Overview → red.
    expect(window.location.pathname).toBe('/models');
    expect(page.text()).not.toContain('No local models yet');
    expect(page.text()).not.toContain('Download model');
  });

  it('keeps any other model list failure on the Overview', async () => {
    dispose = stubApi({ ...routes(), '/models': stubError('E_UNAVAILABLE', 'Dashboard database is unavailable') });
    page = await renderPage(createElement(App), (text) => text.includes('Failed to load models'));
    expect(window.location.pathname).toBe('/');
  });

  it('keeps returning users in their existing workspace', async () => {
    dispose = stubApi({
      ...routes(),
      '/models': { ...routes()['/models'], models: [{ name: 'existing', sizeBytes: 100 }] },
    });
    page = await renderPage(createElement(App), (text) => text.includes('1 installed'));
    expect(window.location.pathname).toBe('/');
    expect(page.container.querySelector('aside')).not.toBeNull();
  });

  it('opens the workspace right away with model placeholders while /models is still loading', async () => {
    const library = deferred({
      ...routes('/test/slow-library')['/models'],
      models: [{ name: 'existing', sizeBytes: 100 }],
    });
    dispose = stubApi({ ...routes('/test/slow-library'), '/models': library.body });
    page = await renderPage(createElement(App), (text) => text.includes('Overview'));
    expect(window.location.pathname).toBe('/');
    expect(page.container.querySelector('aside')).not.toBeNull();
    expect(page.text()).not.toContain('Opening your workspace');
    const localTile = (): HTMLElement | null => byRole(page!.container, 'group', 'Local models');
    const modelsRow = (): Element | null | undefined => {
      const health = byRole(page!.container, 'region', 'Health');
      return [...(health?.querySelectorAll('dt') ?? [])].find((dt) => dt.textContent?.trim() === 'Models')
        ?.nextElementSibling;
    };
    expect(localTile()?.querySelector('[data-placeholder]')).not.toBeNull();
    expect(modelsRow()?.querySelector('[data-placeholder]')).not.toBeNull();
    expect(modelsRow()?.textContent).not.toContain('—');

    await act(async () => library.release());
    await waitFor(() => expect(page!.text()).toContain('1 installed'));
    expect(window.location.pathname).toBe('/');
    expect(localTile()?.querySelector('[data-placeholder]')).toBeNull();
    expect(modelsRow()?.querySelector('[data-placeholder]')).toBeNull();
  });

  it('disarms the first-run redirect when the user navigates away before /models settles', async () => {
    const library = deferred(routes('/test/navigated-away')['/models']);
    dispose = stubApi({ ...routes('/test/navigated-away'), '/models': library.body });
    page = await renderPage(createElement(App), (text) => text.includes('Overview'));
    expect(window.location.pathname).toBe('/');
    await act(async () => page!.container.querySelector<HTMLAnchorElement>('nav a[href="/models"]')!.click());
    await waitFor(() => expect(window.location.pathname).toBe('/models'));

    await act(async () => library.release());
    await waitFor(() => expect(page!.text()).toContain('No local models yet'));
    expect(window.location.pathname).toBe('/models');
    expect(page.container.querySelector('aside')).not.toBeNull();
  });

  it('disarms the first-run redirect on query-only Overview drilldown navigation before /models settles', async () => {
    const library = deferred(routes('/test/query-drilldown')['/models']);
    dispose = stubApi({ ...routes('/test/query-drilldown'), '/models': library.body });
    page = await renderPage(createElement(App), (text) => text.includes('Overview'));
    expect(window.location.pathname).toBe('/');
    expect(window.location.search).toBe('');

    const trigger = byRole(page.container, 'button', 'Open Turns details');
    expect(trigger).not.toBeNull();
    await act(async () => trigger!.click());
    await waitFor(() => expect(window.location.search).toBe('?detail=turns'));

    await act(async () => library.release());
    await waitFor(() =>
      expect(byRole(page!.container, 'group', 'Local models')?.querySelector('[data-placeholder]')).toBeNull(),
    );
    expect(window.location.pathname).toBe('/');
    expect(window.location.search).toBe('?detail=turns');
    expect(page.container.querySelector('aside')).not.toBeNull();
    expect(byRole(document.body, 'region', 'Turns')).not.toBeNull();
  });

  it("does not reopen What's new after manual dismissal while /models settles", async () => {
    const calls: ApiCall[] = [];
    const library = deferred({
      ...routes('/test/whats-new-manual-dismiss')['/models'],
      models: [{ name: 'existing', sizeBytes: 100 }],
    });
    const whatsNewBody = { current: NEWEST, show: true };
    dispose = stubApi(
      {
        ...routes('/test/whats-new-manual-dismiss'),
        '/models': library.body,
        '/app/whats-new': whatsNewBody,
        'POST /app/whats-new/seen': { current: NEWEST, show: false },
      },
      { onCall: (call) => calls.push(call) },
    );
    page = await renderPage(createElement(App), (text) => text.includes('Overview'));
    await waitFor(() => expect(calls.some((call) => call.path === '/api/models')).toBe(true));
    expect(calls.some((call) => call.path === '/api/app/whats-new')).toBe(false);

    await act(async () => openWhatsNew());
    await waitFor(() =>
      expect(byRole(document.body, 'dialog')?.textContent).toContain(`What's new in Portato ${NEWEST}`),
    );

    await act(async () => library.release());
    await waitFor(() => expect(page!.text()).toContain('1 installed'));
    await waitFor(() =>
      expect(calls.filter((call) => call.method === 'GET' && call.path === '/api/app/whats-new')).toHaveLength(2),
    );
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 50));
    });

    const done = byRole(document.body, 'button', 'Got it');
    expect(done).not.toBeNull();
    await act(async () => done!.click());
    await waitFor(() => expect(byRole(document.body, 'dialog')).toBeNull());

    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 850));
    });
    expect(byRole(document.body, 'dialog')).toBeNull();
  });

  it('ignores a late deferred /app/whats-new response after manual dismissal', async () => {
    const calls: ApiCall[] = [];
    const library = deferred({
      ...routes('/test/whats-new-late-auto')['/models'],
      models: [{ name: 'existing', sizeBytes: 100 }],
    });
    const whatsNewBody = { current: NEWEST, show: true };
    const deferredAuto = deferred(whatsNewBody);
    dispose = stubApi(
      {
        ...routes('/test/whats-new-late-auto'),
        '/models': library.body,
        '/app/whats-new': sequence(whatsNewBody, deferredAuto.body),
        'POST /app/whats-new/seen': { current: NEWEST, show: false },
      },
      { onCall: (call) => calls.push(call) },
    );
    page = await renderPage(createElement(App), (text) => text.includes('Overview'));

    await act(async () => openWhatsNew());
    await waitFor(() =>
      expect(byRole(document.body, 'dialog')?.textContent).toContain(`What's new in Portato ${NEWEST}`),
    );

    await act(async () => library.release());
    await waitFor(() =>
      expect(calls.filter((call) => call.method === 'GET' && call.path === '/api/app/whats-new')).toHaveLength(2),
    );

    const done = byRole(document.body, 'button', 'Got it');
    expect(done).not.toBeNull();
    await act(async () => done!.click());
    await waitFor(() => expect(byRole(document.body, 'dialog')).toBeNull());

    await act(async () => deferredAuto.release());
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 850));
    });
    expect(byRole(document.body, 'dialog')).toBeNull();
  });

  it('defers /app/whats-new until the first-run check settles and skips it when redirecting to onboarding', async () => {
    const calls: ApiCall[] = [];
    const emptyLibrary = deferred(routes('/test/whats-new-first-run')['/models']);
    dispose = stubApi(
      {
        ...routes('/test/whats-new-first-run'),
        '/models': emptyLibrary.body,
        '/app/whats-new': { current: NEWEST, show: false },
      },
      { onCall: (call) => calls.push(call) },
    );
    page = await renderPage(createElement(App), (text) => text.includes('Overview'));
    await waitFor(() => expect(calls.some((call) => call.path === '/api/models')).toBe(true));
    expect(calls.some((call) => call.path === '/api/app/whats-new')).toBe(false);

    await act(async () => emptyLibrary.release());
    await waitFor(() => expect(window.location.pathname).toBe('/welcome'));
    await waitFor(() => expect(page!.text()).toContain('Download model'));
    expect(calls.some((call) => call.path === '/api/app/whats-new')).toBe(false);

    page.unmount();
    page = undefined;
    dispose();
    dispose = undefined;
    window.history.replaceState({}, '', '/');

    calls.length = 0;
    const returningLibrary = deferred({
      ...routes('/test/whats-new-returning')['/models'],
      models: [{ name: 'existing', sizeBytes: 100 }],
    });
    dispose = stubApi(
      {
        ...routes('/test/whats-new-returning'),
        '/models': returningLibrary.body,
        '/app/whats-new': { current: NEWEST, show: false },
      },
      { onCall: (call) => calls.push(call) },
    );
    page = await renderPage(createElement(App), (text) => text.includes('Overview'));
    await waitFor(() => expect(calls.some((call) => call.path === '/api/models')).toBe(true));
    expect(calls.some((call) => call.path === '/api/app/whats-new')).toBe(false);

    await act(async () => returningLibrary.release());
    await waitFor(() => expect(calls.some((call) => call.path === '/api/app/whats-new')).toBe(true));
    expect(window.location.pathname).toBe('/');
  });

  it('remembers Set up later for this model library', async () => {
    const dir = '/test/skipped-onboarding';
    dispose = stubApi(routes(dir));
    page = await renderPage(createElement(App), (text) => text.includes('Download model'));
    await act(async () => button('Set up later').click());
    await waitFor(() => expect(page!.text()).toContain('Overview'));
    expect(localStorage.getItem(`mlx-node:onboarding:v1:${dir}`)).toBe('done');
    expect(window.location.pathname).toBe('/');

    page.unmount();
    page = await renderPage(createElement(App), (text) => text.includes('Choose your first model'));
    expect(window.location.pathname).toBe('/');
    const resume = page.container.querySelector<HTMLAnchorElement>('a[href="/welcome"]');
    expect(resume).not.toBeNull();
    await act(async () => resume!.click());
    await waitFor(() => expect(page!.text()).toContain('Download model'));
    expect(window.location.pathname).toBe('/welcome');
  });

  it.each(['Set up later', 'Explore while downloading', 'Portato home'])(
    'waits for the library before allowing %s from a direct welcome visit',
    async (action) => {
      const dir = `/test/delayed-library/${action}`;
      const library = deferred(routes(dir)['/models']);
      window.history.replaceState({}, '', '/welcome');
      dispose = stubApi({
        ...routes(dir),
        '/models': library.body,
        ...(action === 'Explore while downloading'
          ? {
              '/downloads': {
                jobs: [
                  { id: 'ongoing', slug: slugOf(visible[0]), repo: visible[0].builds[0].hfRepo, state: 'running' },
                ],
              },
            }
          : {}),
      });
      page = await renderPage(createElement(App), (text) => text.includes('Choose your first model'));
      const control = () =>
        action === 'Portato home'
          ? page!.container.querySelector<HTMLButtonElement>('[aria-label="Portato home"]')!
          : button(action);
      await waitFor(() => expect(control().disabled).toBe(true));
      await act(async () => control().click());
      expect(window.location.pathname).toBe('/welcome');

      await act(async () => library.release());
      await waitFor(() => expect(control().disabled).toBe(false));
      await act(async () => control().click());
      await waitFor(() => expect(window.location.pathname).toBe('/'));
      expect(localStorage.getItem(`mlx-node:onboarding:v1:${dir}`)).toBe('done');

      page.unmount();
      page = await renderPage(createElement(App), (text) => text.includes('Choose your first model'));
      expect(window.location.pathname).toBe('/');
    },
  );

  it('keeps exits disabled after a library failure until retry identifies the library', async () => {
    const dir = '/test/retry-library';
    const library = deferred(routes(dir)['/models']);
    window.history.replaceState({}, '', '/welcome');
    dispose = stubApi({ ...routes(dir), '/models': sequence(STUB_FAILURE, library.body) });
    page = await renderPage(createElement(App), (text) => text.includes('Try again'));
    const home = page.container.querySelector<HTMLButtonElement>('[aria-label="Portato home"]')!;
    expect(splitWhitespace(home.className)).toEqual(expect.arrayContaining(['font-heading', 'text-strong']));
    expect(button('Set up later').disabled).toBe(true);
    expect(home.disabled).toBe(true);
    await act(async () => {
      button('Set up later').click();
      home.click();
    });
    expect(window.location.pathname).toBe('/welcome');

    await act(async () => button('Try again').click());
    expect(button('Set up later').disabled).toBe(true);
    await act(async () => library.release());
    await waitFor(() => expect(button('Set up later').disabled).toBe(false));
    await act(async () => button('Set up later').click());
    await waitFor(() => expect(window.location.pathname).toBe('/'));
    expect(localStorage.getItem(`mlx-node:onboarding:v1:${dir}`)).toBe('done');
  });

  it('keeps deliberate workspace navigation out of the first-launch redirect', async () => {
    window.history.replaceState({}, '', '/models');
    dispose = stubApi(routes('/test/direct-models'));
    page = await renderPage(createElement(App), (text) => text.includes('No local models yet'));
    await act(async () => page!.container.querySelector<HTMLAnchorElement>('nav a[href="/"]')!.click());
    await waitFor(() => expect(page!.text()).toContain('Choose your first model'));
    expect(window.location.pathname).toBe('/');
    expect(page.container.querySelector('aside')).not.toBeNull();
  });

  it('offers one choice per model and names the build of a model with more builds in the dock', async () => {
    dispose = stubApi({
      ...routes('/test/builds'),
      '/host': { totalMemBytes: 128 * 1024 ** 3, diskFreeBytes: null, platform: 'darwin' },
    });
    await mount();
    const radios = [...page!.container.querySelectorAll<HTMLInputElement>('input[type=radio]')];
    const muse = 'Muse-Glimmer-1.5-30B';
    expect(radios.map((radio) => radio.value)).toEqual([
      muse,
      ...visible.map((item) => item.label).filter((label) => label !== muse),
    ]);
    const qwen4 = visible.find((item) => item.isDefault === true)!;
    expect(qwen4.label).toBe('Qwen4-35B-A3B');
    expect(qwen4.builds.length).toBeGreaterThan(1);
    expect(page!.text()).toContain('Build UD-Q6_K. More builds are on the Models page.');
    expect(page!.text()).toContain('About 51.9 GB to download.');
    const single = visible.find((item) => item.label === 'Qwen3.8-Flash-Next');
    expect(single).toBeDefined();
    if (single !== undefined) {
      await act(async () => page!.container.querySelector<HTMLInputElement>(`input[value="${single.label}"]`)!.click());
      expect(page!.text()).not.toContain('More builds are on the Models page.');
      expect(page!.text()).toContain(`About ${single.builds[0].sizeGb} GB to download.`);
    }

    page!.unmount();
    page = undefined;
    dispose!();

    // Below 64 GiB (e.g. 48 GiB darwin), Qwen4-35B-A3B has only UD-Q4_K_XL, so "More builds" disappears.
    dispose = stubApi({
      ...routes('/test/builds-48'),
      '/host': { totalMemBytes: 48 * 1024 ** 3, diskFreeBytes: null, platform: 'darwin' },
    });
    await mount();
    expect(page!.container.querySelector<HTMLInputElement>('input:checked')?.value).toBe('Qwen4-35B-A3B');
    expect(page!.text()).not.toContain('More builds are on the Models page.');
    expect(page!.text()).toContain('About 47.8 GB to download.');
  });

  it('stands a model for its build on disk when that is not its first build', async () => {
    const inkling = visible.find((item) => item.label === 'Qwen3.8-27B')!;
    const [first, second, ...rest] = inkling.builds;
    const onDisk: CatalogItem = { ...inkling, builds: [first, { ...second, present: true }, ...rest] };
    dispose = stubApi({
      ...routes('/test/second-build'),
      '/catalog': { items: items.map((item) => (item.label === inkling.label ? onDisk : item)) },
    });
    await mount();
    const choice = page!.container.querySelector<HTMLInputElement>(`input[value="${inkling.label}"]`)!;
    const card = choice.closest('label')!;
    // Mutation: Onboarding reads builds[0] → the first build's size and "One-time download" → red.
    expect(card.textContent).toContain(`~${second.sizeGb} GB · Downloaded`);
    expect(card.textContent).toContain('On this computer');
  });

  it.each<[string, Partial<CatalogBuildItem>, string]>([
    ['held', { heldBy: 'UD-Q4_K_M' }, 'Holds UD-Q4_K_M'],
    [
      'locked',
      {
        blockedByForeignDir: true,
        blocker: {
          kind: 'directory',
          fileCount: 1,
          sizeBytes: 10,
          truncated: false,
          names: ['a.txt'],
          listed: false,
          modelLike: false,
          holdsModel: false,
          linkTarget: null,
          dangling: false,
          linkToFile: false,
          locked: true,
        },
      },
      'No access',
    ],
    [
      'needs-update',
      {
        blockedByForeignDir: true,
        blocker: {
          kind: 'directory',
          fileCount: 2,
          sizeBytes: 10,
          truncated: false,
          names: ['a.gguf', 'config.json'],
          listed: false,
          modelLike: true,
          holdsModel: true,
          linkTarget: null,
          dangling: false,
          linkToFile: false,
          locked: false,
        },
      },
      'Folder needs update',
    ],
  ])('names a %s folder for what it is, not as one that needs cleanup', async (_name, change, word) => {
    const qwen = visible.find((item) => item.isDefault === true)!;
    const [first, ...rest] = qwen.builds;
    const blockedEntry: CatalogItem = { ...qwen, builds: [{ ...first, ...change }, ...rest] };
    dispose = stubApi({
      ...routes(`/test/blocked-${_name}`),
      '/catalog': { items: items.map((item) => (item.label === qwen.label ? blockedEntry : item)) },
    });
    await mount();
    const card = page!.container.querySelector<HTMLInputElement>(`input[value="${qwen.label}"]`)!.closest('label')!;
    expect(card.textContent).toContain(`~${first.sizeGb} GB · ${word}`);
    expect(card.textContent).not.toContain('needs cleanup');
  });

  it('downloads the chosen model and waits for refreshed install state before continuing', async () => {
    const chosen = visible[1];
    const calls: ApiCall[] = [];
    let listener: ((event: DownloadEvent) => void) | undefined;
    const refreshed = deferred({ items: items.map((item) => withPresent(item, item.label === chosen.label)) });
    dispose = stubApi(
      {
        ...routes(),
        '/catalog': sequence({ items }, refreshed.body),
        '/downloads': sequence({ jobs: [] }, { id: 'chosen-job', slug: slugOf(chosen), repo: chosen.builds[0].hfRepo }),
        '/downloads/chosen-job': { cancelled: true, id: 'chosen-job' },
      },
      {
        onCall: (call) => calls.push(call),
        subscribe: (_id, fn) => {
          listener = fn;
          return () => {
            listener = undefined;
          };
        },
      },
    );
    await mount();
    const radio = page!.container.querySelector<HTMLInputElement>(`input[value="${chosen.label}"]`)!;
    await act(async () => radio.click());
    expect(radio.checked).toBe(true);
    await act(async () => button('Download model').click());
    await waitFor(() => expect(listener).toBeDefined());
    expect(calls.find((call) => call.method === 'POST')?.body).toEqual({ slug: slugOf(chosen) });
    await act(async () => listener!({ type: 'done', id: 'chosen-job', outputDir: `/models/${slugOf(chosen)}` }));
    await waitFor(() => expect(page!.text()).toContain('Checking download…'));
    expect(page!.text()).not.toContain('Model ready');
    await act(async () => refreshed.release());
    await waitFor(() => expect(page!.text()).toContain('Model ready'));
    expect(page!.container.querySelector<HTMLInputElement>('input:checked')?.value).toBe(chosen.label);
  });

  it('restores an existing non-default download and recovers after cancellation', async () => {
    const chosen = visible[1];
    let listener: ((event: DownloadEvent) => void) | undefined;
    dispose = stubApi(
      {
        ...routes(),
        '/downloads': {
          jobs: [
            {
              id: 'existing-job',
              slug: slugOf(chosen),
              repo: chosen.builds[0].hfRepo,
              state: 'running',
              receivedBytes: 10,
              totalBytes: 100,
            },
          ],
        },
        '/downloads/existing-job': { cancelled: true, id: 'existing-job' },
      },
      {
        subscribe: (_id, fn) => {
          listener = fn;
          return () => {
            listener = undefined;
          };
        },
      },
    );
    page = await renderPage(createElement(MemoryRouter, null, createElement(Models, { onboarding: true })), (text) =>
      text.includes('Getting the model'),
    );
    await waitFor(() => expect(listener).toBeDefined());
    expect(page.text()).toContain('Keep the app open. You can look around while it finishes.');
    expect(page.container.querySelector<HTMLInputElement>('input:checked')?.value).toBe(chosen.label);
    expect(page.container.querySelector('fieldset')?.disabled).toBe(true);
    await act(async () => button('Cancel').click());
    await act(async () => listener!({ type: 'cancelled', id: 'existing-job' }));
    await waitFor(() => expect(page!.text()).toContain('Download model'));
    expect(page.container.querySelector('fieldset')?.disabled).toBe(false);
  });

  it('shows a failed download only for its model and makes retry available', async () => {
    let listener: ((event: DownloadEvent) => void) | undefined;
    dispose = stubApi(
      {
        ...routes(),
        '/downloads': {
          jobs: [{ id: 'failed-job', slug: slugOf(visible[0]), repo: visible[0].builds[0].hfRepo, state: 'running' }],
        },
        '/downloads/failed-job': {},
      },
      {
        subscribe: (_id, fn) => {
          listener = fn;
          return () => {
            listener = undefined;
          };
        },
      },
    );
    page = await renderPage(createElement(MemoryRouter, null, createElement(Models, { onboarding: true })), (text) =>
      text.includes('Getting the model'),
    );
    await waitFor(() => expect(listener).toBeDefined());
    await act(async () => listener!({ type: 'error', id: 'failed-job', message: 'Connection lost' }));
    await waitFor(() => expect(page!.text()).toContain('Download model'));
    expect(page.container.querySelector('[role=alert]')?.textContent).toContain('Connection lost');
    expect(button('Download model').disabled).toBe(false);

    await act(async () =>
      page!.container.querySelector<HTMLInputElement>(`input[value="${visible[1].label}"]`)!.click(),
    );
    expect(page.container.querySelector('[role=alert]')).toBeNull();
    expect(button('Download model').disabled).toBe(false);
    await act(async () =>
      page!.container.querySelector<HTMLInputElement>(`input[value="${visible[0].label}"]`)!.click(),
    );
    expect(page.container.querySelector('[role=alert]')?.textContent).toContain('Connection lost');
  });

  it('keeps a late start failure with the requested model after selection changes', async () => {
    const failedStart = deferred(STUB_FAILURE);
    const calls: ApiCall[] = [];
    dispose = stubApi(
      { ...routes(), '/downloads': sequence({ jobs: [] }, failedStart.body) },
      { onCall: (call) => calls.push(call) },
    );
    await mount();
    const requested = page!.container.querySelector<HTMLInputElement>('input:checked')!.value;
    const other = visible.find((item) => item.label !== requested)!;
    await act(async () => button('Download model').click());
    await waitFor(() => expect(calls.some((call) => call.method === 'POST')).toBe(true));
    await act(async () => page!.container.querySelector<HTMLInputElement>(`input[value="${other.label}"]`)!.click());
    await act(async () => failedStart.release());
    await waitFor(() => expect(button('Download model').disabled).toBe(false));
    expect(page!.container.querySelector('[role=alert]')).toBeNull();

    await act(async () => page!.container.querySelector<HTMLInputElement>(`input[value="${requested}"]`)!.click());
    expect(page!.container.querySelector('[role=alert]')?.textContent).toContain('stubbed failure for /downloads');
    expect(calls.filter((call) => call.method === 'POST')).toHaveLength(1);
  });

  it('offers a retry when library loading fails instead of offering a download', async () => {
    dispose = stubApi({ ...routes(), '/catalog': sequence(STUB_FAILURE, { items }) });
    page = await renderPage(createElement(MemoryRouter, null, createElement(Models, { onboarding: true })), (text) =>
      text.includes('Try again'),
    );
    expect(page.text()).not.toContain('Download model');
    await act(async () => button('Try again').click());
    await waitFor(() => expect(page!.text()).toContain('Download model'));
  });

  it('co-downloads an autoInstall companion draft in onboarding and waits for both before marking ready', async () => {
    const inkling = visible.find((item) => item.label === 'Inkling-2-Mini')!;
    const draft: NonNullable<CatalogItem['draft']> = {
      label: 'Inkling-2-Mini DFlash2',
      hfRepo: 'incoai/Inkling-2-Mini-DFlash2',
      sizeGb: 1,
      autoInstall: true,
      slug: 'inkling-2-mini-dflash2',
      installed: false,
      present: false,
      blockedByForeignDir: false,
      blocker: null,
      localRevision: null,
    };
    const withDraft = items.map((item) => (item.label === inkling.label ? { ...item, draft } : item));
    const buildPresent = withDraft.map((item) => (item.label === inkling.label ? withPresent(item, true) : item));
    const bothPresent = buildPresent.map((item) =>
      item.label === inkling.label ? { ...item, draft: { ...draft, present: true, installed: true } } : item,
    );
    const calls: ApiCall[] = [];
    const listeners = new Map<string, (event: DownloadEvent) => void>();
    dispose = stubApi(
      {
        ...routes(),
        '/catalog': sequence({ items: withDraft }, { items: buildPresent }, { items: bothPresent }),
        '/downloads': sequence(
          { jobs: [] },
          { id: 'inkling-build', slug: slugOf(inkling), repo: inkling.builds[0].hfRepo, kind: 'install' },
          { id: 'inkling-draft', slug: draft.slug, repo: draft.hfRepo, kind: 'install' },
        ),
        '/downloads/inkling-build': { cancelled: true, id: 'inkling-build' },
        '/downloads/inkling-draft': { cancelled: true, id: 'inkling-draft' },
      },
      {
        onCall: (call) => calls.push(call),
        subscribe: (id, fn) => {
          listeners.set(id, fn);
          return () => {
            listeners.delete(id);
          };
        },
      },
    );
    await mount();
    await act(async () => page!.container.querySelector<HTMLInputElement>(`input[value="${inkling.label}"]`)!.click());
    expect(page!.text()).toContain('Includes Inkling-2-Mini DFlash2 (1 GB) for faster replies.');

    await act(async () => button('Download model').click());
    await waitFor(() => expect(listeners.has('inkling-build') && listeners.has('inkling-draft')).toBe(true));
    expect(calls.filter((call) => call.method === 'POST').map((call) => call.body)).toEqual([
      { slug: slugOf(inkling) },
      { slug: draft.slug },
    ]);

    // Finish the main build: onboarding switches to following the queued companion draft.
    await act(async () =>
      listeners.get('inkling-build')!({ type: 'done', id: 'inkling-build', outputDir: `/models/${slugOf(inkling)}` }),
    );
    await waitFor(() => expect(page!.text()).toContain('Getting Inkling-2-Mini DFlash2'));

    // Finish the companion draft: onboarding transitions to ready.
    await act(async () =>
      listeners.get('inkling-draft')!({ type: 'done', id: 'inkling-draft', outputDir: `/models/${draft.slug}` }),
    );
    await waitFor(() => expect(page!.text()).toContain('Model ready'));
  });

  it('co-downloads Qwen4-35B-A3B UD-Q6_K and its DFlash2 companion on the 64 GiB default onboarding model and still finishes if the companion fails', async () => {
    const pick = visible.find((item) => item.isDefault === true)!;
    const draft: NonNullable<CatalogItem['draft']> = {
      label: 'Qwen4-35B-A3B DFlash2',
      hfRepo: 'RadixArk/Qwen4-35B-A3B-Dflash2',
      sizeGb: 0.79,
      autoInstall: true,
      slug: 'qwen4-35b-a3b-dflash2',
      installed: false,
      present: false,
      blockedByForeignDir: false,
      blocker: null,
      localRevision: null,
    };
    const withDraft = items.map((item) => (item.label === pick.label ? { ...item, draft } : item));
    const buildPresent = withDraft.map((item) => (item.label === pick.label ? withPresent(item, true) : item));
    const calls: ApiCall[] = [];
    const listeners = new Map<string, (event: DownloadEvent) => void>();
    dispose = stubApi(
      {
        ...routes(),
        '/catalog': sequence({ items: withDraft }, { items: buildPresent }, { items: buildPresent }),
        '/downloads': sequence(
          { jobs: [] },
          { id: 'pick-build', slug: slugOf(pick), repo: pick.builds[0].hfRepo, kind: 'install' },
          { id: 'pick-draft', slug: draft.slug, repo: draft.hfRepo, kind: 'install' },
        ),
        '/downloads/pick-build': { cancelled: true, id: 'pick-build' },
        '/downloads/pick-draft': { cancelled: true, id: 'pick-draft' },
      },
      {
        onCall: (call) => calls.push(call),
        subscribe: (id, fn) => {
          listeners.set(id, fn);
          return () => {
            listeners.delete(id);
          };
        },
      },
    );
    await mount();
    expect(page!.container.querySelector<HTMLInputElement>('input:checked')?.value).toBe('Qwen4-35B-A3B');
    expect(page!.text()).toContain('Includes Qwen4-35B-A3B DFlash2 (0.79 GB) for faster replies.');

    await act(async () => button('Download model').click());
    await waitFor(() => expect(listeners.has('pick-build') && listeners.has('pick-draft')).toBe(true));
    expect(calls.filter((call) => call.method === 'POST').map((call) => call.body)).toEqual([
      { slug: 'qwen4-35b-a3b-gguf-ud-q6_k' },
      { slug: draft.slug },
    ]);

    await act(async () =>
      listeners.get('pick-build')!({ type: 'done', id: 'pick-build', outputDir: `/models/${slugOf(pick)}` }),
    );
    await waitFor(() => expect(page!.text()).toContain('Getting Qwen4-35B-A3B DFlash2'));

    // Companion draft error must not block finishing onboarding with the installed default model.
    await act(async () =>
      listeners.get('pick-draft')!({ type: 'error', id: 'pick-draft', message: 'companion fetch failed' }),
    );
    await waitFor(() => expect(page!.text()).toContain('Model ready'));
    expect(page!.container.querySelector('[role=alert]')).toBeNull();
  });

  it('co-downloads Qwen4-35B-A3B UD-Q4_K_XL and its autoInstall DFlash2 companion on a 32 GiB darwin host', async () => {
    const qwen4 = visible.find((item) => item.label === 'Qwen4-35B-A3B')!;
    const qwen4Q4 = qwen4.builds.find((build) => build.id === 'UD-Q4_K_XL')!;
    const draft: NonNullable<CatalogItem['draft']> = {
      label: 'Qwen4-35B-A3B DFlash2',
      hfRepo: 'RadixArk/Qwen4-35B-A3B-Dflash2',
      sizeGb: 0.79,
      autoInstall: true,
      slug: 'qwen4-35b-a3b-dflash2',
      installed: false,
      present: false,
      blockedByForeignDir: false,
      blocker: null,
      localRevision: null,
    };
    const withDraft = items.map((item) => (item.label === qwen4.label ? { ...item, draft } : item));
    const buildPresent = withDraft.map((item) =>
      item.label === qwen4.label
        ? { ...item, builds: item.builds.map((b) => (b.slug === qwen4Q4.slug ? { ...b, present: true } : b)) }
        : item,
    );
    const bothPresent = buildPresent.map((item) =>
      item.label === qwen4.label ? { ...item, draft: { ...draft, present: true, installed: true } } : item,
    );
    const calls: ApiCall[] = [];
    const listeners = new Map<string, (event: DownloadEvent) => void>();
    dispose = stubApi(
      {
        ...routes('/test/qwen4-onboarding'),
        '/host': { totalMemBytes: 32 * 1024 ** 3, diskFreeBytes: null, platform: 'darwin' },
        '/catalog': sequence({ items: withDraft }, { items: buildPresent }, { items: bothPresent }),
        '/downloads': sequence(
          { jobs: [] },
          { id: 'qwen4-build', slug: qwen4Q4.slug, repo: qwen4Q4.hfRepo, kind: 'install' },
          { id: 'qwen4-draft', slug: draft.slug, repo: draft.hfRepo, kind: 'install' },
        ),
        '/downloads/qwen4-build': { cancelled: true, id: 'qwen4-build' },
        '/downloads/qwen4-draft': { cancelled: true, id: 'qwen4-draft' },
      },
      {
        onCall: (call) => calls.push(call),
        subscribe: (id, fn) => {
          listeners.set(id, fn);
          return () => {
            listeners.delete(id);
          };
        },
      },
    );
    await mount();
    expect(page!.container.querySelector<HTMLInputElement>('input:checked')?.value).toBe('Qwen4-35B-A3B');
    expect(page!.text()).toContain('About 47.8 GB to download.');
    expect(page!.text()).not.toContain('More builds are on the Models page.');
    expect(page!.text()).toContain('Includes Qwen4-35B-A3B DFlash2 (0.79 GB) for faster replies.');

    await act(async () => button('Download model').click());
    await waitFor(() => expect(listeners.has('qwen4-build') && listeners.has('qwen4-draft')).toBe(true));
    expect(calls.filter((call) => call.method === 'POST').map((call) => call.body)).toEqual([
      { slug: 'qwen4-35b-a3b-gguf' },
      { slug: 'qwen4-35b-a3b-dflash2' },
    ]);

    await act(async () =>
      listeners.get('qwen4-build')!({ type: 'done', id: 'qwen4-build', outputDir: '/models/qwen4-35b-a3b-gguf' }),
    );
    await waitFor(() => expect(page!.text()).toContain('Getting Qwen4-35B-A3B DFlash2'));

    await act(async () =>
      listeners.get('qwen4-draft')!({ type: 'done', id: 'qwen4-draft', outputDir: '/models/qwen4-35b-a3b-dflash2' }),
    );
    await waitFor(() => expect(page!.text()).toContain('Model ready'));
  });
});
