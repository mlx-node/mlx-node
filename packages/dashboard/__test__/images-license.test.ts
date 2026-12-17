/**
 * @vitest-environment happy-dom
 */

import { imageModelLicense as catalogImageModelLicense } from '@mlx-node/image/catalog';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, describe, expect, it } from 'vite-plus/test';

import type { PartDownloads } from '../ui/src/lib/images/downloads.js';
import { imageModelLicense } from '../ui/src/lib/images/families.js';
import type { ImageRecord, ImagesState } from '../ui/src/lib/images/types.js';
import { ModelNotice } from '../ui/src/pages/images/composer-notice.js';
import { ImageComposer } from '../ui/src/pages/images/composer.js';
import { NEW_DRAFT } from '../ui/src/pages/images/draft.js';
import { LicenseNotice, markImageLicenseSeen } from '../ui/src/pages/images/license-notice.js';
import { Setup } from '../ui/src/pages/images/setup.js';
import { Versions } from '../ui/src/pages/images/versions.js';
import { forgetKeptState } from '../ui/src/pages/system-one/kept-state.js';

const QWEN_21_LICENSE_URL = 'https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE';

function makeState(modelName: string, ready = false): ImagesState {
  return {
    engineRunning: true,
    supported: true,
    minMemoryGb: 16,
    memoryGb: 64,
    models: {
      create: { task: 'create', name: modelName, ready, loaded: false, missing: ready ? [] : ['qwen-image-2.1-gguf'] },
      edit: { task: 'edit', name: modelName, ready, loaded: false, missing: ready ? [] : ['qwen-image-2.1-gguf'] },
    },
    parts: [
      {
        slug: 'qwen-image-2.1-gguf',
        repo: 'unsloth/Qwen-Image-2.1-GGUF',
        label: 'Qwen-Image-2.1',
        sizeBytes: 7_640_860_384,
        present: ready,
        folder: ready ? 'qwen-image-2.1-gguf' : null,
        tasks: ['create', 'edit'],
      },
    ],
    timings: {
      create: { fast: null, fine: null },
      edit: { fast: null, fine: null },
    },
    images: [],
    jobs: [],
    failures: [],
    folder: '/tmp/images',
  };
}

function emptyDownloads(overrides: Partial<PartDownloads> = {}): PartDownloads {
  return {
    parts: new Map(),
    paused: false,
    error: null,
    ...overrides,
  };
}

function makeRecord(model: string | null): ImageRecord {
  return {
    id: 'pic-1',
    familyId: 'pic-1',
    parentId: null,
    kind: model === null ? 'import' : 'create',
    prompt: model === null ? '' : 'A lighthouse at sunrise',
    leaveOut: '',
    width: 1024,
    height: 1024,
    seed: 42,
    steps: 20,
    speed: 'fast',
    model,
    sourceIds: [],
    createdAt: 1_700_000_000_000,
    elapsedMs: 5_000,
    bytes: 123_456,
    mimeType: 'image/png',
  };
}

describe('image model license metadata', () => {
  it('exposes Qwen Research License metadata in @mlx-node/image/catalog only for Qwen-Image-2.1', () => {
    const info = catalogImageModelLicense('Qwen-Image-2.1');
    expect(info).toBeDefined();
    expect(info?.nonCommercial).toBe(true);
    expect(info?.name).toBe('Qwen Research License Agreement');
    expect(info?.url).toBe(QWEN_21_LICENSE_URL);
    expect(info?.commercialContact).toBe('model-business@notice.qwencloud.com');

    expect(catalogImageModelLicense('Qwen-Image-2512')).toBeUndefined();
    expect(catalogImageModelLicense('Qwen-Image-Edit-2511')).toBeUndefined();
    expect(catalogImageModelLicense('toString')).toBeUndefined();
    expect(catalogImageModelLicense('constructor')).toBeUndefined();
  });

  it('resolves UI license copy only for Qwen-Image-2.1', () => {
    const info = imageModelLicense('Qwen-Image-2.1');
    expect(info).not.toBeNull();
    expect(info?.tag).toBe('Non-commercial');
    expect(info?.title).toBe('Qwen Research License');
    expect(info?.url).toBe(QWEN_21_LICENSE_URL);
    expect(info?.footnote).toContain('Hangzhou Tongyi Laboratory Technology Co., Ltd.');

    expect(imageModelLicense('Qwen-Image-2512')).toBeNull();
    expect(imageModelLicense('Qwen-Image-Edit-2511')).toBeNull();
    expect(imageModelLicense('')).toBeNull();
  });
});

describe('image model license UI', () => {
  afterEach(() => {
    localStorage.clear();
    forgetKeptState();
  });

  it('renders the full license notice on Setup before download and compact notice while downloading', () => {
    const idleHtml = renderToStaticMarkup(
      createElement(
        MemoryRouter,
        null,
        createElement(Setup, { state: makeState('Qwen-Image-2.1'), downloads: emptyDownloads() }),
      ),
    );
    expect(idleHtml).toContain('Qwen Research License');
    expect(idleHtml).toContain('Non-commercial');
    expect(idleHtml).toContain('For research and evaluation only.');
    expect(idleHtml).toContain('Hangzhou Tongyi Laboratory Technology Co., Ltd.');
    expect(idleHtml).toContain(`href="${QWEN_21_LICENSE_URL}"`);
    expect(idleHtml).toContain('target="_blank"');
    expect(idleHtml).toContain('rel="noreferrer"');

    const activeDownloads = emptyDownloads({
      parts: new Map([['qwen-image-2.1-gguf', { id: 'dl-1', active: true, received: 1024, total: 7_640_860_384 }]]),
    });
    const activeHtml = renderToStaticMarkup(
      createElement(
        MemoryRouter,
        null,
        createElement(Setup, { state: makeState('Qwen-Image-2.1'), downloads: activeDownloads }),
      ),
    );
    expect(activeHtml).toContain('Qwen Research License');
    expect(activeHtml).toContain('data-variant="compact"');
    expect(activeHtml).toContain(`href="${QWEN_21_LICENSE_URL}"`);
  });

  it('omits the Qwen license notice on Setup for non-2.1 models', () => {
    const html = renderToStaticMarkup(
      createElement(
        MemoryRouter,
        null,
        createElement(Setup, { state: makeState('Qwen-Image-2512'), downloads: emptyDownloads() }),
      ),
    );
    expect(html).not.toContain('Qwen Research License');
    expect(html).not.toContain(QWEN_21_LICENSE_URL);
  });

  it('renders compact LicenseNotice for the Models drawer', () => {
    const license = imageModelLicense('Qwen-Image-2.1')!;
    const html = renderToStaticMarkup(createElement(LicenseNotice, { license, variant: 'compact' }));
    expect(html).toContain('data-variant="compact"');
    expect(html).toContain('Qwen Research License');
    expect(html).toContain('Non-commercial');
    expect(html).toContain('Read license');
    expect(html).toContain(`href="${QWEN_21_LICENSE_URL}"`);
  });

  it('shows non-commercial license link in ModelNotice for download, active progress, resume, and retry', () => {
    const qwenHtml = renderToStaticMarkup(
      createElement(ModelNotice, { state: makeState('Qwen-Image-2.1'), task: 'create', downloads: emptyDownloads() }),
    );
    expect(qwenHtml).toContain('Non-commercial license');
    expect(qwenHtml).toContain(`href="${QWEN_21_LICENSE_URL}"`);

    const activeHtml = renderToStaticMarkup(
      createElement(ModelNotice, {
        state: makeState('Qwen-Image-2.1'),
        task: 'edit',
        downloads: emptyDownloads({
          parts: new Map([['qwen-image-2.1-gguf', { id: 'dl-1', active: true, received: 1024, total: 7_640_860_384 }]]),
        }),
      }),
    );
    expect(activeHtml).toContain('Pause');
    expect(activeHtml).toContain('Non-commercial license');
    expect(activeHtml).toContain(`href="${QWEN_21_LICENSE_URL}"`);

    const pausedHtml = renderToStaticMarkup(
      createElement(ModelNotice, {
        state: makeState('Qwen-Image-2.1'),
        task: 'create',
        downloads: emptyDownloads({ paused: true }),
      }),
    );
    expect(pausedHtml).toContain('Resume');
    expect(pausedHtml).toContain('Non-commercial license');
    expect(pausedHtml).toContain(`href="${QWEN_21_LICENSE_URL}"`);

    const retryHtml = renderToStaticMarkup(
      createElement(ModelNotice, {
        state: makeState('Qwen-Image-2.1'),
        task: 'create',
        downloads: emptyDownloads({ error: 'Network error' }),
      }),
    );
    expect(retryHtml).toContain('Try again');
    expect(retryHtml).toContain('Non-commercial license');
    expect(retryHtml).toContain(`href="${QWEN_21_LICENSE_URL}"`);

    const legacyHtml = renderToStaticMarkup(
      createElement(ModelNotice, { state: makeState('Qwen-Image-2512'), task: 'create', downloads: emptyDownloads() }),
    );
    expect(legacyHtml).not.toContain('Non-commercial');
    expect(legacyHtml).not.toContain(QWEN_21_LICENSE_URL);
  });

  it('keeps the non-commercial disclosure visible on a legacy picture when create is ready and edit is missing (Vary path)', () => {
    const createOnly = makeState('Qwen-Image-2.1', false);
    createOnly.models.create.ready = true;
    createOnly.models.create.missing = [];
    const html = renderToStaticMarkup(
      createElement(ImageComposer, {
        state: createOnly,
        downloads: emptyDownloads(),
        draftKey: 'legacy-family',
        openId: 'legacy-pic',
        openSeed: 42,
        follows: null,
        stops: null,
        failure: null,
        onRun: () => {},
      }),
    );
    expect(html).toContain('Non-commercial license');
    expect(html).toContain(`href="${QWEN_21_LICENSE_URL}"`);

    const withFailureHtml = renderToStaticMarkup(
      createElement(ImageComposer, {
        state: createOnly,
        downloads: emptyDownloads(),
        draftKey: 'legacy-family',
        openId: 'legacy-pic',
        openSeed: 42,
        follows: null,
        stops: null,
        failure: {
          id: 'fail-1',
          code: 'failed',
          message: 'Previous run failed',
          at: 1_700_000_000_000,
          job: {
            id: 'job-1',
            task: 'edit',
            kind: 'edit',
            status: 'drawing',
            prompt: 'change it',
            leaveOut: '',
            speed: 'fast',
            seed: 42,
            width: 1024,
            height: 1024,
            sourceIds: ['legacy-pic'],
            parentId: 'legacy-pic',
            familyId: 'legacy-family',
            step: 1,
            totalSteps: 20,
            preview: null,
            queuedAt: 1_700_000_000_000,
            startedAt: 1_700_000_000_000,
            stepStartedAt: null,
            estimateMs: null,
          },
        },
        onRun: () => {},
      }),
    );
    expect(withFailureHtml).toContain('non-commercial research and evaluation only');
    expect(withFailureHtml).toContain(`href="${QWEN_21_LICENSE_URL}"`);
  });

  it('shows a first-use license notice in ImageComposer when Qwen-Image-2.1 is already installed', () => {
    const readyState = makeState('Qwen-Image-2.1', true);
    const props = {
      state: readyState,
      downloads: emptyDownloads(),
      draftKey: NEW_DRAFT,
      openId: null,
      openSeed: null,
      follows: null,
      stops: null,
      failure: null,
      onRun: () => {},
    };
    const firstVisitHtml = renderToStaticMarkup(createElement(ImageComposer, props));
    expect(firstVisitHtml).toContain('Qwen Image 2.1 is for non-commercial research and evaluation only.');
    expect(firstVisitHtml).toContain(`href="${QWEN_21_LICENSE_URL}"`);

    markImageLicenseSeen(QWEN_21_LICENSE_URL);
    const afterSeenHtml = renderToStaticMarkup(createElement(ImageComposer, props));
    expect(afterSeenHtml).not.toContain('non-commercial research and evaluation only');

    forgetKeptState();
    const legacyHtml = renderToStaticMarkup(
      createElement(ImageComposer, { ...props, state: makeState('Qwen-Image-2512', true) }),
    );
    expect(legacyHtml).not.toContain(QWEN_21_LICENSE_URL);
  });

  it('shows the License detail row in Versions only for Qwen-Image-2.1 pictures', () => {
    const state = makeState('Qwen-Image-2.1', true);
    const qwenRecord = makeRecord('Qwen-Image-2.1');
    const qwenHtml = renderToStaticMarkup(
      createElement(Versions, {
        versions: [qwenRecord],
        jobs: [],
        held: [],
        shown: { record: qwenRecord, job: null, ended: null },
        models: state.models,
        onPick: () => {},
      }),
    );
    expect(qwenHtml).toContain('<dt>License</dt>');
    expect(qwenHtml).toContain('Non-commercial');
    expect(qwenHtml).toContain(`href="${QWEN_21_LICENSE_URL}"`);

    const legacyRecord = makeRecord('Qwen-Image-2512');
    const legacyHtml = renderToStaticMarkup(
      createElement(Versions, {
        versions: [legacyRecord],
        jobs: [],
        held: [],
        shown: { record: legacyRecord, job: null, ended: null },
        models: state.models,
        onPick: () => {},
      }),
    );
    expect(legacyHtml).not.toContain('<dt>License</dt>');
    expect(legacyHtml).not.toContain(QWEN_21_LICENSE_URL);
  });
});
