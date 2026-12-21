/**
 * @vitest-environment happy-dom
 */

import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, describe, expect, it } from 'vite-plus/test';

import { isPartPaused, optionalParts, type PartDownloads } from '../ui/src/lib/images/downloads.js';
import { estimateMs } from '../ui/src/lib/images/shapes.js';
import { IMAGES } from '../ui/src/lib/images/strings.js';
import type { ImageJob, ImageRecord, ImagesState } from '../ui/src/lib/images/types.js';
import { AdjustChoice, ShapeChoice } from '../ui/src/pages/images/choices.js';
import { dismissRewriterHint } from '../ui/src/pages/images/composer-notice.js';
import { ImageComposer } from '../ui/src/pages/images/composer.js';
import {
  againInputOf,
  AUTO_SHAPE,
  choicesCell,
  effectiveRewritePrompt,
  inputOf,
  NEW_DRAFT,
  wantedSize,
} from '../ui/src/pages/images/draft.js';
import { markImageLicenseSeen } from '../ui/src/pages/images/license-notice.js';
import { canDeleteOptionalPart, RewritersCard } from '../ui/src/pages/images/models-drawer.js';
import { runLabel } from '../ui/src/pages/images/run-pill.js';
import { Setup } from '../ui/src/pages/images/setup.js';
import { Versions } from '../ui/src/pages/images/versions.js';
import { forgetKeptState } from '../ui/src/pages/system-one/kept-state.js';
import { footerLine } from '../ui/src/shell/status-footer.js';

function makeState(options: { ready?: boolean; peReady?: boolean } = {}): ImagesState {
  const { ready = false, peReady = false } = options;
  return {
    engineRunning: true,
    supported: true,
    minMemoryGb: 16,
    memoryGb: 64,
    models: {
      create: {
        task: 'create',
        name: 'Qwen-Image-2.1',
        ready,
        loaded: false,
        missing: ready ? [] : ['qwen-image-2.1-gguf'],
        promptRewriterReady: peReady,
      },
      edit: {
        task: 'edit',
        name: 'Qwen-Image-2.1',
        ready,
        loaded: false,
        missing: ready ? [] : ['qwen-image-2.1-gguf'],
        promptRewriterReady: peReady,
      },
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
        optional: false,
      },
      {
        slug: 'qwen-image-2.1-pe-t2i-gguf-q8_0',
        repo: 'lightx2v/Qwen-Image-2.1-PE-T2I-GGUF-Q8_0',
        label: 'Prompt rewriter (Create)',
        sizeBytes: 9_527_501_536,
        present: peReady,
        folder: peReady ? 'qwen-image-2.1-pe-t2i-gguf-q8_0' : null,
        tasks: ['create'],
        optional: true,
      },
      {
        slug: 'qwen-image-2.1-pe-i2i-gguf-q8_0',
        repo: 'lightx2v/Qwen-Image-2.1-PE-I2I-GGUF-Q8_0',
        label: 'Prompt rewriter (Edit)',
        sizeBytes: 10_449_206_144,
        present: peReady,
        folder: peReady ? 'qwen-image-2.1-pe-i2i-gguf-q8_0' : null,
        tasks: ['edit'],
        optional: true,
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

function emptyDownloads(): PartDownloads {
  return { parts: new Map(), paused: false, error: null };
}

function makeRecord(rewrittenPrompt?: string | null): ImageRecord {
  return {
    id: 'pic-1',
    familyId: 'pic-1',
    parentId: null,
    kind: 'create',
    prompt: 'A red fox',
    ...(rewrittenPrompt !== undefined ? { rewrittenPrompt } : {}),
    leaveOut: '',
    width: 1024,
    height: 1024,
    seed: 42,
    steps: 40,
    speed: 'fine',
    model: 'Qwen-Image-2.1',
    sourceIds: [],
    createdAt: 1_700_000_000_000,
    elapsedMs: 5_000,
    bytes: 123_456,
    mimeType: 'image/png',
  };
}

function makeJob(status: ImageJob['status'], extra: Partial<ImageJob> = {}): ImageJob {
  return {
    id: 'job-1',
    task: 'create',
    kind: 'create',
    status,
    prompt: 'A red fox',
    leaveOut: '',
    speed: 'fine',
    seed: 42,
    width: 1024,
    height: 1024,
    sourceIds: [],
    parentId: null,
    familyId: null,
    step: 0,
    totalSteps: 40,
    preview: null,
    queuedAt: 1_700_000_000_000,
    startedAt: null,
    stepStartedAt: null,
    estimateMs: null,
    ...extra,
  };
}

describe('Images prompt rewriter and fine-default UI', () => {
  afterEach(() => {
    localStorage.clear();
    forgetKeptState();
  });

  it('defaults choicesCell to Auto shape and fine (40 steps) with rewritePrompt enabled', () => {
    const choices = choicesCell.get();
    expect(choices.shape).toBe(AUTO_SHAPE);
    expect(choices.speed).toBe('fine');
    expect(choices.rewritePrompt).toBe(true);
    expect(effectiveRewritePrompt(choices, false)).toBe(false);
    expect(effectiveRewritePrompt(choices, true)).toBe(true);

    expect(wantedSize(choices, false, true)).toBeNull();
    expect(wantedSize(choices, false, false)).toEqual({ width: 1024, height: 1024 });
    expect(wantedSize({ ...choices, large: true }, false, false)).toEqual({ width: 2048, height: 2048 });
    expect(IMAGES.composer.speeds.fine.note).toBe('{steps} steps. Recommended for quality and detail.');
    expect(IMAGES.composer.speeds.fast.note).toBe('{steps} steps. Faster drafts.');
  });

  it('formats rewriting status in RunPill and StatusFooter', () => {
    const job = makeJob('rewriting');
    expect(runLabel(job)).toBe('Rewriting prompt…');
    const line = footerLine({
      connected: true,
      engine: 'running',
      primary: { port: 8080, modelCount: 1, inFlight: 1 },
      runningDownloads: 0,
      chat: null,
      image: job,
      remote: null,
    });
    expect(line.line2).toBe('Rewriting prompt…');
  });

  it('excludes optional prompt rewriters from Setup initial download total', () => {
    const html = renderToStaticMarkup(
      createElement(
        MemoryRouter,
        null,
        createElement(Setup, { state: makeState({ ready: false, peReady: false }), downloads: emptyDownloads() }),
      ),
    );
    // Required part is ~7.6 GB, NOT ~27.6 GB with optional PE parts.
    expect(html).toContain('Download 7.6 GB');
    expect(html).not.toContain('Prompt rewriter');
  });

  it('renders optional prompt rewriters in their own section of ModelsDrawer without duplicate license, always showing size, paused bar, and job-busy delete guard', () => {
    const missingState = makeState({ ready: true, peReady: false });
    const missingHtml = renderToStaticMarkup(
      createElement(RewritersCard, {
        state: missingState,
        parts: optionalParts(missingState),
        downloads: emptyDownloads(),
        onDeletePart: () => {},
      }),
    );
    expect(missingHtml).toContain('Prompt rewriters (recommended)');
    expect(missingHtml).toContain('Optional — expands short prompts for better quality.');
    expect(missingHtml).toContain('Prompt rewriter (Create)');
    expect(missingHtml).toContain('Prompt rewriter (Edit)');
    expect(missingHtml).toContain('Download 9.5 GB');
    expect(missingHtml).toContain('Download 10.4 GB');
    expect(missingHtml).not.toContain('Qwen Research License');

    // Per-part paused progress keeps PartsBar visible for the paused part while sibling stays active.
    const perPartDownloads: PartDownloads = {
      parts: new Map([
        [
          'qwen-image-2.1-pe-t2i-gguf-q8_0',
          { id: 'dl-t2i', active: false, paused: true, received: 4_000_000_000, total: 9_527_501_536 },
        ],
        [
          'qwen-image-2.1-pe-i2i-gguf-q8_0',
          { id: 'dl-i2i', active: true, paused: false, received: 1_000_000_000, total: 10_449_206_144 },
        ],
      ]),
      paused: false,
      error: null,
    };
    expect(isPartPaused(perPartDownloads, 'qwen-image-2.1-pe-t2i-gguf-q8_0')).toBe(true);
    expect(isPartPaused(perPartDownloads, 'qwen-image-2.1-pe-i2i-gguf-q8_0')).toBe(false);
    const pausedHtml = renderToStaticMarkup(
      createElement(RewritersCard, {
        state: missingState,
        parts: optionalParts(missingState),
        downloads: perPartDownloads,
        onDeletePart: () => {},
      }),
    );
    expect(pausedHtml).toContain('Resume');
    expect(pausedHtml).toContain('Pause');
    expect(pausedHtml).toContain('4.0 of 9.5 GB');

    const readyState = makeState({ ready: true, peReady: true });
    const readyHtml = renderToStaticMarkup(
      createElement(RewritersCard, {
        state: readyState,
        parts: optionalParts(readyState),
        downloads: emptyDownloads(),
        onDeletePart: () => {},
      }),
    );
    expect(readyHtml).toContain('On this device');
    expect(readyHtml).toContain('9.5 GB');
    expect(readyHtml).toContain('10.4 GB');
    expect(readyHtml).toContain('Delete');

    // Delete is disabled while any image job is active.
    const busyState: ImagesState = { ...readyState, jobs: [makeJob('drawing')] };
    const busyHtml = renderToStaticMarkup(
      createElement(RewritersCard, {
        state: busyState,
        parts: [optionalParts(busyState)[0]!],
        downloads: emptyDownloads(),
        onDeletePart: () => {},
      }),
    );
    expect(busyHtml).toContain('disabled=""');
  });

  it('shows a muted note instead of Delete when an optional prompt rewriter shares a folder with a required part', () => {
    const base = makeState({ ready: true, peReady: true });
    const sharedState: ImagesState = {
      ...base,
      parts: base.parts.map((part) => {
        if (part.slug === 'qwen-image-2.1-gguf' || part.slug === 'qwen-image-2.1-pe-t2i-gguf-q8_0') {
          return { ...part, folder: 'shared-qwen' };
        }
        return part;
      }),
    };
    const sharedRewriter = sharedState.parts.find((part) => part.slug === 'qwen-image-2.1-pe-t2i-gguf-q8_0')!;
    const ownRewriter = sharedState.parts.find((part) => part.slug === 'qwen-image-2.1-pe-i2i-gguf-q8_0')!;
    expect(canDeleteOptionalPart(sharedState, sharedRewriter)).toBe(false);
    expect(canDeleteOptionalPart(sharedState, ownRewriter)).toBe(true);

    const sharedOnlyHtml = renderToStaticMarkup(
      createElement(RewritersCard, {
        state: sharedState,
        parts: [sharedRewriter],
        downloads: emptyDownloads(),
        onDeletePart: () => {},
      }),
    );
    expect(sharedOnlyHtml).toContain('Prompt rewriter (Create)');
    expect(sharedOnlyHtml).toContain('Shares a folder with another model.');
    expect(sharedOnlyHtml).not.toContain('Delete');
  });

  it('omits rewritePrompt when ON (best-effort), always sends rewritePrompt: false when OFF, and sends autoSize: true only for Auto shape', async () => {
    const peReadyState = makeState({ ready: true, peReady: true });
    const peMissingState = makeState({ ready: true, peReady: false });
    const draft = { text: 'A red fox', pictures: [], detached: false };

    // 1. Rewrite switched OFF while PE is ready -> explicitly sends rewritePrompt: false (never autoSize).
    const offReadyInput = await inputOf(
      draft,
      null,
      { ...choicesCell.get(), shape: AUTO_SHAPE, rewritePrompt: false },
      peReadyState,
    );
    expect(offReadyInput).toEqual({
      prompt: 'A red fox',
      sources: [],
      speed: 'fine',
      size: { width: 1024, height: 1024 },
      rewritePrompt: false,
    });

    // 2. Rewrite switched OFF while cached promptRewriterReady is false -> STILL sends rewritePrompt: false.
    const offMissingInput = await inputOf(
      draft,
      null,
      { ...choicesCell.get(), shape: AUTO_SHAPE, rewritePrompt: false },
      peMissingState,
    );
    expect(offMissingInput).toEqual({
      prompt: 'A red fox',
      sources: [],
      speed: 'fine',
      size: { width: 1024, height: 1024 },
      rewritePrompt: false,
    });

    // 3. Default ON + PE not installed -> omits rewritePrompt (best-effort) and falls back from Auto to explicit size.
    const missingPeInput = await inputOf(
      draft,
      null,
      { ...choicesCell.get(), shape: AUTO_SHAPE, rewritePrompt: true },
      peMissingState,
    );
    expect(missingPeInput).toEqual({
      prompt: 'A red fox',
      sources: [],
      speed: 'fine',
      size: { width: 1024, height: 1024 },
    });

    // 4. Create + Auto shape + default ON -> sends autoSize: true and targetResolution, omits size and rewritePrompt (best-effort).
    const autoCreateInput = await inputOf(
      draft,
      null,
      { ...choicesCell.get(), shape: AUTO_SHAPE, large: true, rewritePrompt: true },
      peReadyState,
    );
    expect(autoCreateInput).toEqual({
      prompt: 'A red fox',
      sources: [],
      speed: 'fine',
      autoSize: true,
      targetResolution: 2048,
    });

    // 5. Edit "Same shape" (editShape: null) + default ON -> omits size, autoSize, and rewritePrompt (best-effort).
    const editSameInput = await inputOf(
      draft,
      'pic-1',
      { ...choicesCell.get(), editShape: null, rewritePrompt: true },
      peReadyState,
    );
    expect(editSameInput).toEqual({
      prompt: 'A red fox',
      sources: [{ imageId: 'pic-1' }],
      speed: 'fine',
    });

    // 6. Edit "Auto" (editShape: AUTO_SHAPE) + default ON -> sends autoSize: true and targetResolution, omits rewritePrompt.
    const editAutoInput = await inputOf(
      draft,
      'pic-1',
      { ...choicesCell.get(), editShape: AUTO_SHAPE, large: false, rewritePrompt: true },
      peReadyState,
    );
    expect(editAutoInput).toEqual({
      prompt: 'A red fox',
      sources: [{ imageId: 'pic-1' }],
      speed: 'fine',
      autoSize: true,
      targetResolution: 1024,
    });

    // 7. Edit "Same shape" + rewrite OFF -> always sends rewritePrompt: false, omits size and autoSize.
    const editOffInput = await inputOf(
      draft,
      'pic-1',
      { ...choicesCell.get(), editShape: null, rewritePrompt: false },
      peReadyState,
    );
    expect(editOffInput).toEqual({
      prompt: 'A red fox',
      sources: [{ imageId: 'pic-1' }],
      speed: 'fine',
      rewritePrompt: false,
    });

    const editOffMissingInput = await inputOf(
      draft,
      'pic-1',
      { ...choicesCell.get(), editShape: null, rewritePrompt: false },
      peMissingState,
    );
    expect(editOffMissingInput).toEqual({
      prompt: 'A red fox',
      sources: [{ imageId: 'pic-1' }],
      speed: 'fine',
      rewritePrompt: false,
    });
  });

  it('renders a collapsible Rewritten prompt section in Versions only when rewrittenPrompt is present', () => {
    const state = makeState({ ready: true, peReady: true });
    const withRewrite = makeRecord('An atmospheric red fox standing in snow at golden hour');
    const html = renderToStaticMarkup(
      createElement(Versions, {
        versions: [withRewrite],
        jobs: [],
        held: [],
        shown: { record: withRewrite, job: null, ended: null },
        models: state.models,
        onPick: () => {},
      }),
    );
    expect(html).toContain('<details');
    expect(html).toContain('Rewritten prompt');
    expect(html).toContain('Copy');
    expect(html).toContain('An atmospheric red fox standing in snow at golden hour');

    const withoutRewrite = makeRecord(null);
    const plainHtml = renderToStaticMarkup(
      createElement(Versions, {
        versions: [withoutRewrite],
        jobs: [],
        held: [],
        shown: { record: withoutRewrite, job: null, ended: null },
        models: state.models,
        onPick: () => {},
      }),
    );
    expect(plainHtml).not.toContain('Rewritten prompt');
  });

  it('shows Auto size and rewriting LiveDot label while an Auto-shape job is rewriting, then real dimensions while drawing', () => {
    const state = makeState({ ready: true, peReady: true });
    const rewritingJob = makeJob('rewriting', { autoSize: true, width: 1024, height: 1024 });
    const rewritingHtml = renderToStaticMarkup(
      createElement(Versions, {
        versions: [],
        jobs: [rewritingJob],
        held: [],
        shown: { record: null, job: rewritingJob, ended: null },
        models: state.models,
        onPick: () => {},
      }),
    );
    expect(rewritingHtml).toContain('aria-label="Rewriting prompt…"');
    expect(rewritingHtml).toContain('<dt>Size</dt><dd>Auto</dd>');
    expect(rewritingHtml).not.toContain('1024 × 1024');

    const drawingJob = makeJob('drawing', {
      autoSize: true,
      width: 1344,
      height: 768,
      rewrittenPrompt: 'A wide cinematic fox running through snowy pine trees',
    });
    const drawingHtml = renderToStaticMarkup(
      createElement(Versions, {
        versions: [],
        jobs: [drawingJob],
        held: [],
        shown: { record: null, job: drawingJob, ended: null },
        models: state.models,
        onPick: () => {},
      }),
    );
    expect(drawingHtml).toContain('<dt>Size</dt><dd>1344 × 768</dd>');
    expect(drawingHtml).toContain('<details');
    expect(drawingHtml).toContain('Rewritten prompt');
    expect(drawingHtml).toContain('A wide cinematic fox running through snowy pine trees');
  });

  it('adds rewriteMs to composer ETA only when prompt rewriting is active', () => {
    const timing = { fixedMs: 1_000, msPerMegapixelStep: 500, rewriteMs: 10_000 };
    const size = { width: 1000, height: 1000 };
    const withoutRewrite = estimateMs(timing, { task: 'create', speed: 'fast', size, sources: 0, rewrite: false });
    const withRewrite = estimateMs(timing, { task: 'create', speed: 'fast', size, sources: 0, rewrite: true });
    expect(withoutRewrite).toBe(11_000);
    expect(withRewrite).toBe(21_000);

    const state = makeState({ ready: true, peReady: true });
    state.models.create.loaded = true;
    state.timings.create.fine = { fixedMs: 1_000, msPerMegapixelStep: 250, rewriteMs: 20_000 };
    const baseProps = {
      state,
      downloads: emptyDownloads(),
      draftKey: NEW_DRAFT,
      openId: null,
      openSeed: null,
      follows: null,
      stops: null,
      failure: null,
      onRun: () => {},
    };
    // With rewritePrompt ON (default): ~1s + 40 * 1.048576 * 250ms (~10.5s) + 20s = ~31s
    const onHtml = renderToStaticMarkup(createElement(ImageComposer, baseProps));
    expect(onHtml).toContain('About 31 s');

    // With rewritePrompt OFF: ~11s (rewriteMs excluded)
    choicesCell.set((prev) => ({ ...prev, rewritePrompt: false }));
    const offHtml = renderToStaticMarkup(createElement(ImageComposer, baseProps));
    expect(offHtml).toContain('About 11 s');
  });

  it('preserves autoSize, rewritePrompt, and targetResolution when reconstructing a stopped job across tabs', () => {
    const autoJob = makeJob('drawing', {
      autoSize: true,
      rewritePrompt: true,
      targetResolution: 2048,
      width: 2752,
      height: 1536,
    });
    expect(againInputOf(autoJob)).toEqual({
      prompt: 'A red fox',
      sources: [],
      autoSize: true,
      speed: 'fine',
      seed: 42,
      rewritePrompt: true,
      targetResolution: 2048,
    });

    const explicitOffJob = makeJob('drawing', {
      rewritePrompt: false,
      width: 1344,
      height: 768,
    });
    expect(againInputOf(explicitOffJob)).toEqual({
      prompt: 'A red fox',
      sources: [],
      size: { width: 1344, height: 768 },
      speed: 'fine',
      seed: 42,
      rewritePrompt: false,
    });
  });

  it('surfaces the Rewrite toggle pill when ready and shows a quiet dismissible one-time rewriter hint when neither rewriter is installed', () => {
    const QWEN_21_LICENSE_URL = 'https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE';
    markImageLicenseSeen(QWEN_21_LICENSE_URL);

    const noPeState = makeState({ ready: true, peReady: false });
    const baseProps = {
      downloads: emptyDownloads(),
      draftKey: NEW_DRAFT,
      openId: null,
      openSeed: null,
      follows: null,
      stops: null,
      failure: null,
      onRun: () => {},
      onModels: () => {},
    };
    const hintHtml = renderToStaticMarkup(createElement(ImageComposer, { ...baseProps, state: noPeState }));
    expect(hintHtml).toContain('Get rewriters');
    expect(hintHtml).not.toContain('Rewrite prompt: On');

    dismissRewriterHint();
    const afterDismissHtml = renderToStaticMarkup(createElement(ImageComposer, { ...baseProps, state: noPeState }));
    expect(afterDismissHtml).not.toContain('Get rewriters');

    const peReadyHtml = renderToStaticMarkup(
      createElement(ImageComposer, { ...baseProps, state: makeState({ ready: true, peReady: true }) }),
    );
    expect(peReadyHtml).toContain('Rewrite prompt: On');
    expect(peReadyHtml).toContain('aria-pressed="true"');
    expect(peReadyHtml).not.toContain('Get rewriters');
  });

  it('renders Auto shape chip label only when rewriteActive is true', () => {
    const state = makeState({ ready: true, peReady: true });
    const autoChoices = { ...choicesCell.get(), shape: AUTO_SHAPE };
    const activeHtml = renderToStaticMarkup(
      createElement(ShapeChoice, {
        choices: autoChoices,
        onChange: () => {},
        editing: false,
        timings: state.timings,
        pictures: 0,
        size: null,
        rewriteActive: true,
      }),
    );
    expect(activeHtml).toContain('Shape: Auto');

    const inactiveHtml = renderToStaticMarkup(
      createElement(ShapeChoice, {
        choices: autoChoices,
        onChange: () => {},
        editing: false,
        timings: state.timings,
        pictures: 0,
        size: { width: 1024, height: 1024 },
        rewriteActive: false,
      }),
    );
    expect(inactiveHtml).toContain('Shape: 1:1');

    // AdjustChoice smoke check (button mounts cleanly with and without promptRewriterReady)
    const adjustReady = renderToStaticMarkup(
      createElement(AdjustChoice, {
        choices: choicesCell.get(),
        onChange: () => {},
        lastSeed: null,
        promptRewriterReady: true,
      }),
    );
    expect(adjustReady).toContain('Adjust');
  });
});
