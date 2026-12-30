/**
 * @vitest-environment happy-dom
 */

import { act, createElement, type ReactElement } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import { MODEL_CATALOG } from '../../agent/src/catalog.js';
import { LoadCard } from '../ui/src/components/arc-x/load-card/load-card.js';
import { ModelBadge } from '../ui/src/components/arc-x/model-badge/model-badge.js';
import { classifyModel, ModelLogo, parseModelDisplay } from '../ui/src/components/arc-x/model-badge/model-logos.js';
import './render.js';

let mounted: { root: Root; container: HTMLElement } | undefined;

function mount(element: ReactElement): HTMLElement {
  globalThis.IS_REACT_ACT_ENVIRONMENT = true;
  const container = document.createElement('div');
  document.body.appendChild(container);
  const root = createRoot(container);
  act(() => root.render(element));
  mounted = { root, container };
  return container;
}

afterEach(() => {
  if (mounted === undefined) return;
  act(() => mounted!.root.unmount());
  mounted.container.remove();
  mounted = undefined;
});

/** The colours of the official hy.tencent.com mark. */
const HY_COLOURS = new Set(['#B3DDF2', '#0053E0', '#2AB9FF', '#ECECEE']);

/** The five rainbow bands of the official Mistral AI pixel "M" mark. */
const MISTRAL_COLOURS = ['#FFD800', '#FFAF00', '#FF8205', '#FA500F', '#E10500'] as const;

describe('classifyModel', () => {
  it('names the family of every model the catalog lists', () => {
    expect(Object.fromEntries(MODEL_CATALOG.map((entry) => [entry.label, classifyModel(entry.label)]))).toEqual({
      'Qwen3.8-27B': 'qwen',
      'Inkling-2-Mini': 'generic',
      'Muse-Glimmer-1.5-30B': 'meta',
      'Qwen4-35B-A3B': 'qwen',
      'Qwen3.8-Flash-Next': 'qwen',
      'Hy4.1-flash': 'hy',
      'Gemma-4-12B': 'gemma',
      'Nemotron-3.5-Lightning-30B-A3B': 'generic',
      'Clairic Flash (9B)': 'cloudflare',
      'Clairic (27B)': 'cloudflare',
      'CLEF Flash (9B)': 'cloudflare',
      'CLEF (27B)': 'cloudflare',
      'Clef-2 (35B-A3B)': 'cloudflare',
    });
  });

  it.each([
    ['clairic-flash-gguf', 'cloudflare'],
    ['clef-v1', 'cloudflare'],
    ['clef-2', 'cloudflare'],
    ['Clef-2-UD-Q6_K', 'cloudflare'],
    // The Local models rows of the CLEF builds: the file stem and the folder.
    ['Clef-Flash-Q8_0', 'cloudflare'],
    ['clef-gguf-q4_k_m', 'cloudflare'],
    ['gemma-4-26b-a4b-it-gguf', 'gemma'],
    ['LFM2.5-1.2B', 'liquid'],
    ['ornith-7b', 'ornith'],
    ['Agents-A1-35B', 'internscience'],
    ['qwen-agentworld-35b-a3b-gguf', 'qwen'],
    ['Qwen4-35B-A3B-UD-Q4_K_XL', 'qwen'],
    ['Qwen3.8-Flash-Next-UD-Q4_K_XL', 'qwen'],
    ['muse-glimmer-1.5-30b-gguf', 'meta'],
    ['Muse-Glimmer-1.5-30B-UD-Q4_K_XL', 'meta'],
    ['muse_glimmer', 'meta'],
    ['Llama-3.2-3B-Instruct-4bit', 'generic'],
  ])('%s is %s', (name, family) => {
    expect(classifyModel(name)).toBe(family);
  });

  it.each([
    'Hy4-flash',
    'Hy4.1-flash',
    'hy4-flash-gguf',
    'hy4.1-flash-gguf',
    'AngelSlim/Hy4-flash-GGUF',
    'AngelSlim/Hy4.1-flash-GGUF',
    'tencent/Hy4-flash',
    'tencent/Hy4.1-flash',
    'hy_v4_flash',
    'Hy4-flash-Q4_K_M',
    'Hy4.1-flash-Q4_K_M',
    'tencent/Hy3',
    'tencent/Hunyuan-A13B-Instruct',
    'Hy-MT1.5-1.8B',
    'tencent/Hy-MT1.5-1.8B-2bit-GGUF',
  ])('gives the Tencent Hy mark to %s', (name) => {
    expect(classifyModel(name)).toBe('hy');
  });

  it.each([
    'Hybrid Mamba-2 + MoE, native MTP, 1M context',
    'Nemotron-3.5-Lightning-30B-A3B',
    'nemotron_h',
    'Inkling-2-Mini',
    'inkling-2-mini-gguf',
    'Qwen3.8-Flash-Next',
    'shy-7b',
    'org/shy-7b',
    'Physics-1B',
    'tencent/WeDLM-8B',
    'hy',
  ])('does not give the Tencent Hy mark to %s', (name) => {
    expect(classifyModel(name)).not.toBe('hy');
  });

  it.each([
    'mistralai-nemochonk-nano-95b-a7b-preview',
    'mistralai/NemoChonk-Nano-95B-A7B-Preview',
    'NemoChonk-Flash-422B',
    'nemochonk',
    'Mistral-Small-3.2-24B',
    'Ministral-8B-Instruct',
    'Devstral-Small-2505',
    'Codestral-22B',
    'Pixtral-12B',
    'Mixtral-8x7B',
  ])('gives the Mistral mark to %s', (name) => {
    expect(classifyModel(name)).toBe('mistral');
  });

  it.each(['Nemotron-3.5-Lightning-30B-A3B', 'nemotron_h', 'Qwen3.8-27B', 'Inkling-2-Mini'])(
    'does not give the Mistral mark to %s',
    (name) => {
      expect(classifyModel(name)).not.toBe('mistral');
    },
  );
});

describe('the Tencent Hy mark', () => {
  function expectHyMark(svg: SVGSVGElement | null): void {
    expect(svg).not.toBeNull();
    expect(svg!.getAttribute('viewBox')).toBe('0 0 16 16');
    expect(svg!.getAttribute('aria-hidden')).toBe('true');
    expect(svg!.hasAttribute('fill')).toBe(false);
    const paths = [...svg!.querySelectorAll('path')];
    expect(paths.length).toBe(7);
    for (const path of paths) expect(HY_COLOURS.has(path.getAttribute('fill') ?? '')).toBe(true);
    expect(svg!.querySelector('[id], mask, use')).toBeNull();
  }

  it('shows on the Hy4.1-flash catalog card tile, not the monogram', () => {
    const container = mount(createElement(ModelLogo, { model: 'Hy4.1-flash', className: 'size-[18px] shrink-0' }));
    expectHyMark(container.querySelector('svg'));
    expect(container.querySelector('svg')!.getAttribute('class')).toBe('size-[18px] shrink-0');
    expect(container.textContent).toBe('');
  });

  it('shows in the chat badge for a served Hy4 model id', () => {
    const container = mount(createElement(ModelBadge, { name: 'Hy4-flash-Q4_K_M', showLogo: true }));
    const badge = container.querySelector<HTMLElement>('[data-model]')!;
    expectHyMark(badge.querySelector('svg'));
    expect(badge.textContent).toBe('Hy4-flash-Q4_K_M');
  });

  it('leaves an unknown model on its monogram', () => {
    const container = mount(createElement(ModelLogo, { model: 'Inkling-2-Mini' }));
    expect(container.querySelector('svg')).toBeNull();
    expect(container.textContent).toBe('IN');
  });
});

describe('the Mistral mark', () => {
  function expectMistralMark(svg: SVGSVGElement | null): void {
    expect(svg).not.toBeNull();
    expect(svg!.getAttribute('viewBox')).toBe('0 0 16 16');
    expect(svg!.getAttribute('aria-hidden')).toBe('true');
    expect(svg!.hasAttribute('fill')).toBe(false);
    const paths = [...svg!.querySelectorAll('path')];
    expect(paths.map((path) => path.getAttribute('fill'))).toEqual([...MISTRAL_COLOURS]);
    expect(svg!.querySelector('[id], mask, use')).toBeNull();
  }

  it('shows the rainbow M mark for NemoChonk instead of the MI monogram', () => {
    const container = mount(
      createElement(ModelLogo, {
        model: 'mistralai-nemochonk-nano-95b-a7b-preview',
        className: 'size-[18px] shrink-0',
      }),
    );
    expectMistralMark(container.querySelector('svg'));
    expect(container.querySelector('svg')!.getAttribute('class')).toBe('size-[18px] shrink-0');
    expect(container.textContent).toBe('');
  });

  it('shows in the chat badge and load card with short name, experimental flask icon, and Preview hover card', () => {
    vi.useFakeTimers();
    try {
      for (const showLogo of [true, false]) {
        const container = mount(
          createElement(ModelBadge, {
            name: 'mistralai-nemochonk-nano-95b-a7b-preview',
            showLogo,
          }),
        );
        const badge = container.querySelector<HTMLElement>('[data-model]')!;
        if (showLogo) expectMistralMark(badge.querySelector('svg:not([data-preview-icon])'));
        expect(badge.dataset.model).toBe('mistralai-nemochonk-nano-95b-a7b-preview');
        expect(badge.hasAttribute('data-preview')).toBe(true);
        expect(badge.textContent).toBe('Nemochonk-nano');
        const flask = badge.querySelector<SVGSVGElement>('[data-preview-icon]');
        expect(flask).not.toBeNull();
        expect(flask!.getAttribute('aria-hidden')).toBe('true');
      }

      const loadContainer = mount(
        createElement(LoadCard, {
          modelId: 'mistralai-nemochonk-nano-95b-a7b-preview',
          variant: 'loading',
          since: 0,
          sizeBytes: 59 * 1024 ** 3,
          now: () => 4000,
        }),
      );
      const loadBadge = loadContainer.querySelector<HTMLElement>('[data-model]')!;
      expect(loadBadge.dataset.model).toBe('mistralai-nemochonk-nano-95b-a7b-preview');
      expect(loadBadge.hasAttribute('data-preview')).toBe(true);
      expect(loadBadge.querySelector('[data-preview-icon]')).not.toBeNull();
      expect(loadBadge.querySelector('[title]')).toBeNull();
      expect(loadContainer.textContent).toContain('Nemochonk-nano');
      expect(loadContainer.textContent).not.toContain('mistralai-nemochonk-nano-95b-a7b-preview');

      // Hovering opens the Arc preview hover card with Preview badge and full checkpoint id.
      const trigger = loadBadge.querySelector<HTMLElement>('[data-preview-trigger]')!;
      act(() => {
        trigger.dispatchEvent(new PointerEvent('pointerover', { bubbles: true, pointerType: 'mouse' }));
        vi.advanceTimersByTime(300);
      });
      const tooltip = document.body.querySelector<HTMLElement>('[role="tooltip"]');
      expect(tooltip).not.toBeNull();
      expect(tooltip!.textContent).toContain('Preview');
      expect(tooltip!.textContent).toContain('mistralai-nemochonk-nano-95b-a7b-preview');
    } finally {
      vi.useRealTimers();
    }
  });

  it('omits competing native title on preview ModelBadge fit="width" while keeping it on non-preview models', () => {
    const preview = mount(
      createElement(ModelBadge, {
        name: 'mistralai-nemochonk-nano-95b-a7b-preview',
        fit: 'width',
      }),
    );
    expect(preview.querySelector('[title]')).toBeNull();

    const regular = mount(
      createElement(ModelBadge, {
        name: 'Qwen4-35B-A3B',
        fit: 'width',
      }),
    );
    expect(regular.querySelector('[title="Qwen4-35B-A3B"]')).not.toBeNull();

    const queued = mount(
      createElement(LoadCard, {
        modelId: 'Qwen4-35B-A3B',
        variant: 'other-first',
        other: 'mistralai-nemochonk-nano-95b-a7b-preview',
        since: 0,
        sizeBytes: null,
        now: () => 2000,
      }),
    );
    expect(queued.textContent).toContain('Nemochonk-nano');
    expect(queued.textContent).not.toContain('mistralai-nemochonk-nano-95b-a7b-preview');
  });

  it('shortens verbose NemoChonk preview slugs while keeping non-preview models verbatim', () => {
    expect(parseModelDisplay('mistralai-nemochonk-nano-95b-a7b-preview')).toEqual({
      name: 'Nemochonk-nano',
      preview: true,
    });
    expect(parseModelDisplay('nemochonk-nano-95b-a7b-preview')).toEqual({
      name: 'Nemochonk-nano',
      preview: true,
    });
    expect(parseModelDisplay('mistralai-nemochonk-flash-422b-a20b-preview')).toEqual({
      name: 'Nemochonk-flash',
      preview: true,
    });
    expect(parseModelDisplay('Custom-Model-Preview')).toEqual({
      name: 'Custom-Model',
      preview: true,
    });
    expect(parseModelDisplay('Qwen4-35B-A3B')).toEqual({
      name: 'Qwen4-35B-A3B',
      preview: false,
    });
    expect(parseModelDisplay('Hy4-flash')).toEqual({
      name: 'Hy4-flash',
      preview: false,
    });
    expect(parseModelDisplay('Hy4.1-flash')).toEqual({
      name: 'Hy4.1-flash',
      preview: false,
    });
  });
});
