/**
 * @vitest-environment happy-dom
 */

import { act, createElement, type ReactElement } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import { toast } from '../ui/src/lib/toast.js';
import type { LocalModel, ModelsResponse } from '../ui/src/lib/types.js';
import { deleteContent, LocalModels, type UsageView } from '../ui/src/pages/models/local-models.js';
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
  vi.restoreAllMocks();
  if (mounted === undefined) return;
  act(() => mounted!.root.unmount());
  mounted.container.remove();
  mounted = undefined;
  document.body.innerHTML = '';
});

function makeModel(overrides: Partial<LocalModel> & Pick<LocalModel, 'name'>): LocalModel {
  return {
    path: `/models/${overrides.name}`,
    sizeBytes: 59 * 1024 ** 3,
    fileCount: 12,
    modelType: 'nemochonk',
    quant: '4-bit',
    contextWindow: 131072,
    servedIds: [overrides.name],
    located: null,
    link: false,
    ...overrides,
  };
}

const EMPTY_USAGE: UsageView = {
  usage: new Map(),
  points: undefined,
  starts: [],
  loading: false,
  failed: false,
  usageFailed: false,
  retry: () => {},
};

describe('LocalModels delete confirmation and labels for preview checkpoints', () => {
  const FIRST_PREVIEW = 'mistralai-nemochonk-nano-95b-a7b-preview';
  const SECOND_PREVIEW = 'nemochonk-nano-95b-a7b-preview';
  const COMPANION_PREVIEW = 'mistralai-nemochonk-nano-draft-preview';

  it('keeps the exact raw checkpoint id in delete aria-labels and confirmation dialogs when display names collide', () => {
    const data: ModelsResponse = {
      dir: '/models',
      models: [
        makeModel({ name: FIRST_PREVIEW, sizeBytes: 59 * 1024 ** 3 }),
        makeModel({
          name: SECOND_PREVIEW,
          sizeBytes: 31 * 1024 ** 3,
          located: {
            from: '/Volumes/External/nemochonk',
            mode: 'shared',
            filesAvailable: true,
            filesStay: true,
          },
        }),
      ],
      companions: [
        {
          name: COMPANION_PREVIEW,
          path: `/models/${COMPANION_PREVIEW}`,
          sizeBytes: 2 * 1024 ** 3,
          fileCount: 2,
        },
      ],
      warnings: [],
    };

    const container = mount(
      createElement(
        MemoryRouter,
        null,
        createElement(LocalModels, {
          data,
          loading: false,
          error: undefined,
          retry: () => {},
          usage: EMPTY_USAGE,
          live: undefined,
          focus: null,
          onDeleted: () => {},
        }),
      ),
    );

    // Table rows show the shortened display name while delete triggers keep exact directory IDs.
    expect([...container.querySelectorAll('tbody tr [data-model]')].map((node) => node.textContent)).toEqual([
      'Nemochonk-nano',
      'Nemochonk-nano',
    ]);
    expect(container.querySelector('button[aria-label="Delete Nemochonk-nano"]')).toBeNull();
    expect(container.querySelector('button[aria-label="Remove Nemochonk-nano"]')).toBeNull();
    const deleteFirst = container.querySelector<HTMLButtonElement>(`button[aria-label="Delete ${FIRST_PREVIEW}"]`);
    const removeSecond = container.querySelector<HTMLButtonElement>(`button[aria-label="Remove ${SECOND_PREVIEW}"]`);
    expect(deleteFirst).not.toBeNull();
    expect(removeSecond).not.toBeNull();

    // Opening the first row's delete confirmation names the exact raw checkpoint directory.
    act(() => deleteFirst!.click());
    const deleteDialog = [...document.querySelectorAll<HTMLElement>('[role="dialog"]')].find((el) =>
      el.textContent?.includes('Delete model?'),
    );
    expect(deleteDialog).toBeDefined();
    expect(deleteDialog!.textContent).toContain(`This permanently removes ${FIRST_PREVIEW} (`);
    expect(deleteDialog!.textContent).not.toContain('Nemochonk-nano');

    const cancelDelete = [...deleteDialog!.querySelectorAll<HTMLButtonElement>('button')].find(
      (btn) => btn.textContent?.trim() === 'Cancel',
    )!;
    act(() => cancelDelete.click());

    // Opening the second (located) row's remove confirmation names its own exact raw checkpoint directory.
    act(() => removeSecond!.click());
    const removeDialog = [...document.querySelectorAll<HTMLElement>('[role="dialog"]')].find((el) =>
      el.textContent?.includes('Remove model?'),
    );
    expect(removeDialog).toBeDefined();
    expect(removeDialog!.textContent).toContain(`This removes ${SECOND_PREVIEW} from the app.`);
    expect(removeDialog!.textContent).not.toContain(FIRST_PREVIEW);
    expect(removeDialog!.textContent).not.toContain('Nemochonk-nano');

    const cancelRemove = [...removeDialog!.querySelectorAll<HTMLButtonElement>('button')].find(
      (btn) => btn.textContent?.trim() === 'Cancel',
    )!;
    act(() => cancelRemove.click());

    // Companion delete button aria-label and confirmation dialog also preserve the exact raw companion directory ID.
    const companionToggle = [...container.querySelectorAll<HTMLButtonElement>('button')].find((btn) =>
      btn.textContent?.includes('Companion weights (1)'),
    )!;
    act(() => companionToggle.click());
    const deleteCompanion = container.querySelector<HTMLButtonElement>(
      `button[aria-label="Delete companion ${COMPANION_PREVIEW}"]`,
    );
    expect(deleteCompanion).not.toBeNull();
    act(() => deleteCompanion!.click());
    const companionDialog = [...document.querySelectorAll<HTMLElement>('[role="dialog"]')].find((el) =>
      el.textContent?.includes('Delete companion weights?'),
    );
    expect(companionDialog).toBeDefined();
    expect(companionDialog!.textContent).toContain(COMPANION_PREVIEW);
  });

  it('passes the exact raw checkpoint id to confirmation descriptions and success toasts across all delete modes', () => {
    const success = vi.spyOn(toast, 'success').mockImplementation(() => 'toast-id');
    const deleted: string[] = [];

    const cases = [
      {
        target: { name: FIRST_PREVIEW, sizeBytes: 1024 },
        toastTitle: 'Model deleted',
      },
      {
        target: {
          name: SECOND_PREVIEW,
          sizeBytes: 1024,
          located: { from: '/Volumes/Disk/model', mode: 'shared' as const, filesAvailable: true, filesStay: true },
        },
        toastTitle: 'Model removed',
      },
      {
        target: { name: FIRST_PREVIEW, sizeBytes: 1024, link: true },
        toastTitle: 'Link removed',
      },
      {
        target: { name: COMPANION_PREVIEW, sizeBytes: 1024, companion: true },
        toastTitle: 'Companion deleted',
      },
    ];

    for (const item of cases) {
      success.mockClear();
      const content = deleteContent(item.target, { onDeleted: (name) => deleted.push(name) });
      const descriptionNode = mount(createElement('div', null, content.description));
      expect(descriptionNode.textContent).toContain(item.target.name);
      act(() => mounted?.root.unmount());
      mounted?.container.remove();
      mounted = undefined;

      content.onDone?.();
      expect(success).toHaveBeenCalledWith(item.toastTitle, { description: item.target.name });
    }
    expect(deleted).toEqual([FIRST_PREVIEW, SECOND_PREVIEW, FIRST_PREVIEW, COMPANION_PREVIEW]);
  });
});
