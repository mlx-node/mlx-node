import type { UiNode } from '@mlx-node/genui/types';
import { describe, expect, it } from 'vite-plus/test';

import {
  drawnNodes,
  isMadeForPage,
  opensAsPage,
  pageFence,
  pageTitle,
} from '../ui/src/components/arc-x/gen-ui-page/page-view.js';
import type { UiEntries, UiFenceState } from '../ui/src/lib/ui-store.js';

interface Drawn extends Partial<Omit<UiNode, 'id' | 'kids'>> {
  tag: string;
  kids?: Drawn[];
}

/** A fence of the trees `roots`; ids count from the top down. */
function view(roots: Drawn[], meta: Partial<UiFenceState['meta']> = {}): UiFenceState {
  const nodes = new Map<string, UiNode>();
  const add = ({ kids, ...rest }: Drawn): string => {
    const id = String(nodes.size);
    nodes.set(id, { id, props: {}, ...rest });
    if (kids !== undefined) nodes.set(id, { ...nodes.get(id)!, kids: kids.map(add) });
    return id;
  };
  const ids = roots.map(add);
  return {
    f: 0,
    nodes,
    meta: { ordinal: 0, status: 'settled', key: '3:0:a', roots: ids, ...meta } as UiFenceState['meta'],
  };
}

const cover = (title: string): Drawn => ({ tag: 'Cover', props: { title } });
const card = (title: string | undefined, ...kids: Drawn[]): Drawn => ({
  tag: 'Card',
  props: title === undefined ? {} : { title },
  kids,
});
const heading = (text: string): Drawn => ({ tag: 'Heading', text });
const words = (text: string): Drawn => ({ tag: 'Text', text });

describe('the title of a page', () => {
  it('is that of the cover, wherever the cover stands', () => {
    expect(pageTitle(view([card('Card', heading('Days')), cover('Tokyo')]))).toBe('Tokyo');
  });

  it('is the first one in reading order when there is no cover', () => {
    expect(pageTitle(view([heading('Days'), card('Packing'), card('Later')]))).toBe('Days');
    expect(pageTitle(view([card('Packing'), heading('Days')]))).toBe('Packing');
    expect(pageTitle(view([words('Hello'), card(undefined, heading(' Days '))]))).toBe('Days');
  });

  it('passes over what has no words and what does not show', () => {
    expect(pageTitle(view([cover('  '), card(''), card('Second')]))).toBe('Second');
    expect(pageTitle(view([{ ...cover('Hidden'), hidden: true }, heading('Shown')]))).toBe('Shown');
    expect(pageTitle(view([{ ...card('Hidden', cover('Inside')), hidden: true }, heading('Shown')]))).toBe('Shown');
  });

  it('is "View" with none of them', () => {
    expect(pageTitle(view([words('Hello')]))).toBe('View');
    expect(pageTitle(view([]))).toBe('View');
  });
});

describe('the button to the page', () => {
  it('is in sight at all times for a cover, tabs and a map, at any depth', () => {
    for (const tag of ['Cover', 'Tabs', 'Route']) {
      expect(isMadeForPage(view([{ tag }]))).toBe(true);
      expect(isMadeForPage(view([card('Trip', { tag })]))).toBe(true);
    }
  });

  it('comes with the pointer for any other view, and for a map that does not show', () => {
    expect(isMadeForPage(view([card('Packing', { tag: 'Check' }, { tag: 'Timeline' })]))).toBe(false);
    expect(isMadeForPage(view([card('Trip', { tag: 'Route', hidden: true })]))).toBe(false);
  });

  it('is there for a settled view that draws', () => {
    expect(opensAsPage(view([words('Hello')]))).toBe(true);
    expect(opensAsPage(view([words('Hello')], { status: 'streaming' }))).toBe(false);
    expect(opensAsPage(view([words('Hello')], { key: undefined }))).toBe(false);
    expect(opensAsPage(view([]))).toBe(false);
    expect(opensAsPage(view([{ ...words('Hello'), hidden: true }]))).toBe(false);
  });
});

describe('the view of an open page', () => {
  const ref = { entry: 3, ordinal: 0, key: '3:0:a' };
  const entries = (...fences: UiFenceState[]): UiEntries => new Map([[3, { fences }]]);

  it('is the fence of its entry, with the values it has now', () => {
    const fence = view([words('Hello')]);
    expect(pageFence(entries(fence), ref)).toBe(fence);
  });

  it('is gone with its answer, and when the answer is written again', () => {
    expect(pageFence(undefined, ref)).toBeUndefined();
    expect(pageFence(new Map(), ref)).toBeUndefined();
    expect(pageFence(entries(), ref)).toBeUndefined();
    expect(pageFence(entries(view([words('Hello')], { key: '3:0:b' })), ref)).toBeUndefined();
    expect(pageFence(entries(view([words('Hello')], { status: 'streaming', key: undefined })), ref)).toBeUndefined();
  });

  it('is gone when nothing of it shows', () => {
    expect(pageFence(entries(view([{ ...words('Hello'), hidden: true }])), ref)).toBeUndefined();
  });
});

describe('the nodes that draw', () => {
  it('come once each, also when a node names one above it', () => {
    const fence = view([card('Loop', words('Hello'))]);
    const nodes = new Map(fence.nodes);
    nodes.set('1', { ...nodes.get('1')!, kids: ['0'] });
    expect(drawnNodes({ ...fence, nodes }).map((node) => node.id)).toEqual(['0', '1']);
  });
});
