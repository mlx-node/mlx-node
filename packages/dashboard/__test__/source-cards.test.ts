/**
 * @vitest-environment happy-dom
 */

import { act, createElement } from 'react';
import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import { SourceCards, type SourceCardsProps } from '../ui/src/components/arc-x/source-cards/source-cards.js';
import { mount, rerender, unmountAll } from './helpers/mount.js';
import { waitFor } from './render.js';

afterEach(unmountAll);

function pages(count: number): SourceCardsProps['sources'] {
  return Array.from({ length: count }, (_, i) => ({
    title: `Page ${i + 1}`,
    url: `https://www.site${i + 1}.example/a`,
  }));
}

function cards(props: SourceCardsProps) {
  return createElement(SourceCards, props);
}

const links = (node: HTMLElement): (string | null)[] =>
  [...node.querySelectorAll('a')].map((link) => link.getAttribute('aria-label'));

describe('SourceCards', () => {
  it('names each page by its title and its site, and opens it in a new view', () => {
    const view = mount(cards({ sources: pages(2) }));
    expect(links(view)).toEqual(['Page 1, site1.example', 'Page 2, site2.example']);
    const link = view.querySelector('a')!;
    expect(link.getAttribute('href')).toBe('https://www.site1.example/a');
    expect(link.target).toBe('_blank');
    expect(link.rel).toContain('noreferrer');
    expect(view.querySelector('ul')!.getAttribute('aria-label')).toBe('Sources');
    expect(view.textContent).toContain('2 sources');
  });

  it('loads nothing from a site', () => {
    const view = mount(cards({ sources: pages(6), defaultOpen: true }));
    expect(view.querySelector('img, iframe, picture, link, source')).toBeNull();
  });

  it('shows a source that is no page without a link', () => {
    const view = mount(
      cards({
        sources: [
          { title: 'Note: vegetarian', url: null },
          { title: 'Trick', url: 'javascript:alert(1)' },
          { title: 'File', url: 'file:///etc/passwd' },
          { title: 'Broken', url: 'not an address' },
        ],
      }),
    );
    expect(view.querySelector('a')).toBeNull();
    expect(view.textContent).toContain('Note: vegetarian');
    expect(view.textContent).toContain('On this computer');
  });

  it('uses the site when a page has no title', () => {
    const view = mount(cards({ sources: [{ title: ' ', url: 'https://shop.example/x' }] }));
    expect(links(view)).toEqual(['shop.example, shop.example']);
  });

  it('draws nothing without sources', () => {
    expect(mount(cards({ sources: [] })).childElementCount).toBe(0);
  });

  it('folds the rest into a count that opens and closes, and stays the same button', async () => {
    const view = mount(cards({ sources: pages(7), max: 3 }));
    expect(links(view)).toHaveLength(3);
    const button = view.querySelector('button')!;
    button.focus();
    expect(button.textContent).toContain('4 more');
    expect(button.getAttribute('aria-expanded')).toBe('false');
    act(() => button.click());
    expect(links(view)).toHaveLength(7);
    expect(button.getAttribute('aria-expanded')).toBe('true');
    expect(document.activeElement).toBe(button);
    expect(document.getElementById(button.getAttribute('aria-controls')!)!.querySelectorAll('a')).toHaveLength(4);
    act(() => button.click());
    await waitFor(() => links(view).length === 3);
    expect(button.getAttribute('aria-expanded')).toBe('false');
  });

  it('shows one card more than the limit instead of a count of one', () => {
    const view = mount(cards({ sources: pages(4), max: 3 }));
    expect(links(view)).toHaveLength(4);
    expect(view.querySelector('button')).toBeNull();
  });

  it('follows the open prop and reports the press', () => {
    const onOpenChange = vi.fn();
    const view = mount(cards({ sources: pages(6), open: false, onOpenChange }));
    act(() => view.querySelector('button')!.click());
    expect(onOpenChange).toHaveBeenCalledWith(true);
    expect(links(view)).toHaveLength(3);
    rerender(cards({ sources: pages(6), open: true, onOpenChange }));
    expect(links(view)).toHaveLength(6);
  });
});
