/**
 * @vitest-environment happy-dom
 */

import { createElement } from 'react';
import { afterEach, describe, expect, it } from 'vite-plus/test';

import { Message } from '../ui/src/components/arc-x/message/message.js';
import { formatClock } from '../ui/src/lib/format.js';
import { cssRules, cssValue } from './helpers/css-rules.js';
import { mount, unmountAll } from './helpers/mount.js';

afterEach(unmountAll);

const CSS = 'components/arc-x/message/message.module.css';

describe('Message caption', () => {
  it('draws one line under the body, before the footer, outside it', () => {
    const container = mount(
      createElement(Message, {
        role: 'user',
        variant: 'chat',
        ts: 1,
        caption: 'Sent while working · 14:02',
        footer: createElement('button', { type: 'button' }, 'Copy'),
        children: 'use pnpm',
      }),
    );
    const article = container.querySelector('article')!;
    const parts = Array.from(article.children).map((child) => child.textContent);
    expect(parts).toEqual(['use pnpm', 'Sent while working · 14:02', 'Copy']);
    const footer = article.lastElementChild!;
    expect(footer.textContent).not.toContain('Sent while working');
  });

  it('no caption, no line', () => {
    const container = mount(createElement(Message, { role: 'user', variant: 'chat', children: 'hello' }));
    expect(container.querySelector('article')!.children).toHaveLength(1);
  });

  it('the caption is shown with no hover; the footer keeps its hover rule', () => {
    const rules = cssRules(CSS);
    expect(cssValue(rules, '.caption', 'opacity')).toBeUndefined();
    expect(rules.some((rule) => rule.selectors.some((s) => s.includes('.caption') && s.includes(':hover')))).toBe(
      false,
    );
    expect(cssValue(rules, '.caption', 'color')).toBe('var(--text-muted)');
    expect(cssValue(rules, '.caption', 'font-size')).toBe('var(--text-xs)');
    expect(cssValue(rules, '.caption', 'text-align')).toBe('right');
    expect(cssValue(rules, '.footer', 'opacity')).toBe('0');
    expect(cssValue(rules, '.root:hover > .footer', 'opacity')).toBe('1');
  });
});

describe('Message timestamp tooltip', () => {
  const ts = 1700000000000;

  it('chat bubbles have no hover title attribute while keeping aria-label with time', () => {
    const clock = formatClock(ts);
    for (const [role, word] of [
      ['user', 'You'],
      ['assistant', 'Assistant'],
    ] as const) {
      const container = mount(
        createElement(Message, {
          role,
          variant: 'chat',
          ts,
          children: 'hello',
        }),
      );
      const article = container.querySelector('article')!;
      expect(article.hasAttribute('title')).toBe(false);
      expect(article.getAttribute('aria-label')).toBe(`${word}, ${clock}`);
    }
  });

  it('transcript variant keeps its <time title> and has no title on <article>', () => {
    const clock = formatClock(ts);
    const iso = new Date(ts).toISOString();
    const container = mount(
      createElement(Message, {
        role: 'assistant',
        variant: 'transcript',
        label: 'Assistant',
        ts,
        children: 'hello',
      }),
    );
    const article = container.querySelector('article')!;
    const time = container.querySelector('time')!;
    expect(article.hasAttribute('title')).toBe(false);
    expect(article.getAttribute('aria-label')).toBe(`Assistant, ${clock}`);
    expect(time.getAttribute('dateTime')).toBe(iso);
    expect(time.getAttribute('title')).toBe(iso);
    expect(time.textContent).toBe(clock);
  });
});
