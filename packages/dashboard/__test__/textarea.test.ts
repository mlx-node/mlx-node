/** @vitest-environment happy-dom */
import { act, createElement, createRef } from 'react';
import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import { Textarea } from '../ui/src/components/arc/textarea/textarea.js';
import { flush, mount, rerender, unmountAll } from './helpers/mount.js';
import { byLabel, byRole, skipAnimations } from './render.js';

skipAnimations(true);

afterEach(async () => {
  await flush();
  unmountAll();
});

const describedBy = (field: HTMLElement): string[] =>
  (field.getAttribute('aria-describedby') ?? '')
    .split(' ')
    .filter((id) => id !== '')
    .map((id) => document.getElementById(id)?.querySelector('span')?.textContent ?? '');

describe('Textarea', () => {
  it('ties the label, the hint and the error to the field', () => {
    const ref = createRef<HTMLTextAreaElement>();
    const props = { label: 'What to do', description: '12 characters', ref };
    const page = mount(createElement(Textarea, props));
    const field = byLabel(page, 'What to do');
    expect(field).toBe(ref.current);
    expect(field?.getAttribute('aria-invalid')).toBeNull();
    expect(describedBy(field!)).toEqual(['12 characters']);
    rerender(createElement(Textarea, { ...props, description: '4,000 characters', error: 'Too long' }));
    expect(field?.getAttribute('aria-invalid')).toBe('true');
    expect(describedBy(field!)).toEqual(['4,000 characters', 'Too long']);
    expect(byRole(page, 'alert')?.textContent).toContain('Too long');
  });

  it('passes the field its own props', () => {
    const onChange = vi.fn();
    const page = mount(
      createElement(Textarea, { label: 'Note', rows: 6, maxLength: 400, defaultValue: 'a', onChange }),
    );
    const field = byLabel(page, 'Note') as HTMLTextAreaElement;
    expect(field.getAttribute('rows')).toBe('6');
    expect([field.maxLength, field.value]).toEqual([400, 'a']);
    act(() => {
      Object.getOwnPropertyDescriptor(HTMLTextAreaElement.prototype, 'value')?.set?.call(field, 'ab');
      field.dispatchEvent(new Event('input', { bubbles: true }));
    });
    expect(onChange).toHaveBeenCalledOnce();
  });
});
