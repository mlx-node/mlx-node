/**
 * @vitest-environment happy-dom
 */

import { createElement } from 'react';
import { afterEach, describe, expect, it } from 'vite-plus/test';

import { StatusDot, type StatusDotProps } from '../ui/src/components/arc/status-dot/status-dot.js';
import { mount, unmountAll } from './helpers/mount.js';

afterEach(unmountAll);

const dot = (props: StatusDotProps): HTMLElement =>
  mount(createElement(StatusDot, props)).firstElementChild as HTMLElement;
const label = (props: Omit<StatusDotProps, 'showLabel'>): string => dot({ ...props, showLabel: false }).textContent;

describe('StatusDot', () => {
  it('gives each preset its own shape, so the color is not the only sign', () => {
    const shapes = ['online', 'busy', 'away', 'degraded', 'offline'].map((status) => dot({ status }).dataset.shape);
    expect(new Set(shapes).size).toBe(5);
  });

  it('writes a custom status as words', () => {
    expect(label({ status: 'waiting_for--power' })).toBe('Waiting for power');
    expect(label({ status: 'on_hold-' })).toBe('On hold ');
    expect(label({ status: '' })).toBe('');
    expect(label({ status: 'waiting_for--power', label: 'Waits' })).toBe('Waits');
  });

  it('pulses for online only, unless told', () => {
    expect(dot({ status: 'online' }).dataset.live).toBe('true');
    expect(dot({ status: 'busy' }).dataset.live).toBeUndefined();
    expect(dot({ status: 'online', pulse: false }).dataset.live).toBeUndefined();
    expect(dot({ status: 'running', tone: 'info', pulse: true }).dataset).toMatchObject({ live: 'true', tone: 'info' });
  });

  it('is a live region only when asked', () => {
    expect(dot({ status: 'online' }).getAttribute('role')).toBeNull();
    const announced = dot({ status: 'online', announce: true });
    expect([announced.getAttribute('role'), announced.getAttribute('aria-live')]).toEqual(['status', 'polite']);
  });
});
