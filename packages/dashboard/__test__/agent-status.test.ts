/**
 * @vitest-environment happy-dom
 */

import { act, createElement } from 'react';
import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import { AgentStatus, type AgentStatusProps } from '../ui/src/components/arc-x/agent-status/agent-status.js';
import { flush, mount, rerender, unmountAll } from './helpers/mount.js';
import { waitFor } from './render.js';

afterEach(unmountAll);

const line = (props: AgentStatusProps) => createElement(AgentStatus, props);
const buttons = (node: HTMLElement): string[] => [...node.querySelectorAll('button')].map((b) => b.textContent ?? '');
const spoken = (node: HTMLElement): string | null => node.querySelector('[role="status"]')!.textContent;

const RUNNING = {
  state: 'running',
  text: 'Checking GPU prices',
  step: 'Reading shop.example',
  startedAt: Date.now() - 65_000,
} as const;

describe('AgentStatus', () => {
  it('shows the work, its step, a clock and Stop while it runs', async () => {
    const onStop = vi.fn();
    const view = mount(line({ status: RUNNING, onStop, onResume: vi.fn() }));
    expect(view.textContent).toContain('Checking GPU prices');
    expect(view.textContent).toContain('Reading shop.example');
    expect(view.querySelector('[data-wait-clock]')!.textContent).toBe('1:05');
    expect(buttons(view)).toEqual(['Stop']);
    act(() => view.querySelector('button')!.click());
    await flush();
    expect(onStop).toHaveBeenCalledTimes(1);
  });

  it('reads out the line, and not each step', () => {
    const view = mount(line({ status: RUNNING }));
    expect(spoken(view)).toBe('Checking GPU prices');
    rerender(line({ status: { ...RUNNING, step: 'Comparing' } }));
    expect(spoken(view)).toBe('Checking GPU prices');
    rerender(line({ status: { state: 'waiting', text: 'Waits for power' } }));
    expect(spoken(view)).toBe('Waits for power');
  });

  it('says why it waits, with no button and no clock', () => {
    const view = mount(
      line({ status: { state: 'waiting', text: 'Waits for the model', step: 'x', startedAt: 1 }, onStop: vi.fn() }),
    );
    expect(view.textContent).toContain('Waits for the model');
    expect(buttons(view)).toEqual([]);
    expect(view.querySelector('[data-wait-clock]')).toBeNull();
  });

  it('offers Resume while paused, and the action for a problem', async () => {
    const onResume = vi.fn();
    const onAct = vi.fn();
    const action = { label: 'Pick a model', onAct };
    const view = mount(line({ status: { state: 'paused', text: 'Paused until 14:00' }, onResume, action }));
    expect(buttons(view)).toEqual(['Resume']);
    act(() => view.querySelector('button')!.click());
    await flush();
    expect(onResume).toHaveBeenCalledTimes(1);
    rerender(line({ status: { state: 'problem', text: 'No model is loaded' }, onResume, action }));
    await waitFor(() => buttons(view).join() === 'Pick a model');
    act(() => view.querySelector('button')!.click());
    await flush();
    expect(onAct).toHaveBeenCalledTimes(1);
  });

  it('is busy until the press settles, then shows why it failed', async () => {
    let fail: (error: Error) => void = () => undefined;
    const onStop = vi.fn(() => new Promise<void>((_, reject) => (fail = reject)));
    const view = mount(line({ status: RUNNING, onStop }));
    const button = view.querySelector('button')!;
    act(() => button.click());
    await flush();
    expect(button.getAttribute('aria-busy')).toBe('true');
    act(() => button.click());
    await flush();
    expect(onStop).toHaveBeenCalledTimes(1);
    fail(new Error('The run is already over'));
    await waitFor(() => view.querySelector('[role="alert"]') !== null);
    expect(view.querySelector('[role="alert"]')!.textContent).toBe('The run is already over');
    expect(button.getAttribute('aria-busy')).toBeNull();
    rerender(line({ status: { state: 'waiting', text: 'Waits for power' }, onStop }));
    expect(view.querySelector('[role="alert"]')).toBeNull();
  });

  it('leaves when there is nothing to say and keeps the focus inside', async () => {
    const view = mount(line({ status: RUNNING, onStop: vi.fn(), label: 'Ada' }));
    const group = view.querySelector<HTMLElement>('[role="group"]')!;
    expect(group.getAttribute('aria-label')).toBe('Ada');
    view.querySelector('button')!.focus();
    rerender(line({ status: null, onStop: vi.fn(), label: 'Ada' }));
    await waitFor(() => view.querySelector('button') === null);
    expect(document.activeElement).toBe(group);
    expect(view.textContent).toBe('');
  });

  it('opens what the line is about', () => {
    const onOpen = vi.fn();
    const view = mount(line({ status: RUNNING, onOpen }));
    act(() => view.querySelector('button')!.click());
    expect(onOpen).toHaveBeenCalledTimes(1);
  });
});
