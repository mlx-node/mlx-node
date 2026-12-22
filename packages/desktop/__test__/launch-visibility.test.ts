import { describe, expect, it, vi } from 'vite-plus/test';

import { createLaunchVisibility } from '../src/main/launch-visibility.js';

describe('launch visibility', () => {
  it('opens the Control Panel when a new app process becomes ready', () => {
    const show = vi.fn();
    createLaunchVisibility().ready({ show });
    expect(show).toHaveBeenCalledOnce();
  });

  it('does not lose an activation that arrives before async bootstrap', () => {
    const visibility = createLaunchVisibility();
    const show = vi.fn();
    visibility.activate();
    visibility.activate();
    visibility.ready({ show });
    expect(show).toHaveBeenCalledOnce();
  });

  it('opens no window for a start at login, until somebody opens the app', () => {
    const visibility = createLaunchVisibility();
    const show = vi.fn();
    visibility.quietLaunch();
    visibility.ready({ show });
    expect(show).not.toHaveBeenCalled();
    visibility.activate();
    expect(show).toHaveBeenCalledOnce();
  });

  it('opens it when somebody opened the app while a start at login still ran, whichever came first', () => {
    for (const steps of [
      ['activate', 'quietLaunch'],
      ['quietLaunch', 'activate'],
    ] as const) {
      const visibility = createLaunchVisibility();
      const show = vi.fn();
      for (const step of steps) visibility[step]();
      visibility.ready({ show });
      expect(show, steps.join(' then ')).toHaveBeenCalledOnce();
    }
  });

  it('surfaces every activation after bootstrap', () => {
    const visibility = createLaunchVisibility();
    const show = vi.fn();
    visibility.ready({ show });
    show.mockClear();

    visibility.activate();
    visibility.activate();
    expect(show).toHaveBeenCalledTimes(2);
  });

  it('carries an open request across graceful shutdown', () => {
    const visibility = createLaunchVisibility();
    const show = vi.fn();
    visibility.ready({ show });
    show.mockClear();

    visibility.beginShutdown();
    visibility.activate();
    expect(show).not.toHaveBeenCalled();
    expect(visibility.takeRelaunchRequest()).toBe(true);
    expect(visibility.takeRelaunchRequest()).toBe(false);
    expect(visibility.takeHandoffTarget()).toBeNull();
  });

  it('records and consumes a handoff target once, preserving an immutable copy across shutdown activation', () => {
    const visibility = createLaunchVisibility();
    const show = vi.fn();
    visibility.ready({ show });
    show.mockClear();

    const target = {
      execPath: 'C:\\Portato-0.0.28\\Portato.exe',
      version: '0.0.28',
      size: 12_345,
      mtimeMs: 1_700_000_000_000,
    };

    visibility.requestHandoff(target);
    target.version = '9.9.9';
    target.size = 0;

    visibility.beginShutdown();
    visibility.activate();

    expect(show).not.toHaveBeenCalled();
    expect(visibility.takeRelaunchRequest()).toBe(true);
    expect(visibility.takeRelaunchRequest()).toBe(false);
    expect(visibility.takeHandoffTarget()).toEqual({
      execPath: 'C:\\Portato-0.0.28\\Portato.exe',
      version: '0.0.28',
      size: 12_345,
      mtimeMs: 1_700_000_000_000,
    });
    expect(visibility.takeHandoffTarget()).toBeNull();
  });
});
