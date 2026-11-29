import { describe, expect, it, vi } from 'vite-plus/test';

import { createSmokeObserver, isSmokeRun, SMOKE_BROKERED_LINE } from '../src/main/smoke.js';

describe('smoke run', () => {
  it.each([
    [{ MLX_DESKTOP_SMOKE: '1' }, true],
    [{ MLX_DESKTOP_SMOKE: '0' }, false],
    [{ MLX_DESKTOP_SMOKE: 'true' }, false],
    [{}, false],
  ])('reads %j as %s', (env, expected) => {
    expect(isSmokeRun(env)).toBe(expected);
  });

  it('prints the marker the workflow greps for and quits once, on the first brokered event', () => {
    const log = vi.fn();
    const quit = vi.fn();
    const observe = createSmokeObserver({ log, quit });
    observe({ type: 'broker-failed' });
    expect(quit).not.toHaveBeenCalled();
    observe({ type: 'brokered' });
    observe({ type: 'brokered' });
    expect(log).toHaveBeenCalledExactlyOnceWith('[mlx] smoke: control panel brokered');
    expect(SMOKE_BROKERED_LINE).toBe('[mlx] smoke: control panel brokered');
    expect(quit).toHaveBeenCalledTimes(1);
  });
});
