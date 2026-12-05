/** The picture of this computer: laptop only for a Mac an engine called a laptop, the answer kept on the device. */

import { Storage } from 'happy-dom';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vite-plus/test';

import {
  deviceIconKind,
  FORM_FACTOR_STORAGE_KEY,
  liveFormFactor,
  rememberedFormFactor,
  rememberFormFactor,
  resetRememberedFormFactor,
} from '../ui/src/lib/host-form-factor.js';
import type { RuntimeLive, RuntimeProcessLive } from '../ui/src/lib/types.js';

function live(...formFactors: Array<RuntimeProcessLive['formFactor'] | undefined>): RuntimeLive {
  return {
    now: 1,
    status: 'running',
    supervisor: null,
    processes: formFactors.map((formFactor) => ({ formFactor }) as RuntimeProcessLive),
  } as RuntimeLive;
}

describe('the device icon', () => {
  it('draws a laptop only for a Mac known to be a laptop', () => {
    expect(deviceIconKind('mac', 'laptop')).toBe('laptop');
    expect(deviceIconKind('mac', 'desktop')).toBe('monitor');
    expect(deviceIconKind('mac', null)).toBe('monitor');
    expect(deviceIconKind('windows', 'laptop')).toBe('monitor');
    expect(deviceIconKind('linux', null)).toBe('monitor');
  });
});

describe('the live answer', () => {
  it('is unknown before a snapshot, with no engine, or from engines that do not say', () => {
    expect(liveFormFactor(undefined)).toBeNull();
    expect(liveFormFactor(live())).toBeNull();
    expect(liveFormFactor(live(null, undefined))).toBeNull();
  });

  it('takes the first engine that says', () => {
    expect(liveFormFactor(live(null, 'desktop'))).toBe('desktop');
    expect(liveFormFactor(live('laptop', 'desktop'))).toBe('laptop');
  });
});

describe('the kept answer', () => {
  beforeEach(() => {
    // Node 25 also exposes localStorage; use browser storage here.
    vi.stubGlobal('localStorage', new Storage());
    resetRememberedFormFactor();
  });

  afterEach(() => {
    vi.unstubAllGlobals();
    resetRememberedFormFactor();
  });

  it('is unknown when none was ever kept, or the stored value is not one', () => {
    expect(rememberedFormFactor()).toBeNull();
    resetRememberedFormFactor();
    localStorage.setItem(FORM_FACTOR_STORAGE_KEY, 'tablet');
    expect(rememberedFormFactor()).toBeNull();
  });

  it('reads an earlier launch at once', () => {
    localStorage.setItem(FORM_FACTOR_STORAGE_KEY, 'laptop');
    expect(rememberedFormFactor()).toBe('laptop');
  });

  it('reads the device storage once per window', () => {
    const getItem = vi.spyOn(localStorage, 'getItem');
    rememberedFormFactor();
    rememberedFormFactor();
    expect(getItem).toHaveBeenCalledTimes(1);
  });

  it('keeps an answer, and writes the device only when it differs', () => {
    const setItem = vi.spyOn(localStorage, 'setItem');
    rememberFormFactor('laptop');
    expect(rememberedFormFactor()).toBe('laptop');
    expect(localStorage.getItem(FORM_FACTOR_STORAGE_KEY)).toBe('laptop');
    rememberFormFactor('laptop');
    expect(setItem).toHaveBeenCalledTimes(1);
  });

  it('a new answer overwrites the stored one', () => {
    localStorage.setItem(FORM_FACTOR_STORAGE_KEY, 'laptop');
    expect(rememberedFormFactor()).toBe('laptop');
    rememberFormFactor('desktop');
    expect(rememberedFormFactor()).toBe('desktop');
    expect(localStorage.getItem(FORM_FACTOR_STORAGE_KEY)).toBe('desktop');
    resetRememberedFormFactor();
    expect(rememberedFormFactor()).toBe('desktop');
  });

  it('holds for the window when the device storage refuses', () => {
    vi.stubGlobal('localStorage', {
      getItem: () => {
        throw new Error('denied');
      },
      setItem: () => {
        throw new Error('denied');
      },
    });
    expect(rememberedFormFactor()).toBeNull();
    rememberFormFactor('laptop');
    expect(rememberedFormFactor()).toBe('laptop');
  });
});
