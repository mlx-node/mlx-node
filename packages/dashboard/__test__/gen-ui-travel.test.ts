import type { UiNode } from '@mlx-node/genui/types';
import { describe, expect, it } from 'vite-plus/test';

import { daySpans } from '../ui/src/components/arc-x/day-forecast/scale.js';
import { dayOf, firstTab } from '../ui/src/components/arc-x/gen-ui/first-tab.js';
import { byWay, isWay } from '../ui/src/components/arc-x/way-icon/ways.js';

describe('the scale of a forecast', () => {
  const day = (low: number | null, high: number | null) => ({ low, high });

  it('goes from the lowest to the highest value of all days', () => {
    expect(daySpans([day(-6, 0), day(-3, 4), day(2, 14)])).toEqual([
      { from: 0, to: 0.3 },
      { from: 0.15, to: 0.5 },
      { from: 0.4, to: 1 },
    ]);
  });

  it('gives a point for one value, and no bar for none', () => {
    expect(daySpans([day(null, 0), day(null, 10), day(5, null), day(null, null)])).toEqual([
      { from: 0, to: 0 },
      { from: 1, to: 1 },
      { from: 0.5, to: 0.5 },
      null,
    ]);
  });

  it('fills the track for one day, and has no bar when all values are the same', () => {
    expect(daySpans([day(-1, 8)])).toEqual([{ from: 0, to: 1 }]);
    expect(daySpans([day(null, 8)])).toEqual([null]);
    expect(daySpans([day(3, 3), day(3, null)])).toEqual([null, null]);
    expect(daySpans([])).toEqual([]);
  });

  it('keeps the start of a bar before its end when low and high are changed over', () => {
    expect(daySpans([day(10, 0)])).toEqual([{ from: 0, to: 1 }]);
  });
});

describe('the first tab', () => {
  const tab = (id: string, props: UiNode['props'] = {}): UiNode => ({ id, tag: 'Tab', props });

  it('is the one of today, then the open one, then the first', () => {
    const tabs = [tab('a', { date: '2027-03-04' }), tab('b', { date: '2027-03-05' }), tab('c', { open: true })];
    expect(firstTab(tabs, '2027-03-05')).toBe('b');
    expect(firstTab(tabs, '2027-01-01')).toBe('c');
    expect(firstTab(tabs.slice(0, 2), '2027-01-01')).toBe('a');
    expect(firstTab([], '2027-01-01')).toBeUndefined();
  });

  it('takes the day of the device, not of UTC', () => {
    expect(dayOf(new Date(2026, 0, 5, 0, 5))).toBe('2026-01-05');
    expect(dayOf(new Date(2027, 2, 5, 23, 55))).toBe('2027-03-05');
  });
});

describe('the words of a leg', () => {
  it('says how and how long', () => {
    expect(byWay('cablecar')).toBe('By cable car');
    expect(byWay('walk')).toBe('On foot');
  });

  it('knows only the ways of the engine', () => {
    expect(isWay('ship')).toBe(true);
    expect(isWay('ferry')).toBe(false);
    expect(isWay('toString')).toBe(false);
    expect(isWay(undefined)).toBe(false);
  });
});
