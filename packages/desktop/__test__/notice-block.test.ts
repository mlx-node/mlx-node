/** What the end of each notification says about whether the system lets Portato show any. */

import { describe, expect, it } from 'vite-plus/test';

import { createNoticeBlock, noticeSettingsUrl, REFUSAL_MS } from '../src/main/notice-block.js';

const REFUSED = 'Notification failed - Settings prevent the notification from being delivered. (HRESULT: -2143420143)';

function harness(platform: NodeJS.Platform = 'darwin') {
  const fake = {
    now: 1_000,
    timers: [] as Array<{ at: number; fn: () => void }>,
    told: [] as boolean[],
    probes: 0,
  };
  const block = createNoticeBlock({
    platform,
    changed: () => fake.told.push(block.isBlocked()),
    probe: () => {
      fake.probes += 1;
      block.sent();
    },
    now: () => fake.now,
    delay: (fn, ms) => {
      const timer = { at: fake.now + ms, fn };
      fake.timers.push(timer);
      return () => {
        fake.timers = fake.timers.filter((other) => other !== timer);
      };
    },
  });
  return {
    fake,
    block,
    advance: (ms: number) => {
      fake.now += ms;
      const due = fake.timers.filter((timer) => timer.at <= fake.now);
      fake.timers = fake.timers.filter((timer) => timer.at > fake.now);
      for (const { fn } of due) fn();
    },
  };
}

describe('whether the system lets Portato show notifications', () => {
  it('is no after a refusal, and yes again after a notification that came up', () => {
    const h = harness();
    expect(h.block.isBlocked()).toBe(false);
    h.block.failed('Notifications are not allowed for this application');
    h.block.failed('Notifications are not allowed for this application');
    expect(h.fake.told).toEqual([true]);
    h.block.shown();
    h.advance(REFUSAL_MS);
    expect(h.fake.told).toEqual([true, false]);
  });

  it('stays no on Windows, which says shown first and refuses then', () => {
    const h = harness('win32');
    h.block.shown();
    h.block.failed(REFUSED);
    h.block.shown();
    h.advance(100);
    h.block.failed(REFUSED);
    h.advance(REFUSAL_MS);
    expect(h.fake.told).toEqual([true]);
  });

  it('is not judged by another error of Windows', () => {
    const h = harness('win32');
    h.block.failed('Notification failed - The size of the notification tag is too large. (HRESULT: -2143420138)');
    expect(h.block.isBlocked()).toBe(false);
  });

  it('is asked again when the person comes to the window, only after a no, and not while an answer is on its way', () => {
    const h = harness();
    h.block.check();
    expect(h.fake.probes).toBe(0);
    h.block.sent();
    h.block.failed('no');
    h.block.check();
    expect(h.fake.probes).toBe(0);
    h.advance(REFUSAL_MS);
    h.block.check();
    h.block.check();
    expect(h.fake.probes).toBe(1);
    h.block.shown();
    h.advance(REFUSAL_MS);
    h.block.check();
    expect(h.fake.probes).toBe(1);
  });
});

it('knows the page of the settings on macOS and Windows', () => {
  expect(noticeSettingsUrl('darwin')).toBe('x-apple.systempreferences:com.apple.Notifications-Settings.extension');
  expect(noticeSettingsUrl('win32')).toBe('ms-settings:notifications');
  expect(noticeSettingsUrl('linux')).toBeNull();
});
