/**
 * The update notice: one per version, in the window when it has focus and as a system notification otherwise, kept
 * across restarts in a small file; and the state MAIN posts to the Control Panel on every updater change.
 */

import { mkdtempSync, readFileSync, rmSync, statSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { readAppUpdateState } from '@mlx-node/dashboard';
import { afterEach, beforeEach, describe, expect, it } from 'vite-plus/test';

import {
  createUpdateNotice,
  noticeForm,
  noticeVersion,
  readAnnounced,
  updateNoticeFile,
  writeAnnounced,
  type AppUpdateMode,
  type AppUpdateState,
  type UpdateNoticeDeps,
} from '../src/main/update-notice.js';
import type { UpdateStatus } from '../src/main/updates.js';

/** Let the queued file write run. */
const flush = (): Promise<void> => new Promise((resolve) => setTimeout(resolve, 0));

interface Fake {
  status: UpdateStatus;
  version: string | null;
  percent: number | null;
  focused: boolean;
  supported: boolean;
  stored: string | null;
  saved: string[];
  notices: Array<{ title: string; body: string }>;
  published: AppUpdateState[];
  now: number;
}

function harness(mode: AppUpdateMode = 'install', overrides: Partial<UpdateNoticeDeps> = {}) {
  const fake: Fake = {
    status: 'idle',
    version: null,
    percent: null,
    focused: false,
    supported: true,
    stored: null,
    saved: [],
    notices: [],
    published: [],
    now: 1_000,
  };
  const notice = createUpdateNotice({
    mode,
    read: () => ({ status: fake.status, version: fake.version, percent: fake.percent }),
    load: async () => fake.stored,
    save: async (version) => {
      fake.saved.push(version);
      fake.stored = version;
    },
    windowFocused: () => fake.focused,
    systemSupported: () => fake.supported,
    notify: (n) => fake.notices.push(n),
    publish: (state) => fake.published.push(state),
    now: () => fake.now,
    report: (error) => {
      throw error;
    },
    ...overrides,
  });
  const set = (status: UpdateStatus, version: string | null = fake.version, percent: number | null = null): void => {
    fake.status = status;
    fake.version = version;
    fake.percent = percent;
    notice.changed();
  };
  return { fake, notice, set, last: () => fake.published.at(-1) };
}

describe('which form a notice takes', () => {
  it('toasts in a focused window, else shows the system notification, else falls back to the window', () => {
    expect(noticeForm({ windowFocused: true, systemSupported: true })).toBe('window');
    expect(noticeForm({ windowFocused: false, systemSupported: true })).toBe('system');
    expect(noticeForm({ windowFocused: false, systemSupported: false })).toBe('window');
  });

  it('is due only for a ready install or an available notify-only version', () => {
    expect(noticeVersion('install', 'ready', '0.0.29')).toBe('0.0.29');
    expect(noticeVersion('notify', 'available', '0.0.29')).toBe('0.0.29');
    expect(noticeVersion('install', 'downloading', '0.0.29')).toBe(null);
    expect(noticeVersion('install', 'available', '0.0.29')).toBe(null);
    expect(noticeVersion('notify', 'ready', '0.0.29')).toBe(null);
    expect(noticeVersion('none', 'ready', '0.0.29')).toBe(null);
    expect(noticeVersion('install', 'ready', null)).toBe(null);
  });
});

describe('the notice', () => {
  it('asks a focused window to toast a ready version once, and drops it once seen', async () => {
    const { fake, notice, set, last } = harness();
    await notice.start();
    fake.focused = true;
    set('checking');
    set('downloading', '0.0.29', 40);
    expect(last()).toMatchObject({ status: 'downloading', percent: 40, announce: null });
    set('ready', '0.0.29');
    expect(last()).toMatchObject({ status: 'ready', version: '0.0.29', announce: '0.0.29', mode: 'install' });
    expect(fake.notices).toEqual([]);
    await flush();
    expect(fake.saved).toEqual([]);

    notice.seen();
    await flush();
    expect(fake.saved).toEqual(['0.0.29']);
    expect(last()?.announce).toBe(null);
    set('ready', '0.0.29');
    expect([last()?.announce, fake.saved, fake.notices]).toEqual([null, ['0.0.29'], []]);
  });

  it('shows the system notification when no window has focus, and never asks the window', async () => {
    const { fake, notice, set, last } = harness();
    await notice.start();
    set('ready', '0.0.29');
    expect(fake.notices).toEqual([{ title: 'Portato 0.0.29 is ready', body: 'Restart Portato to finish updating.' }]);
    expect(last()?.announce).toBe(null);
    set('ready', '0.0.29');
    expect(fake.notices).toHaveLength(1);
  });

  it('says a notify-only version is out, with the release page', async () => {
    const { fake, notice, set } = harness('notify');
    await notice.start();
    set('available', '0.0.29');
    expect(fake.notices).toEqual([{ title: 'Portato 0.0.29 is out', body: 'Get it from the release page.' }]);
  });

  it('tells a version once across restarts, and a newer one again', async () => {
    const first = harness();
    await first.notice.start();
    first.set('ready', '0.0.29');
    expect(first.fake.notices).toHaveLength(1);
    await flush();

    const second = harness();
    second.fake.stored = first.fake.stored;
    await second.notice.start();
    second.set('ready', '0.0.29');
    expect([second.fake.notices, second.last()?.announce]).toEqual([[], null]);
    second.set('checking');
    second.set('ready', '0.0.30');
    expect(second.fake.notices.map((n) => n.title)).toEqual(['Portato 0.0.30 is ready']);
  });

  it('publishes changes before the file is read without a notice, then tells the due version', async () => {
    const { promise: loaded, resolve: release } = Promise.withResolvers<string | null>();
    const { fake, notice, set, last } = harness('install', { load: () => loaded });
    const started = notice.start();
    set('ready', '0.0.29');
    expect([last()?.status, fake.notices]).toEqual(['ready', []]);
    release(null);
    await started;
    expect(fake.notices).toHaveLength(1);
  });

  it('drops a due announce when the status moves on, and stamps the end of each check', async () => {
    const { fake, notice, set, last } = harness();
    await notice.start();
    fake.focused = true;
    set('ready', '0.0.29');
    expect(last()?.announce).toBe('0.0.29');
    set('installing');
    expect(last()?.announce).toBe(null);

    expect(last()?.checkedAt).toBe(null);
    fake.now = 5_000;
    set('checking');
    expect(last()?.checkedAt).toBe(null);
    fake.now = 6_000;
    set('current', null);
    expect(last()?.checkedAt).toBe(6_000);
  });

  it('keeps percent only while downloading', async () => {
    const { notice, set, last } = harness();
    await notice.start();
    set('downloading', '0.0.29', 12);
    expect(last()?.percent).toBe(12);
    set('ready', '0.0.29', 12);
    expect(last()?.percent).toBe(null);
  });

  it('posts states the Control Panel accepts, in every mode', async () => {
    for (const mode of ['install', 'notify', 'store', 'none'] as const) {
      const { notice, set, fake } = harness(mode);
      fake.focused = true;
      await notice.start();
      set('downloading', '0.0.29', 50);
      set('ready', '0.0.29');
      set('available', '0.0.29');
      set('disabled', null);
      for (const state of fake.published) expect(readAppUpdateState(state)).toEqual(state);
    }
  });

  it('reports a failed write without breaking the state', async () => {
    const errors: unknown[] = [];
    const { notice, set, last } = harness('install', {
      save: async () => {
        throw new Error('disk full');
      },
      report: (error) => errors.push(error),
    });
    await notice.start();
    set('ready', '0.0.29');
    await flush();
    expect(errors.map((e) => (e as Error).message)).toEqual(['disk full']);
    expect(last()?.status).toBe('ready');
  });

  it('hands a failed notification to the window and saves nothing until the window saw it', async () => {
    const errors: unknown[] = [];
    const { fake, notice, set, last } = harness('install', {
      notify: () => {
        throw new Error('no notification server');
      },
      report: (error) => errors.push(error),
    });
    await notice.start();
    set('ready', '0.0.29');
    await flush();
    expect(errors.map((e) => (e as Error).message)).toEqual(['no notification server']);
    expect([last()?.announce, fake.saved]).toEqual(['0.0.29', []]);
    notice.seen();
    await flush();
    expect(fake.saved).toEqual(['0.0.29']);
  });

  it('announces again after a relaunch when the first notice was never delivered', async () => {
    const first = harness('install', {
      notify: () => {
        throw new Error('no notification server');
      },
      report: () => {},
    });
    await first.notice.start();
    first.set('ready', '0.0.29');
    await flush();
    expect(first.fake.saved).toEqual([]);

    const second = harness('install', { load: async () => first.fake.saved.at(-1) ?? null });
    await second.notice.start();
    second.set('ready', '0.0.29');
    expect(second.fake.notices).toEqual([
      { title: 'Portato 0.0.29 is ready', body: 'Restart Portato to finish updating.' },
    ]);
  });
});

describe('the announced file', () => {
  let dir: string;
  beforeEach(() => {
    dir = mkdtempSync(join(tmpdir(), 'update-notice-'));
  });
  afterEach(() => {
    rmSync(dir, { recursive: true, force: true });
  });

  it('lives in desktop/ of the home, and round-trips with mode 0600', async () => {
    const path = updateNoticeFile(dir);
    expect(path).toBe(join(dir, 'desktop', 'update-notice.json'));
    expect(await readAnnounced(path)).toBe(null);
    await writeAnnounced(path, '0.0.29');
    expect(JSON.parse(readFileSync(path, 'utf8'))).toEqual({ version: 1, announced: '0.0.29' });
    expect(statSync(path).mode & 0o777).toBe(0o600);
    expect(await readAnnounced(path)).toBe('0.0.29');
  });

  it('reads a corrupt or foreign file as nothing told', async () => {
    const path = updateNoticeFile(dir);
    await writeAnnounced(path, '0.0.1');
    for (const text of ['{', '[]', '{"version":2,"announced":"0.0.29"}', '{"version":1,"announced":5}']) {
      writeFileSync(path, text);
      expect(await readAnnounced(path)).toBe(null);
    }
  });

  it('drives the notice end to end: told once, then not again after a restart', async () => {
    const path = updateNoticeFile(dir);
    for (const expected of [1, 0]) {
      const writes: Array<Promise<void>> = [];
      const { fake, notice, set } = harness('install', {
        load: () => readAnnounced(path),
        save: (version) => {
          const write = writeAnnounced(path, version);
          writes.push(write);
          return write;
        },
      });
      await notice.start();
      set('ready', '0.0.29');
      await flush();
      await Promise.all(writes);
      expect(fake.notices).toHaveLength(expected);
      expect(writes).toHaveLength(expected);
    }
  });
});
