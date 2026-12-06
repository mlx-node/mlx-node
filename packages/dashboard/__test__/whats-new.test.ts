import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { afterEach, beforeEach, describe, expect, it } from 'vite-plus/test';

import { routeThreadFor } from '../src/api/dispatch.js';
import { compareAppVersions, parseAppVersion } from '../src/app-version.js';
import { createDashboardRuntime, type DashboardRuntime } from '../src/runtime.js';
import { decideWhatsNew, parseWhatsNewFile, WhatsNewStore } from '../src/whats-new.js';
import {
  CHANGELOG,
  currentEntries,
  manualEntries,
  releasedEntries,
  unseenEntries,
  type ChangelogEntry,
  type DemoKey,
} from '../ui/src/lib/changelog.js';

let base: string;

beforeEach(() => {
  base = mkdtempSync(join(tmpdir(), 'dash-whats-new-'));
});

afterEach(() => {
  rmSync(base, { recursive: true, force: true });
});

function seenFile(path: string): unknown {
  return JSON.parse(readFileSync(path, 'utf8'));
}

function writeSeen(path: string, seen: string): void {
  mkdirSync(join(path, '..'), { recursive: true });
  writeFileSync(path, `${JSON.stringify({ version: 1, seen })}\n`);
}

describe('app versions', () => {
  it('reads X.Y.Z and nothing else', () => {
    expect(parseAppVersion('0.0.28')).toEqual({ major: 0, minor: 0, patch: 28 });
    expect(parseAppVersion('12.3.400')).toEqual({ major: 12, minor: 3, patch: 400 });
    for (const bad of [
      '',
      '0.0',
      '0.0.28.1',
      'v0.0.28',
      '0.0.28-beta.1',
      ' 0.0.28',
      '0..1',
      '01.0.0',
      '0.0.x',
      '1.2.-3',
    ]) {
      expect(parseAppVersion(bad), bad).toBeNull();
    }
  });

  it('orders by major, then minor, then patch, as numbers', () => {
    expect(compareAppVersions('0.0.9', '0.0.10')).toBeLessThan(0);
    expect(compareAppVersions('0.1.0', '0.0.99')).toBeGreaterThan(0);
    expect(compareAppVersions('1.0.0', '0.99.99')).toBeGreaterThan(0);
    expect(compareAppVersions('0.0.28', '0.0.28')).toBe(0);
    expect(compareAppVersions('0.0.28', 'dev')).toBeNull();
  });
});

describe('the upgrade rule', () => {
  const decide = (stored: string | null, earlierData: boolean, current = '0.0.28') =>
    decideWhatsNew({ current, stored, earlierData });

  it('a fresh install records the version and shows nothing', () => {
    expect(decide(null, false)).toEqual({ kind: 'fresh' });
  });

  it('an upgrade from before the window shows the running version only', () => {
    expect(decide(null, true)).toEqual({ kind: 'show', after: null });
    expect(decide('garbage', true)).toEqual({ kind: 'show', after: null });
  });

  it('an older stored version shows every version after it', () => {
    expect(decide('0.0.26', true)).toEqual({ kind: 'show', after: '0.0.26' });
    expect(decide('0.0.26', false)).toEqual({ kind: 'show', after: '0.0.26' });
  });

  it('the same version, a downgrade and a dev build show nothing', () => {
    expect(decide('0.0.28', true)).toEqual({ kind: 'none' });
    expect(decide('0.0.30', true)).toEqual({ kind: 'none' });
    expect(decide(null, true, '0.0.0-dev')).toEqual({ kind: 'none' });
  });

  it('reads only version 1 with a string', () => {
    expect(parseWhatsNewFile('{"version":1,"seen":"0.0.27"}')).toBe('0.0.27');
    for (const bad of ['', 'nope', '[]', '{"version":2,"seen":"0.0.27"}', '{"version":1,"seen":27}']) {
      expect(parseWhatsNewFile(bad), bad).toBeNull();
    }
  });
});

describe('WhatsNewStore', () => {
  it('fresh: start records the running version, and the window stays shut', async () => {
    const path = join(base, 'desktop', 'whats-new.json');
    const store = new WhatsNewStore({ path, current: '0.0.28', earlierData: false });
    await store.start();
    expect(seenFile(path)).toEqual({ version: 1, seen: '0.0.28' });
    expect(await store.state()).toEqual({ current: '0.0.28', show: false, after: null });
  });

  it('an upgrade shows (stored, current] until it is seen, then nothing', async () => {
    const path = join(base, 'desktop', 'whats-new.json');
    writeSeen(path, '0.0.26');
    const store = new WhatsNewStore({ path, current: '0.0.28', earlierData: true });
    await store.start();
    expect(seenFile(path)).toEqual({ version: 1, seen: '0.0.26' });
    expect(await store.state()).toEqual({ current: '0.0.28', show: true, after: '0.0.26' });
    expect(await store.state()).toEqual({ current: '0.0.28', show: true, after: '0.0.26' });
    await store.markSeen();
    expect(seenFile(path)).toEqual({ version: 1, seen: '0.0.28' });
    expect(await store.state()).toEqual({ current: '0.0.28', show: false, after: null });
  });

  it('an upgrade from before the window: no file, earlier data', async () => {
    const path = join(base, 'whats-new.json');
    const store = new WhatsNewStore({ path, current: '0.0.28', earlierData: true });
    await store.start();
    expect(existsSync(path)).toBe(false);
    expect(await store.state()).toEqual({ current: '0.0.28', show: true, after: null });
  });

  it('a downgrade keeps the newer stored version, also after the window is closed', async () => {
    const path = join(base, 'whats-new.json');
    writeSeen(path, '0.0.30');
    const store = new WhatsNewStore({ path, current: '0.0.28', earlierData: true });
    expect(await store.state()).toEqual({ current: '0.0.28', show: false, after: null });
    await store.markSeen();
    expect(seenFile(path)).toEqual({ version: 1, seen: '0.0.30' });
  });

  it('no file path (an in-memory database) never opens and writes nothing', async () => {
    const store = new WhatsNewStore({ path: null, current: '0.0.28', earlierData: true });
    await store.start();
    expect(await store.state()).toEqual({ current: '0.0.28', show: false, after: null });
    expect(await store.markSeen()).toEqual({ current: '0.0.28', show: false, after: null });
  });
});

describe('the What’s new routes', () => {
  let runtime: DashboardRuntime | undefined;

  afterEach(async () => {
    await runtime?.close();
    runtime = undefined;
  });

  function start(opts: { dbPath: string; whatsNew?: { path?: string; version?: string; earlierData?: boolean } }) {
    runtime = createDashboardRuntime({
      chat: { tempRoots: [], root: join(base, 'chat'), homeDir: join(base, 'home') },
      agentHome: join(base, 'agent-home'),
      tracesDir: join(base, 'traces'),
      modelsDir: join(base, 'models'),
      systemOneHistoryPath: join(base, 'systemone.json'),
      inProcessWorker: true,
      ...opts,
    });
    return runtime;
  }

  it('live on the transport thread', () => {
    expect(routeThreadFor('GET', '/api/app/whats-new')).toBe('main');
    expect(routeThreadFor('POST', '/api/app/whats-new/seen')).toBe('main');
  });

  it('GET answers what to show, POST seen records the running version; neither takes a body', async () => {
    const path = join(base, 'desktop', 'whats-new.json');
    writeSeen(path, '0.0.26');
    const rt = start({ dbPath: ':memory:', whatsNew: { path, version: '0.0.28', earlierData: true } });
    const state = await rt.call({ method: 'GET', path: '/api/app/whats-new' });
    expect(state).toMatchObject({ ok: true, body: { current: '0.0.28', show: true, after: '0.0.26' } });
    const refused = await rt.call({ method: 'POST', path: '/api/app/whats-new/seen', body: { seen: '9.9.9' } });
    expect(refused).toMatchObject({ ok: false, status: 400 });
    expect(seenFile(path)).toEqual({ version: 1, seen: '0.0.26' });
    const seen = await rt.call({ method: 'POST', path: '/api/app/whats-new/seen' });
    expect(seen).toMatchObject({ ok: true, body: { current: '0.0.28', show: false } });
    expect(seenFile(path)).toEqual({ version: 1, seen: '0.0.28' });
    const after = await rt.call({ method: 'GET', path: '/api/app/whats-new' });
    expect(after).toMatchObject({ ok: true, body: { show: false } });
  });

  it('by default the file sits beside the database, and a database that was not there is a fresh install', async () => {
    const dbPath = join(base, 'dashboard.db');
    const rt = start({ dbPath, whatsNew: { version: '0.0.28' } });
    const state = await rt.call({ method: 'GET', path: '/api/app/whats-new' });
    expect(state).toMatchObject({ ok: true, body: { current: '0.0.28', show: false, after: null } });
    expect(seenFile(join(base, 'desktop', 'whats-new.json'))).toEqual({ version: 1, seen: '0.0.28' });
  });

  it('a database from an earlier start with no stored version shows the running version', async () => {
    const dbPath = join(base, 'dashboard.db');
    writeFileSync(dbPath, '');
    const rt = start({ dbPath, whatsNew: { version: '0.0.28' } });
    const state = await rt.call({ method: 'GET', path: '/api/app/whats-new' });
    expect(state).toMatchObject({ ok: true, body: { current: '0.0.28', show: true, after: null } });
    expect(existsSync(join(base, 'desktop', 'whats-new.json'))).toBe(false);
  });

  it('an in-memory database keeps nothing and never opens the window', async () => {
    const rt = start({ dbPath: ':memory:', whatsNew: { version: '0.0.28', earlierData: true } });
    const state = await rt.call({ method: 'GET', path: '/api/app/whats-new' });
    expect(state).toMatchObject({ ok: true, body: { show: false } });
  });
});

const DEMOS: readonly DemoKey[] = [
  'warm-start',
  'engine-control',
  'recommended-model',
  'web-search-duckduckgo',
  'gmail-route',
  'qwen4-model',
  'peek-links',
  'peek-dev-server',
  'code-preview',
  'remote-pair',
  'remote-switch',
];

function isDay(text: string): boolean {
  if (text.length !== 10 || text[4] !== '-' || text[7] !== '-') return false;
  const [y, m, d] = [text.slice(0, 4), text.slice(5, 7), text.slice(8, 10)].map(Number);
  if (y === undefined || m === undefined || d === undefined) return false;
  if (!Number.isInteger(y) || !Number.isInteger(m) || !Number.isInteger(d)) return false;
  const date = new Date(Date.UTC(y, m - 1, d));
  return date.getUTCFullYear() === y && date.getUTCMonth() === m - 1 && date.getUTCDate() === d;
}

function copyOf(entry: ChangelogEntry): string[] {
  return [
    ...entry.highlights.flatMap((highlight) => [highlight.title, highlight.text]),
    ...entry.changes.map((change) => change.text),
  ];
}

describe('the changelog data', () => {
  it('versions are X.Y.Z and strictly newest first', () => {
    for (const entry of CHANGELOG) expect(parseAppVersion(entry.version), entry.version).not.toBeNull();
    for (let i = 1; i < CHANGELOG.length; i++) {
      expect(compareAppVersions(CHANGELOG[i - 1]!.version, CHANGELOG[i]!.version)).toBeGreaterThan(0);
    }
  });

  it('dates are real days, newest first; only the newest entry may have none', () => {
    CHANGELOG.forEach((entry, index) => {
      if (entry.date === null) expect(index, entry.version).toBe(0);
      else expect(isDay(entry.date), `${entry.version} ${entry.date}`).toBe(true);
    });
    const dates = releasedEntries().map((entry) => entry.date!);
    expect([...dates].sort().reverse()).toEqual(dates);
  });

  it('every entry says something, and every highlight and change has text', () => {
    for (const entry of CHANGELOG) {
      expect(entry.highlights.length + entry.changes.length, entry.version).toBeGreaterThan(0);
      for (const highlight of entry.highlights) {
        expect(highlight.title.trim().length, entry.version).toBeGreaterThan(0);
        expect(highlight.text.trim().length, entry.version).toBeGreaterThan(0);
        if (highlight.demo !== undefined) expect(DEMOS).toContain(highlight.demo);
      }
      for (const change of entry.changes) {
        expect(['new', 'improved', 'fixed']).toContain(change.type);
        expect(change.text.trim().length, entry.version).toBeGreaterThan(0);
        if (change.pr !== undefined) expect(Number.isInteger(change.pr) && change.pr > 0).toBe(true);
      }
    }
  });

  it('the copy is plain: sentence case titles, full stops on text, no em dash', () => {
    for (const entry of CHANGELOG) {
      for (const text of copyOf(entry)) expect(text.includes('—'), text).toBe(false);
      for (const highlight of entry.highlights) {
        expect(highlight.title.endsWith('.'), highlight.title).toBe(false);
        expect(highlight.text.endsWith('.'), highlight.text).toBe(true);
      }
      for (const change of entry.changes) expect(change.text.endsWith('.'), change.text).toBe(true);
    }
  });

  it('the website lists only released versions', () => {
    expect(releasedEntries().every((entry) => entry.date !== null)).toBe(true);
    expect(releasedEntries().length).toBe(CHANGELOG.filter((entry) => entry.date !== null).length);
  });
});

describe('what the window shows', () => {
  const log: ChangelogEntry[] = [
    { version: '0.0.29', date: null, highlights: [], changes: [{ type: 'new', text: 'Next.' }] },
    { version: '0.0.28', date: null, highlights: [], changes: [{ type: 'new', text: 'Now.' }] },
    { version: '0.0.27', date: '2026-12-01', highlights: [], changes: [{ type: 'new', text: 'B.' }] },
    { version: '0.0.26', date: '2026-11-29', highlights: [], changes: [{ type: 'new', text: 'A.' }] },
  ];
  const versions = (entries: ChangelogEntry[]) => entries.map((entry) => entry.version);

  it('every version after the stored one up to the running one, newest first', () => {
    expect(versions(unseenEntries({ current: '0.0.28', show: true, after: '0.0.25' }, log))).toEqual([
      '0.0.28',
      '0.0.27',
      '0.0.26',
    ]);
    expect(versions(unseenEntries({ current: '0.0.28', show: true, after: '0.0.27' }, log))).toEqual(['0.0.28']);
  });

  it('only the running version with no stored one; an undated entry only when it is running', () => {
    expect(versions(unseenEntries({ current: '0.0.28', show: true, after: null }, log))).toEqual(['0.0.28']);
    expect(versions(unseenEntries({ current: '0.0.27', show: true, after: '0.0.26' }, log))).toEqual(['0.0.27']);
    expect(versions(unseenEntries({ current: '0.0.30', show: true, after: '0.0.27' }, log))).toEqual([]);
  });

  it('opened by hand: the running version, else the newest released one before it', () => {
    expect(versions(currentEntries('0.0.28', log))).toEqual(['0.0.28']);
    expect(versions(currentEntries('0.0.30', log))).toEqual(['0.0.27']);
    expect(versions(currentEntries('0.0.20', log))).toEqual([]);
    expect(versions(currentEntries('dev', log))).toEqual([]);
  });

  it('opened by hand before the upgrade range was shown: the whole range, so closing it skips nothing', () => {
    const upgrade = { current: '0.0.28', show: true, after: '0.0.26' };
    expect(versions(manualEntries(upgrade, false, log))).toEqual(['0.0.28', '0.0.27']);
    expect(versions(manualEntries(upgrade, true, log))).toEqual(['0.0.28']);
    expect(versions(manualEntries({ current: '0.0.28', show: false, after: '0.0.28' }, false, log))).toEqual([
      '0.0.28',
    ]);
  });
});
