import { spawn } from 'node:child_process';
import { once } from 'node:events';
import {
  chmodSync,
  copyFileSync,
  mkdirSync,
  readdirSync,
  readFileSync,
  statSync,
  symlinkSync,
  writeFileSync,
} from 'node:fs';
import { join } from 'node:path';
import { DatabaseSync } from 'node:sqlite';

import { describe, expect, it, onTestFinished } from 'vite-plus/test';

import { MIGRATIONS } from '../src/personal/store/migrations.js';
import { openPersonalStore, PERSONAL_DB_FILE } from '../src/personal/store/open.js';
import { berlinDay, newJob, newNote, newRun, START, tempDir, testStore } from './helpers/personal-store.js';

const mode = (path: string): number => statSync(path).mode & 0o777;

/** Another process with a lock on the file: a second copy of the app. */
async function lockElsewhere(path: string): Promise<() => Promise<void>> {
  const code = `
    const { DatabaseSync } = require('node:sqlite');
    const db = new DatabaseSync(process.argv[1]);
    db.exec('PRAGMA locking_mode = EXCLUSIVE; PRAGMA journal_mode = WAL; CREATE TABLE IF NOT EXISTS other (a)');
    process.stdin.on('data', () => { db.close(); process.exit(0); });
    console.log('locked');`;
  const child = spawn(process.execPath, ['-e', code, path], { stdio: ['pipe', 'pipe', 'ignore'] });
  onTestFinished(() => void child.kill());
  await once(child.stdout, 'data');
  return async () => {
    child.stdin.write('go\n');
    await once(child, 'exit');
  };
}

describe('the file of the store', () => {
  it('is only for the user, with its folder and its log', () => {
    const dir = join(tempDir(), 'chat', 'personal');
    const { store } = testStore(dir);
    store.setMeta('a', 'b');
    expect(mode(dir)).toBe(0o700);
    for (const name of readdirSync(dir)) expect([name, mode(join(dir, name))]).toEqual([name, 0o600]);
    expect(readdirSync(dir)).not.toContain(`${PERSONAL_DB_FILE}-shm`);
  });

  it('becomes private again before its log is made, when a copy of it came back readable for all', () => {
    const { store, dir } = testStore();
    store.close();
    chmodSync(join(dir, PERSONAL_DB_FILE), 0o644);
    const again = testStore(dir);
    again.store.setMeta('a', 'b');
    expect(readdirSync(dir)).toHaveLength(2);
    for (const name of readdirSync(dir)) expect([name, mode(join(dir, name))]).toEqual([name, 0o600]);
  });

  it('keeps everything over a restart and leaves one file behind', () => {
    const test = testStore();
    const { note } = test.store.addNote(newNote('Lena is allergic to nuts.'), 'agent');
    const job = test.store.addJob(newJob());
    const run = test.store.claimRun(newRun(job.id, 'a'))!;
    const store = test.reopen();
    expect(store.note(note.id)).toEqual(note);
    expect(store.job(job.id)).toEqual(job);
    expect(store.openRuns()).toEqual([run]);
    store.close();
    store.close();
    expect(readdirSync(test.dir)).toEqual([PERSONAL_DB_FILE]);
  });

  it('has everything that was written before a crash, the first writes too', () => {
    const { store, dir } = testStore();
    const copy = (): string => {
      const to = tempDir();
      for (const name of readdirSync(dir)) copyFileSync(join(dir, name), join(to, name));
      return to;
    };
    // The file and its log as they are when the app is killed: nothing was closed.
    expect(testStore(copy()).store.notes()).toEqual([]);
    store.addNote(newNote('Lena is allergic to nuts.'), 'agent');
    const after = copy();
    expect(readFileSync(join(after, PERSONAL_DB_FILE)).includes('allergic')).toBe(false);
    expect(testStore(after).store.notes()).toHaveLength(1);
  });

  it('is not given a second time in one process, also by another path, and is free after close', () => {
    const { store, dir } = testStore();
    const link = join(tempDir(), 'link');
    symlinkSync(dir, link);
    expect(openPersonalStore({ dir })).toEqual({ problem: 'locked' });
    expect(openPersonalStore({ dir: link })).toEqual({ problem: 'locked' });
    store.addNote(newNote('Still works.'), 'person');
    store.close();
    const again = openPersonalStore({ dir });
    expect('store' in again && again.store.notes().length).toBe(1);
    if ('store' in again) again.store.close();
  });

  it('of the first version opens with everything in it, and works like a new one', () => {
    const dir = tempDir();
    const db = new DatabaseSync(join(dir, PERSONAL_DB_FILE));
    db.exec(`${MIGRATIONS[0]}; PRAGMA user_version = 1;
      INSERT INTO jobs (kind, title, task, tell_when, stop_when, reads, delivery, plan, at_night, state, by, created_at,
        updated_at, addresses) VALUES ('routine', 'Papers', 'The papers.', '', '', 'private', 'brief',
        '{"type":"every","minutes":60}', 0, 'on', 'person', 1, 1, '[]'),
        ('routine', 'Rain', 'The rain.', '', '', 'private', 'tell',
        '{"type":"every","minutes":60}', 0, 'draft', 'agent', 1, 1, '[]');
      INSERT INTO brief_items (at, text, sources, job) VALUES (${START}, 'A line', '[]', 1)`);
    db.close();
    const { store } = testStore(dir);
    expect(store.job('j_1')).toMatchObject({ title: 'Papers', state: 'on', neverOn: false });
    expect(store.briefItems()).toMatchObject([{ text: 'A line', jobId: 'j_1', runId: null }]);
    const run = store.claimRun(newRun('j_1', 'a'))!;
    store.patchJob('j_1', { reads: 'web' });
    const end = { at: START, state: 'done', result: 'brief', why: '' } as const;
    store.finishRun(run.id, end, { brief: [{ text: 'Another', actBy: null, sources: [], jobId: 'j_1' }] });
    expect(store.briefItems()[1]).toMatchObject({ text: 'Another', runId: run.id });
    // A draft from then was never on.
    store.patchJob('j_2', { state: 'ended' });
    expect(store.job('j_2')!.neverOn).toBe(true);
  });

  it('is locked while another copy of the app has it, and opens when that one is gone', async () => {
    const test = testStore();
    test.store.addNote(newNote('Lena is allergic to nuts.'), 'agent');
    test.store.close();
    const release = await lockElsewhere(join(test.dir, PERSONAL_DB_FILE));
    expect(openPersonalStore({ dir: test.dir })).toEqual({ problem: 'locked' });
    await release();
    expect(test.reopen().notes()).toHaveLength(1);
  });

  it('keeps the lock while this process tries to open the file once more', async () => {
    const { store, dir } = testStore();
    openPersonalStore({ dir });
    const code = `
      const { DatabaseSync } = require('node:sqlite');
      try { new DatabaseSync(process.argv[1]).exec('PRAGMA locking_mode = EXCLUSIVE; CREATE TABLE other (a)'); console.log('open'); }
      catch (error) { console.log(error.errcode); }`;
    const child = spawn(process.execPath, ['-e', code, join(dir, PERSONAL_DB_FILE)], {
      stdio: ['ignore', 'pipe', 'ignore'],
    });
    const [said] = (await once(child.stdout, 'data')) as [Buffer];
    expect(said.toString().trim()).toBe('5');
    store.setMeta('a', 'b');
  });
});

describe('a file that is not ours to change', () => {
  function folderWith(bytes: string | Buffer): { dir: string; path: string } {
    const dir = tempDir();
    const path = join(dir, PERSONAL_DB_FILE);
    writeFileSync(path, bytes);
    return { dir, path };
  }

  function storeOf(sql: string): { dir: string; path: string } {
    const dir = tempDir();
    const path = join(dir, PERSONAL_DB_FILE);
    const db = new DatabaseSync(path);
    db.exec(sql);
    db.close();
    return { dir, path };
  }

  it.each([
    ['text', () => folderWith('no database at all, but the notes of somebody')],
    ['a short one', () => folderWith('SQLite format 3\0')],
    ['the database of something else', () => storeOf('CREATE TABLE cookies (a)')],
  ])('is left as it is: %s', (_name, make) => {
    const { dir, path } = make();
    const before = readFileSync(path);
    expect(openPersonalStore({ dir })).toEqual({ problem: 'unreadable' });
    expect(readFileSync(path).equals(before)).toBe(true);
    expect(readdirSync(dir)).toEqual([PERSONAL_DB_FILE]);
  });

  it('is left as it is when a newer app wrote it', () => {
    const { dir, path } = storeOf(
      'PRAGMA user_version = 99; CREATE TABLE notes (thought TEXT); PRAGMA journal_mode = WAL',
    );
    const before = readFileSync(path);
    expect(openPersonalStore({ dir })).toEqual({ problem: 'newer' });
    expect(readFileSync(path).equals(before)).toBe(true);
    expect(readdirSync(dir)).toEqual([PERSONAL_DB_FILE]);
  });

  it('is found damaged when pages in its middle are', () => {
    const test = testStore();
    for (let i = 0; i < 300; i++) test.store.addNote(newNote(`Note ${i} ${'word '.repeat(60)}`), 'person');
    test.store.close();
    const path = join(test.dir, PERSONAL_DB_FILE);
    const bytes = readFileSync(path);
    bytes.fill(0xa5, 4096 * 8, 4096 * 60);
    writeFileSync(path, bytes);
    expect(openPersonalStore({ dir: test.dir })).toEqual({ problem: 'unreadable' });
    expect(readFileSync(path).equals(bytes)).toBe(true);
  });

  it('is not taken for a new one when the file is empty and its log is not', () => {
    const { dir } = folderWith('');
    writeFileSync(join(dir, `${PERSONAL_DB_FILE}-wal`), 'the last hour');
    expect(openPersonalStore({ dir })).toEqual({ problem: 'unreadable' });
    expect(readFileSync(join(dir, `${PERSONAL_DB_FILE}-wal`), 'utf8')).toBe('the last hour');
  });

  it('is a folder: the answer is a problem, not an error', () => {
    const dir = tempDir();
    mkdirSync(join(dir, PERSONAL_DB_FILE));
    expect(openPersonalStore({ dir })).toEqual({ problem: 'unreadable' });
  });

  it('starts anew in an empty file: the app ended before it wrote the first table', () => {
    const { dir } = folderWith('');
    const opened = openPersonalStore({ dir });
    expect('store' in opened && opened.store.notes()).toEqual([]);
    if ('store' in opened) opened.store.close();
  });
});

describe('a write', () => {
  it('is told of once, after it landed, with every list it moved', () => {
    const { store, moves } = testStore();
    const job = store.addJob(newJob());
    const run = store.claimRun(newRun(job.id, 'a'))!;
    moves();
    const seen: Array<string | null> = [];
    const tell = store.onChange!;
    store.onChange = (moved) => {
      seen.push(store.run(run.id)!.messageId);
      tell(moved);
    };
    store.finishRun(
      run.id,
      { at: START, state: 'done', result: 'told', why: 'New papers.' },
      {
        job: { nextAt: START + 1, fails: 0 },
        message: {
          kind: 'routine',
          title: 'Papers',
          text: 'Three.',
          report: null,
          points: [],
          question: null,
          actBy: null,
          sources: [],
          jobId: job.id,
          runId: run.id,
          notifyAt: null,
          counts: false,
        },
      },
    );
    expect(moves()).toEqual(['activity jobs messages']);
    expect(seen).toEqual(['m_1']);
  });

  it('that fails half way leaves nothing, and the store goes on', () => {
    const { store, moves } = testStore();
    const job = store.addJob(newJob());
    const run = store.claimRun(newRun(job.id, 'a'))!;
    store.searchSaid('anything', 1);
    moves();
    const broken = { at: START, state: 'done', result: 'told', why: 'x' } as const;
    expect(() => store.finishRun(run.id, broken, { message: { kind: null } as never })).toThrow();
    expect(store.run(run.id)!.state).toBe('waiting');
    expect(moves()).toEqual([]);
    expect(store.finishRun(run.id, broken)!.run.state).toBe('done');
  });

  it('has landed also when the listener throws', () => {
    const { store } = testStore();
    store.onChange = () => {
      throw new Error('a listener');
    };
    expect(store.addNote(newNote('Kept.'), 'person').note.id).toBe('n_1');
    expect(store.notes()).toHaveLength(1);
  });

  it('inside a listener is a write of its own', () => {
    const { store } = testStore();
    store.onChange = (moved) => {
      if (moved.has('notes')) store.addEvent({ at: START, title: 'Seen', detail: '' });
    };
    store.addNote(newNote('Kept.'), 'person');
    expect(
      store
        .activity({ limit: 10 })
        .map((item) => item.type)
        .sort(),
    ).toEqual(['event', 'note']);
  });
});

describe('small values', () => {
  it('are kept, replaced and removed, and move no list', () => {
    const { store, moves } = testStore();
    expect(store.meta('writer')).toBeNull();
    store.setMeta('writer', '12');
    store.setMeta('writer', '13');
    expect(store.meta('writer')).toBe('13');
    store.setMeta('writer', null);
    expect(store.meta('writer')).toBeNull();
    expect(moves()).toEqual([]);
  });

  it('the day of the helper is the day in Berlin', () => {
    expect(berlinDay(Date.UTC(2026, 6, 1, 22, 30))).toBe('2026-07-02');
  });
});
