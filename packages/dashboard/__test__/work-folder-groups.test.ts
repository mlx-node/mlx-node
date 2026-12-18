import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import { CHAT, fill } from '../ui/src/lib/chat-strings.js';
import {
  folderHints,
  groupByFolder,
  groupLive,
  matchesQuery,
  NO_FOLDER_KEY,
  placeName,
  spokenFolder,
} from '../ui/src/lib/conversations.js';
import {
  bindNewDraftFolderInScope,
  chooseFolder,
  chooseFolderInScope,
  chosenFolder,
  chosenFolderInScope,
  conversationPlace,
  defaultPick,
  firstModeDraft,
  forgetPlaceInScope,
  type ModeDraft,
  NEW_PLACE,
  type NewPlace,
  newPlace,
  nextModeDraft,
  pinOpenWorkFolder,
  placeBlock,
  readDraftInScope,
  readNewDraftFolder,
  readNewDraftFolderInScope,
  recentFolders,
  setDraftHostScope,
  setOpenWorkPlaceInScope,
  settleNewPlace,
  writeDraft,
  writeDraftInScope,
  writePending,
} from '../ui/src/pages/chat/drafts.js';
import { nextFolded, readFolded, revealed, toReveal, writeFolded } from '../ui/src/pages/chat/work/folds.js';

afterEach(() => {
  setDraftHostScope('local');
  writeDraft(NEW_PLACE, '');
  chooseFolder(null);
  chooseFolderInScope('remote:studio-1', null);
  vi.unstubAllGlobals();
  vi.useRealTimers();
});

const DAY = new Date(2026, 10, 26, 0, 0, 0).getTime();
const at = (hour: number, dayOffset = 0): number => DAY + dayOffset * 86_400_000 + hour * 3_600_000;

type Row = { id: string; updatedAt: number; folder?: string | null; noFolder?: boolean };
const row = (id: string, folder: string | null, updatedAt: number, noFolder?: boolean): Row => ({
  id,
  updatedAt,
  folder,
  ...(noFolder === undefined ? {} : { noFolder }),
});

const shape = (rows: readonly Row[]) =>
  groupByFolder(rows).map((group) => [group.key, group.name, group.items.map((item) => item.id)]);

describe('groupByFolder', () => {
  // Mutations: group by folder name instead of path; keep rows in input order.
  it('one group per folder, rows newest first', () => {
    const rows = [
      row('n1', '/w/napi-rs', at(1)),
      row('o1', '/w/oxc-project', at(10)),
      row('n2', '/w/napi-rs', at(13)),
      row('t1', '/w/tar', at(9)),
      row('n3', '/w/napi-rs', at(5)),
      row('f1', '/w/woff-build', at(8)),
      row('n4', '/w/napi-rs', at(3)),
    ];
    expect(shape(rows)).toEqual([
      ['/w/napi-rs', 'napi-rs', ['n2', 'n3', 'n4', 'n1']],
      ['/w/oxc-project', 'oxc-project', ['o1']],
      ['/w/tar', 'tar', ['t1']],
      ['/w/woff-build', 'woff-build', ['f1']],
    ]);
  });

  // Mutation: key = folder name.
  it('two folders with one name are two groups', () => {
    const groups = groupByFolder([row('a', '/x/2026-10-29/task', at(2)), row('b', '/x/2026-10-30/task', at(1))]);
    expect(groups.map((group) => group.key)).toEqual(['/x/2026-10-29/task', '/x/2026-10-30/task']);
    expect(groups.map((group) => group.hint)).toEqual(['2026-10-29', '2026-10-30']);
  });

  // Mutation: a case fold of the key.
  it('/a/Repo and /a/repo are two groups', () => {
    expect(groupByFolder([row('a', '/a/Repo', at(2)), row('b', '/a/repo', at(1))])).toHaveLength(2);
  });

  // Mutation: plain newest-first group order.
  it('a group last used yesterday sorts under one used today; one day sorts by name, not by time', () => {
    const rows = [row('y', '/w/aaa', at(23, -1)), row('late', '/w/zed', at(20)), row('early', '/w/bar', at(1))];
    expect(shape(rows).map((group) => group[1])).toEqual(['bar', 'zed', 'aaa']);
  });

  // Mutations: a text compare without `numeric`; an unstable tie.
  it('v2 sorts before v10; Tar and tar tie-break by path', () => {
    expect(shape([row('a', '/w/v10', at(2)), row('b', '/w/v2', at(1))]).map((group) => group[1])).toEqual([
      'v2',
      'v10',
    ]);
    const tie = [row('a', '/w/tar', at(2)), row('b', '/w/Tar', at(1))];
    expect(shape(tie).map((group) => group[0])).toEqual(['/w/Tar', '/w/tar']);
    expect(shape([...tie].reverse()).map((group) => group[0])).toEqual(['/w/Tar', '/w/tar']);
  });

  // Mutation: No folder pinned first, or pinned last.
  it('No folder is last among the groups of its day and above an older day', () => {
    const rows = [row('none', null, at(12)), row('today', '/w/zzz', at(2)), row('old', '/w/aaa', at(12, -2))];
    expect(shape(rows).map((group) => group[0])).toEqual(['/w/zzz', NO_FOLDER_KEY, '/w/aaa']);
  });

  // Mutation: a group named after the dated folder of a No folder row.
  it('noFolder, a null and an empty folder all land in the No folder group', () => {
    const groups = groupByFolder([
      row('flag', '/Users/me/Portato/2026-11-26-2057', at(3), true),
      row('null', null, at(2)),
      row('empty', '', at(1)),
    ]);
    expect(groups.map((group) => [group.key, group.name, group.hint, group.items.map((item) => item.id)])).toEqual([
      [NO_FOLDER_KEY, null, null, ['flag', 'null', 'empty']],
    ]);
  });

  // Mutation: an order tied to the clock.
  it('the order is the same at any time of day', () => {
    const rows = [row('a', '/w/b', at(23)), row('b', '/w/a', at(0, -1)), row('c', '/w/c', at(1))];
    vi.useFakeTimers();
    vi.setSystemTime(at(23, 0));
    const before = shape(rows);
    vi.setSystemTime(at(1, 3));
    expect(shape(rows)).toEqual(before);
  });
});

describe('folderHints', () => {
  // Mutations: a hint on every group; a hint that does not tell them apart.
  it('only shared names get a hint: the fewest parent parts that tell them apart', () => {
    expect(folderHints(['/w/napi-rs', '/w/tar']).size).toBe(0);
    expect(Object.fromEntries(folderHints(['/d/2026-10-29/task', '/d/2026-10-30/task', '/w/tar']))).toEqual({
      '/d/2026-10-29/task': '2026-10-29',
      '/d/2026-10-30/task': '2026-10-30',
    });
    expect(Object.fromEntries(folderHints(['/x/a/task', '/y/a/task', '/z/b/task']))).toEqual({
      '/x/a/task': 'x/a',
      '/y/a/task': 'y/a',
      '/z/b/task': 'z/b',
    });
    expect(Object.fromEntries(folderHints(['C:\\x\\a\\task', 'D:\\x\\b\\task']))).toEqual({
      'C:\\x\\a\\task': 'a',
      'D:\\x\\b\\task': 'b',
    });
  });
});

describe('spokenFolder', () => {
  // Mutation: the hint left out → two folders named task give two "+" buttons with one name.
  it('a shared name is read with its hint, a lone one alone', () => {
    const groups = groupByFolder([row('a', '/d/2026-10-29/task', at(1)), row('b', '/d/2026-10-30/task', at(2))]);
    const spoken = groups.map((group) => spokenFolder({ name: group.name!, hint: group.hint }));
    expect(spoken).toEqual(['task, 2026-10-29', 'task, 2026-10-30']);
    expect(fill(CHAT.list.newIn, { folder: spoken[0]! })).toBe('New conversation in task, 2026-10-29');
    expect(spokenFolder({ name: 'tar', hint: null })).toBe('tar');
  });
});

describe('groupLive', () => {
  // Mutation: running wins over waiting.
  it('waiting wins over running; idle rows give none', () => {
    expect(groupLive([{ state: 'running' }, { state: 'waiting' }])).toBe('waiting');
    expect(groupLive([{ state: 'idle' }, { state: 'running' }])).toBe('running');
    expect(groupLive([{ state: 'idle' }])).toBeNull();
  });
});

describe('matchesQuery', () => {
  const napi = { mode: 'work' as const, updatedAt: 0, folder: '/Users/me/workspace/github/napi-rs' };
  const hit = (entry: Parameters<typeof placeName>[0] & { title: string }, query: string): boolean =>
    matchesQuery({ title: entry.title, folderName: placeName(entry) }, query);

  // Mutation: the whole path still matched.
  it('the folder name matches, the folders above it do not; "no folder" matches a No folder row', () => {
    expect(hit({ ...napi, title: 'Fix the build' }, 'workspace')).toBe(false);
    expect(hit({ ...napi, title: 'Fix the build' }, 'NAPI')).toBe(true);
    expect(hit({ ...napi, title: 'Fix the build' }, 'build')).toBe(true);
    expect(hit({ mode: 'work', updatedAt: 0, folder: null, title: 'Plan' }, 'no folder')).toBe(true);
    expect(hit({ mode: 'work', updatedAt: 0, folder: '/p/x', noFolder: true, title: 'Plan' }, 'No folder')).toBe(true);
    expect(hit({ mode: 'chat', updatedAt: 0, folder: null, title: 'Plan' }, CHAT.folderNone)).toBe(false);
  });
});

describe('folds', () => {
  // Mutations: folds that never clear; a toggle that wipes other folds; keys of gone folders kept.
  it('a fold adds its key, an open removes it, keys not in the list are dropped', () => {
    const keys = new Set(['/a', '/b', '/c']);
    expect([...nextFolded(new Set(['/a']), '/b', false, keys)].sort()).toEqual(['/a', '/b']);
    expect([...nextFolded(new Set(['/a', '/b']), '/a', true, keys)]).toEqual(['/b']);
    expect([...nextFolded(new Set(['/gone', '/c']), '/a', false, keys)].sort()).toEqual(['/a', '/c']);
  });

  // Mutation: a failed or odd read that throws, or folds every group.
  it('the store reads back what was written; a broken or failing read means all open', () => {
    const store = new Map<string, string>();
    vi.stubGlobal('localStorage', {
      getItem: (key: string) => store.get(key) ?? null,
      setItem: (key: string, value: string) => store.set(key, value),
    });
    expect(readFolded().size).toBe(0);
    writeFolded(new Set(['/a', NO_FOLDER_KEY]));
    expect([...readFolded()].sort()).toEqual([NO_FOLDER_KEY, '/a']);
    store.set('mlx-node:work-folded:v1', '{"not":"a list"}');
    expect(readFolded().size).toBe(0);
    vi.stubGlobal('localStorage', {
      getItem: () => {
        throw new Error('blocked');
      },
      setItem: () => {
        throw new Error('blocked');
      },
    });
    expect(readFolded().size).toBe(0);
    expect(() => writeFolded(new Set(['/a']))).not.toThrow();
  });

  // Mutation: the window's first look opens the group of the conversation that is open then.
  it('the first look reveals nothing; a new open id is revealed until it is marked done', () => {
    expect(toReveal('a')).toBeNull();
    expect(toReveal('a')).toBeNull();
    expect(toReveal('b')).toBe('b');
    expect(toReveal('b')).toBe('b');
    revealed();
    expect(toReveal('b')).toBeNull();
  });
});

describe('the place of a new Work conversation', () => {
  const work = (cwd: string | null, updatedAt: number, noFolder?: true) => ({
    cwd,
    updatedAt,
    ...(noFolder === undefined ? {} : { noFolder }),
  });

  // Mutations: No folder never chosen; the dated folder of a No folder conversation offered as a pick.
  it('the newest row gives its folder, or none when it has no folder; no rows give none', () => {
    expect(defaultPick([work('/p/a', 1), work('/p/b', 3), work('/p/c', 2)])).toEqual({ kind: 'folder', path: '/p/b' });
    expect(defaultPick([work('/p/a', 1), work('/h/Portato/2026-11-26-2057', 2, true)])).toEqual({ kind: 'none' });
    expect(defaultPick([])).toEqual({ kind: 'none' });
  });

  // Mutation: the folders the app made offered as recent folders.
  it('recent folders leave out No folder conversations', () => {
    const rows = [work('/h/Portato/2026-11-26-2057', 3, true), work('/p/a', 2), work('/p/a', 1), work('/p/b', 0)];
    expect(recentFolders(rows)).toEqual(['/p/a', '/p/b']);
  });
  // Mutation: the default read from an empty list while it loads → No folder, and a send makes a ~/Portato folder.
  // Mutation: a failed list read as loading → Send waits for a list that is not coming.
  // Mutation: the window's pick read after the list → a pick made while the list loads is lost.
  it('no place while the Work list loads or after it failed; the window pick wins at any time', () => {
    const rows = [work('/p/a', 1), work('/p/b', 3)];
    const loading = newPlace(null, { rows: undefined, failed: false });
    const failed = newPlace(null, { rows: undefined, failed: true });
    expect([loading, failed]).toEqual([{ kind: 'loading' }, { kind: 'unset' }]);
    expect([placeBlock(loading), placeBlock(failed)]).toEqual([CHAT.folderLoading, CHAT.folderUnsetBlock]);
    expect(newPlace(null, { rows, failed: false })).toEqual({ kind: 'folder', path: '/p/b' });
    // A list that failed on a refresh keeps the rows it had.
    expect(newPlace(null, { rows, failed: true })).toEqual({ kind: 'folder', path: '/p/b' });
    expect(newPlace(null, { rows: [], failed: false })).toEqual({ kind: 'none' });
    for (const list of [
      { rows: undefined, failed: false },
      { rows: undefined, failed: true },
      { rows, failed: false },
    ]) {
      expect(newPlace({ kind: 'none' }, list)).toEqual({ kind: 'none' });
      expect(newPlace({ kind: 'folder', path: '/p/a' }, list)).toEqual({ kind: 'folder', path: '/p/a' });
    }
    expect(placeBlock({ kind: 'none' })).toBeUndefined();
    expect(placeBlock({ kind: 'folder', path: '/p/a' })).toBeUndefined();
  });

  // Mutation: a draft made while the list loads gets a new id when the list comes in → a mode picked then is lost.
  // Mutation: no new id when a known folder changes → a mode raised for one folder reaches another.
  it('the mode draft keeps its id when the list comes in; a new visit, mode or folder makes a new one', () => {
    let n = 0;
    const id = () => `d${++n}`;
    const at = (place: NewPlace, visit = 'new:1') => ({ place, visit, mode: 'work' as const });
    const start: ModeDraft = firstModeDraft(at({ kind: 'loading' }), id());
    expect(start).toEqual({ id: 'd1', folder: undefined, visit: 'new:1', mode: 'work' });
    expect(nextModeDraft(start, at({ kind: 'loading' }), id)).toBe(start);
    const placed = nextModeDraft(start, at({ kind: 'folder', path: '/p/a' }), id);
    expect(placed).toEqual({ id: 'd1', folder: '/p/a', visit: 'new:1', mode: 'work' });
    expect(nextModeDraft(placed, at({ kind: 'folder', path: '/p/a' }), id)).toBe(placed);
    // A reconnect empties the list for a moment: the draft keeps its folder.
    expect(nextModeDraft(placed, at({ kind: 'loading' }), id)).toBe(placed);
    expect(nextModeDraft(placed, at({ kind: 'none' }), id)).toEqual({
      id: 'd2',
      folder: null,
      visit: 'new:1',
      mode: 'work',
    });
    expect(nextModeDraft(placed, at({ kind: 'folder', path: '/p/a' }, 'new:2'), id).id).toBe('d3');
    expect(nextModeDraft(placed, { ...at({ kind: 'folder', path: '/p/a' }), mode: 'chat' }, id).id).toBe('d4');
  });

  // Mutation: drop the latch on list reload → deleting the only conversation of keyring-node silently flips to mlx-node.
  // Mutation: latch while inactive (Chat tab) → deleting in Chat freezes an unseen Work default.
  // Mutation: ignore hostScope → switching to a remote host leaks the local latched folder.
  it('settleNewPlace latches the first concrete default for a visit and resists list reloads, while honoring explicit picks and host switches', () => {
    const keyring = work('/w/keyring-node', 20);
    const mlx = work('/w/mlx-node', 10);
    const base = { choice: null, hostScope: 'local', visit: 'new:1', active: true } as const;

    // Loading and failed states never latch.
    const loading = settleNewPlace(null, { ...base, list: { rows: undefined, failed: false } });
    expect(loading).toEqual({ place: { kind: 'loading' }, settled: null });
    const failed = settleNewPlace(null, { ...base, list: { rows: undefined, failed: true } });
    expect(failed).toEqual({ place: { kind: 'unset' }, settled: null });

    // Inactive (e.g. Chat screen) never starts a latch.
    const inactive = settleNewPlace(null, { ...base, active: false, list: { rows: [keyring, mlx], failed: false } });
    expect(inactive).toEqual({ place: { kind: 'folder', path: '/w/keyring-node' }, settled: null });

    // First concrete default while active on New Work latches keyring-node.
    const latched = settleNewPlace(null, { ...base, list: { rows: [keyring, mlx], failed: false } });
    expect(latched.place).toEqual({ kind: 'folder', path: '/w/keyring-node' });
    expect(latched.settled).not.toBeNull();

    // Deleting the last keyring-node conversation leaves only mlx-node: the active draft keeps keyring-node.
    const afterDelete = settleNewPlace(latched.settled, { ...base, list: { rows: [mlx], failed: false } });
    expect(afterDelete.place).toEqual({ kind: 'folder', path: '/w/keyring-node' });
    expect(afterDelete.settled).toBe(latched.settled);

    // Switching New Work → New Chat → New Work keeps the latch for the same visit and host.
    const onChat = settleNewPlace(latched.settled, { ...base, active: false, list: { rows: [mlx], failed: false } });
    expect(onChat.place).toEqual({ kind: 'folder', path: '/w/keyring-node' });
    expect(onChat.settled).toBe(latched.settled);

    // An explicit choice immediately overrides and clears the latch.
    const picked = settleNewPlace(latched.settled, {
      ...base,
      choice: { kind: 'none' },
      list: { rows: [mlx], failed: false },
    });
    expect(picked).toEqual({ place: { kind: 'none' }, settled: null });

    // A new visit or host switch drops the previous latch.
    const nextVisit = settleNewPlace(latched.settled, {
      ...base,
      visit: 'new:2',
      list: { rows: [mlx], failed: false },
    });
    expect(nextVisit.place).toEqual({ kind: 'folder', path: '/w/mlx-node' });
    const otherHost = settleNewPlace(latched.settled, {
      ...base,
      hostScope: 'remote:studio-1',
      list: { rows: [], failed: false },
    });
    expect(otherHost.place).toEqual({ kind: 'none' });
  });

  it('conversationPlace extracts reusable Work places and excludes Chat, scratch paths, and broken folders', () => {
    expect(conversationPlace({ mode: 'work', folder: '/w/keyring-node' })).toEqual({
      kind: 'folder',
      path: '/w/keyring-node',
    });
    expect(conversationPlace({ mode: 'work', folder: '/Users/me/Portato/2026-11-26-2057', noFolder: true })).toEqual({
      kind: 'none',
    });
    expect(conversationPlace({ mode: 'work', folder: '/w/missing', cwdProblem: 'missing' })).toBeNull();
    expect(conversationPlace({ mode: 'work', folder: null })).toBeNull();
    expect(conversationPlace({ mode: 'work', folder: '' })).toBeNull();
    expect(conversationPlace({ mode: 'chat', folder: '/w/keyring-node' })).toBeNull();
  });

  it('open Work place pins per host scope and ignores stale cleanup tokens from exiting mounts', () => {
    const first = Symbol('mount-1');
    const second = Symbol('mount-2');
    setDraftHostScope('local');
    setOpenWorkPlaceInScope('local', first, { kind: 'folder', path: '/w/keyring-node' });
    setOpenWorkPlaceInScope('local', second, { kind: 'folder', path: '/w/mlx-node' });
    // Exiting mount 1 must not clear mount 2's active place.
    setOpenWorkPlaceInScope('local', first, null);
    pinOpenWorkFolder();
    expect(chosenFolder()).toEqual({ kind: 'folder', path: '/w/mlx-node' });

    // Switching to another host does not leak local's open place.
    setDraftHostScope('remote:studio-1');
    chooseFolder(null);
    pinOpenWorkFolder();
    expect(chosenFolder()).toBeNull();

    setOpenWorkPlaceInScope('local', second, null);
    setDraftHostScope('local');
  });

  // Mutation: latch while list.refreshing === true -> stale cached folder sticks after initial refresh returns newer folder.
  it('settleNewPlace does not latch stale cached rows while refreshing, then latches once fresh data arrives', () => {
    const staleA = work('/w/folder-a', 10);
    const freshB = work('/w/folder-b', 20);
    const base = { choice: null, draftChoice: null, hostScope: 'local', visit: 'new:1', active: true } as const;

    // Initial mount serves cached [staleA] while refreshing is true: shows folder-a, does NOT latch.
    const stale = settleNewPlace(null, { ...base, list: { rows: [staleA], failed: false, refreshing: true } });
    expect(stale).toEqual({ place: { kind: 'folder', path: '/w/folder-a' }, settled: null });

    // Initial refresh finishes with newer folder-b: updates to folder-b and latches it.
    const fresh = settleNewPlace(stale.settled, {
      ...base,
      list: { rows: [freshB, staleA], failed: false, refreshing: false },
    });
    expect(fresh.place).toEqual({ kind: 'folder', path: '/w/folder-b' });
    expect(fresh.settled).not.toBeNull();

    // Subsequent deletion reload removes folder-b: latch holds folder-b even during and after refresh.
    const reloading = settleNewPlace(fresh.settled, {
      ...base,
      list: { rows: [staleA], failed: false, refreshing: true },
    });
    expect(reloading.place).toEqual({ kind: 'folder', path: '/w/folder-b' });
    const afterReload = settleNewPlace(reloading.settled, {
      ...base,
      list: { rows: [staleA], failed: false, refreshing: false },
    });
    expect(afterReload.place).toEqual({ kind: 'folder', path: '/w/folder-b' });
  });

  // Mutation: drop `!input.list.failed` in settleNewPlace -> failed initial refresh latches stale cached folder.
  it('settleNewPlace does not latch stale cached rows after a failed initial refresh, then updates on retry', () => {
    const staleA = work('/w/folder-a', 10);
    const freshB = work('/w/folder-b', 20);
    const base = { choice: null, draftChoice: null, hostScope: 'local', visit: 'new:2', active: true } as const;

    // Initial refresh fails while useJson retains cached [staleA] (refreshing: false, failed: true).
    const failedRefresh = settleNewPlace(null, { ...base, list: { rows: [staleA], failed: true, refreshing: false } });
    expect(failedRefresh).toEqual({ place: { kind: 'folder', path: '/w/folder-a' }, settled: null });

    // A later successful refresh brings newer folder-b -> updates to folder-b and latches it.
    const recovered = settleNewPlace(failedRefresh.settled, {
      ...base,
      list: { rows: [freshB, staleA], failed: false, refreshing: false },
    });
    expect(recovered.place).toEqual({ kind: 'folder', path: '/w/folder-b' });
    expect(recovered.settled).not.toBeNull();
  });

  it('cancelling the only pending PDF on host switch clears draftWorkPlace for the emptied NEW_PLACE', () => {
    setDraftHostScope('local');
    const stop = new AbortController();
    writePending(NEW_PLACE, 'pdf-1', {
      id: 'pdf-1',
      name: 'spec.pdf',
      done: 0,
      total: 4,
      bytes: 1024,
      startedAt: 100,
      at: 100,
      thumbnail: null,
      stop,
    });
    bindNewDraftFolderInScope('local', { kind: 'folder', path: '/w/keyring-node' });
    expect(readNewDraftFolder()).toEqual({ kind: 'folder', path: '/w/keyring-node' });

    // Switching hosts aborts and clears pending PDFs; NEW_PLACE is now empty so draftWorkPlace must clear too.
    setDraftHostScope('remote:studio-1');
    expect(stop.signal.aborted).toBe(true);
    expect(readNewDraftFolderInScope('local')).toBeNull();

    setDraftHostScope('local');
    expect(readNewDraftFolder()).toBeNull();
  });

  it('draftWorkPlace binds to unsent NEW_PLACE content, clears when emptied or overridden, and stays scoped per host', () => {
    setDraftHostScope('local');
    // Cannot bind without unsent draft content.
    bindNewDraftFolderInScope('local', { kind: 'folder', path: '/w/keyring-node' });
    expect(readNewDraftFolder()).toBeNull();

    writeDraft(NEW_PLACE, 'Fix keyring');
    bindNewDraftFolderInScope('local', { kind: 'folder', path: '/w/keyring-node' });
    expect(readNewDraftFolder()).toEqual({ kind: 'folder', path: '/w/keyring-node' });
    expect(chosenFolder()).toBeNull();

    // Preserved across host switch and isolated from remote host.
    setDraftHostScope('remote:studio-1');
    expect(readNewDraftFolder()).toBeNull();
    chooseFolderInScope('local', { kind: 'folder', path: '/w/local-only' });
    expect(chosenFolder()).toBeNull();
    expect(chosenFolderInScope('local')).toEqual({ kind: 'folder', path: '/w/local-only' });

    // Writing to remote scope never touches local; forgetPlaceInScope targets only its scope.
    writeDraftInScope('remote:studio-1', 'c-r1', 'remote note');
    forgetPlaceInScope('remote:studio-1', 'c-r1');
    expect(readDraftInScope('remote:studio-1', 'c-r1')).toBe('');
    expect(readDraftInScope('local', NEW_PLACE)).toBe('Fix keyring');

    // Back on local: explicit chooseFolderInScope cleared draftWorkPlace; clearing text clears a newly bound one.
    setDraftHostScope('local');
    expect(readNewDraftFolder()).toBeNull();
    chooseFolder(null);
    bindNewDraftFolderInScope('local', { kind: 'folder', path: '/w/keyring-node' });
    expect(readNewDraftFolder()).toEqual({ kind: 'folder', path: '/w/keyring-node' });
    writeDraft(NEW_PLACE, '');
    expect(readNewDraftFolder()).toBeNull();
  });
});
