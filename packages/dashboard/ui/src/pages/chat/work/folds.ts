/** The Work list's folder groups, per viewer and kept: which are folded, which show every row. */

const FOLDED_KEY = 'mlx-node:work-folded:v1';
const SHOWN_ALL_KEY = 'mlx-node:work-shown-all:v1';

/** The group keys under `name`; a failed or odd read means none. */
function readKeys(name: string): Set<string> {
  try {
    const raw = globalThis.localStorage?.getItem(name);
    if (raw === null || raw === undefined) return new Set();
    const value: unknown = JSON.parse(raw);
    if (!Array.isArray(value)) return new Set();
    return new Set(value.filter((key): key is string => typeof key === 'string'));
  } catch {
    return new Set();
  }
}

function writeKeys(name: string, keys: ReadonlySet<string>): void {
  try {
    globalThis.localStorage?.setItem(name, JSON.stringify([...keys]));
  } catch {
    // A per-viewer convenience: the keys hold until the list is drawn again.
  }
}

/** `keys` with `key` added or removed; keys of folders no longer in the list are dropped. */
function nextKeys(keys: ReadonlySet<string>, key: string, add: boolean, keysNow: ReadonlySet<string>): Set<string> {
  const next = new Set([...keys].filter((entry) => keysNow.has(entry)));
  if (!add) next.delete(key);
  else if (keysNow.has(key)) next.add(key);
  return next;
}

/** The folded group keys; a failed or odd read means every group is open. */
export function readFolded(): Set<string> {
  return readKeys(FOLDED_KEY);
}

export function writeFolded(folded: ReadonlySet<string>): void {
  writeKeys(FOLDED_KEY, folded);
}

/** The folds after `key` opens or folds; keys of folders no longer in the list are dropped. */
export function nextFolded(
  folded: ReadonlySet<string>,
  key: string,
  open: boolean,
  keysNow: ReadonlySet<string>,
): Set<string> {
  return nextKeys(folded, key, !open, keysNow);
}

/** Groups whose every row shows after "Show more"; a failed or odd read means each shows its newest rows. */
export function readShownAll(): Set<string> {
  return readKeys(SHOWN_ALL_KEY);
}

export function writeShownAll(shown: ReadonlySet<string>): void {
  writeKeys(SHOWN_ALL_KEY, shown);
}

/** The groups that show every row after `key`'s "Show more" (`all`) or "Show less"; gone folders are dropped. */
export function nextShownAll(
  shown: ReadonlySet<string>,
  key: string,
  all: boolean,
  keysNow: ReadonlySet<string>,
): Set<string> {
  return nextKeys(shown, key, all, keysNow);
}

let lastOpen: string | null | undefined;
let revealFor: string | null = null;

/**
 * The open conversation whose folded group should open: set when the open id changes after the window's first look,
 * and kept until `revealed` (its row may be listed only later).
 */
export function toReveal(openId: string | null): string | null {
  if (lastOpen === undefined) {
    lastOpen = openId;
    return null;
  }
  if (openId !== lastOpen) {
    lastOpen = openId;
    revealFor = openId;
  }
  return revealFor;
}

export function revealed(): void {
  revealFor = null;
}
