/**
 * Make's lines, by the sign-up form's origin and the page's main origin when Make started, for the life of the Control
 * Panel page: a tab closed while its Make waits, another tab, or the same address typed again (a new guest, a save line
 * that knows nothing) does not lose them. Any page that shows that main origin reads the line. Make for that form there
 * stays held while one waits for 1Password, and after a lost answer until the person closed the line that says so:
 * 1Password may have saved that login, and a second Make saves another one. An answer stays to be read until the
 * person closes it or a new Make for that form replaces it.
 */

import type { SaveStage } from './peek-signin-view';

export interface MakeOutcome {
  /** The sign-up form's origin. */
  origin: string;
  /** The page's main origin when Make started. */
  page: string | null;
  /** The Make's save line key. */
  key: string;
  /** Waiting, 1Password's answer, or lost (`unknown`). */
  stage: SaveStage;
}

/** Make waits while one for its form waits, or after its lost answer until the person closed that line. */
export function holdsMake(outcome: MakeOutcome | null): boolean {
  return outcome !== null && (outcome.stage.phase === 'waiting' || outcome.stage.phase === 'unknown');
}

/** The line a page whose main origin is `page` shows: one that holds Make first, else the newest. */
export function makeOutcomeAt(outcomes: readonly MakeOutcome[], page: string | null): MakeOutcome | null {
  const here = outcomes.filter((one) => one.page === page);
  return here.find((one) => holdsMake(one)) ?? here.at(-1) ?? null;
}

export interface MakeOutcomes {
  /** Every line kept, a new array on each change (for `useSyncExternalStore`). */
  list: () => readonly MakeOutcome[];
  /** Keeps a waiting Make in place of an answered one for the form; false, and nothing kept, while {@link holdsMake}. */
  begin: (origin: string, page: string | null, key: string) => boolean;
  /** The Make's answer, or `unknown` when none came. */
  settle: (key: string, stage: SaveStage) => void;
  /** The person closed the Make's line. A Make that waits has no Close and stays. */
  close: (key: string) => void;
  subscribe: (listener: () => void) => () => void;
}

export function createMakeOutcomes(): MakeOutcomes {
  let outcomes: readonly MakeOutcome[] = [];
  const listeners = new Set<() => void>();
  const set = (next: readonly MakeOutcome[]): void => {
    outcomes = next;
    for (const listener of listeners) listener();
  };
  return {
    list: () => outcomes,
    begin: (origin, page, key) => {
      const same = (one: MakeOutcome): boolean => one.origin === origin && one.page === page;
      if (outcomes.some((one) => same(one) && holdsMake(one))) return false;
      set([...outcomes.filter((one) => !same(one)), { origin, page, key, stage: { phase: 'waiting', kind: 'make' } }]);
      return true;
    },
    settle: (key, stage) => {
      if (!outcomes.some((one) => one.key === key)) return;
      set(outcomes.map((one) => (one.key === key ? { ...one, stage } : one)));
    },
    close: (key) => {
      const at = outcomes.find((one) => one.key === key);
      if (at === undefined || at.stage.phase === 'waiting') return;
      set(outcomes.filter((one) => one !== at));
    },
    subscribe: (listener) => {
      listeners.add(listener);
      return () => {
        listeners.delete(listener);
      };
    },
  };
}

/** The Control Panel page's Make lines, kept across its Peek tabs and their pages. */
export const makeOutcomes = createMakeOutcomes();
