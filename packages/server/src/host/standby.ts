/**
 * Standby: the chat model stays in memory while nobody uses it, and it comes back by itself when something else took
 * its place. Without it the engine frees the model after the idle release time (`weight-residency.ts`).
 */

export interface StandbyDeps {
  on: boolean;
  /** Stops the idle release, or starts it again. */
  apply: (on: boolean) => void;
  /** The model in the chat slot, or null. */
  resident: () => string | null;
  /** Another model that needs the memory of the chat model is loaded, for example one for images. */
  isDisplaced: () => boolean;
  /** The chat model to start with while none was loaded in this process. */
  startModel: () => Promise<string | null>;
  /** Waits for its turn, and asks `isWanted` then: a request can have loaded another model meanwhile. */
  load: (name: string, isWanted: () => boolean) => Promise<void>;
  log?: (line: string) => void;
}

export interface Standby {
  readonly on: boolean;
  set: (on: boolean) => void;
  /** The app is ready: loads the chat model when Standby is on. */
  wake: () => void;
  /** Nobody used a model for the idle release time. */
  idle: () => void;
  /** A chat model came into memory. */
  loaded: (name: string) => void;
  /** Somebody took the models out of memory. They stay out until the next request. */
  unloaded: () => void;
}

export function createStandby(deps: StandbyDeps): Standby {
  const log = deps.log ?? ((line: string): void => console.log(line));
  let on = false;
  let last: string | null = null;
  let isParked = false;
  /** A model for images was in the way of the first load. */
  let isOwed = false;
  let loading = false;

  const load = async (find: () => Promise<string | null>): Promise<void> => {
    if (loading) return;
    loading = true;
    try {
      const name = await find();
      const used = last;
      if (name !== null) await deps.load(name, () => on && !isParked && last === used && deps.resident() !== name);
    } catch (error) {
      log(`Standby could not load the model: ${error instanceof Error ? error.message : String(error)}`);
    } finally {
      loading = false;
    }
  };
  const wake = (): void => {
    if (!on || isParked || deps.resident() !== null) return;
    isOwed = deps.isDisplaced();
    if (!isOwed) void load(async () => last ?? (await deps.startModel()));
  };
  const set = (next: boolean): void => {
    if (next === on) return;
    on = next;
    isParked = false;
    deps.apply(on);
    wake();
  };

  if (deps.on) {
    on = true;
    deps.apply(true);
  }

  return {
    get on() {
      return on;
    },
    set,
    wake,
    // Never the first load of a process that nobody asked for: a model that crashes the engine would do it again and
    // again.
    idle: () => {
      if (on && !isParked && (last !== null || isOwed)) void load(async () => last ?? (await deps.startModel()));
    },
    loaded: (name) => {
      last = name;
      isParked = false;
    },
    unloaded: () => {
      isParked = true;
    },
  };
}
