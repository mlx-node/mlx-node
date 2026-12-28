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
  load: (name: string) => Promise<void>;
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
  let loading = false;

  const load = async (find: () => Promise<string | null>): Promise<void> => {
    if (loading) return;
    loading = true;
    try {
      const name = await find();
      if (name !== null && on && !isParked && deps.resident() !== name) await deps.load(name);
    } catch (error) {
      log(`Standby could not load the model: ${error instanceof Error ? error.message : String(error)}`);
    } finally {
      loading = false;
    }
  };
  const wake = (): void => {
    if (!on) return;
    isParked = false;
    if (deps.resident() !== null || deps.isDisplaced()) return;
    void load(async () => last ?? (await deps.startModel()));
  };
  const set = (next: boolean): void => {
    if (next === on) return;
    on = next;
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
    // Only a model that loaded before in this process: one that crashes the engine must not do it every ten minutes.
    idle: () => {
      if (on && !isParked && last !== null) void load(async () => last);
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
