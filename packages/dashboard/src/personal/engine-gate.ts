/**
 * Whether the app's own work may use the engine now: a question of `LocalAsker` or a background run. One reader of the
 * engine and of the user for both, so they never disagree. It reads and decides; it starts nothing.
 */

import type { ChatHostState } from '../chat/types.js';
import type { AskInput, Presence, RunGate } from './ports.js';

/** The user types: work of the app waits this long after the last key. */
export const TYPING_HOLD_MS = 20_000;
/** Nobody is at the computer after this long without a key or a click. */
export const AWAY_SECONDS = 600;

export type EngineState = Pick<
  ChatHostState,
  'inference' | 'loading' | 'resident' | 'answers' | 'requests' | 'models' | 'defaultModelId' | 'active'
>;

/** What the engine lets the app's own work do, and on which model. */
export type AskGate =
  | {
      free: true;
      url: string;
      token: string;
      modelId: string;
      /** No model is in memory: this question loads `modelId`. */
      loads: boolean;
      /** The model's context window in tokens; null when no agent has listed it yet. */
      window: number | null;
    }
  | { free: false; why: Extract<RunGate, { free: false }>['why'] | 'present' };

export interface EngineGateDeps {
  endpoint: () => Promise<{ url: string; token: string } | null>;
  /** The app uses the engine of another computer. */
  remote: () => boolean;
  /** `ChatService.state()`. */
  state: () => Promise<EngineState>;
  /** The memory pressure of this computer; null when nothing names it. */
  pressure: () => Promise<'normal' | 'warning' | 'critical' | null>;
  /** The Images page makes a picture. */
  pictures: () => boolean;
  /** The app builds a view of an answer in Chat or Work (the UI pass): no list of turns shows that work. */
  views: () => boolean;
  /** The thread answers or has a message in its queue: its sessions are not in `active`. */
  threadBusy: () => boolean;
  /** A background run is on the agent now. */
  runWorks: () => boolean;
  /** `LocalAsker.isAsking`: a run waits for the end of a question. */
  asks: () => boolean;
  /** When the user last typed (epoch ms); 0 for never. */
  typedAt: () => number;
  /** Null until MAIN has told: then somebody may be there. */
  presence: () => Presence | null;
  /** The model of Personal's settings; null: the app's default. */
  modelId: () => string | null;
  /** Session names of the app's own requests, shared with `LocalAsker` and the runner: they are nobody's work. */
  own: ReadonlySet<string>;
  now: () => number;
}

type Now =
  | { free: false; why: Extract<RunGate, { free: false }>['why'] }
  | { free: true; url: string; token: string; modelId: string; loads: boolean; window: number | null };

export class EngineGate {
  constructor(private readonly deps: EngineGateDeps) {}

  /** For one question. With no model in memory only `mayLoad` goes on. */
  async forAsk(need: AskInput<unknown>['need'], mayLoad: boolean): Promise<AskGate> {
    if (this.deps.runWorks()) return { free: false, why: 'busy' };
    if (need === 'away') {
      const presence = this.deps.presence();
      if (!isAway(presence)) return { free: false, why: 'present' };
      if (presence?.onBattery === true) return { free: false, why: 'battery' };
    }
    const now = await this.look();
    return now.free && now.loads && !mayLoad ? { free: false, why: 'no-model' } : now;
  }

  /**
   * For a background run. `mayUseBattery`: the setting allows it, or the user asked for this run by hand. `no-model`
   * means that the computer has none: a run may load one.
   */
  async forRun(options: { mayUseBattery: boolean }): Promise<RunGate> {
    if (!options.mayUseBattery && this.deps.presence()?.onBattery === true) return { free: false, why: 'battery' };
    const now = await this.look();
    if (now.free && this.deps.asks()) return { free: false, why: 'busy' };
    return now.free ? { free: true, modelId: now.modelId, loads: now.loads } : now;
  }

  /** The user is at work: a turn of theirs runs in the thread, an answer gets its view, or they typed a moment ago. */
  private userWorks(): boolean {
    const { threadBusy, views, now, typedAt } = this.deps;
    return threadBusy() || views() || Math.abs(now() - typedAt()) < TYPING_HOLD_MS;
  }

  private async look(): Promise<Now> {
    try {
      return await this.read();
    } catch {
      return { free: false, why: 'engine-off' };
    }
  }

  private async read(): Promise<Now> {
    if (this.deps.remote()) return { free: false, why: 'other-computer' };
    const endpoint = await this.deps.endpoint();
    if (endpoint === null) return { free: false, why: 'engine-off' };
    const state = await this.deps.state();
    if (state.inference === 'stopped' || state.inference === 'starting') return { free: false, why: 'engine-off' };
    const model = this.pickModel(state);
    if (model === null) return { free: false, why: 'no-model' };
    if (state.loading.length > 0 || this.isTaken(state) || this.deps.pictures()) return { free: false, why: 'busy' };
    const pressure = await this.deps.pressure();
    // A model in memory needs little more for one answer; a load needs all of its size.
    if (pressure === 'critical' || (pressure === 'warning' && model.loads)) return { free: false, why: 'memory' };
    // Last, after every wait above: a key pressed during them counts.
    if (this.userWorks()) return { free: false, why: 'busy' };
    const window = state.models.find((row) => row.id === model.modelId)?.contextTokens ?? null;
    return { free: true, url: endpoint.url, token: endpoint.token, ...model, window };
  }

  /** The model in memory, whichever it is; with none, the picked one or the app's default. */
  private pickModel(state: EngineState): { modelId: string; loads: boolean } | null {
    const picked = this.deps.modelId();
    const inMemory = state.resident.find((row) => row.modelId === picked) ?? state.resident[0];
    if (inMemory !== undefined) return { modelId: inMemory.modelId, loads: false };
    const modelId = state.models.some((row) => row.id === picked) ? picked : state.defaultModelId;
    return modelId === null ? null : { modelId, loads: true };
  }

  /** A turn of the user runs somewhere, or any other program asks the engine. A command left running uses no engine. */
  private isTaken(state: EngineState): boolean {
    const { own } = this.deps;
    return (
      state.active.some(
        (row) => !own.has(row.conversationId) && ((row.busy && !row.waiting) || row.background || row.op !== null),
      ) ||
      state.requests.some((row) => row.session === null || !own.has(row.session)) ||
      state.answers.some((row) => row.queued > 0)
    );
  }
}

function isAway(presence: Presence | null): boolean {
  return presence !== null && !presence.asleep && (presence.locked || presence.idleSeconds >= AWAY_SECONDS);
}
