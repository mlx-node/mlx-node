import type { ModelLoadRecord } from './health.js';
import { noteQueueRejection } from './queue-rejections.js';
import type { PreDispatchAdmission } from './session-registry.js';

/** Minimal admission surface shared by chat sessions and decision inference. */
export interface ModelAdmissionLane {
  beginPreDispatchAdmission(): PreDispatchAdmission;
}

/**
 * Render a thrown value for {@link ModelLoadRecord.error}.
 *
 * Deliberately avoids `String(unknown)`: a rejection carrying a plain object
 * would render as the useless `[object Object]` in the one field a supervisor
 * reads to find out why the model would not load.
 */
function describeLoadFailure(error: unknown): string {
  if (error instanceof Error) return error.message;
  if (typeof error === 'string') return error;
  if (error == null) return 'unknown error';
  try {
    return JSON.stringify(error) ?? 'unknown error';
  } catch {
    // Circular structure, or a `toJSON` that throws.
    return 'unknown error';
  }
}

/**
 * Sentinel error thrown by a load wrapper before starting the actual model load
 * when the client transport is already gone (e.g. `socket.destroyed` flipped
 * synchronously before the `'close'` event ran). `ModelWorkCoordinator` skips
 * recording `lastLoad` for this sentinel so a cancelled handoff neither clears
 * a prior error nor flips `/health` into `'error'`.
 */
export class ModelLoadCancelledError extends Error {
  constructor(message = 'Model load cancelled before start') {
    super(message);
    this.name = 'ModelLoadCancelledError';
  }
}

/**
 * Result of a `withModelLoad` call that surfaces who actually drove the load
 * vs. who merely parked behind one that was already in flight. Callers use
 * this to split observability between the request that triggered a cold
 * weight-materialize from one that arrived a millisecond later and merely
 * inherited the wait — without the split a 60-second cold-load shows up
 * on every concurrent request as if each one paid for a separate load.
 *
 * `owner` reflects the SYNCHRONOUS state observed at lock acquisition:
 * `true` if the writer lock was free when this caller arrived and the
 * caller itself executed the supplied `fn`; `false` if there was already
 * a writer active (or queued ahead of this caller) when it arrived.
 *
 * `waitMs` and `ownMs` partition the wall-clock interval between when
 * the caller arrived at the coordinator and when its `fn` resolved:
 *  - `waitMs` is time spent blocked inside `acquireWrite()` (zero for a
 *    no-contention owner; ≈ peer's load duration for a follower).
 *  - `ownMs` is time spent inside `fn` once the writer lock was held
 *    (≈ load duration for an owner driving a cold load; near-zero for a
 *    follower whose `fn` is a no-op cache lookup).
 * Both are measured from `Date.now()` and clamped at zero to absorb
 * monotonic-skew. Their sum equals the total elapsed time in the call,
 * so handlers can plumb them into separate observability fields
 * (`server_load_wait_ms` vs. `server_model_resolve_ms`) without
 * double-counting.
 */
export interface ModelLoadOutcome<T> {
  result: T;
  owner: boolean;
  waitMs: number;
  ownMs: number;
}

/**
 * How long the model of a finished token count stays in memory while requests
 * for another model wait. A client that selects a model with a token count
 * sends the prompt milliseconds later; a swap between the two loads the model
 * twice.
 */
export const MODEL_KEEP_MS = 2_000;

/** What {@link ModelWorkCoordinator.acquireModelUse} needs to know of a request. */
export interface ModelUseRequest {
  /**
   * Whether the requested name is bound to a loaded model now. Synchronous, and
   * may bind the name to the loaded model itself. It also runs when another
   * request gives its slot back, so a throw counts as "not ready": the request
   * then runs its own `load`, which reports the error.
   */
  ready: () => boolean;
  /** Runs in the exclusive slot, only when the turn comes and `ready` is still false. */
  load: () => Promise<void> | void;
  /** As the `label` of {@link ModelWorkCoordinator.withModelLoad}. */
  label?: string;
  signal?: AbortSignal;
}

/** A held reader slot: no load, swap or unload starts until {@link release}. */
export interface ModelUse {
  /** The slot was free on arrival: the request waited for nothing and loaded nothing. */
  readonly immediate: boolean;
  /** As {@link ModelLoadOutcome.owner}: this request ran the load, with no load active or queued on its arrival. */
  readonly owner: boolean;
  /** Time spent in the queue. */
  readonly waitMs: number;
  /** Time spent in this request's own load; zero when another request loaded the model. */
  readonly ownMs: number;
  /** Idempotent. `keepModel` holds back loads of another model for {@link MODEL_KEEP_MS}. */
  release(options?: { keepModel?: boolean }): void;
}

interface SlotGrant {
  shared: boolean;
  /** Granted past an earlier request that still waits. */
  overtook: boolean;
}

interface SlotWaiter {
  /** Set on a model use; a load or a weight release always needs the exclusive slot. */
  ready?: () => boolean;
  grant(slot: SlotGrant): void;
}

function isReady(ready: (() => boolean) | undefined): boolean {
  try {
    return ready?.() === true;
  } catch {
    return false;
  }
}

/** A bounded request admission transferred into the resident FIFO budget. */
export interface ModelLoadAdmission {
  /**
   * Atomically move this request from the cold-load budget into the
   * resident model's ordinary pre-dispatch budget. Idempotent for the same
   * registry; transferring after a hot-swap releases the old reservation
   * before charging the new binding. The unit then belongs to the caller: a
   * later bind or unbind of the name does not move it.
   */
  transferToResident(registry: ModelAdmissionLane): PreDispatchAdmission;
  /** Idempotently release this request's current cold or resident unit. */
  release(): void;
}

interface ModelLoadAdmissionState {
  released: boolean;
  coldCounted: boolean;
  residentRegistry?: ModelAdmissionLane;
  residentAdmission?: PreDispatchAdmission;
  transferError?: unknown;
}

/** Raised synchronously when unresolved model-load traffic is over capacity. */
export class ModelLoadQueueFullError extends Error {
  readonly admissionFootprint: number;
  readonly limit: number;

  constructor(admissionFootprint: number, limit: number) {
    super(`Model load queue full: admission footprint ${admissionFootprint} (waiter limit ${limit})`);
    this.name = 'ModelLoadQueueFullError';
    this.admissionFootprint = admissionFootprint;
    this.limit = limit;
  }
}

/**
 * Process-local gate for native MLX work.
 *
 * Individual model instances already have a per-model execution mutex, but a
 * lazy `loadModel()` can still run load-time materialization / warmup Metal
 * work while another model is decoding. MLX's allocator and command queues are
 * process-wide, so model load/swap takes an exclusive writer slot; inference
 * takes shared reader slots. A request that may have to load its own model
 * takes one slot for both, {@link ModelWorkCoordinator.acquireModelUse}.
 *
 * Lock order: this gate, then a model's `SessionRegistry` FIFO. A caller that
 * holds a place in that FIFO must never wait here.
 */
export class ModelWorkCoordinator {
  private activeReaders = 0;
  private writerHeld = false;
  /** Loads, weight releases and model uses, in arrival order. */
  private readonly queue: SlotWaiter[] = [];
  /** {@link withInference} calls; they run once {@link queue} is empty. */
  private readonly readerWaiters: SlotWaiter[] = [];
  private keepTimer: ReturnType<typeof setTimeout> | null = null;
  private requestLoadAdmissions = 0;
  /** Outstanding permits grouped by the requested model name. */
  private readonly requestLoadAdmissionsByModel = new Map<string, Set<ModelLoadAdmissionState>>();
  /**
   * Resident bindings published synchronously by `ModelRegistry.register`.
   * Publishing transfers every already-admitted cold request before another
   * request can spend the resident budget independently.
   */
  private readonly residentRegistriesByModel = new Map<string, ModelAdmissionLane>();
  private readonly maxRequestLoadQueueDepth: number | undefined;
  /**
   * Most recent settled load bracket. Retained here because the coordinator
   * is the ONE place that brackets every load: a `resolveModel` failure in
   * `/v1/messages` becomes a 500 and is otherwise dropped on the floor, so a
   * supervisor polling `/health` afterwards had no way to learn what went
   * wrong. See {@link ModelLoadRecord} for the "successful no-op overwrites
   * an earlier failure" caveat.
   */
  private lastLoadRecord: ModelLoadRecord | null = null;

  constructor(maxRequestLoadQueueDepth?: number) {
    this.maxRequestLoadQueueDepth = maxRequestLoadQueueDepth;
  }

  /**
   * Bound requests that arrive before a model has a resident
   * `ModelAdmissionLane`. The capacity mirrors the resident FIFO: `limit`
   * waiters plus one owner/runner. Callers retain the permit through every
   * pre-lock await; registration synchronously transfers it into the resident
   * `ModelAdmissionLane` budget before any later arrival can spend that capacity.
   *
   * `residentLane` is the lane the name is bound to on arrival: the request is
   * charged there, and a full lane throws its own error. The unit still follows
   * the name when the model is swapped out and loaded again before
   * {@link ModelLoadAdmission.transferToResident} claims it.
   */
  beginRequestLoadAdmission(modelId: string, residentLane?: ModelAdmissionLane): ModelLoadAdmission {
    const limit = this.maxRequestLoadQueueDepth;
    const admissions = this.requestLoadAdmissionsByModel.get(modelId) ?? new Set<ModelLoadAdmissionState>();
    let coldFootprint = 0;
    for (const admission of admissions) {
      if (!admission.released && admission.coldCounted) coldFootprint += 1;
    }
    if (residentLane === undefined && limit !== undefined && coldFootprint >= limit + 1) {
      noteQueueRejection('load');
      throw new ModelLoadQueueFullError(coldFootprint, limit);
    }
    if (!this.requestLoadAdmissionsByModel.has(modelId)) {
      this.requestLoadAdmissionsByModel.set(modelId, admissions);
    }
    const state: ModelLoadAdmissionState = {
      released: false,
      coldCounted: true,
    };
    admissions.add(state);
    this.requestLoadAdmissions += 1;
    const forget = (): void => {
      const active = this.requestLoadAdmissionsByModel.get(modelId);
      active?.delete(state);
      if (active?.size === 0) this.requestLoadAdmissionsByModel.delete(modelId);
    };
    const admission: ModelLoadAdmission = {
      transferToResident: (registry): PreDispatchAdmission => {
        const residentAdmission = this.transferAdmission(state, registry);
        forget();
        return residentAdmission;
      },
      release: (): void => {
        if (state.released) return;
        state.released = true;
        state.residentAdmission?.release();
        state.residentAdmission = undefined;
        state.residentRegistry = undefined;
        if (state.coldCounted) {
          state.coldCounted = false;
          this.requestLoadAdmissions -= 1;
          if (this.requestLoadAdmissions < 0) this.requestLoadAdmissions = 0;
        }
        forget();
      },
    };
    const resident = residentLane ?? this.residentRegistriesByModel.get(modelId);
    if (resident) {
      try {
        this.transferAdmission(state, resident);
      } catch (error) {
        if (residentLane) {
          admission.release();
          throw error;
        }
        // Preserve the failure on `state`; the handler observes it from its
        // explicit transfer after resolving the binding and returns 429.
      }
    }
    return admission;
  }

  /**
   * Publish a requested model name's resident admission lane. Called
   * synchronously from `ModelRegistry.register`, so every outstanding cold
   * permit moves into the registry before a later arrival can be admitted
   * against an apparently empty resident budget.
   */
  bindRequestLoadAdmissions(modelId: string, registry: ModelAdmissionLane): void {
    this.residentRegistriesByModel.set(modelId, registry);
    const admissions = this.requestLoadAdmissionsByModel.get(modelId);
    if (!admissions) return;
    for (const admission of admissions) {
      if (admission.released) continue;
      try {
        this.transferAdmission(admission, registry);
      } catch {
        // A cold request that cannot fit after an alias/hot-swap transition is
        // marked fail-closed. Its handler will surface the stored QueueFullError
        // rather than running outside either budget.
      }
    }
  }

  /**
   * Forget a name only when it still points at the supplied binding. Requests
   * that wait for the name go back to the cold budget: they stay counted while
   * the name has no lane, and hold nothing of the model that leaves.
   */
  unbindRequestLoadAdmissions(modelId: string, registry: ModelAdmissionLane): void {
    if (this.residentRegistriesByModel.get(modelId) !== registry) return;
    this.residentRegistriesByModel.delete(modelId);
    for (const state of this.requestLoadAdmissionsByModel.get(modelId) ?? []) {
      if (state.residentRegistry !== registry || !state.residentAdmission) continue;
      state.residentAdmission.release();
      state.residentAdmission = undefined;
      state.residentRegistry = undefined;
      state.coldCounted = true;
      this.requestLoadAdmissions += 1;
    }
  }

  private transferAdmission(state: ModelLoadAdmissionState, registry: ModelAdmissionLane): PreDispatchAdmission {
    if (state.released) {
      throw new Error('Model load admission has already been released');
    }
    if (state.residentRegistry === registry && state.transferError !== undefined) {
      throw state.transferError;
    }
    if (state.residentRegistry === registry && state.residentAdmission) {
      return state.residentAdmission;
    }
    if (state.residentAdmission) {
      state.residentAdmission.release();
      state.residentAdmission = undefined;
      state.residentRegistry = undefined;
    }
    state.transferError = undefined;
    try {
      const residentAdmission = registry.beginPreDispatchAdmission();
      state.residentRegistry = registry;
      state.residentAdmission = residentAdmission;
      if (state.coldCounted) {
        state.coldCounted = false;
        this.requestLoadAdmissions -= 1;
        if (this.requestLoadAdmissions < 0) this.requestLoadAdmissions = 0;
      }
      return residentAdmission;
    } catch (error) {
      // This permit is now a rejected resident transition, not an invisible
      // cold unit. Remove its cold charge; `transferToResident` rethrows the
      // exact resident error when the owning request resumes.
      if (state.coldCounted) {
        state.coldCounted = false;
        this.requestLoadAdmissions -= 1;
        if (this.requestLoadAdmissions < 0) this.requestLoadAdmissions = 0;
      }
      state.transferError = error;
      state.residentRegistry = registry;
      throw error;
    }
  }

  /** Read-only unresolved/pre-FIFO request footprint for diagnostics/tests. */
  get requestLoadAdmissionCount(): number {
    return this.requestLoadAdmissions;
  }

  /** Read-only: inference calls holding a shared reader slot. */
  get readerCount(): number {
    return this.activeReaders;
  }

  /** Read-only: `true` while a load holds the exclusive writer slot. */
  get writerActive(): boolean {
    return this.writerHeld;
  }

  /** Read-only: loads, weight releases and model uses waiting for their turn. */
  get waitingWriters(): number {
    return this.queue.length;
  }

  /** Read-only: outcome of the most recent settled load bracket, or `null`. */
  get lastLoad(): ModelLoadRecord | null {
    return this.lastLoadRecord;
  }

  /**
   * Record a settled bracket. Called from the `finally` of both load
   * wrappers so a throw is captured just as reliably as a success.
   */
  private recordLoad(label: string | undefined, startedAt: number, error: unknown, ok: boolean): void {
    this.lastLoadRecord = {
      label: label ?? null,
      startedAt,
      finishedAt: Date.now(),
      ok,
      error: ok ? null : describeLoadFailure(error),
    };
  }

  /**
   * @param label Optional identifier (normally the model name) stamped into
   *   {@link lastLoad} so `/health` can name what was being loaded.
   */
  async withModelLoad<T>(fn: () => Promise<T> | T, label?: string, signal?: AbortSignal): Promise<T> {
    await this.acquireWrite(signal);
    if (signal?.aborted) {
      this.releaseWrite();
      signal.throwIfAborted();
    }
    // Measured from lock acquisition, not from arrival: `startedAt` is meant
    // to answer "how long has the actual materialization been running",
    // which is what a supervisor deciding whether to wait needs.
    const startedAt = Date.now();
    let ok = false;
    let failure: unknown;
    try {
      const result = await fn();
      ok = true;
      return result;
    } catch (err) {
      failure = err;
      throw err;
    } finally {
      if (!(failure instanceof ModelLoadCancelledError)) {
        this.recordLoad(label, startedAt, failure, ok);
      }
      this.releaseWrite();
    }
  }

  /**
   * Like {@link withModelLoad} but reports whether THIS caller owned the
   * load (acquired the writer lock with no contention) or merely waited
   * behind a load that was already in flight when it arrived.
   *
   * Decided at sync-time before any await: if neither a writer is active
   * nor any writer is queued ahead, this caller is the owner; otherwise
   * it is parked behind someone else's load and `owner` is `false`. The
   * distinction is used by `/v1/messages` to split `resolve_ms` (own
   * load + lookup) from `load_wait_ms` (waiting on a peer's load) so a
   * 60-second cold-load does not look like 60 seconds of own work for
   * every concurrent request.
   */
  async withModelLoadInstrumented<T>(
    fn: () => Promise<T> | T,
    label?: string,
    signal?: AbortSignal,
  ): Promise<ModelLoadOutcome<T>> {
    // `owner` MUST be decided synchronously, before any await, so the
    // signal reflects coordinator state at arrival rather than after
    // any peer transition. The wait/own split is measured around the
    // actual phase boundaries (lock acquisition, fn completion) so the
    // two intervals partition cleanly instead of both reporting total
    // elapsed time — see `ModelLoadOutcome` for the contract.
    const owner = !this.writerHeld && this.queue.length === 0;
    const arrivedAt = Date.now();
    await this.acquireWrite(signal);
    if (signal?.aborted) {
      this.releaseWrite();
      signal.throwIfAborted();
    }
    const lockAcquiredAt = Date.now();
    let ok = false;
    let failure: unknown;
    try {
      const result = await fn();
      ok = true;
      const fnDoneAt = Date.now();
      const waitMs = Math.max(0, lockAcquiredAt - arrivedAt);
      const ownMs = Math.max(0, fnDoneAt - lockAcquiredAt);
      return { result, owner, waitMs, ownMs };
    } catch (err) {
      failure = err;
      throw err;
    } finally {
      if (!(failure instanceof ModelLoadCancelledError)) {
        this.recordLoad(label, lockAcquiredAt, failure, ok);
      }
      this.releaseWrite();
    }
  }

  /**
   * Run `fn` in the exclusive writer slot without a load record: a release of
   * the weights is no load, and `/health` reports it under `weights`.
   */
  async withWeightRelease<T>(fn: () => Promise<T> | T): Promise<T> {
    await this.acquireWrite();
    try {
      return await fn();
    } finally {
      this.releaseWrite();
    }
  }

  async withInference<T>(fn: () => Promise<T> | T, signal?: AbortSignal): Promise<T> {
    await this.acquireRead(signal);
    if (signal?.aborted) {
      this.releaseRead();
      signal.throwIfAborted();
    }
    try {
      return await fn();
    } finally {
      this.releaseRead();
    }
  }

  /**
   * Take the reader slot of a request that runs on one model, and load that
   * model first when it is not in memory. The slot covers the load, every later
   * wait of the request and its inference, so no other load can replace the
   * model in between. The caller releases it after everything that pins the
   * model (its dispatch lease).
   *
   * A request whose model is ready while nobody waits gets the slot at once.
   * Every other request waits in one FIFO with the loads. When its turn comes it
   * takes a reader slot if the model is ready by then, else it runs `load` in
   * the exclusive slot, which then becomes its reader slot with no gap. Each
   * grant also takes along every waiting request whose model is ready, so one
   * load serves all of them; a later arrival waits behind the queue.
   */
  async acquireModelUse({ ready, load, label, signal }: ModelUseRequest): Promise<ModelUse> {
    signal?.throwIfAborted();
    const overtakes = this.queue.length > 0;
    if (!this.writerHeld && (!overtakes || this.keepTimer !== null) && isReady(ready)) {
      this.activeReaders += 1;
      return this.modelUse(overtakes, { immediate: true, owner: false, waitMs: 0, ownMs: 0 });
    }
    const owner = !this.writerHeld && !overtakes;
    const arrivedAt = Date.now();
    const granted = this.park(this.queue, signal, ready);
    this.drain();
    const slot = await granted;
    if (signal?.aborted) {
      if (slot.shared) this.releaseRead();
      else this.releaseWrite();
      signal.throwIfAborted();
    }
    const startedAt = Date.now();
    const waitMs = Math.max(0, startedAt - arrivedAt);
    if (slot.shared) return this.modelUse(slot.overtook, { immediate: false, owner: false, waitMs, ownMs: 0 });

    let ok = false;
    let failure: unknown;
    try {
      await load();
      ok = true;
    } catch (err) {
      failure = err;
      throw err;
    } finally {
      if (!(failure instanceof ModelLoadCancelledError)) {
        this.recordLoad(label, startedAt, failure, ok);
      }
      if (!ok) this.releaseWrite();
    }
    const ownMs = Math.max(0, Date.now() - startedAt);
    this.writerHeld = false;
    this.activeReaders += 1;
    this.grantReadyUses();
    this.drain();
    return this.modelUse(false, { immediate: false, owner, waitMs, ownMs });
  }

  private modelUse(overtook: boolean, outcome: Pick<ModelUse, 'immediate' | 'owner' | 'waitMs' | 'ownMs'>): ModelUse {
    let released = false;
    return {
      ...outcome,
      release: (options): void => {
        if (released) return;
        released = true;
        // A use that passed a waiting request must not hold that request back
        // again, or overlapping token counts would keep it waiting forever.
        if (options?.keepModel === true && !overtook) this.keepModel();
        this.releaseRead();
      },
    };
  }

  /** Not extended while it runs, and not started over a queued load or weight release that is no model use. */
  private keepModel(): void {
    if (this.keepTimer !== null || this.queue.some((waiter) => waiter.ready === undefined)) return;
    this.keepTimer = setTimeout(() => {
      this.keepTimer = null;
      this.drain();
    }, MODEL_KEEP_MS);
    this.keepTimer.unref?.();
  }

  private acquireRead(signal?: AbortSignal): Promise<unknown> {
    signal?.throwIfAborted();
    if (!this.writerHeld && this.queue.length === 0) {
      this.activeReaders += 1;
      return Promise.resolve();
    }
    return this.park(this.readerWaiters, signal);
  }

  private acquireWrite(signal?: AbortSignal): Promise<unknown> {
    signal?.throwIfAborted();
    if (this.keepTimer !== null) {
      clearTimeout(this.keepTimer);
      this.keepTimer = null;
    }
    // Requests may still be queued here: the ones that the keep held back.
    if (!this.writerHeld && this.activeReaders === 0) {
      this.writerHeld = true;
      return Promise.resolve();
    }
    return this.park(this.queue, signal);
  }

  /**
   * Queue on `queue` until a grant, rejecting on `signal` abort. An aborted
   * waiter is removed from the queue, so it neither holds a slot nor wakes up
   * dead. The caller checks `signal` again after the grant.
   */
  private park(queue: SlotWaiter[], signal?: AbortSignal, ready?: () => boolean): Promise<SlotGrant> {
    return new Promise<SlotGrant>((resolve, reject) => {
      const waiter: SlotWaiter = {
        ready,
        grant: (slot) => {
          signal?.removeEventListener('abort', onAbort);
          resolve(slot);
        },
      };
      const onAbort = () => {
        const index = queue.indexOf(waiter);
        if (index >= 0) queue.splice(index, 1);
        reject(signal?.reason ?? new Error('Request aborted'));
        this.drain();
      };
      queue.push(waiter);
      signal?.addEventListener('abort', onAbort, { once: true });
    });
  }

  private releaseRead(): void {
    this.activeReaders -= 1;
    if (this.activeReaders < 0) this.activeReaders = 0;
    this.drain();
  }

  private releaseWrite(): void {
    this.writerHeld = false;
    this.drain();
  }

  /** Give a reader slot to every queued model use whose model is ready. */
  private grantReadyUses(): void {
    for (const waiter of this.queue.splice(0)) {
      if (isReady(waiter.ready)) {
        this.activeReaders += 1;
        waiter.grant({ shared: true, overtook: this.queue.length > 0 });
      } else this.queue.push(waiter);
    }
  }

  private drain(): void {
    if (this.writerHeld) return;
    const keeping = this.keepTimer !== null;
    if (keeping || isReady(this.queue[0]?.ready)) this.grantReadyUses();
    if (this.queue.length > 0) {
      if (keeping || this.activeReaders > 0) return;
      this.writerHeld = true;
      this.queue.shift()!.grant({ shared: false, overtook: false });
      return;
    }
    for (const reader of this.readerWaiters.splice(0)) {
      this.activeReaders += 1;
      reader.grant({ shared: true, overtook: false });
    }
  }
}
