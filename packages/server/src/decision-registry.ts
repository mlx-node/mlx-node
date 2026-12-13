import type { DecisionModel, ExtractionModel } from '@mlx-node/lm';

import type { ModelAdmissionLane } from './model-work-coordinator.js';
import { noteQueueRejection } from './queue-rejections.js';
import type { PreDispatchAdmission } from './session-registry.js';
import { notifyTurnEdge, type LiveTurn, type ModelIdentity } from './turn-trace.js';
import { WORK, type LaneMark, type WorkLedger } from './work-ledger.js';

export type SystemOneModel = DecisionModel | ExtractionModel;

export class DecisionQueueFullError extends Error {}
interface Binding extends ModelAdmissionLane {
  model: SystemOneModel;
  canonicalName: string;
  identity: ModelIdentity | undefined;
  refCount: number;
  pending: number;
  active: number;
  begun: number;
  lastSettleAt: number;
  tail: Promise<void>;
  onIdle?: () => void;
}
function finishIfIdle(binding: Binding): void {
  if (binding.refCount !== 0 || binding.pending !== 0 || binding.active !== 0 || !binding.onIdle) return;
  const finish = binding.onIdle;
  delete binding.onIdle;
  finish();
}

export interface DecisionEntry {
  id: string;
  created: number;
  binding: Binding;
}

interface PendingDecisionDisposal {
  cancelled: boolean;
  onCancel?: () => void;
}

/** Coordination handle for a queued decision-model disposal microtask. */
export interface DecisionDisposalHandle {
  /**
   * Transition a queued disposal from pending to started iff it was not
   * cancelled by re-registration and the model is still unowned and idle.
   * Marks the model as disposing/disposed so later `register()` calls throw.
   */
  tryStart(): boolean;
}

/** Injectable seams for {@link DecisionRegistry} (unit tests). */
export interface DecisionRegistryDeps {
  /** Lane time ledger each running decision credits; defaults to the process-wide {@link WORK}. */
  work?: WorkLedger;
  /** Clock of the ledger lanes. Default: `Date.now`. */
  now?: () => number;
}

export interface ResidentDecisionBinding {
  names: string[];
  model: SystemOneModel;
  kind: 'decision';
  sessions: {
    liveTurns(): LiveTurn[];
    turnStats(): { live: number; begun: number; lastSettleAt: number };
    readonly activeDispatches: number;
    readonly queueDepth: number;
    readonly queueDepthLimit: number | undefined;
    readonly concurrentAdmissionLimit: number;
    readonly identity: ModelIdentity | undefined;
    readonly servedWindowTokens: number | undefined;
    tryIdleProbe<T>(call: () => Promise<T>): Promise<T> | null;
  };
}

/** Identity-based serial admission; aliases and re-registration share one queue. */
export class DecisionRegistry {
  private readonly entries = new Map<string, DecisionEntry>();
  private readonly bindings = new WeakMap<SystemOneModel, Binding>();
  private readonly pendingDisposals = new Map<SystemOneModel, PendingDecisionDisposal>();
  private readonly disposedModels = new WeakSet<SystemOneModel>();
  private readonly permits = new WeakMap<
    PreDispatchAdmission,
    { binding: Binding; released: boolean; consumed: boolean }
  >();
  private readonly work: WorkLedger;
  private readonly now: () => number;
  private totalLeases = 0;
  private totalPreDispatchAdmits = 0;
  constructor(
    private readonly maxQueueDepth?: number,
    deps: DecisionRegistryDeps = {},
  ) {
    this.work = deps.work ?? WORK;
    this.now = deps.now ?? Date.now;
  }
  /** Active/acquired decision leases across all bindings (including unregistered bindings pending teardown). */
  get dispatchLeaseCount(): number {
    return this.totalLeases;
  }
  /** Unconsumed pre-dispatch decision permits across all bindings. */
  get preDispatchAdmitCount(): number {
    return this.totalPreDispatchAdmits;
  }
  private reserve(binding: Binding): PreDispatchAdmission {
    if (this.maxQueueDepth !== undefined && binding.pending >= this.maxQueueDepth + 1) {
      noteQueueRejection('decision');
      throw new DecisionQueueFullError('CLEF request queue is full');
    }
    binding.pending++;
    this.totalPreDispatchAdmits++;
    const state = { binding, released: false, consumed: false };
    const permit = {
      release: () => {
        if (!state.released && !state.consumed) {
          state.released = true;
          binding.pending--;
          this.totalPreDispatchAdmits--;
          finishIfIdle(binding);
        }
      },
    };
    this.permits.set(permit, state);
    return permit;
  }
  lane(name: string): ModelAdmissionLane | undefined {
    return this.entries.get(name)?.binding;
  }
  /** True once `model.dispose()` has started (or completed) for this instance. */
  isDisposingOrDisposed(model: SystemOneModel): boolean {
    return this.disposedModels.has(model);
  }
  /** True while `model` has any live alias, pre-dispatch permit, or active dispatch. */
  hasModel(model: SystemOneModel): boolean {
    const binding = this.bindings.get(model);
    return binding !== undefined && (binding.refCount > 0 || binding.pending > 0 || binding.active > 0);
  }
  /**
   * Register a cancellable pending disposal for an idle, unowned model.
   * Re-registering the same model before `tryStart()` runs cancels the pending
   * teardown and invokes `onCancel` instead of disposing the live instance.
   */
  beginPendingDisposal(model: SystemOneModel, onCancel?: () => void): DecisionDisposalHandle {
    const previous = this.pendingDisposals.get(model);
    if (previous) {
      previous.cancelled = true;
      this.pendingDisposals.delete(model);
      previous.onCancel?.();
    }
    const token: PendingDecisionDisposal = { cancelled: false, onCancel };
    this.pendingDisposals.set(model, token);
    return {
      tryStart: () => {
        if (token.cancelled || this.pendingDisposals.get(model) !== token) return false;
        if (this.hasModel(model)) {
          token.cancelled = true;
          this.pendingDisposals.delete(model);
          return false;
        }
        this.pendingDisposals.delete(model);
        this.disposedModels.add(model);
        return true;
      },
    };
  }
  register(name: string, model: SystemOneModel, opts?: { identity?: ModelIdentity }): void {
    if (this.disposedModels.has(model)) {
      throw new Error('Cannot register a decision model that is disposing or disposed');
    }
    const pendingDisposal = this.pendingDisposals.get(model);
    if (pendingDisposal) {
      pendingDisposal.cancelled = true;
      this.pendingDisposals.delete(model);
      pendingDisposal.onCancel?.();
    }
    const existing = this.entries.get(name);
    if (existing) {
      if (existing.binding.model === model) {
        if (existing.binding.identity === undefined && opts?.identity !== undefined) {
          existing.binding.identity = opts.identity;
        }
        delete existing.binding.onIdle;
        existing.created = Math.floor(Date.now() / 1000);
        return;
      }
      this.entries.delete(name);
      existing.binding.refCount = Math.max(0, existing.binding.refCount - 1);
      finishIfIdle(existing.binding);
    }
    let binding = this.bindings.get(model);
    if (!binding) {
      const created: Binding = {
        model,
        canonicalName: name,
        identity: opts?.identity,
        refCount: 0,
        pending: 0,
        active: 0,
        begun: 0,
        lastSettleAt: 0,
        tail: Promise.resolve(),
        beginPreDispatchAdmission: () => this.reserve(created),
      };
      binding = created;
      this.bindings.set(model, binding);
    } else if (binding.identity === undefined && opts?.identity !== undefined) {
      binding.identity = opts.identity;
    }
    delete binding.onIdle;
    binding.refCount += 1;
    this.entries.set(name, { id: name, created: Math.floor(Date.now() / 1000), binding });
  }
  get(name: string): SystemOneModel | undefined {
    return this.entries.get(name)?.binding.model;
  }
  unregister(name: string, onIdle?: (model: SystemOneModel) => void): boolean {
    const binding = this.entries.get(name)?.binding;
    if (!binding) return false;
    this.entries.delete(name);
    binding.refCount = Math.max(0, binding.refCount - 1);
    // Aliases, pre-dispatch permits and admitted requests share ownership.
    // Record teardown even while other aliases remain so dropping the final
    // alias (e.g. during alias repointing) still disposes once idle;
    // re-registering the same instance cancels a pending teardown.
    if (onIdle) {
      binding.onIdle = () => onIdle(binding.model);
    }
    finishIfIdle(binding);
    return true;
  }
  list(): { id: string; object: string; created: number; owned_by: string }[] {
    return [...this.entries.values()].map((e) => ({
      id: e.id,
      object: 'model',
      created: e.created,
      owned_by: 'mlx-node',
    }));
  }
  /** One resident entry per distinct decision model object, with all registered names pointing to it. */
  listResidentBindings(): ResidentDecisionBinding[] {
    const grouped = new Map<Binding, string[]>();
    for (const [name, entry] of this.entries) {
      const list = grouped.get(entry.binding);
      if (list === undefined) grouped.set(entry.binding, [name]);
      else list.push(name);
    }
    const maxQueueDepth = this.maxQueueDepth;
    const out: ResidentDecisionBinding[] = [];
    for (const [binding, names] of grouped) {
      out.push({
        names,
        model: binding.model,
        kind: 'decision',
        sessions: {
          liveTurns: () => [],
          turnStats: () => ({ live: binding.active, begun: binding.begun, lastSettleAt: binding.lastSettleAt }),
          get activeDispatches() {
            return binding.active;
          },
          get queueDepth() {
            return Math.max(0, binding.pending - binding.active);
          },
          queueDepthLimit: maxQueueDepth,
          concurrentAdmissionLimit: 1,
          identity: binding.identity,
          servedWindowTokens: binding.identity?.contextWindow,
          tryIdleProbe: () => null,
        },
      });
    }
    return out;
  }
  acquire(
    name: string,
    permit?: PreDispatchAdmission,
  ):
    | {
        model: SystemOneModel;
        canonicalName: string;
        identity: ModelIdentity | undefined;
        run<T>(fn: () => Promise<T>, signal?: AbortSignal): Promise<T>;
        release(): void;
        current(): boolean;
      }
    | undefined {
    const entry = this.entries.get(name);
    if (!entry) return;
    const binding = entry.binding;
    // Count the running request plus waiters, including those waiting on the
    // process reader lock. Reserve synchronously before the first await.
    const admission = permit ?? this.reserve(binding);
    const state = this.permits.get(admission);
    if (!state || state.binding !== binding || state.released || state.consumed)
      throw new Error('Invalid CLEF admission permit');
    state.consumed = true;
    this.totalPreDispatchAdmits--;
    this.totalLeases++;
    let released = false;
    let used = false;
    const work = this.work;
    const now = this.now;
    return {
      model: binding.model,
      canonicalName: binding.canonicalName,
      identity: binding.identity,
      current: () => this.entries.get(name)?.binding === binding,
      release: () => {
        if (!released) {
          released = true;
          binding.pending--;
          this.totalLeases--;
          finishIfIdle(binding);
        }
      },
      async run<T>(fn: () => Promise<T>, signal?: AbortSignal): Promise<T> {
        if (used || released) throw new Error('Decision admission already consumed');
        used = true;
        const previous = binding.tail;
        let finish!: () => void;
        binding.tail = new Promise<void>((resolve) => {
          finish = resolve;
        });
        let onAbort: (() => void) | undefined;
        let activeIncremented = false;
        let lane: LaneMark | null = null;
        try {
          if (signal) {
            signal.throwIfAborted();
            const aborted = new Promise<never>((_, reject) => {
              onAbort = () => reject(signal.reason ?? new Error('Request aborted'));
              signal.addEventListener('abort', onAbort, { once: true });
            });
            await Promise.race([previous, aborted]);
          } else await previous;
          signal?.throwIfAborted();
          binding.active += 1;
          binding.begun += 1;
          activeIncremented = true;
          lane = work.open(now(), true);
          notifyTurnEdge();
          return await fn();
        } finally {
          if (activeIncremented) {
            binding.active = Math.max(0, binding.active - 1);
            binding.lastSettleAt = Date.now();
            if (lane !== null) work.close(lane, null, now(), undefined, false);
            notifyTurnEdge();
          }
          if (onAbort) signal?.removeEventListener('abort', onAbort);
          // A cancelled waiter must not let its successor overtake the
          // still-running predecessor.
          void previous.then(finish);
          finishIfIdle(binding);
        }
      },
    };
  }
}
