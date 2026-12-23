/**
 * ModelRegistry -- maps friendly model names to loaded model instances.
 *
 * All models exposing the chat-session surface (see `SessionCapableModel`
 * from `@mlx-node/lm`) are eligible for serving. Every registered model
 * is paired with a `SessionRegistry` — an LRU+TTL cache of live
 * `ChatSession` instances keyed by server-allocated response id.
 *
 * **Model-instance identity, not name.** Session registries are keyed
 * by MODEL OBJECT identity. The single-warm-session invariant
 * enforced by `SessionRegistry` is a property of the underlying
 * `SessionCapableModel` (one shared native KV cache per instance), so
 * registering the SAME model object under two names MUST yield the
 * SAME `SessionRegistry` — otherwise each alias's local single-warm
 * cache would hand out warm wrappers while the other alias silently
 * stomps them via the shared native state. `register()` looks the
 * model up in an identity-keyed map and reuses the existing registry
 * on alias, or allocates a fresh one on first sight.
 *
 * **Monotonic per-instance ids.** Every distinct model object gets a
 * monotonic `instanceId` on first registration, reused across aliases,
 * and dropped when the binding is fully torn down. The responses
 * endpoint persists this id alongside each stored record and, on a
 * `previous_response_id` continuation, compares the stored id against
 * the live id for `body.model`. This closes two holes a friendly-name
 * check leaves open:
 *
 *  1. A name hot-swap — `register("foo", modelA)` then
 *     `register("foo", modelB)` — would pass a string check, so a
 *     chain produced by `modelA` could be silently replayed through
 *     `modelB`'s tokenizer / chat template / KV layout. With instance
 *     ids the stored id (modelA's) no longer matches the live id
 *     (modelB's) and the continuation is rejected with 400.
 *  2. Two NAMES aliasing the SAME model object would be spuriously
 *     rejected by a string check comparing the stored name against
 *     `body.model`. Instance ids recognise them as the same binding
 *     and the continuation is accepted.
 */

import type { ChatConfig } from '@mlx-node/core';
import {
  contextLane,
  getLoadedModelPath,
  type SessionCapableModel,
  type SessionContextLimits,
} from '@mlx-node/lm/chat-session';
import {
  chatFamilyIdFor,
  reasoningEffortsFor,
  type ChatFamilyId,
  type ReasoningEffortOption,
} from '@mlx-node/lm/family-data';
import { readModelChatTemplateSync } from '@mlx-node/lm/model-detection';

import { AudioRegistry } from './audio-registry.js';
import { DecisionRegistry, type ResidentDecisionBinding, type SystemOneModel } from './decision-registry.js';
import { ImageRegistry } from './image-registry.js';
import type { ModelAdmissionLane } from './model-work-coordinator.js';
import { PerfMetricsRegistry } from './perf-metrics-registry.js';
import { RerankRegistry } from './rerank-registry.js';
import { SessionRegistry } from './session-registry.js';
import type { LiveTurn, ModelIdentity } from './turn-trace.js';

interface ModelLoadAdmissionCoordinator {
  bindRequestLoadAdmissions(modelId: string, registry: ModelAdmissionLane): void;
  unbindRequestLoadAdmissions(modelId: string, registry: ModelAdmissionLane): void;
}

function concurrentDispatchCapacity(model: ServableModel): number {
  if (model.hasBlockPagedCache?.() !== true) return 1;
  const reported = model.maxConcurrentSequences?.();
  if (reported === undefined || !Number.isSafeInteger(reported) || reported < 2) return 1;
  return reported;
}

const MODEL_CLASS_TO_FAMILY: Readonly<Record<string, ChatFamilyId>> = {
  Qwen3Model: 'qwen3',
  Qwen3MoeModel: 'qwen3_moe',
  Qwen35Model: 'qwen3_5',
  Qwen35MoeModel: 'qwen3_5_moe',
  Qwen4ExpModel: 'qwen4_exp',
  DeepseekV41Model: 'deepseek_v41',
  HyV4FlashModel: 'hy_v4_flash',
  Inkling2Model: 'inkling2',
  NemoChonkModel: 'nemochonk',
  Lfm2Model: 'lfm2',
  NemotronHModel: 'nemotron_h',
  K2HorizonModel: 'k2_horizon',
  Gemma4Model: 'gemma4',
  MuseGlimmerModel: 'muse_glimmer',
  FishOmniModel: 'fish_omni',
};

function modelTypeFromInstance(model: ServableModel): ChatFamilyId | undefined {
  for (
    let proto = Object.getPrototypeOf(model) as { constructor?: { name?: unknown } } | null;
    proto !== null && proto !== Object.prototype;
    proto = Object.getPrototypeOf(proto) as { constructor?: { name?: unknown } } | null
  ) {
    const name = proto.constructor?.name;
    if (typeof name === 'string') {
      const family = MODEL_CLASS_TO_FAMILY[name];
      if (family !== undefined) return family;
    }
  }
  return undefined;
}

function readChatTemplateForModel(model: ServableModel): string | undefined {
  try {
    const modelPath = getLoadedModelPath(model);
    return modelPath !== undefined ? readModelChatTemplateSync(modelPath) : undefined;
  } catch {
    return undefined;
  }
}

/** Minimal contract for a model that can be served via chat sessions. */
export type ServableModel = SessionCapableModel;

/** The window and K/V format a default text turn on a loaded model gets. */
export interface ServedContext {
  windowTokens: number;
  kvFormat?: 'fp8' | 'int8' | 'bf16';
  /** The model's `model_id` in the memory governor's `scheduler` status. */
  governorModelId?: number;
}

/** The whole-token window of the lane the default text turn takes; `undefined` when unusable. */
function servedWindowOf(limits: SessionContextLimits): number | undefined {
  const windowTokens = Math.floor(contextLane(limits).windowTokens);
  return Number.isSafeInteger(windowTokens) && windowTokens > 0 ? windowTokens : undefined;
}

/** Model entry stored in the registry. */
export interface ModelEntry {
  id: string;
  model: ServableModel;
  createdAt: number;
  /**
   * Per-model-instance session cache, shared across every name that
   * points at this exact model object. See the module-level rustdoc.
   */
  sessionRegistry: SessionRegistry;
}

/**
 * Refcounted binding between a `ServableModel` and its shared
 * `SessionRegistry`. One binding per distinct model object currently
 * referenced by at least one registered name.
 *
 * - `refCount` tracks how many names point at this binding so
 *   `unregister()` can drop it once the last alias goes away.
 * - `inFlight` tracks dispatches currently holding the binding via
 *   `acquireDispatchLease()`. Teardown must not tear the binding
 *   down while any lease is held — otherwise an unregister +
 *   re-register of the SAME model mid-dispatch would allocate a
 *   FRESH `SessionRegistry` with an empty `execLock` chain and
 *   concurrent requests would race on the same native model.
 *   Teardown is deferred via `pendingTeardown`; a `register()` that
 *   sees the flag clears it and reuses the still-live binding so
 *   the fresh request's mutex chain serializes behind the in-flight
 *   dispatch on one shared `execLock`.
 * - `pendingPersists` tracks post-commit persist writes still
 *   in-flight under this binding's instance identity. Orthogonal to
 *   `inFlight` so the dispatch lease can be released eagerly once
 *   `withExclusive` returns (a wedged `store.store(...)` cannot pin
 *   the request's abort listeners / lease) while the binding's
 *   `modelInstanceId` still stays valid until every row it stamped
 *   has durably landed. `finalizeBindingTeardown` requires
 *   `pendingPersists === 0` so a same-model unregister + re-register
 *   during a slow persist cannot mint a fresh `modelInstanceId` that
 *   would invalidate the row the persist is about to land.
 */
interface SessionRegistryBinding {
  registry: SessionRegistry;
  refCount: number;
  inFlight: number;
  pendingPersists: number;
  pendingTeardown: boolean;
  /** `unregister(name, { dispose: true })`: the teardown also frees the model's weights. */
  disposeOnTeardown: boolean;
  /** The model's load-time context snapshot, read once with the binding. */
  context?: { limits: SessionContextLimits };
  /** Resolved family id for `/v1/models`, cached once with the binding. */
  modelFamily?: string;
  /** Canonical validated chat family id, cached once with the binding. */
  chatFamily?: ChatFamilyId;
  /** Resolved reasoning-effort options for `/v1/models`, cached once with the binding. */
  reasoningEfforts?: readonly ReasoningEffortOption[];
}

/**
 * Constructor options for {@link ModelRegistry}.
 */
export interface ModelRegistryOptions {
  /**
   * Maximum queue depth (waiters-only) per-model for the session
   * registry's execution mutex. Forwarded into every
   * `SessionRegistry` this registry allocates. See
   * {@link SessionRegistryOptions.maxQueueDepth}. Default: `undefined`
   * (unbounded — current behaviour).
   */
  maxQueueDepth?: number;
  /** Optional per-session perf-metrics toggle registry shared across every model binding. */
  perfMetrics?: PerfMetricsRegistry;
  /** Optional process identity key (`<startedAt>-<pid>`) stamped on turn traces. */
  procKey?: string;
}

/**
 * Per-registration options for {@link ModelRegistry.register}.
 */
export interface RegisterOptions {
  /**
   * Per-model sampling defaults forwarded through the bound
   * `SessionRegistry` into every `ChatSession` it allocates (as the
   * session's `defaultConfig`). Clients' per-request sampling values
   * (OpenAI `temperature`/`top_p`, Anthropic equivalents) still win
   * where present because `ChatSession.mergeConfig` treats them as an
   * overlay — these defaults only fill the gaps for parameters the
   * client never sent (`top_k`, `min_p`, penalties, etc.).
   *
   * Re-registering the same name with a fresh `samplingDefaults` value
   * overwrites the binding's defaults in place so the next
   * `ChatSession` allocated out of the registry picks up the new
   * values. Warm sessions already in flight keep the previous defaults
   * until they settle; this matches how the refresh path treats other
   * per-binding state.
   */
  samplingDefaults?: ChatConfig;
  /**
   * Optional per-model non-thinking sampling defaults forwarded through the
   * bound `SessionRegistry` into every `ChatSession` it allocates (as
   * `nonThinkingSamplingDefaults`). Applied when a turn runs with thinking
   * disabled (`reasoningEffort` `'none'` or `'off'`).
   */
  nonThinkingSamplingDefaults?: ChatConfig;
  /**
   * Optional per-model upper bound for generated output tokens. This is
   * intentionally separate from `samplingDefaults.maxNewTokens`: client
   * requests still provide the desired length, while endpoint handlers can
   * clamp pathological values before dispatch.
   */
  maxOutputTokens?: number;
  /**
   * Identity stamped on the traces of the binding this call creates. An
   * existing binding keeps the identity it was created with: aliases
   * register against the same model object, so the first registration wins.
   */
  identity?: ModelIdentity;
}

/** Minimal session/admission view read by the runtime sampler for any resident binding. */
export interface ResidentSessionView {
  liveTurns(): LiveTurn[];
  turnStats(): { live: number; begun: number; lastSettleAt: number };
  readonly activeDispatches: number;
  readonly queueDepth: number;
  readonly queueDepthLimit: number | undefined;
  readonly concurrentAdmissionLimit: number;
  readonly identity: ModelIdentity | undefined;
  readonly servedWindowTokens: number | undefined;
  tryIdleProbe<T>(call: () => Promise<T>): Promise<T> | null;
}

/** One resident model binding, for the runtime sampler (chat or decision). */
export interface ResidentModel {
  names: string[];
  model: ServableModel | SystemOneModel;
  sessions: ResidentSessionView;
  kind?: 'chat' | 'decision';
}

export class ModelRegistry {
  readonly decisions: DecisionRegistry;
  readonly audio: AudioRegistry;
  readonly rerank: RerankRegistry;
  readonly images = new ImageRegistry();
  /** Per-session registry toggling opt-in `/perf-metrics on` profiling across every binding. */
  readonly perfMetrics: PerfMetricsRegistry;
  getAny(name: string): ServableModel | SystemOneModel | undefined {
    return this.get(name) ?? this.decisions.get(name);
  }
  registerDecision(name: string, model: SystemOneModel, opts?: { identity?: ModelIdentity }): void {
    if (this.decisions.isDisposingOrDisposed(model)) {
      throw new Error('Cannot register a decision model that is disposing or disposed');
    }
    const previousLane = this.decisions.lane(name);
    if (this.models.has(name)) this.unregister(name);
    this.decisions.register(name, model, opts);
    const nextLane = this.decisions.lane(name)!;
    if (previousLane && previousLane !== nextLane) {
      this.modelLoadAdmissionCoordinator?.unbindRequestLoadAdmissions(name, previousLane);
    }
    this.modelLoadAdmissionCoordinator?.bindRequestLoadAdmissions(name, nextLane);
  }
  registerAny(name: string, model: ServableModel | SystemOneModel, opts?: RegisterOptions): void {
    if ('kind' in model && model.kind === 'decision') this.registerDecision(name, model, opts);
    else this.register(name, model as ServableModel, opts);
  }
  private readonly maxQueueDepth: number | undefined;
  private readonly procKey: string | undefined;
  private readonly models = new Map<string, ModelEntry>();
  /**
   * Identity-keyed (WeakMap semantics, but strong refs because the
   * registry already holds the model through its ModelEntry) map
   * from a model instance to its shared `SessionRegistry` binding.
   * Every name that references the same model object resolves to
   * the same binding — an alias of a registered model shares its
   * session cache and therefore its single-warm invariant.
   */
  private readonly sessionRegistriesByModel = new Map<ServableModel, SessionRegistryBinding>();
  /**
   * Identity-keyed map from a model instance to its monotonic
   * instance id. Entries are allocated on first registration,
   * reused across aliasing, and dropped when the last binding
   * releases (mirrors `sessionRegistriesByModel` lifetime exactly).
   */
  private readonly instanceIds = new Map<ServableModel, number>();
  /** Monotonic counter for `instanceIds`. Never reused. */
  private nextInstanceId = 1;
  /**
   * Tombstone map for instance ids retired by the hard-timeout
   * breaker. When the responses endpoint force-releases a wedged
   * persist's `retainBinding`, the breaker calls
   * `retireInstanceIdForForceRelease(model)` BEFORE dropping the
   * retain so the live id (already stamped into the pending record)
   * is preserved here. A subsequent `register()` of the SAME model
   * object that arrives AFTER the binding has fully torn down
   * inherits the retired id instead of minting a fresh one — so a
   * late-landing persist's row stays chainable. A true hot-swap
   * (different model object) has no tombstone for the new model,
   * so a fresh id is minted and the stale stored row is correctly
   * rejected with 400 instance-mismatch.
   *
   * `WeakMap`-keyed on the model object so entries do not keep the
   * model alive; if the model is GC'd the tombstone is cleaned up
   * automatically.
   *
   * Lifetime is refcounted: store ONE `{ instanceId, outstandingCount }`
   * entry per model. `retireInstanceIdForForceRelease` increments
   * (creating the entry on first retire); `releaseTombstone`
   * decrements and drops the entry when count hits zero. Because
   * `register()` inherits the retired id whenever the tombstone
   * exists, concurrent breakers on the same model all target the
   * SAME numeric `instanceId` — one shared refcount keeps the
   * tombstone alive as long as ANY pending persist still needs it,
   * and memory is bounded at O(1) per model regardless of how many
   * hard-timeouts have fired.
   */
  private readonly retiredInstanceIds = new WeakMap<ServableModel, { instanceId: number; outstandingCount: number }>();
  private modelLoadAdmissionCoordinator: ModelLoadAdmissionCoordinator | undefined;
  private readonly modelDisposals = new Set<Promise<void>>();
  private bindingReleaseListener: (() => void) | undefined;

  constructor(opts?: ModelRegistryOptions) {
    this.maxQueueDepth = opts?.maxQueueDepth;
    this.procKey = opts?.procKey;
    this.perfMetrics = opts?.perfMetrics ?? new PerfMetricsRegistry();
    this.decisions = new DecisionRegistry(opts?.maxQueueDepth);
    this.audio = new AudioRegistry(opts?.maxQueueDepth);
    this.rerank = new RerankRegistry(opts?.maxQueueDepth);
  }

  /** Configured per-model waiter cap, or `undefined` when unbounded. */
  get queueDepthLimit(): number | undefined {
    return this.maxQueueDepth;
  }

  /**
   * Connect cold-load admission to name registration. The coordinator is
   * attached by the HTTP handler before dispatch; existing names are
   * published immediately and future `register`/`unregister` calls keep the
   * mapping current.
   */
  setModelLoadAdmissionCoordinator(coordinator: ModelLoadAdmissionCoordinator | undefined): void {
    if (this.modelLoadAdmissionCoordinator === coordinator) return;
    if (this.modelLoadAdmissionCoordinator) {
      for (const [name, entry] of this.models) {
        this.modelLoadAdmissionCoordinator.unbindRequestLoadAdmissions(name, entry.sessionRegistry);
      }
    }
    for (const entry of this.decisions.list()) {
      const lane = this.decisions.lane(entry.id)!;
      this.modelLoadAdmissionCoordinator?.unbindRequestLoadAdmissions(entry.id, lane);
      coordinator?.bindRequestLoadAdmissions(entry.id, lane);
    }
    this.modelLoadAdmissionCoordinator = coordinator;
    this.audio.setCoordinator(coordinator);
    this.rerank.setCoordinator(coordinator);
    if (coordinator) {
      for (const [name, entry] of this.models) {
        coordinator.bindRequestLoadAdmissions(name, entry.sessionRegistry);
      }
    }
  }

  /**
   * Called once per model binding that no name, dispatch lease or persist
   * retention holds any more, after its cached sessions are released and,
   * when the teardown disposes the model, after that dispose settles. From
   * then on the registry holds no reference to that model object.
   */
  setBindingReleaseListener(listener: (() => void) | undefined): void {
    this.bindingReleaseListener = listener;
  }

  /**
   * Register a model under a given name.
   *
   * If the name is already registered and the new model is a
   * DIFFERENT instance, the old binding's refcount is decremented
   * (and dropped if no other alias references it) before the new
   * binding is taken. Re-registering with the SAME model instance
   * leaves the binding unchanged.
   *
   * On first sight of a model object a fresh `SessionRegistry` is
   * allocated. On alias the existing registry is reused so the
   * single-warm invariant spans both names.
   *
   * Tombstone-inherit path: if the binding was previously torn down
   * AND the hard-timeout breaker called
   * `retireInstanceIdForForceRelease(model)` before teardown fired,
   * the fresh binding inherits the retired instance id from
   * `retiredInstanceIds` — so a late-landing persist's record stays
   * chainable. A hot-swap (different model object) has no tombstone,
   * so a fresh id is minted and the stale record fails
   * `previous_response_id` with 400. The aliasing path naturally
   * preserves the id because `instanceIds.has(model)` is already
   * true.
   */
  register(name: string, model: ServableModel, opts?: RegisterOptions): void {
    const samplingDefaults = opts?.samplingDefaults;
    const nonThinkingSamplingDefaults = opts?.nonThinkingSamplingDefaults;
    const maxOutputTokens = opts?.maxOutputTokens;
    const existing = this.models.get(name);
    if (existing && existing.model === model) {
      // Same name + same model object: leave the binding and refcount
      // alone. Refresh createdAt so `/v1/models` surfaces the most
      // recent registration time. A fresh `samplingDefaults` from the
      // re-registration is applied in place so the operator can tune
      // per-model knobs without fully unregistering first.
      existing.createdAt = Math.floor(Date.now() / 1000);
      if (opts && 'samplingDefaults' in opts) {
        existing.sessionRegistry.setSamplingDefaults(samplingDefaults);
      }
      if (opts && 'nonThinkingSamplingDefaults' in opts) {
        existing.sessionRegistry.setNonThinkingSamplingDefaults(nonThinkingSamplingDefaults);
      }
      if (opts && 'maxOutputTokens' in opts) {
        existing.sessionRegistry.setMaxOutputTokens(maxOutputTokens);
      }
      this.modelLoadAdmissionCoordinator?.bindRequestLoadAdmissions(name, existing.sessionRegistry);
      return;
    }

    // Look up or construct the replacement binding BEFORE mutating or dropping
    // any existing registration for `name`. If `contextLimits()`,
    // `concurrentDispatchCapacity()`, or `SessionRegistry` construction throws,
    // the previous model stays registered and dispatchable instead of being
    // stranded without a binding.
    let binding = this.sessionRegistriesByModel.get(model);
    const createdBinding = !binding;
    if (!binding) {
      const limits = typeof model.contextLimits === 'function' ? model.contextLimits() : undefined;
      const maxConcurrentDispatches = concurrentDispatchCapacity(model);
      const modelFamily = opts?.identity?.modelType ?? modelTypeFromInstance(model);
      const chatFamily = modelFamily !== undefined ? chatFamilyIdFor(modelFamily) : undefined;
      const chatTemplate =
        chatFamily === 'qwen3_5' ||
        chatFamily === 'qwen3_5_moe' ||
        chatFamily === 'qwen4_exp' ||
        chatFamily === 'muse_glimmer'
          ? readChatTemplateForModel(model)
          : undefined;
      const reasoningEfforts =
        modelFamily !== undefined ? reasoningEffortsFor(modelFamily, { chatTemplate }) : undefined;
      binding = {
        registry: new SessionRegistry({
          model,
          maxQueueDepth: this.maxQueueDepth,
          maxConcurrentDispatches,
          samplingDefaults,
          nonThinkingSamplingDefaults,
          maxOutputTokens,
          // Resolve the trace name per turn — requests stamp their own alias,
          // and the binding outlives `name` whenever aliases rebind it.
          modelName: () => this.bindingDisplayName(model) ?? name,
          identity: opts?.identity,
          servedWindowTokens: limits !== undefined ? servedWindowOf(limits) : undefined,
          kvFormat: limits !== undefined ? contextLane(limits).kvFormat : undefined,
          perfMetrics: this.perfMetrics,
          ...(this.procKey !== undefined ? { procKey: this.procKey } : {}),
        }),
        refCount: 0,
        inFlight: 0,
        pendingPersists: 0,
        pendingTeardown: false,
        disposeOnTeardown: false,
        ...(modelFamily !== undefined ? { modelFamily } : {}),
        ...(chatFamily !== undefined ? { chatFamily } : {}),
        ...(reasoningEfforts !== undefined ? { reasoningEfforts } : {}),
      };
      if (limits !== undefined) binding.context = { limits };
    }

    // Commit phase (infallible): tear down any previous registration under
    // `name` only now that the replacement binding is ready.
    if (this.decisions.get(name)) this.unregister(name);
    if (existing) {
      this.modelLoadAdmissionCoordinator?.unbindRequestLoadAdmissions(name, existing.sessionRegistry);
      this.dropNameReference(existing.model);
    }

    if (createdBinding) {
      this.sessionRegistriesByModel.set(model, binding);
    } else {
      // Registering the object revives it, including swap-error recovery while
      // another alias still holds the binding and teardown is not pending yet.
      binding.pendingTeardown = false;
      binding.disposeOnTeardown = false;
      // Aliasing or reviving an existing binding: if this call passed
      // `samplingDefaults` explicitly, overwrite the shared binding's
      // defaults so the latest registration wins for every alias.
      // Call sites that omit the field leave the existing defaults
      // intact.
      if (opts && 'samplingDefaults' in opts) {
        binding.registry.setSamplingDefaults(samplingDefaults);
      }
      if (opts && 'nonThinkingSamplingDefaults' in opts) {
        binding.registry.setNonThinkingSamplingDefaults(nonThinkingSamplingDefaults);
      }
      if (opts && 'maxOutputTokens' in opts) {
        binding.registry.setMaxOutputTokens(maxOutputTokens);
      }
    }
    binding.refCount += 1;
    // Allocate a fresh monotonic instance id on first sight of this
    // model object; reuse the existing id on every alias thereafter.
    // Id lifetime mirrors the binding's — see `finalizeBindingTeardown`.
    // If the binding was fully torn down but the hard-timeout breaker
    // retired the previous id for the same model object, inherit it
    // from the tombstone instead of minting fresh.
    if (!this.instanceIds.has(model)) {
      // Tombstone is refcounted; we do NOT decrement here — the
      // still-pending persists own the outstanding count and balance
      // it via `releaseTombstone` in their own `.finally(...)`.
      const tombstone = this.retiredInstanceIds.get(model);
      if (tombstone) {
        this.instanceIds.set(model, tombstone.instanceId);
      } else {
        this.instanceIds.set(model, this.nextInstanceId);
        this.nextInstanceId += 1;
      }
    }

    this.models.set(name, {
      id: name,
      model,
      createdAt: Math.floor(Date.now() / 1000),
      sessionRegistry: binding.registry,
    });
    this.modelLoadAdmissionCoordinator?.bindRequestLoadAdmissions(name, binding.registry);
  }

  /**
   * Unregister a model by name.
   *
   * Drops the name -> ModelEntry mapping and decrements the shared
   * session-registry binding's refcount. When the refcount hits zero
   * (no other alias references this model object) the binding — and
   * the `SessionRegistry` it owns — is dropped entirely so cached
   * sessions for the now-unreferenced model are released.
   *
   * With `dispose`, the binding's teardown (now, or when its last lease and
   * persist release) also calls the model's `dispose()` once its sessions
   * are flushed; {@link settleModelDisposals} waits for it.
   *
   * @returns true if the model was removed.
   */
  unregister(name: string, opts?: { dispose?: boolean }): boolean {
    const lane = this.decisions.lane(name);
    if (lane) {
      this.modelLoadAdmissionCoordinator?.unbindRequestLoadAdmissions(name, lane);
      if (!opts?.dispose) return this.decisions.unregister(name);
      return this.decisions.unregister(name, (model) => {
        if (!('dispose' in model) || !model.dispose) {
          this.bindingReleaseListener?.();
          return;
        }
        let disposal!: Promise<void>;
        const handle = this.decisions.beginPendingDisposal(model, () => {
          this.modelDisposals.delete(disposal);
        });
        disposal = Promise.resolve().then(async () => {
          if (!handle.tryStart()) return;
          try {
            await model.dispose!();
          } catch (error: unknown) {
            console.error('[server] failed to dispose a decision model:', error);
          } finally {
            this.modelDisposals.delete(disposal);
            this.bindingReleaseListener?.();
          }
        });
        this.modelDisposals.add(disposal);
      });
    }
    const entry = this.models.get(name);
    if (!entry) return false;
    this.modelLoadAdmissionCoordinator?.unbindRequestLoadAdmissions(name, entry.sessionRegistry);
    this.models.delete(name);
    if (opts?.dispose === true) {
      const binding = this.sessionRegistriesByModel.get(entry.model);
      if (binding) binding.disposeOnTeardown = true;
    }
    this.dropNameReference(entry.model);
    return true;
  }

  /** Dispatch leases held across every chat and decision binding. */
  get dispatchLeaseCount(): number {
    let leases = this.decisions.dispatchLeaseCount;
    for (const binding of this.sessionRegistriesByModel.values()) leases += binding.inFlight;
    return leases;
  }

  /** Pre-dispatch permits outstanding across every chat and decision binding. */
  get preDispatchAdmitCount(): number {
    let admits = this.decisions.preDispatchAdmitCount;
    for (const binding of this.sessionRegistriesByModel.values()) admits += binding.registry.preDispatchAdmitCount;
    return admits;
  }

  /** Post-commit persists still retaining a chat binding. */
  get persistRetainCount(): number {
    let retains = 0;
    for (const binding of this.sessionRegistriesByModel.values()) retains += binding.pendingPersists;
    return retains;
  }

  /** Waits for every model disposal a teardown has started. */
  async settleModelDisposals(): Promise<void> {
    await Promise.all(this.modelDisposals);
  }

  /**
   * Decrement the refcount on a model binding; drop it at zero iff
   * no dispatch holds a lease AND no post-commit persist is still
   * retaining it. When either counter is non-zero the teardown is
   * deferred via `pendingTeardown` so the `SessionRegistry` (and
   * its `execLock` FIFO) stays alive until the last holder releases.
   *
   * A concurrent `register(sameModel)` between `dropNameReference()`
   * and the final release clears `pendingTeardown` and reuses the
   * still-live binding, preserving `modelInstanceId` so any row the
   * pending persist is about to land still resolves to a live id
   * when the next continuation arrives.
   */
  private dropNameReference(model: ServableModel): void {
    const binding = this.sessionRegistriesByModel.get(model);
    if (!binding) return;
    binding.refCount -= 1;
    if (binding.refCount <= 0) {
      if (binding.inFlight > 0 || binding.pendingPersists > 0) {
        // Defer until the last lease AND the last persist retention
        // drop. The binding and its instance id stay in the maps so
        // a same-object re-registration before finalisation can
        // revive it in place.
        binding.pendingTeardown = true;
        return;
      }
      this.finalizeBindingTeardown(model);
    }
  }

  /**
   * Drop `model`'s binding and instance id from the registry.
   * Shared teardown step; a subsequent re-registration usually mints
   * a FRESH instance id — once the last alias, lease, and persist
   * retention all release, any previously stored record referencing
   * this id belongs to a logically dead binding and a continuation
   * against it must fall through to the `currentInstanceId === undefined`
   * rejection path so the stale chain cannot be replayed.
   *
   * Tombstone exception: if the hard-timeout breaker retired the
   * previous id via `retireInstanceIdForForceRelease` before the
   * forced release, a subsequent same-object `register()` inherits
   * the retired id from `retiredInstanceIds` instead of minting
   * fresh — this preserves chain continuity for late-landing
   * persists that crossed the safety breaker.
   */
  private finalizeBindingTeardown(model: ServableModel): void {
    const binding = this.sessionRegistriesByModel.get(model);
    if (!binding) return;
    binding.registry.clear();
    // The binding maps are removed synchronously below, so no later request can
    // discover this registry and call flushPendingDisposals() for it. Start the
    // flush while the registry is still in hand: the promise retains it until
    // every pending disposal has settled and every transient failure observed
    // during this flush has received its one bounded retry.
    const flushed = binding.registry.flushPendingDisposals().catch((error: unknown) => {
      console.error('[server] failed to flush final chat-session owner disposals:', error);
    });
    let settled: Promise<void> = flushed;
    if (binding.disposeOnTeardown && typeof model.dispose === 'function') {
      // The sessions' owner releases run on the model thread, so they land
      // before the thread is joined.
      const disposal = flushed
        .then(() => model.dispose!())
        .then(
          () => undefined,
          (error: unknown) => {
            console.error('[server] failed to dispose a released model:', error);
          },
        )
        .finally(() => this.modelDisposals.delete(disposal));
      this.modelDisposals.add(disposal);
      settled = disposal;
    }
    void settled.then(() => this.bindingReleaseListener?.());
    this.sessionRegistriesByModel.delete(model);
    this.instanceIds.delete(model);
  }

  /**
   * Acquire a dispatch lease on the session registry bound to `name`.
   * Returns the live `SessionRegistry` and the binding's instance id,
   * or `undefined` if the name is not registered. Every successful
   * acquisition MUST be balanced with exactly one
   * `releaseDispatchLease(model)` call (typically via try/finally).
   *
   * The lease keeps the binding alive past a concurrent
   * `unregister()` / `register(differentModel)` sequence: the
   * `SessionRegistry` and its `execLock` FIFO remain valid while any
   * lease is outstanding, so a newly registered same-model alias
   * will rebind to the SAME registry and its `withExclusive` will
   * serialize behind the in-flight dispatch.
   *
   * The returned `model` handle is what the caller passes to
   * `releaseDispatchLease()` — the lease binds to the model OBJECT
   * (not the friendly name) because the name can be hot-swapped
   * while the lease is held.
   */
  acquireDispatchLease(name: string):
    | {
        model: ServableModel;
        registry: SessionRegistry;
        instanceId: number;
        modelFamily: ChatFamilyId | undefined;
        reasoningEfforts: readonly ReasoningEffortOption[] | undefined;
      }
    | undefined {
    const entry = this.models.get(name);
    if (!entry) return undefined;
    const binding = this.sessionRegistriesByModel.get(entry.model);
    if (!binding) return undefined;
    const instanceId = this.instanceIds.get(entry.model);
    if (instanceId === undefined) return undefined;
    binding.inFlight += 1;
    return {
      model: entry.model,
      registry: binding.registry,
      instanceId,
      modelFamily: binding.chatFamily,
      reasoningEfforts: binding.reasoningEfforts,
    };
  }

  /**
   * Release a dispatch lease previously obtained via
   * `acquireDispatchLease()`. Decrements the binding's in-flight
   * counter and, if the binding has been flagged for teardown (its
   * refcount hit zero while the lease was held), drops it once the
   * last lease releases. Safe to call exactly once per acquired
   * lease; calling it on a model whose binding has already been
   * fully torn down is a no-op.
   */
  releaseDispatchLease(model: ServableModel): void {
    const binding = this.sessionRegistriesByModel.get(model);
    if (!binding) return;
    binding.inFlight -= 1;
    if (binding.inFlight < 0) binding.inFlight = 0;
    if (binding.pendingTeardown && binding.refCount <= 0 && binding.inFlight === 0 && binding.pendingPersists === 0) {
      this.finalizeBindingTeardown(model);
    }
  }

  /**
   * Retain the binding for the duration of a post-commit persist.
   *
   * The responses endpoint starts `store.store(record)` synchronously
   * inside `withExclusive` so the pending-writes tracker observes
   * the in-flight write before the mutex releases, but does NOT
   * await it on the critical path. The write still carries the
   * binding's `modelInstanceId` (stamped into `configJson` by
   * `buildResponseRecord`); without a retention, a same-model
   * unregister + re-register completing while the write is in flight
   * would delete the instance id and the re-registration would mint
   * a fresh one, so the row — when it finally lands — would
   * reference a dead id and the next continuation would be rejected
   * with 400 instance-mismatch.
   *
   * The retention counter is CHECKED in every teardown gate
   * (`dropNameReference`, `releaseDispatchLease`, `releaseBinding`).
   * It is orthogonal to `inFlight` so the dispatch lease can release
   * eagerly after `withExclusive` returns while the binding stays
   * pinned long enough for the backgrounded `store.store(...)` to
   * settle.
   *
   * Safe to call on a model whose binding has already been torn down
   * (no-op). The matching `releaseBinding(model)` MUST still run in
   * the persist's `.finally(...)` so the counter stays balanced.
   */
  retainBinding(model: ServableModel): void {
    const binding = this.sessionRegistriesByModel.get(model);
    if (!binding) return;
    binding.pendingPersists += 1;
  }

  /**
   * Balance a prior `retainBinding()` call. Decrements the persist
   * retention counter and, if the binding has been flagged for
   * teardown (refcount hit zero while the retention was held AND
   * every dispatch lease has already released), drops it once the
   * last retention releases. Safe to call exactly once per retain;
   * calling it on a model whose binding has already been fully torn
   * down is a no-op.
   */
  releaseBinding(model: ServableModel): void {
    const binding = this.sessionRegistriesByModel.get(model);
    if (!binding) return;
    binding.pendingPersists -= 1;
    if (binding.pendingPersists < 0) binding.pendingPersists = 0;
    if (binding.pendingTeardown && binding.refCount <= 0 && binding.inFlight === 0 && binding.pendingPersists === 0) {
      this.finalizeBindingTeardown(model);
    }
  }

  /**
   * Tombstone installer, invoked exclusively by the responses
   * endpoint's hard-timeout breaker (see
   * `getPostCommitPersistHardTimeoutMs` in `endpoints/responses.ts`)
   * when it force-releases the `retainBinding` on a wedged persist.
   * Must be called BEFORE the idempotent
   * `persistRetainBox.release?.()` so `instanceIds.get(model)`
   * still returns the live id that the already-stamped record
   * carries.
   *
   * Returns the retired id so the caller can capture it and scope
   * the tombstone's lifetime to the specific wedged persist via
   * `releaseTombstone(model)` inside that persist's `.finally(...)`.
   * Returns `undefined` when the model has no current instance id
   * assignment (caller raced the natural teardown path).
   *
   * Refcounted: each call increments a shared
   * `{ instanceId, outstandingCount }` entry per model. Overlapping
   * breakers share one slot (they all target the same numeric id
   * because `register()` inherits the retired id whenever the
   * tombstone is present), so memory stays O(1) per model.
   */
  retireInstanceIdForForceRelease(model: ServableModel): { instanceId: number } | undefined {
    const id = this.instanceIds.get(model);
    if (id === undefined) return undefined;
    const existing = this.retiredInstanceIds.get(model);
    if (existing) {
      existing.outstandingCount += 1;
      return { instanceId: existing.instanceId };
    }
    this.retiredInstanceIds.set(model, { instanceId: id, outstandingCount: 1 });
    return { instanceId: id };
  }

  /**
   * Tombstone cleanup. Called from the post-commit persist's
   * `.finally(...)` to balance exactly one prior
   * `retireInstanceIdForForceRelease(model)` call. Decrements the
   * shared refcount and drops the entry at zero so the next natural
   * teardown mints a fresh id.
   *
   * Safe to call on a model whose tombstone has already been drained
   * (no-op). The counter is clamped non-negative so spurious
   * releases cannot underflow and re-enable inheritance.
   */
  releaseTombstone(model: ServableModel): void {
    const entry = this.retiredInstanceIds.get(model);
    if (!entry) return;
    entry.outstandingCount -= 1;
    if (entry.outstandingCount <= 0) {
      this.retiredInstanceIds.delete(model);
    }
  }

  /**
   * Retrieve a model instance by name.
   */
  get(name: string): ServableModel | undefined {
    return this.models.get(name)?.model;
  }

  /**
   * Retrieve the monotonic instance id for the model currently bound
   * to `name`, or `undefined` if the name isn't registered.
   *
   * Two names that alias the same model object return the SAME id
   * (they share a binding), and a name that has been hot-swapped to
   * a different model object returns a DIFFERENT id than before the
   * swap (the prior binding's id was dropped by `dropNameReference`
   * and a fresh id was minted for the new model on re-registration).
   *
   * The responses endpoint uses this to key the
   * `previous_response_id` cross-chain guard on instance identity
   * instead of friendly name, so hot swaps are caught and safe
   * aliases are not spuriously rejected.
   */
  getInstanceId(name: string): number | undefined {
    const entry = this.models.get(name);
    if (!entry) return undefined;
    return this.instanceIds.get(entry.model);
  }

  /**
   * Retrieve the session registry for a given model name, or
   * `undefined` if the name is not registered.
   *
   * Every name that points at the same model instance returns the
   * SAME `SessionRegistry` object. Two aliases `a` and `b` of one
   * model therefore satisfy
   * `registry.getSessionRegistry('a') === registry.getSessionRegistry('b')`,
   * which is what the single-warm invariant requires: any turn
   * through either alias advances the same cache's state, so a later
   * lookup via either alias sees the current warm wrapper (if
   * freshly adopted) or misses and cold-replays (if it was leased
   * out by the other alias) — never a stale wrapper pointing at
   * stomped native state.
   */
  getSessionRegistry(name: string): SessionRegistry | undefined {
    return this.models.get(name)?.sessionRegistry;
  }

  /**
   * Any live name currently bound to `model`, or undefined once every alias
   * is gone — the turn-trace fallback, so traces never attribute work to a
   * name the registry already released while another alias survives.
   */
  private bindingDisplayName(model: ServableModel): string | undefined {
    for (const [alias, entry] of this.models) {
      if (entry.model === model) return alias;
    }
    return undefined;
  }

  /**
   * Iterate every DISTINCT session registry currently in use.
   *
   * Two aliases of the same model share one `SessionRegistry`, so
   * naively walking every `ModelEntry` would yield duplicates. We
   * walk the identity-keyed bindings instead so each registry
   * appears exactly once, which is what the periodic `sweep()`
   * scheduler in `server.ts` needs to avoid redundantly sweeping
   * the same cache multiple times per tick.
   */
  listSessionRegistries(): SessionRegistry[] {
    const out: SessionRegistry[] = [];
    for (const binding of this.sessionRegistriesByModel.values()) {
      out.push(binding.registry);
    }
    return out;
  }

  /**
   * Inspect every distinct resident model (chat, decision, audio, rerank, image) via
   * its lock-free `isModelThreadHealthy()` atomic check. Never touches the MLX
   * allocator or blocks on a wedged model thread.
   */
  unhealthyModels(): { id: string; reason: string | null }[] {
    const unhealthy: { id: string; reason: string | null }[] = [];
    const probe = (names: string[], candidate: unknown): void => {
      if (candidate === null || typeof candidate !== 'object') return;
      const check = (candidate as { isModelThreadHealthy?: unknown }).isModelThreadHealthy;
      if (typeof check !== 'function') return;
      if (check.call(candidate) !== false) return;
      const reasonFn = (candidate as { modelThreadPanicReason?: unknown }).modelThreadPanicReason;
      let reason: string | null = null;
      if (typeof reasonFn === 'function') {
        const raw = reasonFn.call(candidate);
        if (typeof raw === 'string') reason = raw;
      }
      unhealthy.push({ id: names[0] ?? 'unknown', reason });
    };
    for (const resident of this.listResidentModels()) {
      probe(resident.names, resident.model);
    }
    for (const resident of this.audio.listResidentModels()) {
      probe(resident.names, resident.model.model);
    }
    for (const resident of this.rerank.listResidentModels()) {
      probe(resident.names, resident.model);
    }
    for (const resident of this.images.listResidentModels()) {
      probe(resident.names, resident.model);
    }
    return unhealthy;
  }

  /** One entry per resident binding (chat and decision), with every registered name that resolves to it. */
  listResidentModels(): ResidentModel[] {
    const out: ResidentModel[] = [];
    for (const [model, binding] of this.sessionRegistriesByModel) {
      const names: string[] = [];
      for (const [name, entry] of this.models) {
        if (entry.model === model) names.push(name);
      }
      out.push({ names, model, sessions: binding.registry, kind: 'chat' });
    }
    for (const decision of this.decisions.listResidentBindings() as ResidentDecisionBinding[]) {
      out.push(decision);
    }
    return out;
  }

  /**
   * The window and K/V format every turn on `name` takes (the window the
   * ChatSession clamp reads); `undefined` when
   * `name` is not a loaded chat model or publishes no load-time context.
   */
  servedContext(name: string): ServedContext | undefined {
    const entry = this.models.get(name);
    const context = entry && this.sessionRegistriesByModel.get(entry.model)?.context;
    if (!entry || !context) return undefined;
    const lane = contextLane(context.limits);
    const windowTokens = servedWindowOf(context.limits);
    if (windowTokens === undefined) return undefined;
    const { governorModelId } = context.limits;
    return {
      windowTokens,
      ...(lane.kvFormat !== undefined ? { kvFormat: lane.kvFormat } : {}),
      ...(governorModelId != null ? { governorModelId } : {}),
    };
  }

  /**
   * Reasoning-effort options resolved for the loaded chat model under `name`,
   * or `undefined` when `name` is not a resident chat model with known efforts.
   */
  reasoningEfforts(name: string): readonly ReasoningEffortOption[] | undefined {
    const entry = this.models.get(name);
    return entry && this.sessionRegistriesByModel.get(entry.model)?.reasoningEfforts;
  }

  /**
   * Canonical chat family id of the loaded chat model under `name`, or
   * `undefined` when `name` is not a resident chat model with a known family.
   */
  modelFamily(name: string): ChatFamilyId | undefined {
    const entry = this.models.get(name);
    return entry && this.sessionRegistriesByModel.get(entry.model)?.chatFamily;
  }

  /**
   * List all registered models in the OpenAI /v1/models format. A loaded
   * chat model always pins `api_backend: 'messages'` (matching `swap.ts`),
   * carries its served window when available, and emits `model_family` and
   * `reasoning_efforts` when its family is known.
   */
  list(): {
    id: string;
    object: string;
    created: number;
    owned_by: string;
    api_backend?: 'messages' | 'responses';
    context_window?: number;
    max_model_len?: number;
    context_length?: number;
    model_family?: string;
    reasoning_efforts?: readonly ReasoningEffortOption[];
  }[] {
    const result: {
      id: string;
      object: string;
      created: number;
      owned_by: string;
      api_backend?: 'messages' | 'responses';
      context_window?: number;
      max_model_len?: number;
      context_length?: number;
      model_family?: string;
      reasoning_efforts?: readonly ReasoningEffortOption[];
    }[] = [];
    for (const entry of this.models.values()) {
      const window = this.servedContext(entry.id)?.windowTokens;
      const binding = this.sessionRegistriesByModel.get(entry.model);
      const modelFamily = binding?.modelFamily;
      const reasoningEfforts = binding?.reasoningEfforts;
      result.push({
        id: entry.id,
        object: 'model',
        created: entry.createdAt,
        owned_by: 'mlx-node',
        api_backend: 'messages',
        ...(window !== undefined ? { context_window: window, max_model_len: window, context_length: window } : {}),
        ...(modelFamily !== undefined ? { model_family: modelFamily } : {}),
        ...(reasoningEfforts !== undefined ? { reasoning_efforts: reasoningEfforts } : {}),
      });
    }
    return [...result, ...this.decisions.list(), ...this.audio.list(), ...this.rerank.list(), ...this.images.list()];
  }

  /**
   * Check whether a model supports streaming.
   *
   * Every `SessionCapableModel` structurally exposes
   * `chatStreamSessionStart`, so this is universally `true` for any
   * properly-typed model registered through the session-capable
   * interface. Kept as a belt-and-suspenders duck-type so a partially
   * stubbed test double (pre-migration or intentionally non-streaming)
   * can still opt out by omitting the method.
   */
  hasStreamSupport(model: ServableModel): boolean {
    const fn = (model as unknown as Record<string, unknown>)['chatStreamSessionStart'];
    return typeof fn === 'function';
  }
}
