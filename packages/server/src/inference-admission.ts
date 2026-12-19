import type { ModelUse, ModelUseRequest, ModelWorkCoordinator } from './model-work-coordinator.js';
import type { ModelRegistry } from './registry.js';
import type { PreDispatchAdmission, SessionRegistry } from './session-registry.js';

/**
 * The session registry `name` resolves to with no model work: its own, or the
 * loaded model's once `bindLoadedModel` binds `name` to it. `undefined` sends
 * the request through `resolveModel` under the writer slot, which waits for
 * every running turn.
 */
export function residentSessionRegistry(
  registry: ModelRegistry,
  name: string,
  bindLoadedModel: ((name: string) => boolean) | undefined,
  modelWorkCoordinator: ModelWorkCoordinator | undefined,
): SessionRegistry | undefined {
  const resident = registry.getSessionRegistry(name);
  if (resident !== undefined || bindLoadedModel === undefined) return resident;
  // A held or queued writer may swap the model out before this request gets its turn.
  if (
    modelWorkCoordinator !== undefined &&
    (modelWorkCoordinator.writerActive || modelWorkCoordinator.waitingWriters > 0)
  )
    return undefined;
  return bindLoadedModel(name) ? registry.getSessionRegistry(name) : undefined;
}

/**
 * The coordinator's slot for a chat request on `name`. Take it before the
 * dispatch lease and release it after: a lease held by a request that still
 * waits keeps the old model in memory while another one loads.
 *
 * With no `load` the name is resident and the host loads nothing itself: the
 * request waits behind the queued loads as a plain reader.
 */
export function acquireChatModelUse(
  registry: ModelRegistry,
  name: string,
  bindLoadedModel: ((name: string) => boolean) | undefined,
  modelWorkCoordinator: ModelWorkCoordinator,
  load: ModelUseRequest['load'] | undefined,
  label: string | undefined,
  signal: AbortSignal,
): Promise<ModelUse> {
  return modelWorkCoordinator.acquireModelUse({
    ready: () =>
      load === undefined || registry.getSessionRegistry(name) !== undefined || bindLoadedModel?.(name) === true,
    load: load ?? (() => {}),
    label,
    signal,
  });
}

/** Run `fn` in the model's own lane. The caller holds the coordinator's slot already: the lane never waits for it. */
export function withAdmissionControlledInference<T>(
  sessionReg: SessionRegistry,
  // Pre-dispatch permit handed off ATOMICALLY as this call's admission
  // (the selected admission lane consumes it instead of charging
  // `queuedCount` a second time). See `beginPreDispatchAdmission`. Placed BEFORE `fn`
  // so call sites keep the trailing-closure layout.
  permit: PreDispatchAdmission | undefined,
  fn: () => Promise<T>,
): Promise<T> {
  return sessionReg.concurrentAdmissionLimit > 1
    ? sessionReg.withAdmission(fn, permit)
    : sessionReg.withExclusive(fn, permit);
}
