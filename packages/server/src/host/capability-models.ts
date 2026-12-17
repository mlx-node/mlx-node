import type { PublicModelEntry } from '../handler.js';
import type { ModelRegistry } from '../registry.js';
import type { SwapController } from './swap.js';
export interface CapabilityAdapter {
  kind: 'chat' | 'asr' | 'tts' | 'rerank' | 'image';
  listModels(): PublicModelEntry[];
  hasResident(name: string): boolean;
  resolveModel(name: string): Promise<void>;
  /** See {@link SwapController.bindLoadedAlias}. */
  bindLoadedAlias?(name: string): boolean;
  disposeAll(): Promise<void>;
}
/** Called under ModelWorkCoordinator's writer admission, shared by every task. */
export function withCapabilityModels(
  adapters: CapabilityAdapter[],
  residency: 'capability' | 'single',
): SwapController {
  // Read per call: the adapters' lists change while the host runs.
  const listing = (name: string): CapabilityAdapter | undefined =>
    adapters.find((a) => a.listModels().some((entry) => entry.id === name));
  const chat = adapters.find((a) => a.kind === 'chat');
  const standIn = (): CapabilityAdapter | undefined =>
    chat !== undefined && chat.listModels().length > 0 ? chat : undefined;
  return {
    async resolveModel(name) {
      const adapter = listing(name) ?? standIn();
      // Nothing to bind, and so nothing to unload: the endpoint answers 404.
      if (adapter === undefined) return;
      if (adapter.hasResident(name)) return;
      if (residency === 'single') for (const other of adapters) if (other !== adapter) await other.disposeAll();
      await adapter.resolveModel(name);
    },
    bindLoadedAlias(name) {
      if (residency === 'single' || listing(name) !== undefined) return false;
      return chat?.bindLoadedAlias?.(name) ?? false;
    },
    listModels: () => adapters.flatMap((a) => a.listModels()).sort((a, b) => (a.id < b.id ? -1 : a.id > b.id ? 1 : 0)),
  };
}
export function chatCapability(chat: SwapController, registry: ModelRegistry): CapabilityAdapter {
  return {
    kind: 'chat',
    listModels: () => chat.listModels(),
    hasResident: (name) => !!registry.getAny(name),
    resolveModel: (name) => chat.resolveModel(name),
    bindLoadedAlias: (name) => chat.bindLoadedAlias?.(name) ?? false,
    async disposeAll() {
      if (chat.disposeAll) {
        await chat.disposeAll();
        return;
      }
      const sessions = registry.listSessionRegistries();
      for (const item of registry.list()) if (registry.getAny(item.id)) registry.unregister(item.id);
      await Promise.all(sessions.map((s) => s.flushPendingDisposals()));
    },
  };
}
