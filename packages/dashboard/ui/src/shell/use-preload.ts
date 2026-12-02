import { useEffect } from 'react';

import { mutate } from '../lib/api';
import { startModel } from '../pages/chat/composer-tools';
import { storedMode, storedModel } from '../pages/chat/drafts';
import { useChatHost } from '../pages/chat/use-chat-host';

let decided = false;

/**
 * Once per window: when the engine is up and holds no chat model, load the model a new conversation would start on,
 * so its kernels are ready before the first message. The service sends at most one preload per engine.
 */
export function usePreload(): void {
  const host = useChatHost().state;
  useEffect(() => {
    if (decided || host === null || host.inference !== 'ready') return;
    if (host.resident.length > 0 || host.loading.length > 0) {
      decided = true;
      return;
    }
    const modelId = startModel(host, storedModel(storedMode()));
    if (modelId === null) return;
    decided = true;
    mutate('POST', '/chat/engine/preload', { modelId }).catch(() => undefined);
  }, [host]);
}
