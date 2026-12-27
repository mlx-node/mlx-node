/**
 * The auto-compact limit of the Context panel: one for each base model, on the computer, for every conversation and
 * every quant of that model. A choice shows at once; a refused save goes back to the saved limit.
 */

import { useCallback, useRef, useState } from 'react';

import { autoCompactLimit, withAutoCompactLimit, type AutoCompactLimits } from '../../../../src/chat/auto-compact.js';
import { mutate } from '../../lib/api';
import { CHAT } from '../../lib/chat-strings';
import { parseModelDisplay } from '../../lib/model-display';
import { toast } from '../../lib/toast';
import { useJson } from '../../lib/use-api';

const PATH = '/chat/work/settings';

interface LimitSettings {
  /** Absent on a paired computer with an older Portato. */
  autoCompactTokens?: AutoCompactLimits;
}

export interface AutoCompact {
  /** The base model's name as the page writes it. */
  model: string;
  /** What the page shows, in tokens; null is Auto. */
  tokens: number | null;
  /** What the computer has: the panel reads the context again when it changes. */
  saved: number | null;
  onChange: (tokens: number | null) => void;
  /** Reads the settings again: a paired device may have saved another limit. */
  reload: () => void;
}

/** `base`: the base model of the conversation. Undefined until the settings are read, and on a computer without them. */
export function useAutoCompact(base: string | null): AutoCompact | undefined {
  const { data, patch, reload } = useJson<LimitSettings>(PATH);
  const [draft, setDraft] = useState<{ base: string; tokens: number | null } | null>(null);
  const asked = useRef(0);

  const onChange = useCallback(
    (tokens: number | null): void => {
      if (base === null) return;
      const ask = ++asked.current;
      setDraft({ base, tokens });
      mutate<LimitSettings>('PUT', PATH, { autoCompactTokens: { [base]: tokens } }).then(
        () => {
          patch((current) => ({
            ...current,
            autoCompactTokens: withAutoCompactLimit(current.autoCompactTokens ?? {}, base, tokens),
          }));
          if (asked.current === ask) setDraft(null);
        },
        () => {
          if (asked.current === ask) setDraft(null);
          toast.error(CHAT.history.contextLimitFailed);
          reload();
        },
      );
    },
    [base, patch, reload],
  );

  const limits = data?.autoCompactTokens;
  if (base === null || limits === undefined) return undefined;
  const saved = autoCompactLimit(limits, base);
  return {
    model: parseModelDisplay(base).name,
    tokens: draft?.base === base ? draft.tokens : saved,
    saved,
    onChange,
    reload,
  };
}
