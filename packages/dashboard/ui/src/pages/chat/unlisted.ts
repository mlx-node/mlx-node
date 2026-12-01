/**
 * List rows of conversations the stored list does not hold yet: the open one and the host's `unlisted` (made this app
 * run, a turn of it runs now, and no turn of it has reached the agent). The stored list hides a session until the
 * agent stores a prompt, after the model load.
 */

import { useMemo, useState } from 'react';

import type { ChatMode, ConversationInfo, ConversationRow } from '../../lib/chat-types';

export interface ListBody {
  conversations: ConversationRow[];
}

/** One mode's stored list as `useJson` gives it. */
export interface ListState {
  data: ListBody | undefined;
  refreshing: boolean;
  /** Set when the last reload failed: the body is then still the one the held rows left. */
  error?: unknown;
}

interface Held {
  info: ConversationInfo;
  /** The list body of its mode when it left `unlisted`: it is shown while the reload over that body runs. */
  body: ListBody;
}

interface Kept {
  unlisted: readonly ConversationInfo[];
  chat: ListBody | undefined;
  work: ListBody | undefined;
  held: readonly Held[];
}

const NO_INFOS: readonly ConversationInfo[] = [];
const NO_HELD: readonly Held[] = [];

/** `rows` with each extra of `mode` it lacks first, as a row with no turns; the first extra of an id wins. */
export function withUnlisted(
  rows: readonly ConversationRow[] | undefined,
  extras: readonly ConversationInfo[],
  mode: ChatMode,
): readonly ConversationRow[] | undefined {
  if (rows === undefined) return rows;
  const added: ConversationRow[] = [];
  for (const info of extras) {
    if (info.mode !== mode || rows.some((row) => row.id === info.id) || added.some((row) => row.id === info.id))
      continue;
    added.push({ ...info, turns: 0 });
  }
  return added.length === 0 ? rows : [...added, ...rows];
}

/**
 * At a turn end the list reload starts before the host state drops the id from `unlisted` and may land on either side
 * of it. A row that leaves `unlisted` is held while a reload over the same body runs or has failed: without the hold a
 * listed turn blinks out, and holding past a good reload keeps a stopped or failed first turn as a ghost row.
 */
function nextKept(prev: Kept, unlisted: readonly ConversationInfo[], chat: ListState, work: ListState): Kept {
  const live = new Set(unlisted.map((info) => info.id));
  const held: Held[] = [];
  const holds = (info: ConversationInfo, body: ListBody): boolean => {
    const list = info.mode === 'chat' ? chat : work;
    return (
      (list.refreshing || list.error !== undefined) &&
      list.data === body &&
      !live.has(info.id) &&
      !held.some((h) => h.info.id === info.id) &&
      !body.conversations.some((row) => row.id === info.id)
    );
  };
  for (const h of prev.held) if (holds(h.info, h.body)) held.push(h);
  for (const info of prev.unlisted) {
    const body = info.mode === 'chat' ? prev.chat : prev.work;
    if (body !== undefined && holds(info, body)) held.push({ info, body });
  }
  const same = held.length === prev.held.length && held.every((h, i) => h === prev.held[i]);
  return { unlisted, chat: chat.data, work: work.data, held: same ? prev.held : held };
}

/** The Chat and Work list rows: the stored rows, with the open conversation, `unlisted` and held rows first. */
export function useListedRows(
  chat: ListState,
  work: ListState,
  shown: ConversationInfo | null,
  hostUnlisted: readonly ConversationInfo[] | undefined,
): { chat: readonly ConversationRow[] | undefined; work: readonly ConversationRow[] | undefined } {
  // Every state push parses a new array: an empty one must not count as a change, or each push renders the page twice.
  const unlisted = hostUnlisted === undefined || hostUnlisted.length === 0 ? NO_INFOS : hostUnlisted;
  const [kept, setKept] = useState<Kept>(() => ({ unlisted, chat: chat.data, work: work.data, held: NO_HELD }));
  let current = kept;
  if (
    kept.unlisted !== unlisted ||
    kept.chat !== chat.data ||
    kept.work !== work.data ||
    kept.held.some((h) => {
      const list = h.info.mode === 'chat' ? chat : work;
      return !list.refreshing && list.error === undefined;
    })
  ) {
    current = nextKept(kept, unlisted, chat, work);
    setKept(current);
  }
  const held = current.held;
  const extras = useMemo(
    () => [...(shown === null ? [] : [shown]), ...unlisted, ...held.map((h) => h.info)],
    [shown, unlisted, held],
  );
  const chatData = chat.data;
  const workData = work.data;
  const chatRows = useMemo(() => withUnlisted(chatData?.conversations, extras, 'chat'), [chatData, extras]);
  const workRows = useMemo(() => withUnlisted(workData?.conversations, extras, 'work'), [workData, extras]);
  return { chat: chatRows, work: workRows };
}
