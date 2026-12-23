import { useEffect, useRef } from 'react';

import { PERSONAL } from '../../../lib/personal/personal-strings';
import type { PersonalMessage } from '../../../lib/personal/types';

/** One that comes back after Later has a new time. */
const nameOf = ({ id, at }: PersonalMessage): string => `${id} ${at}`;

function wordsOf({ kind, title, text }: PersonalMessage): string {
  const what = PERSONAL.kinds[kind];
  const head = title === '' || title === what ? what : `${what}: ${title}`;
  return text === '' ? `${head}.` : `${head}. ${text}`;
}

/**
 * Says a card that comes while the page is open: there is no notification then. `messages` by their time, null until
 * the page has its first ones; `newestAt` is when the last thing on the page was, for a page without a card.
 */
export function useSayNews(
  messages: readonly PersonalMessage[] | null,
  { newestAt, announce }: { newestAt: number; announce: (sentence: string) => void },
): void {
  const known = useRef<{ names: ReadonlySet<string>; at: number } | null>(null);
  useEffect(() => {
    if (messages === null) return;
    const before = known.current;
    known.current = {
      names: new Set([...(before?.names ?? []), ...messages.map(nameOf)]),
      at: Math.max(before?.at ?? newestAt, messages.at(-1)?.at ?? 0),
    };
    if (before === null) return;
    // What Show earlier brings is older than all that was here.
    const news = messages.filter(
      (message) => message.at >= before.at && message.state === 'open' && !before.names.has(nameOf(message)),
    );
    if (news.length > 0) announce(news.map(wordsOf).join(' '));
  }, [messages, newestAt, announce]);
}
