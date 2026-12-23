import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react';

import { placeName, type ProposalPlace } from '../../../components/personal/proposals';
import { THREAD } from '../../../components/personal/thread-strings';
import { getMessage, personalProblem } from '../../../lib/personal/api';
import { problemWords } from '../../../lib/personal/problem-words';
import type { ThreadHit } from '../../../lib/personal/types';
import { leaveEnd } from '../../../lib/stick-to-bottom';
import type { Earlier, ShownPart } from './parts';
import { entryNear } from './rows';

/** A place of the thread that the page goes to. */
export type Aim =
  | { type: 'hit'; hit: Pick<ThreadHit, 'sessionId' | 'at' | 'who'> }
  | { type: 'part'; sessionId: string }
  | { type: 'message'; id: string }
  | { type: 'proposal'; place: ProposalPlace };

/** Where a match of the search is: the card itself, else the message nearest to its time. */
export function aimOf(hit: ThreadHit): Aim {
  return hit.messageId === undefined ? { type: 'hit', hit } : { type: 'message', id: hit.messageId };
}

/** The mark of the place, as in Chat. */
const FLASH_MS = 1_200;
/** A message that the host has and the page does not show is on its way at most this long, once its part is open. */
const WAIT_MS = 10_000;
/** What the user does to stay where they are. */
const STAYS = ['wheel', 'touchmove', 'input', 'keydown'] as const;

const quoted = (value: string): string => `"${CSS.escape(value)}"`;

function sessionOf(aim: Aim): string | null {
  if (aim.type === 'hit') return aim.hit.sessionId;
  if (aim.type === 'proposal') return aim.place.sessionId;
  return aim.type === 'part' ? aim.sessionId : null;
}

/** What the user sent or what was answered nearest to the time of a hit. */
function hitElement(box: Element, part: ShownPart, { at, who }: { at: number; who: ThreadHit['who'] }): Element | null {
  const near = entryNear(part.entries, at);
  let turn: Element | null = null;
  for (const item of box.querySelectorAll('[data-turn]')) {
    if (turn === null || Number(item.getAttribute('data-turn')) <= near) turn = item;
  }
  const messages = turn?.querySelectorAll(`[data-role=${quoted(who === 'user' ? 'user' : 'assistant')}]`) ?? [];
  return messages[messages.length - 1] ?? turn;
}

function find(column: Element, aim: Aim, parts: readonly ShownPart[]): Element | null {
  if (aim.type === 'message') return column.querySelector(`[data-message=${quoted(aim.id)}]`);
  if (aim.type === 'proposal') return column.querySelector(`[data-proposal=${quoted(placeName(aim.place))}]`);
  const id = sessionOf(aim);
  const box = column.querySelector(`[data-part=${quoted(id ?? '')}]`);
  const part = parts.find((item) => item.id === id);
  if (box === null || part === undefined) return null;
  return aim.type === 'hit' ? hitElement(box, part, aim.hit) : box;
}

/** Brings a place into view, marks it and gives it the focus. A far one is not scrolled past. */
function show(
  root: HTMLElement,
  element: Element,
  { isStart, still }: { isStart: boolean; still: boolean },
): HTMLElement {
  const target = element as HTMLElement;
  const rect = target.getBoundingClientRect();
  const isFar = Math.abs(rect.top - root.getBoundingClientRect().top) > root.clientHeight * 2;
  const isTall = rect.height > root.clientHeight * 0.6;
  leaveEnd(root);
  target.scrollIntoView({
    block: isStart || isTall ? 'start' : 'center',
    behavior: still || isFar ? 'instant' : 'smooth',
  });
  if (!target.hasAttribute('tabindex')) target.setAttribute('tabindex', '-1');
  target.focus({ preventScroll: true });
  if (!isStart) {
    target.setAttribute('data-entry-flash', '');
    setTimeout(() => target.removeAttribute('data-entry-flash'), FLASH_MS);
  }
  return target;
}

export interface Aiming {
  goTo: (aim: Aim) => void;
  /** The parts down to the place open now. */
  isOnTheWay: boolean;
  /** The place that got the focus last. */
  shown: { current: HTMLElement | null };
}

/** Goes to a place of the thread; older parts open first. `say`: why it did not. */
export function useAim({
  root,
  column,
  parts,
  earlier,
  isReady,
  still,
  say,
}: {
  root: HTMLElement | null;
  column: { current: HTMLElement | null };
  parts: readonly ShownPart[];
  earlier: Earlier;
  /** The first parts are on the page. */
  isReady: boolean;
  still: boolean;
  say: (sentence: string) => void;
}): Aiming {
  const [aim, setAim] = useState<{ aim: Aim; isAsked: boolean } | null>(null);
  const wanted = useRef<Aim | null>(null);
  const shown = useRef<HTMLElement | null>(null);
  const { openTo, stop, isGone, openError, isLoading } = earlier;
  const goTo = useCallback(
    (next: Aim) => {
      shown.current = null;
      // The parts down to the place before it are not wanted any more.
      stop();
      setAim({ aim: next, isAsked: false });
    },
    [stop],
  );

  // After every render: the place may have come with it.
  useLayoutEffect(() => {
    wanted.current = aim?.aim ?? null;
    if (aim === null || !isReady || root === null || column.current === null) return;
    const element = find(column.current, aim.aim, parts);
    if (element === null) return;
    setAim(null);
    shown.current = show(root, element, { isStart: aim.aim.type === 'part', still });
  });

  /** Ends this way only: the user may be on another one by now. */
  const end = useCallback(
    (of: Aim, words: string): void => {
      setAim((now) => (now?.aim === of ? null : now));
      say(words);
    },
    [say],
  );
  useEffect(() => {
    if (aim === null || !isReady || aim.isAsked) return;
    setAim({ ...aim, isAsked: true });
    const sessionId = sessionOf(aim.aim);
    if (sessionId !== null) openTo(sessionId);
    else if (aim.aim.type === 'message') {
      getMessage(aim.aim.id).then(
        ({ message }) => {
          if (wanted.current === aim.aim) openTo(message.at);
        },
        (reason: unknown) =>
          end(aim.aim, personalProblem(reason) === 'gone' ? THREAD.search.messageGone : problemWords(reason)),
      );
    }
  }, [aim, isReady, openTo, end]);

  useEffect(() => {
    if (aim === null || !aim.isAsked) return;
    const { aim: of } = aim;
    if (openError !== null) end(of, problemWords(openError));
    else if (of.type !== 'message') {
      if (isGone) end(of, THREAD.search.gone);
    } else if (!isLoading) {
      const timer = setTimeout(() => end(of, THREAD.search.messageGone), WAIT_MS);
      return () => clearTimeout(timer);
    }
  }, [aim, isGone, openError, isLoading, end]);

  // Many parts take a while. Who scrolls, writes or presses Escape meanwhile does not want to be moved any more.
  const isOnTheWay = aim?.isAsked === true;
  useEffect(() => {
    if (!isOnTheWay) return;
    const leave = (event: Event): void => {
      if (event instanceof KeyboardEvent && event.key !== 'Escape') return;
      setAim(null);
      stop();
    };
    // Not in the capture phase: drawn before a field has its new letter, the page would take the letter away.
    for (const type of STAYS) window.addEventListener(type, leave, { passive: true });
    return () => {
      for (const type of STAYS) window.removeEventListener(type, leave);
    };
  }, [isOnTheWay, stop]);

  return { goTo, isOnTheWay, shown };
}
