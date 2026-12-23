import { type ReactElement, useLayoutEffect, useRef } from 'react';

import { NoticeLine } from '../../../components/arc-x/notice-line/notice-line';
import { Button } from '../../../components/arc/button/button';
import { THREAD } from '../../../components/personal/thread-strings';
import { PERSONAL } from '../../../lib/personal/personal-strings';
import { withDetail } from '../../../lib/personal/problem-words';
import type { Earlier } from './parts';

/** Opens the next older part. `firstId`: the oldest part on the page, by its `data-part`. */
export function ShowEarlier({
  earlier,
  firstId,
  announce,
}: {
  earlier: Earlier;
  firstId: string | null;
  announce: (sentence: string) => void;
}): ReactElement | null {
  const { hasMore, isLoading, error, open } = earlier;
  const button = useRef<HTMLButtonElement>(null);
  /** The oldest part when the button was pressed, and whether the keyboard was on it. */
  const pressed = useRef<{ firstId: string | null; hadFocus: boolean } | null>(null);
  useLayoutEffect(() => {
    const was = pressed.current;
    if (was === null || was.firstId === firstId || firstId === null) return;
    pressed.current = null;
    announce(THREAD.earlierLoaded);
    // The last part took the button with it: the keyboard goes on from what came in.
    if (!was.hadFocus || document.activeElement !== document.body) return;
    const part = document.querySelector<HTMLElement>(`[data-part="${CSS.escape(firstId)}"]`);
    part?.setAttribute('tabindex', '-1');
    part?.focus({ preventScroll: true });
  }, [firstId, announce]);

  const ask = (): void => {
    pressed.current = { firstId, hadFocus: document.activeElement === button.current };
    open();
  };
  if (error !== null) {
    return (
      <NoticeLine
        tone="warning"
        text={withDetail(THREAD.partFailed, error)}
        action={
          <Button ref={button} type="button" size="sm" variant="ghost" loading={isLoading} onClick={ask}>
            {PERSONAL.load.again}
          </Button>
        }
        wrap
      />
    );
  }
  if (!hasMore) return null;
  return (
    <span className="flex justify-center">
      <Button ref={button} type="button" size="sm" variant="ghost" loading={isLoading} onClick={ask}>
        {isLoading ? THREAD.loadingEarlier : PERSONAL.thread.earlier}
      </Button>
    </span>
  );
}
