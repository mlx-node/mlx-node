import { useState } from 'react';

const KEY = 'portato.personal.today';

function readIsHidden(): boolean {
  try {
    return localStorage.getItem(KEY) === 'hidden';
  } catch {
    return false;
  }
}

/** Today shows beside a wide thread until the user hides it. In a narrow window it is a sheet, closed at first. */
export function useTodayRail(isDocked: boolean): {
  isOpen: boolean;
  toggle: () => void;
  setSheet: (isOpen: boolean) => void;
} {
  const [isHidden, setHidden] = useState(readIsHidden);
  const [isSheet, setSheet] = useState(false);
  // A sheet that became the rail does not open again by itself when the window gets narrow.
  if (isDocked && isSheet) setSheet(false);
  return {
    isOpen: isDocked ? !isHidden : isSheet,
    toggle: () => {
      if (!isDocked) {
        setSheet(!isSheet);
        return;
      }
      setHidden(!isHidden);
      try {
        localStorage.setItem(KEY, isHidden ? 'shown' : 'hidden');
      } catch {
        // Storage can be full or off; the choice then holds for this window.
      }
    },
    setSheet,
  };
}
