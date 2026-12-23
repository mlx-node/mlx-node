import { useState } from 'react';

import { leaveEnd } from '../../lib/stick-to-bottom';
import { useScrollRoot } from '../../shell/scroll-root';

/** Messages whose report is open in this window: a card moves in the thread when an answer comes after it. */
const open = new Set<string>();

export function useReportOpen(messageId: string): [boolean, (isOpen: boolean) => void] {
  const root = useScrollRoot();
  const [isOpen, setIsOpen] = useState(() => open.has(messageId));
  return [
    isOpen,
    (next) => {
      if (next) {
        open.add(messageId);
        // It is read from its start: the page does not go to its end.
        leaveEnd(root);
      } else open.delete(messageId);
      setIsOpen(next);
    },
  ];
}
