import { useState } from 'react';

/** Messages whose report is open in this window: a card moves in the thread when an answer comes after it. */
const open = new Set<string>();

export function useReportOpen(messageId: string): [boolean, (isOpen: boolean) => void] {
  const [isOpen, setIsOpen] = useState(() => open.has(messageId));
  return [
    isOpen,
    (next) => {
      if (next) open.add(messageId);
      else open.delete(messageId);
      setIsOpen(next);
    },
  ];
}
