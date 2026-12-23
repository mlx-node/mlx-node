/** Tells the host that the user types to Personal, so work of the app gives way before the message comes. */

import { chatHost } from '../chat-host';
import { getTransportUp } from '../connection';
import { postTyping } from './api';

export const TYPING_GAP_MS = 5_000;

export function createTypingBeat(send: () => Promise<unknown>, now: () => number = Date.now): () => void {
  let sentAt = -Infinity;
  return () => {
    if (now() - sentAt < TYPING_GAP_MS || !getTransportUp()) return;
    sentAt = now();
    // It is a hint: without it the message still comes first.
    send().catch(() => {});
  };
}

/** Call it for each change of the message box. */
export const typingBeat = createTypingBeat(postTyping);

/** The same for a message box of Chat and Work: the host has no use for it while Personal is off. */
export function typingElsewhere(): void {
  if (chatHost.personal.getSnapshot()?.on === true) typingBeat();
}
