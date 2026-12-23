/** The message that is on its way. It outlives the page: the first one of a session waits for the agent to start. */

import { useSyncExternalStore } from 'react';

import type { AttachmentInput } from '../../../../../src/chat/attachment-rule.js';
import type { DraftAttachment } from '../../../lib/chat-attachments';
import { onForget } from '../../../lib/personal/resource';
import { personalState, usePersonalValue } from '../../../lib/personal/state';
import type { PersonalMessage } from '../../../lib/personal/types';
import { getDraftHostScope } from '../../chat/drafts';

/** A message as the user sent it. */
export interface OutMessage {
  text: string;
  pasted: readonly string[];
  files: readonly DraftAttachment[];
  /** The files as they go to the host. */
  inputs: readonly AttachmentInput[];
  /** The message of Personal that it answers. */
  about: PersonalMessage | null;
}

/** It shows as the user's bubble until the stream has it. */
export interface Sending extends OutMessage {
  /** The live session when it was sent. */
  from: string | null;
  /** How many entries `from` had. */
  base: number;
  /** The session and the turn that took it; null until the host answers. */
  taken: { sessionId: string; turnId: string } | null;
  ts: number;
}

/** A new session that the answer of a send named before the state did. */
interface Move {
  from: string | null;
  to: string;
}

const sent = new Map<string, Sending>();
const moves = new Map<string, Move>();
const listeners = new Set<() => void>();

function subscribe(listener: () => void): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

function tell(): void {
  for (const listener of listeners) listener();
}

const stateId = (): string | null => personalState.getSnapshot().state?.conversationId ?? null;

export function useSending(): Sending | null {
  return useSyncExternalStore(subscribe, () => sent.get(getDraftHostScope()) ?? null);
}

export function startSending(scope: string, next: Sending): void {
  sent.set(scope, next);
  tell();
}

/** The host took it: `next` as it is now, or null when something else ended it meanwhile. */
export function takeSending(scope: string, was: Sending, taken: NonNullable<Sending['taken']>): void {
  if (sent.get(scope) === was) sent.set(scope, { ...was, taken });
  const from = stateId();
  if (scope === getDraftHostScope() && from === was.from && from !== taken.sessionId) {
    moves.set(scope, { from, to: taken.sessionId });
    const end = personalState.subscribe(() => {
      if (stateId() === from) return;
      end();
      moves.delete(scope);
      tell();
    });
  }
  tell();
}

export function endSending(scope: string, was: Sending): void {
  const now = sent.get(scope);
  if (now === undefined || now.ts !== was.ts) return;
  sent.delete(scope);
  tell();
}

/** What sent messages answered, by session and by the place the host counts them with, until its answer has them. */
const subjects = new Map<string, Readonly<Record<string, string>>>();

export function keepSubject(sessionId: string, place: number, words: string): void {
  subjects.set(sessionId, { ...subjects.get(sessionId), [place]: words });
}

export function keptSubjects(sessionId: string): Readonly<Record<string, string>> | undefined {
  return subjects.get(sessionId);
}

onForget(() => {
  sent.clear();
  moves.clear();
  subjects.clear();
  tell();
});

/** The session that takes the next message; null before the first one. */
export function useLiveId(): string | null {
  const id = usePersonalValue((state) => state?.conversationId ?? null);
  const move = useSyncExternalStore(subscribe, () => moves.get(getDraftHostScope()) ?? null);
  return move !== null && move.from === id ? move.to : id;
}
