/** Which calls of an answer made the card of a job, and which card of a job is its newest one. */

import { createContext } from 'react';

import { type PersonalHead, personalCallOf } from '../../lib/personal/tools';
import type { TranscriptEntry } from '../../lib/types';

type HeadOf<Kind extends PersonalHead['kind']> = Extract<PersonalHead, { kind: Kind }>;
export type Proposal = Pick<HeadOf<'draft'>, 'id' | 'job'>;

function headOf(entry: TranscriptEntry): PersonalHead | null {
  return entry.kind === 'tool' ? (personalCallOf(entry)?.head ?? null) : null;
}

/** The job whose card this call made: a new one, or a change of one that is on. */
export function proposalOf(entry: TranscriptEntry): Proposal | null {
  const head = headOf(entry);
  return head?.kind === 'draft' ? head : null;
}

const RECORDS: ReadonlySet<PersonalHead['kind']> = new Set([
  'saved',
  'forgotten',
  'reminder',
  'task',
  'changed',
  'job-set',
]);

/** The call changed something the user asked for: its row is never folded into "Used 3 tools". */
export function madeRecord(entry: TranscriptEntry): boolean {
  const head = headOf(entry);
  return head !== null && RECORDS.has(head.kind);
}

export interface ProposalPlace {
  sessionId: string;
  callId: string;
}

export interface NewestProposals {
  /** By job id, over every part that is on the page. */
  places: ReadonlyMap<string, ProposalPlace>;
  /** Goes to a card and gives it the focus. */
  onShow: (place: ProposalPlace) => void;
}

/** Null: no card has a newer one. */
export const NewestProposalsContext = createContext<NewestProposals | null>(null);

/** `parts` oldest first. */
export function newestProposals(
  parts: ReadonlyArray<{ sessionId: string; entries: readonly TranscriptEntry[] }>,
): Map<string, ProposalPlace> {
  const places = new Map<string, ProposalPlace>();
  for (const { sessionId, entries } of parts) {
    for (const entry of entries) {
      const proposal = proposalOf(entry);
      if (proposal !== null && entry.kind === 'tool') places.set(proposal.id, { sessionId, callId: entry.id });
    }
  }
  return places;
}

export const placeName = ({ sessionId, callId }: ProposalPlace): string => `${sessionId}/${callId}`;
