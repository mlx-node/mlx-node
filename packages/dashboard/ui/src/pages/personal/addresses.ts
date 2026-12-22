/** Where a thing of Personal opens on its pages. */

/** The open row of a job. `edit`: with its form. */
export function jobAddress(id: string, { edit = false }: { edit?: boolean } = {}): string {
  return `/personal/routines?j=${encodeURIComponent(id)}${edit ? '&edit=1' : ''}`;
}

/** A message in the thread. */
export function messageAddress(id: string): string {
  return `/personal?m=${encodeURIComponent(id)}`;
}

/** A part of the conversation in the thread. */
export function partAddress(sessionId: string): string {
  return `/personal?part=${encodeURIComponent(sessionId)}`;
}

/** A note on the Memory page. */
export function noteAddress(id: string): string {
  return `/personal/memory?n=${encodeURIComponent(id)}`;
}

export const PERSONAL_SETTINGS = '/settings?section=personal';

export const MONITORS = '/personal/routines?show=monitor';
