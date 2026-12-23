/** How a look fails: a fixed code, one sentence for the user, and when the site wants to be asked again. */

import type { MonitorLook } from '../ports.js';

export type Failed = Extract<MonitorLook, { type: 'failed' }>;

export function failed(code: string, reason: string, retryAt: number | null = null): Failed {
  return { type: 'failed', code, reason, retryAt };
}

/** The look was aborted. It says nothing about the target. */
export const stopped = (): Failed => failed('stopped', 'The check was stopped.');

/** The computer, the day or the app stood in the way, not the target: such a look is no step toward the pause of a job. */
const PASSING: ReadonlySet<string> = new Set(['offline', 'limit', 'stopped', 'no-key']);

/** Whether a failed look counts as one of the failures in a row that pause a job. */
export function countsAsFailure(code: string): boolean {
  return !PASSING.has(code);
}

export const SITE_REASONS = {
  offline: 'This computer is offline.',
  'no-answer': 'The site does not answer.',
  timeout: 'The site took too long to answer.',
  blocked: 'Portato reads only public web pages, and this address is not one.',
  redirect: 'The page sends its visitors on to an address that Portato does not open.',
  'too-big': 'The page is too big to read.',
  'no-text': 'The page has no text that Portato can read. It may work only in a browser.',
  'sign-in': 'The page asks for a sign-in, so Portato cannot read it.',
} as const;

export function siteFailure(code: keyof typeof SITE_REASONS): Failed {
  return failed(code, SITE_REASONS[code]);
}

/** The sentence for an answer that is no page. */
export function statusReason(status: number): string {
  if (status === 401 || status === 407) return SITE_REASONS['sign-in'];
  if (status === 403) return 'The site does not let Portato read this page.';
  if (status === 404 || status === 410) return 'There is no page at this address.';
  if (status === 429) return 'The site asked Portato to come back later.';
  if (status >= 500) return 'The site has a problem of its own now.';
  return `The site answered with the error ${status}.`;
}
