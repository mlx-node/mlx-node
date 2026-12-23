/**
 * The title of a job as a tool call gives it. It stands in a notification of the app, and a page the agent read can
 * have written it: so no hidden character stays in it, and no address but one that the user typed in this session or
 * that the title of the job has already.
 */

import { oneLineField } from '../chat/web/normalize.js';
import { shownLine } from './output.js';
import { isKnownAddress, knownAddresses } from './tool-addresses.js';
import { PERSONAL_LIMITS } from './types.js';

/** The marks around an address in a sentence. */
const AROUND = /^([([{<"'`]*)(.*?)([.,;:!?)\]}>"'`]*)$/s;
/** Characters without a meaning of their own: one of them stands for a typed address while the rest is cleaned. */
const PRIVATE_USE = /[\uE000-\uF8FF]/g;
const FIRST = 0xe100;

/** The title without what the user may not see; '' when no word is left. */
export function cleanTitle(title: string, typed: readonly string[]): string {
  const known = knownAddresses({ typed, addresses: [] });
  const kept: string[] = [];
  const held = (part: string): string => {
    const [, before = '', core = '', after = ''] = AROUND.exec(part) ?? [];
    // Any word can be the name of a site, so only what the cleaning would take out is looked up.
    if (shownLine(core, PERSONAL_LIMITS.title) === core) return part;
    if (!isKnownAddress(known, core.includes('://') ? core : `https://${core}`)) return part;
    kept.push(core);
    return before + String.fromCharCode(FIRST + kept.length - 1) + after;
  };
  const words = oneLineField(title.replace(PRIVATE_USE, ''))
    .split(' ')
    .map((word) => {
      const whole = held(word);
      // Chinese and Japanese text puts no space around an address.
      return whole === word ? word.replace(/https?:\/\/[!-~]+/gi, (address) => held(address)) : whole;
    });
  const clean = shownLine(words.join(' '), PERSONAL_LIMITS.title);
  return clean.replace(PRIVATE_USE, (mark) => kept[mark.charCodeAt(0) - FIRST] ?? '');
}
