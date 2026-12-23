/** The time zone of this computer, also one it got after this process started. */

import { readlinkSync } from 'node:fs';

import { isZone } from '../zone-time.js';

const LINK = '/etc/localtime';
const FOLDER = 'zoneinfo/';

/**
 * Node reads the zone once, at its start. The system's own link names the zone of now (macOS and Linux); without one,
 * or with `TZ` set, Node's answer counts.
 */
export function computerZone(link = LINK): string {
  const own = Intl.DateTimeFormat().resolvedOptions().timeZone;
  if (process.env.TZ !== undefined && process.env.TZ !== '') return own;
  try {
    const target = readlinkSync(link);
    const at = target.lastIndexOf(FOLDER);
    const name = at === -1 ? '' : target.slice(at + FOLDER.length);
    return name !== '' && isZone(name) ? name : own;
  } catch {
    return own;
  }
}
