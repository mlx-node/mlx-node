/**
 * What some sites give in the place of a page: a question about cookies, a sign-in, a check for robots, the empty shell
 * of an app. Only signs that an ordinary page does not have count, so a wall can still pass for a page; the open row of
 * the monitor shows what was read.
 */

import { isWordChar } from './page-units.js';

/** Text this short beside so much markup is no content. */
const MIN_LETTERS = 40;
const MUCH_MARKUP = 5_000;
/** A page with more text than this may well speak of a check itself. */
const WALL_CHARS = 1_500;
/** A wall says what it is at its start. A note under a form does not count. */
const WALL_UNITS = 5;

const WALL_WORDS = [
  'verifying your request',
  'verifying you are human',
  'verify you are human',
  'verify you are a human',
  'checking your browser',
  'enable javascript',
  'javascript is disabled',
  'unusual traffic',
  'not a robot',
  'solve the captcha',
  'complete the captcha',
  'enter the characters you see',
  'click the button below to continue shopping',
  'javascript aktivieren',
  'aktivieren sie javascript',
  'um mit dem einkauf fortzufahren',
  '安全检测',
  '安全验证',
  '正在验证',
  '人机验证',
];

/** Parts of an address that a site sends its visitors to before they get the page they asked for. */
const CONSENT_PARTS = ['consent', 'zustimmung'];
const SIGN_IN_PARTS = ['login', 'signin', 'sign-in', 'sign_in', 'log-in', 'logon', 'wp-login', 'authwall'];

/** Null: it reads like a page. */
export function wallOf(page: {
  /** The address the person watches, and the one it led to. */
  asked: string;
  got: string;
  htmlChars: number;
  units: readonly string[];
}): 'no-text' | 'sign-in' | null {
  const { units } = page;
  const before = addressParts(page.asked);
  const added = addressParts(page.got).filter((part) => !before.includes(part));
  if (added.some((part) => SIGN_IN_PARTS.includes(part))) return 'sign-in';
  if (added.some((part) => CONSENT_PARTS.includes(part))) return 'no-text';
  const chars = units.reduce((sum, unit) => sum + unit.length, 0);
  if (chars >= WALL_CHARS) return null;
  const start = units.slice(0, WALL_UNITS).join('\n').toLowerCase();
  if (WALL_WORDS.some((words) => start.includes(words))) return 'no-text';
  if (hasLetters(units)) return null;
  return page.htmlChars - chars > MUCH_MARKUP || start.includes('loading') ? 'no-text' : null;
}

/** The labels of the host and the names of the path, without an ending such as `.aspx`. */
function addressParts(address: string): string[] {
  const { hostname, pathname } = new URL(address);
  const names = pathname.split('/').map((name) => name.split('.', 1)[0]);
  return [...hostname.split('.'), ...names].map((part) => part.toLowerCase());
}

function hasLetters(units: readonly string[]): boolean {
  let count = 0;
  for (const unit of units) for (const char of unit) if (isWordChar(char) && ++count === MIN_LETTERS) return true;
  return false;
}
