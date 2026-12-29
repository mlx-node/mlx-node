/**
 * One call of `mlx_github` from its arguments to the text of its result: the reads of `src/github/agent-read.ts`, then
 * the formatters, then the limits. The arguments are read here again: what the server checked in the agent's process
 * counts for nothing.
 */

import {
  localMinute,
  readChecks,
  readFound,
  readInbox,
  readItem,
  type GhAsk,
  type GhRefusal,
} from '../../github/agent-read.js';
import { isGithubTool, readArgs, SEARCH_ROWS_DEFAULT, type GithubArgs } from '../github/args.js';
import { RESULT_MAX_BYTES, RESULT_MAX_CHARS } from '../github/broker-wire.js';
import { readTarget } from '../github/names.js';
import {
  blockText,
  errorText,
  formatChecksText,
  formatInboxText,
  formatItemText,
  formatListText,
  refusalText,
  textLines,
  type GithubBlock,
  type GithubChecks,
  type GithubInbox,
  type GithubItem,
  type GithubList,
} from '../github/result-text.js';
import { capBytes, capChars } from '../web/normalize.js';

/**
 * A result text. `reads`: what must be noted before the text leaves the host: `private` when any row it was made from
 * is in a private or unknown repository, `text` for the rest, `nothing` for a fixed sentence of the app.
 */
export interface GithubAnswer {
  text: string;
  reads: 'private' | 'text' | 'nothing';
}

export interface AnswerDeps {
  ask: GhAsk;
  now: () => number;
}

const said = (text: string): GithubAnswer => ({ text, reads: 'nothing' });
const made = (text: string, hidden: boolean): GithubAnswer => ({ text, reads: hidden ? 'private' : 'text' });

function refused({ code, resetAt }: GhRefusal): GithubAnswer {
  if (code !== 'rate-limited' || resetAt === null) return said(errorText(code));
  const until = localMinute(resetAt).split('T').join(' ');
  return said(
    refusalText(
      code,
      `GitHub asks Portato to wait until ${until}. Tell the user. Do not call the GitHub tools again in this answer.`,
    ),
  );
}

function fits(text: string): boolean {
  return text.length <= RESULT_MAX_CHARS && Buffer.byteLength(text, 'utf8') <= RESULT_MAX_BYTES;
}

/** The text of a list that fits: `drop` takes one row away, and says false when there is none left. */
function fitted(write: () => string, drop: () => boolean): string {
  let text = write();
  while (!fits(text) && drop()) text = write();
  return text;
}

/** Of the inbox the notifications go first, down to these, then the longest part. */
const NOTIFICATIONS_KEPT = 10;

export function inboxText(inbox: GithubInbox): string {
  const kept: GithubInbox = {
    reviews: inbox.reviews && { ...inbox.reviews, rows: [...inbox.reviews.rows] },
    pulls: inbox.pulls && { ...inbox.pulls, rows: [...inbox.pulls.rows] },
    issues: inbox.issues && { ...inbox.issues, rows: [...inbox.issues.rows] },
    notifications: inbox.notifications && { ...inbox.notifications, rows: [...inbox.notifications.rows] },
  };
  return fitted(
    () => formatInboxText(kept),
    () => {
      const bell = kept.notifications?.rows ?? [];
      const lists = [bell, kept.issues?.rows ?? [], kept.pulls?.rows ?? [], kept.reviews?.rows ?? []];
      const longest = lists.reduce((a, b) => (b.length > a.length ? b : a));
      return (bell.length > NOTIFICATIONS_KEPT ? bell : longest).pop() !== undefined;
    },
  );
}

export function listText(list: GithubList): string {
  const rows = [...list.rows];
  return fitted(
    () => formatListText({ ...list, rows }),
    () => rows.pop() !== undefined,
  );
}

export function checksText(checks: GithubChecks): string {
  const rows = [...checks.rows];
  return fitted(
    () => formatChecksText({ ...checks, rows }),
    () => rows.pop() !== undefined,
  );
}

/** A text up to this long is never cut in two: it goes into the next part whole. */
const WHOLE_MAX = 2_000;
/** Less room than this at the end of a part stays empty. */
const PIECE_MIN = 200;
/** The two line breaks before a block. */
const BLOCK_GAP = 2;

/** The start of `text` that has at most `chars` characters and `bytes` bytes, up to a line or word end near its cut. */
function startOf(text: string, chars: number, bytes: number): string {
  const start = capBytes(capChars(text, chars), bytes);
  if (start.length === text.length) return start;
  const near = Math.floor(start.length * 0.8);
  const line = start.lastIndexOf('\n');
  const word = start.lastIndexOf(' ');
  return start.slice(0, line > near ? line : word > near ? word : start.length);
}

/** The blocks of an item in parts that each fit beside its head. A text cut by the end of a part goes on in the next. */
export function itemParts(item: GithubItem): GithubBlock[][] {
  const head = formatItemText({ ...item, part: 998, parts: 999, blocks: [] });
  const charsMax = RESULT_MAX_CHARS - head.length;
  const bytesMax = RESULT_MAX_BYTES - Buffer.byteLength(head, 'utf8');
  const parts: GithubBlock[][] = [[]];
  let chars = charsMax;
  let bytes = bytesMax;
  const put = (block: GithubBlock): boolean => {
    const text = blockText(block);
    const size = Buffer.byteLength(text, 'utf8') + BLOCK_GAP;
    if (text.length + BLOCK_GAP > chars || size > bytes) return false;
    parts[parts.length - 1]!.push(block);
    chars -= text.length + BLOCK_GAP;
    bytes -= size;
    return true;
  };
  const nextPart = (): void => {
    parts.push([]);
    chars = charsMax;
    bytes = bytesMax;
  };
  for (const whole of item.blocks) {
    let block: GithubBlock = { ...whole, text: textLines(whole.text) };
    while (!put(block)) {
      const first = blockText({ ...block, text: '' }).length + 1 + BLOCK_GAP;
      const room = Math.min(chars, bytes) - first;
      // An empty part always takes more than either: its head is never that long.
      if (block.text.length <= WHOLE_MAX || room < PIECE_MIN) {
        nextPart();
        continue;
      }
      const text = startOf(block.text, chars - first, bytes - first);
      put({ ...block, text: text.trimEnd() });
      block = { ...block, continued: true, text: textLines(block.text.slice(text.length).trimStart()) };
      if (block.text === '') break;
      nextPart();
    }
  }
  return parts;
}

function itemText(item: GithubItem, part: number): GithubAnswer {
  const parts = itemParts(item);
  const blocks = parts[part - 1];
  if (blocks === undefined) {
    const count = parts.length === 1 ? 'There is only 1 part' : `There are only ${String(parts.length)} parts`;
    return said(refusalText('bad-request', `${count}. Do not ask for a later one.`));
  }
  return made(formatItemText({ ...item, part, parts: parts.length, blocks }), item.private);
}

export async function answerCall(
  { ask, now }: AnswerDeps,
  tool: string,
  given: GithubArgs,
  signal: AbortSignal,
): Promise<GithubAnswer> {
  if (!isGithubTool(tool)) return said(refusalText('bad-request', 'There is no tool with that name.'));
  const read = readArgs(tool, given);
  if (!read.ok) return said(refusalText('bad-request', read.sentence));
  const { args } = read;
  switch (tool) {
    case 'github_inbox': {
      const inbox = await readInbox(ask, typeof args.days === 'number' ? args.days : null, now(), signal);
      return inbox.ok ? made(inboxText(inbox.value), inbox.hidden) : refused(inbox);
    }
    case 'github_search': {
      const query = String(args.query);
      const repo = typeof args.repo === 'string' ? args.repo : null;
      const max = typeof args.max === 'number' ? args.max : SEARCH_ROWS_DEFAULT;
      const found = await readFound(ask, { query, repo, max }, signal);
      return found.ok ? made(listText({ ...found.value, query, repo }), found.hidden) : refused(found);
    }
    case 'github_read': {
      const target = readTarget(String(args.ref));
      if (target === null || typeof target === 'string' || target.kind !== 'item') return said(errorText('not-found'));
      const item = await readItem(ask, target, signal);
      return item.ok ? itemText(item.value, typeof args.part === 'number' ? args.part : 1) : refused(item);
    }
    case 'github_checks': {
      const target = readTarget(String(args.target));
      if (target === null || typeof target === 'string') return said(errorText('not-found'));
      const checks = await readChecks(ask, target, signal);
      if (!checks.ok) return refused(checks);
      if ('wrong' in checks.value) return said(refusalText('not-found', checks.value.wrong));
      return made(checksText(checks.value), checks.hidden);
    }
  }
}
