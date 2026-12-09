/**
 * The numbers MAIN's agent tabs live by. The first group is the wire contract with the Control Panel and must equal
 * `dashboard/src/chat/browser/main-wire.ts` (a test pins them); MAIN does not import that file at run time.
 */

import type { AgentTabOp, AgentTabRequest } from '@mlx-node/dashboard';

/** The role and name of a ref's item in the list the model was shown, exactly as the walk wrote them. */
export interface SeenItem {
  role: string;
  name: string;
}
/**
 * The ops as MAIN reads them: a click and a type carry `seen`, the item the model was shown for their ref, or null
 * when it was shown none (main-wire.ts gains the same field with the Control Panel's half).
 */
export type TabOp =
  | Exclude<AgentTabOp, { kind: 'click' | 'type' }>
  | (Extract<AgentTabOp, { kind: 'click' | 'type' }> & { seen: SeenItem | null });
export interface TabRequest extends Omit<AgentTabRequest, 'op'> {
  op: TabOp;
}
/** A list item's role word and its name as the page agent writes them: the name cut at 200 characters. */
export const ITEM_ROLE_MAX_CHARS = 32;
export const ITEM_NAME_MAX_CHARS = 200;

export const AGENT_TAB_ID_MAX_CHARS = 128;
export const OP_BUDGET_MS = { open: 30_000, act: 20_000, look: 10_000, release: 2_000 } as const;
export const WALK_ITEMS_MAX = 3_000;
export const WALK_SECTIONS_MAX = 500;
export const READ_STEPS_MAX = 200_000;
/** The characters of one read's texts and link addresses together. */
export const READ_CHARS_MAX = 2_000_000;
/** Raw JPEG bytes. */
export const SHOT_MAX_BYTES = 1024 * 1024;
/** All strings of one reply together. */
export const REPLY_MAX_CHARS = 4_000_000;
/** Owners one Stop or close event names. */
export const EVENT_OWNERS_MAX = 256;
export const BROWSER_KEYS = [
  'Enter',
  'Escape',
  'Tab',
  'Shift+Tab',
  'ArrowDown',
  'ArrowUp',
  'ArrowLeft',
  'ArrowRight',
  'PageDown',
  'PageUp',
  'Home',
  'End',
  'Backspace',
  'Space',
] as const;

/** MAIN's budget for one op; the Control Panel waits this plus its own margin. */
export function opBudgetMs(op: AgentTabOp): number {
  switch (op.kind) {
    case 'open':
      return OP_BUDGET_MS.open;
    case 'snapshot':
    case 'read':
    case 'screenshot':
      return OP_BUDGET_MS.look;
    case 'release':
    case 'end':
    case 'close':
      return OP_BUDGET_MS.release;
    default:
      return OP_BUDGET_MS.act;
  }
}

/** Agent tabs at once; past it the least recently used idle or stopped one closes. */
export const AGENT_TABS_MAX = 4;
/** From the `open` message to the SPA until the guest attaches. */
export const ATTACH_WAIT_MS = 10_000;
/** Every CDP command, and `Runtime.evaluate`'s own `timeout`. */
export const CDP_COMMAND_MS = 2_000;
/** A capture that has not come back by then is of a covered or hidden tab. */
export const CAPTURE_WAIT_MS = 2_000;
/** A load past this goes on, and the list says `state: loading`. */
export const LOAD_WAIT_MS = 15_000;
/** After an act: how long a navigation may take to start. */
export const NAVIGATION_START_MS = 300;
/** After an act on the same page: no DOM change for this long, or the cap. */
export const QUIET_MS = 300;
export const QUIET_CAP_MS = 3_000;
/** The whole settle when the user took over after the input went in. */
export const HURRIED_SETTLE_MS = 1_000;
/** The highlight shows this long before the act, and goes off this long after it. */
export const HIGHLIGHT_BEFORE_MS = 150;
export const HIGHLIGHT_AFTER_MS = 600;
/**
 * Chromium's caps on a page's address and title (`kMaxURLChars`, `kMaxTitleChars`): the guest's `getURL` and `getTitle`
 * keep to them, while the page's own `location.href` and `document.title` can be longer.
 */
export const URL_MAX_CHARS = 2 * 1024 * 1024;
export const TITLE_MAX_CHARS = 4_096;
/** Elements one walk visits at most. */
export const WALK_VISIT_MAX = 60_000;
/** Elements one read visits at most. */
export const READ_VISIT_MAX = 120_000;
/** How long one read walks before it stops, cut: well under {@link CDP_COMMAND_MS}, its evaluation's own cap. */
export const READ_WALK_MS = 1_200;
/**
 * The characters of one walk's strings. The rest of {@link REPLY_MAX_CHARS} is for the facts beside it: a URL (Chromium
 * gives up to 2 MiB), a title (up to 4,096), eight events, a target, a pick and a reason.
 */
export const WALK_MAX_CHARS = REPLY_MAX_CHARS - 2_200_000;
/** How long the SPA has to answer a focus request before the key goes as page events. */
export const FOCUS_ANSWER_MS = 500;
/** A `key-blocked` notice at most this often. */
export const KEY_NOTICE_GAP_MS = 1_000;
export const PAGE_EVENTS_MAX = 8;
/** Longer URLs in a notice are cut and end with `…`. */
export const NOTICE_URL_MAX_CHARS = 2_048;
export const ACTION_TARGET_MAX_CHARS = 200;
export const FOCUS_ID_MAX_CHARS = 64;
export const SHOT_WIDTH_MAX = 1_280;
export const SHOT_QUALITY = 70;
export const SHOT_RETRY_QUALITY = 50;
/** The name of the isolated world the page agent lives in. */
export const AGENT_WORLD = 'mlx-agent';
