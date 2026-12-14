/**
 * The wire between the Control Panel's browser service and MAIN, which owns the agent tabs: one call per op over the
 * utility process's parentPort, answered by one reply, plus tab state events from MAIN. Ops name refs as numbers and
 * carry the origin a grant covered; replies carry raw page facts and the walk, which the Control Panel formats. The
 * desktop's readers pin their constants to these. No imports: MAIN and the Control Panel both use it.
 */

/** Same as the remote call id cap. */
export const AGENT_TAB_ID_MAX_CHARS = 128;
/** MAIN's budget for one op of each class. */
export const OP_BUDGET_MS = { open: 30_000, act: 20_000, look: 10_000, release: 2_000, close: 5_000 } as const;
/** The Control Panel's pending timer is the op budget plus this. */
export const PANEL_WAIT_EXTRA_MS = 5_000;
/** The broker's timer is the op budget plus this. */
export const BROKER_WAIT_EXTRA_MS = 10_000;
/** How long a call waits while the user has taken over the tab. */
export const TAKE_OVER_WAIT_MS = 10 * 60_000;
export const WALK_ITEMS_MAX = 3_000;
export const WALK_SECTIONS_MAX = 500;
export const READ_STEPS_MAX = 200_000;
/** The characters of one read's texts and link addresses together. */
export const READ_CHARS_MAX = 2_000_000;
/** Raw JPEG bytes. */
export const SHOT_MAX_BYTES = 1024 * 1024;
/** All strings of one reply together. */
export const REPLY_MAX_CHARS = 4_000_000;
/** Owners one Stop or close event names; MAIN names no more. */
export const EVENT_OWNERS_MAX = 256;

/** The keys an agent tab presses, as `browser_press` names them. */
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
export type BrowserKey = (typeof BROWSER_KEYS)[number];

/**
 * A ref's control as the model saw it: the role and name, unchanged, of the ref's `c` item in the newest text of its
 * tab and document whose shown part listed it (a result's list or an error's fresh list, after the byte cap, the page
 * and `find`), or as the newest shown `covered by` reason named it; for a call allowed on a card, the one the card
 * showed when it opened.
 */
export interface RefSeen {
  role: string;
  name: string;
}

export type AgentTabOp =
  | { kind: 'open'; url: string }
  | { kind: 'snapshot' }
  | { kind: 'read' }
  | { kind: 'screenshot' }
  | { kind: 'scroll'; direction: 'down' | 'up' }
  | { kind: 'back' }
  /**
   * `tab`: the agent tab the ref came from ({@link AgentTabAnswer.tab}), for a press the one its grant named; MAIN acts
   * on no other. `seen`: null when the host showed no item for the ref. Before the first input event MAIN builds the
   * ref's item as its walk does: null or another role or name answers `page-changed` with a fresh list, no input sent.
   */
  | { kind: 'click'; ref: number; origin: string; tab: number; seen: RefSeen | null }
  | {
      kind: 'type';
      ref: number;
      text: string;
      press: 'Enter' | 'Tab' | null;
      origin: string;
      tab: number;
      seen: RefSeen | null;
    }
  | { kind: 'press'; key: BrowserKey; origin: string; tab: number }
  /**
   * The request's owner waits (a paused run, which may run again): drop it from the tab; with no owners left the tab
   * goes idle and the highlight goes off. A stop MAIN holds for it stays.
   */
  | { kind: 'release' }
  /** The request's owner ended, or its session's key did: as `release`, and its stop goes too. */
  | { kind: 'end' }
  /** The session was deleted: close the tab and clear its data. */
  | { kind: 'close' };

export interface AgentTabRequest {
  /** The agent session id (the conversation id), at most {@link AGENT_TAB_ID_MAX_CHARS} characters. */
  conv: string;
  mode: 'chat' | 'work';
  /** The turn id of a turn or wake, or `run:<runId>`; at most 128 characters; `none` only for `close`. */
  owner: string;
  /**
   * The conversation's stop generation as the Control Panel knew it when the call was allowed (its grant minted).
   * MAIN raises its own on the agent bar's Stop and on the tab's close, and answers `stopped` to a call below it before
   * the call touches the tab; `release`, `end` and `close` run whatever theirs.
   */
  gen: number;
  op: AgentTabOp;
}

/** Visible, below or above the visible area. */
export type Pos = 'v' | 'b' | 'a';
export type WalkItem =
  | {
      t: 'c';
      ref: number;
      role: string;
      name: string;
      hint: string | null;
      states: string[];
      value: string | null;
      options: string[] | null;
      more: number;
      pos: Pos;
      sec: number;
    }
  | { t: 'h'; level: number; text: string; pos: Pos; sec: number }
  | { t: 'm'; role: 'alert' | 'status'; text: string; pos: Pos; sec: number }
  /** A frame the walk did not read. */
  | { t: 'f'; name: string; pos: Pos; sec: number };
export interface Walk {
  /** 16 hex characters, new for each document. */
  doc: string;
  /** CSS px. */
  vw: number;
  vh: number;
  /** The name of the modal the items are limited to. */
  modal: string | null;
  /** The page had more than {@link WALK_ITEMS_MAX} items. */
  cut: boolean;
  /** Section 0 means none and is never listed. */
  sections: { id: number; role: string; name: string | null }[];
  items: WalkItem[];
}

export type PageEvent =
  | { kind: 'alert' | 'confirm' | 'prompt'; text: string }
  | { kind: 'window'; url: string; opened: boolean }
  /** A form that posts to a new window: refused, its body never sent. */
  | { kind: 'form-window'; url: string }
  | { kind: 'download'; file: string }
  | { kind: 'file-picker' }
  | { kind: 'blocked'; url: string };
export interface PageFacts {
  url: string;
  title: string;
  loading: boolean;
  newDocument: boolean;
  urlChanged: boolean;
  titleChanged: boolean;
  target: { ref: number; role: string; name: string } | null;
  /** The option label a type picked. */
  picked: string | null;
  pressed: 'Enter' | 'Tab' | null;
  /** A back with no earlier page. */
  stayed: boolean;
  /** At most 8. */
  events: PageEvent[];
}

export type AgentTabErrorCode =
  | 'no-tab'
  | 'unknown-ref'
  | 'stale-ref'
  | 'not-clickable'
  | 'not-editable'
  | 'no-option'
  | 'blocked'
  | 'load-failed'
  | 'timeout'
  | 'user-control'
  | 'stopped'
  | 'hidden'
  | 'no-window'
  | 'page-changed'
  | 'failed'
  /**
   * The op's input went out, then a Take over or Stop came: it may have gone through and must not be sent again. The
   * page is the one the op started on, since the page may be the user's now; no reason, no list.
   */
  | 'sent-taken-over'
  | 'sent-stopped';

/** The elements whose start and end a read names: the ones its Markdown writes as blocks, breaks, code or cells. */
export const READ_TAGS = [
  'address',
  'article',
  'aside',
  'blockquote',
  'dd',
  'details',
  'dialog',
  'div',
  'dl',
  'dt',
  'figcaption',
  'figure',
  'h1',
  'h2',
  'h3',
  'h4',
  'h5',
  'h6',
  'header',
  'hgroup',
  'hr',
  'li',
  'main',
  'ol',
  'p',
  'pre',
  'section',
  'table',
  'tbody',
  'tfoot',
  'thead',
  'tr',
  'ul',
  'br',
  'code',
  'td',
  'th',
] as const;
export type ReadTag = (typeof READ_TAGS)[number];
/**
 * One step of MAIN's walk of the live page, in tree order: a shown text node's data as the DOM holds it, the start or
 * end of a {@link READ_TAGS} element, or the start or end of an HTML `a` with an `href`, its `href` as the isolated
 * world reads it (the address the tab goes to).
 */
export type ReadStep =
  | { t: 'text'; s: string }
  | { t: 'open'; tag: ReadTag }
  | { t: 'close'; tag: ReadTag }
  | { t: 'link'; href: string }
  | { t: 'unlink' };

/**
 * A read: MAIN's walk of the live page's main part (or its body) as {@link ReadStep}s. `cut`: the walk stopped at one
 * of its caps, or MAIN dropped steps to fit the reply, before the end of the part.
 */
export interface AgentTabRead {
  steps: ReadStep[];
  cut: boolean;
}

export type AgentTabReply =
  | {
      ok: true;
      page: PageFacts;
      walk: Walk | null;
      read: AgentTabRead | null;
      image: { data: string; width: number; height: number } | null;
    }
  | { ok: false; code: AgentTabErrorCode; reason: string | null; page: PageFacts | null; walk: Walk | null };

/**
 * MAIN's answer to one call: its reply, and whether MAIN holds the call's owner as an owner of the tab as it answers
 * (this call admitted it, an earlier one did, or a Stop caught its call waiting for the tab). The Control Panel takes
 * an owner for tab use only from `admitted`: a refusal before admission (no window, no tab, a stop generation, an
 * address the policy blocks) is not.
 */
export interface AgentTabAnswer {
  reply: AgentTabReply;
  admitted: boolean;
  /**
   * The agent tab the op ran on, so the refs of its walk are that tab's: a number MAIN gives each tab it opens and
   * never again in its life; null when the op ran on none. A walk always comes with one.
   */
  tab: number | null;
}

export type AgentTabState = 'driving' | 'user' | 'stopped' | 'idle';

/**
 * `stop`: the user pressed Stop in the agent bar; a `stopped` state alone can also come from an owner's end. `owners`
 * of a `stop` or `closed`: those it stopped, each an owner of the tab at that moment; the Control Panel stops each until
 * it ends, though it may have let it go meanwhile. Each event carries the conversation's stop generation at MAIN; a new
 * Control Panel gets a `state` event for each conversation MAIN raised it for.
 */
export type AgentTabEvent =
  | { conv: string; kind: 'state'; state: AgentTabState; gen: number }
  | { conv: string; kind: 'stop'; gen: number; owners: string[] }
  | { conv: string; kind: 'closed'; gen: number; owners: string[] };

/**
 * MAIN's agent tabs as the dashboard runtime sees them; only the desktop app has them. `call` resolves to null when no
 * answer of MAIN came (the call was not sent, or the Control Panel's own timer or close ended it): MAIN may have
 * admitted the owner with it or refused it, so it is never an answer.
 */
export type BrowserControl = {
  call(id: string, request: AgentTabRequest): Promise<AgentTabAnswer | null>;
  abort(id: string): void;
  onEvent(listener: (event: AgentTabEvent) => void): () => void;
};

/** The parentPort envelopes, with exact keys. */
export const BROWSER_CALL_TYPE = 'mlx-browser-call';
export const BROWSER_REPLY_TYPE = 'mlx-browser-reply';
export const BROWSER_EVENT_TYPE = 'mlx-browser-event';
export const BROWSER_ABORT_TYPE = 'mlx-browser-abort';

export interface BrowserCallEnvelope {
  type: typeof BROWSER_CALL_TYPE;
  id: string;
  request: AgentTabRequest;
}
export interface BrowserReplyEnvelope {
  type: typeof BROWSER_REPLY_TYPE;
  id: string;
  reply: AgentTabReply;
  admitted: boolean;
  tab: number | null;
}
export interface BrowserEventEnvelope {
  type: typeof BROWSER_EVENT_TYPE;
  event: AgentTabEvent;
}
export interface BrowserAbortEnvelope {
  type: typeof BROWSER_ABORT_TYPE;
  id: string;
}
