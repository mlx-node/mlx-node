/**
 * A notice: one thing the person should know while they look elsewhere. The Control Panel process finds them
 * (`tracker.ts`) and MAIN decides which device tells the person (`packages/desktop/src/main/notices.ts`).
 * See docs/notifications.md.
 */

/**
 * What the notice is about. The first group waits for the person and the second one reports an end.
 * `stuck`: a goal or a workflow run paused, and only the person can go on with it.
 * `tell`: a message of Personal, which waits for the person or not.
 */
export type NoticeKind =
  | 'permission'
  | 'question'
  | 'plan'
  | 'form'
  | 'web'
  | 'browser'
  | 'login'
  | 'stuck'
  | 'done'
  | 'mail'
  | 'imessage'
  | 'goal'
  | 'failed'
  | 'picture'
  | 'download'
  | 'tell';

export interface Notice {
  /** New for each notice, a UUID. */
  id: string;
  /**
   * What it belongs to: a conversation id, {@link IMAGES_SUBJECT}, `download:<job id>`, {@link PERSONAL_SUBJECT}, or
   * `tell:<message id>`. A subject has one notice at most: a later one takes the place of the earlier one.
   */
  subject: string;
  kind: NoticeKind;
  /** Work stands still until the person acts, or a message of Personal asks something of them. */
  needsPerson: boolean;
  /** The conversation's mode; null for a subject that is no conversation. */
  mode: 'chat' | 'work' | null;
  /** The conversation's title, or fixed words. At most {@link NOTICE_TITLE_MAX} characters. */
  title: string;
  /**
   * Fixed words, at most with the name of a site or a server: never a command, a path or words of an answer. Only a
   * `tell` has words of the model: the text of its message.
   */
  body: string;
  /** Only a `tell` has it, and always: what a device says that shows no words of a message. */
  fixed?: string;
  /** Epoch ms. */
  at: number;
  /** How long the work ran that ended; null for a notice that needs the person. */
  tookMs: number | null;
  /** A paired device leads the conversation: the person is at that device. */
  fromPeer: boolean;
}

/** The subject of the Images page. */
export const IMAGES_SUBJECT = 'images';
/** The subject of a turn in the thread of Personal. */
export const PERSONAL_SUBJECT = 'personal';
/** Before the id of a message of Personal. */
export const TELL_PREFIX = 'tell:';
/** The messages of one night together. No message has the id `held`. */
export const TELLS_HELD_SUBJECT = `${TELL_PREFIX}held`;
export const NOTICE_TITLE_MAX = 120;
export const NOTICE_BODY_MAX = 200;
/** At most this many ids in each list of a {@link NoticeViewers}. */
export const NOTICE_VIEWERS_MAX = 32;

/** The conversations on a screen now: in this computer's window, and on paired devices. */
export interface NoticeViewers {
  local: string[];
  peer: string[];
}

/** What the Control Panel process tells MAIN about notices. */
export type NoticeEvent =
  | { op: 'show'; notice: Notice }
  /**
   * Answered, cancelled or opened: no device should show it any more. A `tell:` subject ends whatever its `id`: the
   * message can be older than this process, which then does not know the notice.
   */
  | { op: 'withdraw'; subject: string; id: string }
  | { op: 'viewers'; viewers: NoticeViewers };
