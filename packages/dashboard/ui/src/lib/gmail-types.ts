/** Wire shapes of Gmail in Portato: the SPA's copy of `src/chat/gmail-account/types.ts`, pinned equal by type. */

export type GmailStatus =
  /** No Google client ID and secret in this build. */
  | 'unavailable'
  | 'not-connected'
  /** A browser sign-in for Connect is open. */
  | 'connecting'
  | 'connected'
  /** Google ended the sign-in (`invalid_grant`, or the Keychain item is gone): Gmail is off. */
  | 'access-ended'
  /** Connected, but the Keychain did not answer: Gmail is off until it does. The app retries on its own. */
  | 'keychain-error';

export type GmailSignInPurpose = 'connect' | 'allow-send';

export type GmailSignInOutcome =
  | 'connected'
  | 'send-allowed'
  /** The person did not allow access (`access_denied`, or no Gmail scope granted). */
  | 'refused'
  /** `admin_policy_enforced` / `org_internal`. */
  | 'blocked'
  | 'timed-out'
  | 'cancelled'
  /** Allow sending was finished with another Google account than the connected one. */
  | 'wrong-account'
  /** The Keychain did not take the sign-in. */
  | 'keychain'
  | 'failed';

export interface GmailSignIn {
  purpose: GmailSignInPurpose;
  /** The Google page the browser opens: what Copy link copies. */
  authUrl: string;
  /** Epoch ms. */
  startedAt: number;
  /** Epoch ms: the sign-in times out then (5 minutes). */
  expiresAt: number;
}

export interface GmailSignInEnd {
  purpose: GmailSignInPurpose;
  outcome: GmailSignInOutcome;
  /** Epoch ms. */
  at: number;
}

/** `GET /api/gmail`, and `gmail` of the Chat host state (pushed on every change). */
export interface GmailState {
  status: GmailStatus;
  /** The account (connected, keychain-error, access-ended); null when unknown. */
  email: string | null;
  /** The granted scopes include `gmail.readonly`. */
  canRead: boolean;
  /** The granted scopes include `gmail.send`; false is "read only". */
  canSend: boolean;
  /** Epoch ms of the last token Google gave; null before one. */
  checkedAt: number | null;
  useInChat: boolean;
  useInWork: boolean;
  /** Chat asks before each web search or page after it read mail (Settings and the web card's Always allow). */
  askBeforeWeb: boolean;
  /** The browser sign-in in progress (Connect, or Allow sending while connected); null when none. */
  signIn: GmailSignIn | null;
  /** How the last sign-in ended; null before any in this app run. */
  lastSignIn: GmailSignInEnd | null;
  /**
   * Disconnect turned Gmail off, but asking Google to end access, deleting the sign-in from the secret store, or
   * saving that could not finish yet. Portato tries again at start and on the next Disconnect or Connect.
   */
  cleanupPending: boolean;
  /**
   * How many Sends of this app run have ended (sent, refused or unknown). The page reads a conversation's draft
   * records again when it changes, so a card that read `sending` (after a reload) shows how the Send ended.
   */
  sendsEnded: number;
}

/** `POST /api/gmail/connect`, `/connect/open` and `/allow-send`. `opened`: the app opened the system browser itself. */
export interface GmailSignInReply {
  authUrl: string;
  opened: boolean;
  gmail: GmailState;
}

/** `PUT /api/gmail/switches`: each field optional, at least one. */
export interface GmailSwitchesInput {
  useInChat?: boolean;
  useInWork?: boolean;
  askBeforeWeb?: boolean;
}

/** The draft the user sends: the card's fields as the user left them. */
export interface GmailSendInput {
  to: string;
  cc?: string;
  subject: string;
  body: string;
  /** Reply in this thread: In-Reply-To and References come from its last message. */
  threadId?: string;
}

/**
 * What became of the `gmail_draft` call `toolCallId` of a conversation. A sent record keeps the fields exactly as the
 * send route got them; `cc`, `subject` and `body` are absent only when the conversation's file ran out of room and an
 * older record gave its text up (the card then shows the model's draft).
 */
export type GmailDraftRecord =
  | {
      state: 'sent';
      messageId: string;
      threadId: string;
      to: string;
      cc?: string;
      subject?: string;
      body?: string;
      at: number;
    }
  /**
   * Send was pressed and the request may have reached Gmail, but no answer said it was accepted (the reply was lost,
   * or the record of it could not be saved). It is never sent again on its own: the person checks in Gmail, then
   * marks it as not sent to edit and send it again.
   */
  | {
      state: 'unknown';
      to: string;
      cc?: string;
      subject?: string;
      body?: string;
      at: number;
    }
  /** Only in a reply: a Send of this draft is going on now. Never on disk. */
  | { state: 'sending'; at: number }
  | { state: 'discarded'; at: number };

/** `GET /api/gmail/conversations/:id/drafts`: by tool call id. */
export interface GmailDraftsResponse {
  drafts: Record<string, GmailDraftRecord>;
}

/** `POST …/drafts/:call/send` and `…/discard`. */
export interface GmailDraftReply {
  draft: GmailDraftRecord;
  gmail: GmailState;
}

/** `POST …/drafts/:call/not-sent`: the draft whose delivery was unknown is open to edit and send again. */
export interface GmailDraftReopenReply {
  gmail: GmailState;
}

/** The `reason` of a refused Send (`ApiError.reason`); the message is a fixed sentence. */
export type GmailSendFailure =
  | 'gmail-unavailable'
  | 'not-connected'
  | 'access-ended'
  | 'read-only'
  | 'already-sent'
  | 'discarded'
  | 'sending'
  /** A Discard of this draft is going on now. */
  | 'discarding'
  /** The draft's delivery is unknown: it is not sent or discarded until the person marks it as not sent. */
  | 'delivery-unknown'
  | 'bad-address'
  | 'refused'
  | 'rate-limited'
  | 'unreachable'
  | 'keychain-unavailable'
  /** The conversation holds the most draft records Portato keeps: a draft with no record is not sent or discarded. */
  | 'drafts-full'
  /** The conversation's records file is there but does not read: no draft of it is sent, discarded or opened again. */
  | 'drafts-unreadable';
