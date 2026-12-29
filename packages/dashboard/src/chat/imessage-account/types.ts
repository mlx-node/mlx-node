/**
 * Wire types for Portato's macOS iMessage integration (`GET /api/imessage`, `ChatHostState.imessage`,
 * draft confirmation routes, and remote-control settings).
 *
 * Zero Node imports: mirrored to `packages/dashboard/ui/src/lib/imessage-types.ts` and pinned equal in
 * `packages/dashboard/__test__/chat-store.test.ts`.
 */

export const IMESSAGE_ALLOWED_HANDLES_MAX = 32;
export const IMESSAGE_DEBOUNCE_MIN_MS = 1_500;
export const IMESSAGE_DEBOUNCE_MAX_MS = 3_000;
export const IMESSAGE_DEBOUNCE_DEFAULT_MS = 2_000;
export const IMESSAGE_TRIGGER_DEFAULT = '/ai';

export type IMessageStatus = 'unavailable' | 'needs-permissions' | 'ready' | 'error';

export type IMessageUnavailableReason = 'not-macos' | 'no-messages-db' | null;

export type IMessagePermissionStatus = 'granted' | 'denied' | 'not-determined' | 'unavailable';

export type IMessagePermissionPane = 'full-disk-access' | 'automation' | 'contacts';

export interface IMessagePermissions {
  fullDiskAccess: IMessagePermissionStatus;
  automation: IMessagePermissionStatus;
  contacts: IMessagePermissionStatus;
  /** True when Messages.app was running during the last Automation TCC check. */
  messagesAppRunning: boolean;
  /** True when AddressBook SQLite databases can be read via Full Disk Access as a contact-name fallback. */
  contactsViaAddressBook: boolean;
  /** Epoch ms of the last Automation check, or 0 while Messages was never asked. Full Disk Access alone never sets it. */
  checkedAt: number;
}

export type IMessageRemoteControlMode = 'self-only' | 'allowlist';

export type IMessageRemoteControlTarget = 'chat' | 'personal';

export interface IMessageRemoteControlConfig {
  enabled: boolean;
  mode: IMessageRemoteControlMode;
  selfChatGuid: string | null;
  allowedHandles: string[];
  triggerPrefix: string;
  debounceMs: number;
  targetAgent: IMessageRemoteControlTarget;
}

export interface IMessageSyncStats {
  chatCount: number;
  messageCount: number;
  contactCount: number;
  lastRowId: number;
  lastSyncAt: number | null;
  watching: boolean;
  lastError: string | null;
}

export interface IMessageDetectedSelfChat {
  guid: string;
  displayName: string;
  handle: string;
}

export interface IMessageState {
  status: IMessageStatus;
  unavailableReason: IMessageUnavailableReason;
  permissions: IMessagePermissions;
  useInChat: boolean;
  useInWork: boolean;
  useInPersonal: boolean;
  askBeforeWeb: boolean;
  sync: IMessageSyncStats;
  remoteControl: IMessageRemoteControlConfig;
  detectedSelfChats: IMessageDetectedSelfChat[];
  /** Monotonic counter bumped whenever an in-flight iMessage draft send settles (triggers thread draft refetch). */
  sendsEnded: number;
}

export interface IMessageSwitchesInput {
  useInChat?: boolean;
  useInWork?: boolean;
  useInPersonal?: boolean;
  askBeforeWeb?: boolean;
}

export interface IMessageRemoteControlInput {
  enabled?: boolean;
  mode?: IMessageRemoteControlMode;
  selfChatGuid?: string | null;
  allowedHandles?: string[];
  triggerPrefix?: string;
  debounceMs?: number;
  targetAgent?: IMessageRemoteControlTarget;
}

export interface IMessagePermissionOpenInput {
  pane: IMessagePermissionPane;
}

export interface IMessagePermissionPromptInput {
  permission: 'automation' | 'contacts';
}

export interface IMessageSendInput {
  /** Original target (chat GUID or recipient handle) passed to send_message. */
  target: string;
  /** Resolved chat.guid when targeting an existing 1:1 or group chat. */
  chatGuid?: string | null;
  /** Resolved recipient handle when targeting a 1:1 participant (new chat fallback). */
  handle?: string | null;
  /** Resolved display name shown on the confirmation card. */
  displayName?: string | null;
  /** Message body text (may be empty if sending an attachment only). */
  text: string;
  /** Optional absolute file path to stage and send as an attachment. */
  attachmentPath?: string | null;
}

export type IMessageDraftRecord =
  | {
      state: 'sent';
      target: string;
      chatGuid: string | null;
      handle: string | null;
      displayName: string | null;
      text: string;
      attachmentPath: string | null;
      at: number;
    }
  | {
      state: 'unknown';
      target: string;
      chatGuid: string | null;
      handle: string | null;
      displayName: string | null;
      text: string;
      attachmentPath: string | null;
      at: number;
    }
  | { state: 'sending'; at: number }
  | { state: 'discarded'; at: number };

export interface IMessageDraftsResponse {
  drafts: Record<string, IMessageDraftRecord>;
}

export interface IMessageDraftReply {
  draft: IMessageDraftRecord;
  imessage: IMessageState;
}

export interface IMessageDraftReopenReply {
  imessage: IMessageState;
}

export const IMESSAGE_SEND_FAILURES = [
  'unavailable',
  'no-automation',
  'not-found',
  'bad-target',
  'empty-message',
  'bad-attachment',
  'rate-limited',
  'send-failed',
  'already-sent',
  'already-discarded',
  'in-flight',
  'needs-check',
  'drafts-full',
  'drafts-unreadable',
] as const;

export type IMessageSendFailure = (typeof IMESSAGE_SEND_FAILURES)[number];

export interface IMessageChatParticipant {
  handle: string;
  displayName: string | null;
}

export interface IMessageChatSummary {
  guid: string;
  identifier: string;
  displayName: string;
  service: string;
  isGroup: boolean;
  isSelfChat: boolean;
  participants: IMessageChatParticipant[];
  lastMessageAt: number;
  lastMessagePreview: string;
  messageCount: number;
}

export interface IMessageAttachmentInfo {
  guid: string;
  filename: string | null;
  resolvedPath: string | null;
  transferName: string | null;
  mimeType: string | null;
  uti: string | null;
  totalBytes: number;
  isSticker: boolean;
  kind: 'image' | 'audio' | 'video' | 'document' | 'other';
}

export interface IMessageMirroredMessage {
  rowid: number;
  guid: string;
  chatGuid: string;
  senderHandle: string;
  senderName: string | null;
  isFromMe: boolean;
  dateMs: number;
  text: string;
  isEdited: boolean;
  isRetracted: boolean;
  threadOriginatorGuid: string | null;
  service: string;
  attachments: IMessageAttachmentInfo[];
}
