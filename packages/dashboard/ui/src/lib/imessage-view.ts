/** Pure view rules of iMessage in Portato: Settings row, composer Tools row, macOS permission steps, remote control. */

import { fill } from './chat-strings';
import type { ChatMode } from './chat-types';
import { IMESSAGE } from './imessage-strings';
import {
  IMESSAGE_TRIGGER_DEFAULT,
  type IMessagePermissionPane,
  type IMessagePermissions,
  type IMessagePermissionStatus,
  type IMessageRemoteControlConfig,
  type IMessageState,
  type IMessageSyncStats,
} from './imessage-types';

/** Where iMessage settings live: Settings, Integrations. */
export const IMESSAGE_SETTINGS_PATH = '/settings?section=integrations';

export type IMessageRowTone = 'quiet' | 'live' | 'warning' | 'error';

export interface IMessageRowLine {
  text: string;
  tone: IMessageRowTone;
}

export type IMessageRowDetails = 'none' | 'setup' | 'ready';

export interface IMessageRowModel {
  key: string;
  line: IMessageRowLine;
  badge?: string;
  needsAttention: boolean;
  canToggle: boolean;
  details: IMessageRowDetails;
}

export interface IMessageComposerRow {
  label: string;
  statusText: string;
  on: boolean;
  needsAttention: boolean;
  ready: boolean;
}

export type IMessagePermissionAction = 'open-settings' | 'prompt';

export interface IMessagePermissionStep {
  id: IMessagePermissionPane;
  title: string;
  status: IMessagePermissionStatus;
  required: boolean;
  primaryAction: IMessagePermissionAction;
  actionLabel: string;
  description: string;
  note: string | null;
}

function countLabel(n: number, one: string, many: string): string {
  return n === 1 ? one : fill(many, { n });
}

/** Short sync summary for the settings detail pane (`"12 chats · 340 messages · 85 contacts"`). */
export function imessageSyncSummary(sync: IMessageSyncStats): string {
  return fill(IMESSAGE.syncSummary, {
    chats: countLabel(sync.chatCount, IMESSAGE.syncOneChat, IMESSAGE.syncChats),
    messages: countLabel(sync.messageCount, IMESSAGE.syncOneMessage, IMESSAGE.syncMessages),
    contacts: countLabel(sync.contactCount, IMESSAGE.syncOneContact, IMESSAGE.syncContacts),
  });
}

/** True when iMessage is ready and enabled for the given composer mode. */
export function imessageOnForMode(state: IMessageState, mode: ChatMode): boolean {
  if (state.status !== 'ready') return false;
  if (mode === 'chat') return state.useInChat;
  return mode === 'work' ? state.useInWork : state.useInPersonal;
}

/** True when none of Chat, Work and Personal uses iMessage. */
export function imessageOff(state: IMessageState): boolean {
  return !state.useInChat && !state.useInWork && !state.useInPersonal;
}

/** True when Portato may read messages but not send them. While iMessage is off nothing checks that, so it is not said. */
export function imessageReadOnly(state: IMessageState): boolean {
  return state.status === 'ready' && state.permissions.checkedAt !== 0 && state.permissions.automation !== 'granted';
}

/** Pure model for the iMessage row in Settings › Integrations. */
export function imessageRowModel(
  state: IMessageState | null,
  loadFailed: boolean,
  checking: boolean,
): IMessageRowModel {
  if (state === null) {
    if (loadFailed && !checking) {
      return {
        key: 'load-failed',
        line: { text: IMESSAGE.loadError, tone: 'error' },
        badge: IMESSAGE.badgeError,
        needsAttention: true,
        canToggle: false,
        details: 'none',
      };
    }
    return {
      key: 'loading',
      line: { text: IMESSAGE.checking, tone: 'live' },
      needsAttention: false,
      canToggle: false,
      details: 'none',
    };
  }

  const checkingLine: IMessageRowLine = { text: IMESSAGE.checking, tone: 'live' };

  switch (state.status) {
    case 'unavailable':
      if (state.unavailableReason === 'no-messages-db') {
        return {
          key: 'no-messages-db',
          line: checking ? checkingLine : { text: IMESSAGE.statusNoMessagesDb, tone: 'quiet' },
          needsAttention: false,
          canToggle: false,
          details: 'none',
        };
      }
      return {
        key: 'unavailable',
        line: { text: IMESSAGE.statusUnavailableOs, tone: 'quiet' },
        needsAttention: false,
        canToggle: false,
        details: 'none',
      };

    case 'needs-permissions': {
      const text =
        state.permissions.fullDiskAccess !== 'granted' ? IMESSAGE.statusNeedsFullDisk : IMESSAGE.statusNeedsPermissions;
      return {
        key: 'needs-permissions',
        line: checking ? checkingLine : { text, tone: 'warning' },
        badge: IMESSAGE.badgeNeedsAccess,
        needsAttention: true,
        canToggle: true,
        details: 'setup',
      };
    }

    case 'error': {
      const errorText =
        state.sync.lastError !== null && state.sync.lastError.trim() !== ''
          ? fill(IMESSAGE.syncFailed, { error: state.sync.lastError })
          : IMESSAGE.statusError;
      return {
        key: 'error',
        line: checking ? checkingLine : { text: errorText, tone: 'error' },
        badge: IMESSAGE.badgeError,
        needsAttention: true,
        canToggle: true,
        details: state.permissions.fullDiskAccess === 'granted' ? 'ready' : 'setup',
      };
    }

    case 'ready': {
      const canSend = !imessageReadOnly(state);
      const off = imessageOff(state) && !state.remoteControl.enabled;
      const badge = off ? IMESSAGE.badgeOff : canSend ? IMESSAGE.badgeConnected : IMESSAGE.badgeReadOnly;
      let line: IMessageRowLine;
      if (checking) {
        line = checkingLine;
      } else if (off) {
        line = { text: IMESSAGE.statusOff, tone: 'quiet' };
      } else if (state.sync.chatCount > 0 || state.sync.messageCount > 0) {
        const counts = fill(IMESSAGE.syncRowSummary, {
          chats: countLabel(state.sync.chatCount, IMESSAGE.syncOneChat, IMESSAGE.syncChats),
          messages: countLabel(state.sync.messageCount, IMESSAGE.syncOneMessage, IMESSAGE.syncMessages),
        });
        line = { text: canSend ? counts : `${counts} · ${IMESSAGE.menuReadOnly}`, tone: 'quiet' };
      } else {
        line = { text: canSend ? IMESSAGE.statusReady : IMESSAGE.statusReadyReadOnly, tone: 'quiet' };
      }
      return {
        key: 'ready',
        line,
        badge,
        needsAttention: false,
        canToggle: true,
        details: 'ready',
      };
    }
  }
}

/** The iMessage row in the composer `+` Tools menu; returns null when iMessage is unavailable on this device. */
export function imessageComposerRow(state: IMessageState, mode: ChatMode): IMessageComposerRow | null {
  switch (state.status) {
    case 'unavailable':
      return null;
    case 'needs-permissions':
      return {
        label: IMESSAGE.row,
        statusText: IMESSAGE.endNeedsPermissions,
        on: false,
        needsAttention: true,
        ready: false,
      };
    case 'error':
      return {
        label: IMESSAGE.row,
        statusText: IMESSAGE.endError,
        on: false,
        needsAttention: true,
        ready: false,
      };
    case 'ready': {
      const on = imessageOnForMode(state, mode);
      return {
        label: IMESSAGE.row,
        statusText: on ? IMESSAGE.endOn : IMESSAGE.endOff,
        on,
        needsAttention: false,
        ready: true,
      };
    }
  }
}

/** Ordered 3-step macOS TCC permission checklist: Full Disk Access, Automation → Messages.app, and Contacts. */
export function imessagePermissionSteps(permissions: IMessagePermissions): IMessagePermissionStep[] {
  const automationPrompt = permissions.automation === 'not-determined';
  const contactsPrompt = permissions.contacts === 'not-determined';

  return [
    {
      id: 'full-disk-access',
      title: IMESSAGE.stepFullDiskTitle,
      status: permissions.fullDiskAccess,
      required: true,
      primaryAction: 'open-settings',
      actionLabel: IMESSAGE.openFullDisk,
      description: IMESSAGE.stepFullDiskText,
      note: permissions.fullDiskAccess === 'granted' ? null : IMESSAGE.stepFullDiskRestartNote,
    },
    {
      id: 'automation',
      title: IMESSAGE.stepAutomationTitle,
      status: permissions.automation,
      required: true,
      primaryAction: automationPrompt ? 'prompt' : 'open-settings',
      actionLabel: automationPrompt ? IMESSAGE.allowAutomation : IMESSAGE.openAutomation,
      description: IMESSAGE.stepAutomationText,
      note:
        permissions.automation !== 'granted' && !permissions.messagesAppRunning
          ? IMESSAGE.stepAutomationNotRunningNote
          : null,
    },
    {
      id: 'contacts',
      title: IMESSAGE.stepContactsTitle,
      status: permissions.contacts,
      required: false,
      primaryAction: contactsPrompt ? 'prompt' : 'open-settings',
      actionLabel: contactsPrompt ? IMESSAGE.allowContacts : IMESSAGE.openContacts,
      description: IMESSAGE.stepContactsText,
      note:
        permissions.contacts !== 'granted' && permissions.contactsViaAddressBook
          ? IMESSAGE.stepContactsFallbackNote
          : null,
    },
  ];
}

/** One-line summary of the remote control configuration for Settings headers and compact badges. */
export function imessageRemoteControlSummary(rc: IMessageRemoteControlConfig): string {
  if (!rc.enabled) return IMESSAGE.remoteSummaryOff;
  const prefix = rc.triggerPrefix.trim() || IMESSAGE_TRIGGER_DEFAULT;
  const target = rc.targetAgent === 'personal' ? IMESSAGE.remoteTargetPersonal : IMESSAGE.remoteTargetChat;
  const hasSelfChat = rc.selfChatGuid !== null && rc.selfChatGuid.trim() !== '';

  if (rc.mode === 'self-only') {
    return hasSelfChat ? fill(IMESSAGE.remoteSummarySelf, { prefix, target }) : IMESSAGE.remoteSummarySelfNoChat;
  }

  const count = rc.allowedHandles.length;
  if (count === 0) {
    return hasSelfChat
      ? fill(IMESSAGE.remoteSummaryAllowlistSelfOnly, { prefix, target })
      : IMESSAGE.remoteSummaryAllowlistEmpty;
  }
  if (count === 1) {
    return fill(IMESSAGE.remoteSummaryAllowlistOne, { prefix, target });
  }
  return fill(IMESSAGE.remoteSummaryAllowlist, { n: count, prefix, target });
}
