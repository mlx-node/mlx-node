// The parts the Work mocks share: the permission chip, the folder group of the list, the marks a slice may pass.
// Each is the app's own component with the props pages/chat.tsx and pages/chat/list-pane.tsx give it; the values are
// constants here, where the page computes them from live state.
import { conversations } from '@/data/portato-run';
import type { ConversationGroup } from '@dashboard/components/arc-x/conversation-list/conversation-list';
import { CHAT, fill } from '@dashboard/lib/chat-strings';
import type { PermissionMark } from '@dashboard/lib/chat-types';
import { PermissionModeChip } from '@dashboard/pages/chat/work/permission-mode';
import type { ReactNode } from 'react';

import { noop } from './still';

export const work = conversations.work;

/** The folder's name, as the list group and the folder chip show it. */
const FOLDER_NAME = 'todo-lib';

/** The mode chip at rest in Auto, nothing blocked, as the page passes it for an open Work conversation in Auto. */
export function permissionChip(place: 'composer' | 'header'): ReactNode {
  return (
    <PermissionModeChip
      place={place}
      mode="auto"
      block={{ chip: null, auto: null, bypass: null }}
      facts={{ folder: work.folder, userHooks: false, draft: false, openAllowOnce: 0, temp: null }}
      providers={null}
      pending={false}
      onSet={async () => false}
    />
  );
}

/** The list's folder group, open, with the one conversation of the run (list-pane.tsx builds it per folder). */
export function workGroups(): ConversationGroup[] {
  return [
    {
      key: work.folder,
      label: null,
      items: [
        {
          id: work.id,
          title: work.title,
          mode: 'work',
          updatedAt: work.updatedAt,
          folder: work.folder,
          state: 'idle',
          permissionMode: 'auto',
        },
      ],
      fold: {
        open: true,
        onToggle: noop,
        count: 1,
        live: null,
        name: FOLDER_NAME,
        hint: null,
        title: work.folder,
        action: { label: fill(CHAT.list.newIn, { folder: FOLDER_NAME }), onPress: noop },
      },
    },
  ];
}

/**
 * Only the "allowed" mark of the edit, for a slice of the transcript: the mode mark belongs to the first entry, which
 * a slice does not hold, and would draw its line on top.
 */
export function editMarks(): PermissionMark[] {
  return work.marks.filter((mark) => mark.kind === 'allowed' && mark.toolCallId === work.editCallId);
}

/** The edit call, so its card shows the diff open, as in the capture. */
export const askCalls: ReadonlySet<string> = new Set([work.editCallId]);
