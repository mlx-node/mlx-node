// The parts the Work mocks share: the permission chip, the folder group of the list, the marks of the slice.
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
const FOLDER_NAME = 'woff-build';

/** The mode chip at rest in the run's mode (Bypass), nothing blocked, as the page passes it for an open conversation. */
export function permissionChip(place: 'composer' | 'header'): ReactNode {
  return (
    <PermissionModeChip
      place={place}
      mode={work.permissionMode}
      block={{ chip: null, auto: null, bypass: null }}
      facts={{ folder: work.folder, userHooks: false, draft: false, openAllowOnce: 0, temp: null, start: 'ask' }}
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
          permissionMode: work.permissionMode,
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
 * The "allowed" marks of the slice's calls: the rows say which mode allowed them. The open call's mark stays with the
 * open call: a mark whose call the thread does not hold draws a line of its own.
 */
export const sliceMarks: readonly PermissionMark[] = work.marks.filter(
  (mark) => mark.kind !== 'allowed' || mark.toolCallId !== work.open.id,
);

/** The open call's mark, for the picture that draws that call alone. */
export const openMarks: readonly PermissionMark[] = work.marks.filter(
  (mark) => mark.kind === 'allowed' && mark.toolCallId === work.open.id,
);

/** The call drawn open, its output under it (the app opens a row whose request waits, so the picture uses that). */
export const askCalls: ReadonlySet<string> = new Set([work.open.id]);
