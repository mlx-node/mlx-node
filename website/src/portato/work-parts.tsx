// The parts the Work mocks share: the permission chip, the folder group of the list, the marks of the slice.
// Each is the app's own component with the props pages/chat.tsx and pages/chat/list-pane.tsx give it; the values are
// constants here, where the page computes them from live state.
import { conversations } from '@/data/portato-run';
import type { ConversationGroup } from '@dashboard/components/arc-x/conversation-list/conversation-list';
import { CHAT, fill } from '@dashboard/lib/chat-strings';
import type { PermissionInteraction, PermissionMark, PermissionMode } from '@dashboard/lib/chat-types';
import type { TranscriptEntry } from '@dashboard/lib/types';
import { PermissionModeChip } from '@dashboard/pages/chat/work/permission-mode';
import type { ReactNode } from 'react';

import { noop } from './still';

export const work = conversations.work;

/** The folder's name, as the list group and the folder chip show it. */
const FOLDER_NAME = 'woff-build';

/** The mode chip at rest, nothing blocked, as the page passes it for an open conversation. The run's mode is Bypass. */
export function permissionChip(place: 'composer' | 'header', mode: PermissionMode = work.permissionMode): ReactNode {
  return (
    <PermissionModeChip
      place={place}
      mode={mode}
      block={{ chip: null, auto: null, bypass: null }}
      facts={{ folder: work.folder, userHooks: false, draft: false, openAllowOnce: 0, temp: null, start: 'ask' }}
      pending={false}
      onSet={async () => false}
    />
  );
}

/** The list's folder group, open, with the one conversation of the run (list-pane.tsx builds it per folder). */
export function workGroups(state: 'idle' | 'waiting', mode: 'ask' | 'bypass'): ConversationGroup[] {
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
          state,
          ...(mode === 'ask' ? {} : { permissionMode: mode }),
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

/** The open call's mark, for the picture that draws that call alone. */
export const openMarks: readonly PermissionMark[] = work.marks.filter(
  (mark) => mark.kind === 'allowed' && mark.toolCallId === work.open.id,
);

/** The call drawn open, its output under it (the app opens a row whose request waits, so the picture uses that). */
export const askCalls: ReadonlySet<string> = new Set([work.open.id]);

type ToolEntry = Extract<TranscriptEntry, { kind: 'tool' }>;

/** A command row's own command, as the agent sent it. */
export function commandOf(entry: ToolEntry): string {
  const { command } = JSON.parse(entry.input ?? '{}') as { command?: string };
  return command ?? '';
}

const MERGE = work.entries.findIndex((entry) => entry.kind === 'tool' && commandOf(entry).includes('gh pr merge'));
const merged = work.entries[MERGE];
if (merged?.kind !== 'tool') throw new Error('the recorded Work run holds no merge command');

/** The run up to its merge command, which waits for an answer. */
export const waitingEntries: readonly TranscriptEntry[] = [
  ...work.entries.slice(0, MERGE),
  { ...merged, status: 'pending', endTs: undefined },
];

/** The request Ask opens for that command, with the options the agent offers for a command. */
export const mergeAsk: PermissionInteraction = {
  id: 'ask-merge',
  kind: 'permission',
  toolCallId: merged.id,
  openedAt: merged.ts,
  toolName: merged.name,
  access: 'bash',
  title: merged.title ?? '',
  input: merged.input ?? '',
  command: commandOf(merged),
  path: null,
  resolvedPath: null,
  flags: [],
  options: [
    { optionId: 'always-allow', kind: 'allow_always', name: "Yes, and don't ask again for bash commands" },
    { optionId: 'allow-once', kind: 'allow_once', name: 'Yes, proceed' },
    { optionId: 'reject-once', kind: 'reject_once', name: 'No, and tell the agent what to do differently' },
  ],
};
