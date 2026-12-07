import { conversations } from '@/data/portato-run';
import { InteractionPresence } from '@dashboard/components/arc-x/interaction-card/interaction-card';
import { ChatThread } from '@dashboard/components/chat-thread';
import type { PermissionInteraction, PermissionMark, PermissionMode } from '@dashboard/lib/chat-types';
import type { TranscriptEntry } from '@dashboard/lib/types';
import { PermissionCard } from '@dashboard/pages/chat/work/permission';
import type { ReactNode } from 'react';

import { diffEdits } from '../../../packages/dashboard/src/agent-sessions/line-diff';
import { Fit } from './Fit';
import styles from './ModeExamples.module.css';
import { EXAMPLE_ATTRIBUTE, EXAMPLES_ATTRIBUTE } from './permission-modes';
import { PortatoScope } from './PortatoScope';
import { never } from './still';

const FOLDER = conversations.work.folder;
/** A one-line edit of the project's CI workflow: a longer job timeout. */
const PATH = '.github/workflows/CI.yml';
const OLD = '    timeout-minutes: 20';
const NEW = '    timeout-minutes: 30';
/** The lines around the match in the new file, as the agent's result names them. */
const BEFORE = '  build:\n    name: Build\n    runs-on: macos-latest\n';
const AFTER = '    steps:\n      - uses: actions/checkout@v6\n      - uses: actions/setup-node@v6\n';
const LINE = 14;

const ID = 'toolu_mode_example';
const AT = conversations.work.open.ts;
const EDIT_MS = 41;
const INPUT = JSON.stringify({ variant: 'SearchReplace', file_path: PATH, old_string: OLD, new_string: NEW }, null, 2);
const TITLE = `Edit \`${PATH}\``;

const asked = { path: PATH, oldText: OLD, newText: NEW, line: null, create: false };

/** The edit while it waits for an answer: the asked-for change, not applied yet. */
const PENDING: Extract<TranscriptEntry, { kind: 'tool' }> = {
  kind: 'tool',
  ts: AT,
  id: ID,
  name: 'search_replace',
  title: TITLE,
  status: 'pending',
  input: INPUT,
  edits: diffEdits([{ ...asked, details: null }]),
};

/** The edit after it ran: the change as made, with the file's lines around it. */
const DONE: Extract<TranscriptEntry, { kind: 'tool' }> = {
  ...PENDING,
  status: 'completed',
  endTs: AT + EDIT_MS,
  edits: diffEdits([
    {
      ...asked,
      details: [{ oldString: OLD, newString: NEW, line: LINE, before: BEFORE, after: AFTER, prefix: '' }],
    },
  ]),
};

/** The card the agent's request opens in Ask, with the options the agent offers for an edit. */
const CARD: PermissionInteraction = {
  id: 'ask-mode-example',
  kind: 'permission',
  toolCallId: ID,
  openedAt: AT,
  toolName: 'search_replace',
  access: 'edit',
  title: TITLE,
  input: INPUT,
  command: null,
  path: PATH,
  resolvedPath: null,
  flags: [],
  options: [
    { optionId: 'allow-edits-session', kind: 'allow_always', name: 'Yes, allow all edits this session' },
    { optionId: 'allow-once', kind: 'allow_once', name: 'Yes' },
    { optionId: 'reject-once', kind: 'reject_once', name: 'No' },
  ],
};

/** Opens the row, as the app opens the row of a call whose request waits: its diff shows. */
const OPEN = new Set([ID]);

function allowed(mode: 'auto' | 'bypass'): PermissionMark[] {
  return [{ kind: 'allowed', at: AT, mode, toolCallId: ID, access: 'edit', card: null }];
}

/** The sheet's smallest good width: the card's three buttons sit on one row from here. */
const MIN = 440;
/** The widest: the app's message column (42.5rem) and the sheet's padding. */
const MAX = 704;

function Sheet({ children }: { children: ReactNode }) {
  return (
    <Fit min={MIN} max={MAX}>
      <PortatoScope sheet>{children}</PortatoScope>
    </Fit>
  );
}

const EXAMPLES: Record<PermissionMode, { label: string; picture: ReactNode }> = {
  ask: {
    label:
      'Portato in Ask: the agent asks to edit .github/workflows/CI.yml in the Work folder. The row shows the change as a diff, not applied yet, and the card under it asks "Change this file?" with Deny, Allow once and Allow all edits in this conversation.',
    picture: (
      <ChatThread
        mode="work"
        entries={[PENDING]}
        turns={[]}
        turn={{ turnId: 'mode-example', phase: 'running', startedAt: AT, wait: null }}
        asOfMs={AT + 1200}
        lastEnd={null}
        folder={FOLDER}
        asking
        askCalls={OPEN}
        card={
          <InteractionPresence>
            <PermissionCard
              key={CARD.id}
              interaction={CARD}
              permissionMode="ask"
              folder={FOLDER}
              temp={null}
              position={{ index: 1, count: 1 }}
              composerRef={{ current: null }}
              onAnswer={never}
            />
          </InteractionPresence>
        }
      />
    ),
  },
  auto: {
    label:
      'Portato in Auto: the same edit of .github/workflows/CI.yml ran without a card. Its row reads "Edited", "Allowed by auto" and the change as a diff.',
    picture: (
      <ChatThread
        mode="work"
        entries={[DONE]}
        turns={[]}
        turn={null}
        lastEnd={null}
        folder={FOLDER}
        marks={allowed('auto')}
        askCalls={OPEN}
      />
    ),
  },
  bypass: {
    label:
      'Portato in Bypass: the same edit of .github/workflows/CI.yml ran without a card. Its row reads "Edited", "Allowed by bypass" and the change as a diff.',
    picture: (
      <ChatThread
        mode="work"
        entries={[DONE]}
        turns={[]}
        turn={null}
        lastEnd={null}
        folder={FOLDER}
        marks={allowed('bypass')}
        askCalls={OPEN}
      />
    ),
  },
};

/**
 * One file edit the agent asks for, inside the Work folder, as each permission mode meets it, drawn by the app's own
 * thread and card. The server HTML holds all three; Auto and Bypass are hidden until the mode picker island shows
 * them, so a page without JavaScript shows Ask.
 */
export function ModeExamples() {
  return (
    <figure className={styles.figure}>
      <div className={styles.examples} {...{ [EXAMPLES_ATTRIBUTE]: '' }}>
        {(Object.keys(EXAMPLES) as PermissionMode[]).map((mode) => (
          <div
            key={mode}
            className={styles.example}
            role="img"
            aria-label={EXAMPLES[mode].label}
            hidden={mode !== 'ask'}
            {...{ [EXAMPLE_ATTRIBUTE]: mode }}
          >
            <Sheet>{EXAMPLES[mode].picture}</Sheet>
          </div>
        ))}
      </div>
      <figcaption className={styles.caption}>
        The same edit in each mode. Portato&apos;s own interface with example data.
      </figcaption>
    </figure>
  );
}
