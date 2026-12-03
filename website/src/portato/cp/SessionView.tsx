// A session page on its Activity tab, put together as pages/session-detail.tsx puts it: the header, the facts panel
// and the tab strip, then the app's whole Activity part. That page itself imports the transcript (markdown, the code
// highlighter, the PDF viewer) and the session dialogs, so it is not drawn whole. One part is left out: the app draws
// `SessionActions` (a "more" menu, from components/session-dialogs) between "Open in Chat" and Refresh, so the frame
// has one button fewer. check-portato-mock compares the shared labels of the two files and counts the app's facts.
import { ButtonLink } from '@dashboard/components/arc-x/button-link/button-link';
import { IconButton } from '@dashboard/components/arc-x/icon-button/icon-button';
import { KeyValue, type KeyValueItem } from '@dashboard/components/arc-x/key-value/key-value';
import { ModelBadge } from '@dashboard/components/arc-x/model-badge/model-badge';
import { Panel } from '@dashboard/components/arc-x/panel/panel';
import { PathText } from '@dashboard/components/arc-x/path-text/path-text';
import { Badge } from '@dashboard/components/arc/badge/badge';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '@dashboard/components/arc/tabs/tabs';
import { CHAT } from '@dashboard/lib/chat-strings';
import { formatNumber, formatRelativeTime } from '@dashboard/lib/format';
import {
  AGENT_MESSAGES,
  AGENT_MESSAGES_TIP,
  groupTurns,
  isoMs,
  sessionTitle,
  TRANSCRIPT_ROWS_TIP,
} from '@dashboard/lib/sessions';
import type { SessionDetailResponse } from '@dashboard/lib/types';
import { Activity } from '@dashboard/pages/session-detail/activity';
import { Page, PageHeader } from '@dashboard/shell/page';
import { GitBranch, RefreshCw } from 'lucide-react';
import { useState } from 'react';

import { cp } from './answers';

const noop = (): void => {};
const data = cp.session as unknown as SessionDetailResponse;
const groups = groupTurns(data.transcript, data.turns);
/** DIRECTORY_CHARS of the app's page. */
const DIRECTORY_CHARS = 17;
const CRUMBS = [{ label: 'Sessions', to: '/sessions' }];

/** The app's `facts()` for this session: a Work conversation in its git root, one model, one remote, a title. */
function facts(): KeyValueItem[] {
  const session = data.session;
  return [
    {
      key: 'cwd',
      label: 'Directory',
      value: <PathText path={session.cwd} maxChars={DIRECTORY_CHARS} />,
      mono: true,
      copy: session.cwd,
    },
    {
      key: 'branch',
      label: 'Branch',
      value: (
        <span className="inline-flex min-w-0 items-center gap-1">
          <GitBranch size={12} aria-hidden="true" className="shrink-0" />
          <span className="truncate">{session.branch}</span>
        </span>
      ),
      mono: true,
    },
    {
      key: 'models',
      label: 'Models',
      value: (
        <span className="flex min-w-0 flex-wrap gap-1">
          <ModelBadge name={session.model!} size="sm" maxChars={24} />
        </span>
      ),
    },
    {
      key: 'created',
      label: 'Created',
      value: <span title={session.createdAt}>{formatRelativeTime(isoMs(session.createdAt))}</span>,
    },
    {
      key: 'last',
      label: 'Last active',
      value: <span title={session.lastActiveAt}>{formatRelativeTime(isoMs(session.lastActiveAt))}</span>,
    },
    {
      key: 'messages',
      label: AGENT_MESSAGES,
      labelTip: AGENT_MESSAGES_TIP,
      value: formatNumber(session.messageCount),
      numeric: true,
    },
    {
      key: 'commit',
      label: 'Commit',
      value: session.headCommit!.slice(0, 7),
      mono: true,
      copy: session.headCommit!,
    },
    {
      key: 'remotes',
      label: 'Remotes',
      value: <span title={session.remotes.join('\n')}>{session.remotes[0]}</span>,
      mono: true,
    },
    { key: 'mode', label: CHAT.mode, value: CHAT.modeWork },
    { key: 'reasoning', label: 'Reasoning', value: session.reasoningEffort },
  ];
}

export function SessionView({ turn }: { turn: number }) {
  const session = data.session;
  // The app keeps the turn in the route's `?turn=`; here the frame's router never changes the query, so it lives here.
  const [selected, setSelected] = useState(turn);
  return (
    <Page>
      <PageHeader
        title={sessionTitle(session)}
        crumbs={CRUMBS}
        meta={
          <Badge size="sm" outline>
            {CHAT.modeWork}
          </Badge>
        }
        actions={
          <>
            <ButtonLink to="/chat" variant="secondary">
              {CHAT.commands.openInChat}
            </ButtonLink>
            <IconButton
              label="Refresh"
              variant="secondary"
              icon={<RefreshCw size={16} aria-hidden="true" />}
              onClick={noop}
            />
          </>
        }
      />
      <Panel ariaLabel="Session details">
        <div className="grid min-w-0 gap-3">
          <KeyValue ariaLabel="Session details" items={facts()} />
        </div>
      </Panel>
      <Tabs value="activity" onValueChange={noop}>
        <TabsList aria-label="Session views">
          <TabsTrigger value="activity">Activity</TabsTrigger>
          <TabsTrigger value="transcript" title={TRANSCRIPT_ROWS_TIP}>
            Transcript
            <span className="ms-1.5 text-muted tabular-nums">{formatNumber(data.transcript.length)}</span>
          </TabsTrigger>
        </TabsList>
        <TabsContent value="activity">
          <Activity
            data={data}
            groups={groups}
            selected={selected}
            onSelect={setSelected}
            transcriptLink={() => '#'}
            liveQuery={false}
            live={false}
          />
        </TabsContent>
      </Tabs>
    </Page>
  );
}
