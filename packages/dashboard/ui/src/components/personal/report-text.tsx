import type { ReactElement } from 'react';

import { useMessage } from '../../lib/personal/lists';
import { PERSONAL } from '../../lib/personal/personal-strings';
import { withDetail } from '../../lib/personal/problem-words';
import { ChatMarkdown, type LinkRule } from '../arc-x/chat-markdown/chat-markdown';
import { NoticeLine } from '../arc-x/notice-line/notice-line';
import { Placeholder } from '../arc-x/placeholder/placeholder';
import { Button } from '../arc/button/button';
import { THREAD } from './thread-strings';

/** A message can quote a page, so nothing in its words is a link: only its sources open one. */
const NO_LINKS: LinkRule = { mode: 'chat', hosts: new Set() };

export function MessageWords({ text }: { text: string }): ReactElement {
  return <ChatMarkdown text={text} links={NO_LINKS} />;
}

/** The long form of a message, read when it is opened. */
export function ReportText({ messageId }: { messageId: string }): ReactElement {
  const { data, error, isRefreshing, reload } = useMessage(messageId);
  if (data !== null) return <MessageWords text={data.report ?? data.text} />;
  if (error !== null) {
    return (
      <NoticeLine
        tone="warning"
        text={withDetail(THREAD.card.reportFailed, error)}
        action={
          <Button type="button" size="sm" variant="ghost" loading={isRefreshing} onClick={reload}>
            {PERSONAL.load.again}
          </Button>
        }
        wrap
      />
    );
  }
  return (
    <div aria-busy="true" className="grid gap-2">
      <span className="sr-only">{THREAD.card.reportLoading}</span>
      <Placeholder width="90%" />
      <Placeholder width="75%" />
      <Placeholder width="82%" />
    </div>
  );
}
