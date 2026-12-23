import { AlarmClock, Eye, NotebookPen, Sunrise } from 'lucide-react';
import { type ReactElement, type ReactNode, useEffect } from 'react';

import {
  type StarterPrompt,
  type StarterPromptGroup,
  StarterPrompts,
} from '../../../components/arc-x/starter-prompts/starter-prompts';
import { THREAD } from '../../../components/personal/thread-strings';
import { fill } from '../../../lib/chat-strings';
import { useMessages } from '../../../lib/personal/lists';
import { PERSONAL } from '../../../lib/personal/personal-strings';
import type { PersonalMessage } from '../../../lib/personal/types';
import { BlockedPanel } from '../../chat/new-screen';
import { useChatHost } from '../../chat/use-chat-host';
import { LoadProblem, ShowMore } from '../live-list';
import { useBlockAction, useBlocker } from './box';
import { useDraftText } from './draft';
import { CardRow } from './lines';

const WORDS = THREAD.empty;
const ICON = { size: 14, strokeWidth: 1.75 } as const;
const ICONS: Record<keyof typeof WORDS.groups, ReactNode> = {
  remind: <AlarmClock {...ICON} />,
  watch: <Eye {...ICON} />,
  prepare: <Sunrise {...ICON} />,
  remember: <NotebookPen {...ICON} />,
};
const GROUPS: readonly StarterPromptGroup[] = (Object.keys(WORDS.groups) as Array<keyof typeof WORDS.groups>).map(
  (id) => ({ id, label: WORDS.groups[id], icon: ICONS[id] }),
);

/** Without a search provider these come behind the others: what the first page offers has to work. */
const WITHOUT_WEB: readonly StarterPrompt[] = [
  ...WORDS.prompts.filter((prompt) => !('web' in prompt)),
  ...WORDS.prompts.filter((prompt) => 'web' in prompt),
];

/** Before the first message of the user: what Personal said alone, and what to begin with. */
export function EmptyThread({
  name,
  onStart,
  onMessages,
}: {
  name: string;
  onStart: (text: string) => void;
  /** The cards that show, for the page that marks them as read. */
  onMessages: (messages: readonly PersonalMessage[]) => void;
}): ReactElement {
  const live = useMessages();
  const blocker = useBlocker();
  const act = useBlockAction();
  const hasWeb = useChatHost().state?.providers.search !== null;
  const text = useDraftText();
  const rows = live.data?.rows;
  useEffect(() => {
    if (rows !== undefined) onMessages(rows);
  }, [rows, onMessages]);
  const picked = WORDS.prompts.find(({ prompt }) => prompt === text)?.id ?? null;
  return (
    <div className="grid gap-6">
      <ShowMore live={live} label={PERSONAL.thread.earlier} />
      {live.data === null
        ? null
        : [...live.data.rows].reverse().map((message) => <CardRow key={message.id} message={message} />)}
      {live.error === null ? null : <LoadProblem live={live} title={PERSONAL.load.messages} />}
      {blocker?.panel === undefined ? null : <BlockedPanel panel={blocker.panel} onAction={act} />}
      <StarterPrompts
        title={fill(WORDS.title, { name })}
        description={WORDS.description}
        groups={GROUPS}
        prompts={hasWeb ? WORDS.prompts : WITHOUT_WEB}
        pickedId={picked}
        onPick={({ prompt }: StarterPrompt) => onStart(prompt)}
      />
    </div>
  );
}
