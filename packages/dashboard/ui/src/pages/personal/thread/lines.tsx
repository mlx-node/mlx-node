import { RotateCcw } from 'lucide-react';
import { motion } from 'motion/react';
import { memo, type ReactElement, type ReactNode, useState } from 'react';

import { RuleLabel } from '../../../components/arc-x/event-row/event-row';
import { motionX } from '../../../components/arc-x/motion/motion';
import { useStaticMotion } from '../../../components/arc-x/motion/use-static-motion';
import { ThreadMark } from '../../../components/arc-x/thread-mark/thread-mark';
import { MessageCard } from '../../../components/personal/message-card';
import { THREAD } from '../../../components/personal/thread-strings';
import { fill } from '../../../lib/chat-strings';
import { type TimeWords, useTimes } from '../../../lib/personal/times';
import type { PersonalMessage } from '../../../lib/personal/types';
import type { ThreadLine } from './rows';

/** A card that came this short ago came while the page was open, so it rises in. */
const NEW_MS = 5_000;

/** A card of the thread. The page finds it by its id, and reads it once it was on the screen. */
export function CardRow({ message }: { message: PersonalMessage }): ReactElement {
  const still = useStaticMotion();
  const [isNew] = useState(() => !message.read && Date.now() - message.at < NEW_MS);
  const { in: enter } = motionX.page;
  return (
    <motion.div
      className="min-w-0"
      tabIndex={-1}
      data-message={message.id}
      data-unread={message.read ? undefined : ''}
      initial={isNew && !still ? { opacity: 0, y: enter.y } : false}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: enter.duration, ease: [...enter.ease] }}
    >
      <MessageCard message={message} />
    </motion.div>
  );
}

/** "14:20" today, else the day. */
function sinceWords(at: number, times: TimeWords): string {
  return times.date(at) === times.date(times.now) ? times.clock(at) : times.day(at);
}

function lineOf(line: ThreadLine, name: string, times: TimeWords): ReactNode {
  switch (line.type) {
    case 'day':
      return (
        <RuleLabel key={`day ${times.date(line.at)}`}>
          <time dateTime={times.date(line.at)}>{times.dayLine(line.at)}</time>
        </RuleLabel>
      );
    case 'fresh':
      return (
        <ThreadMark
          key="fresh"
          kind="fresh"
          icon={<RotateCcw size={12} strokeWidth={1.75} />}
          label={fill(THREAD.fresh, { name })}
          detail={line.files.length === 0 ? undefined : fill(THREAD.freshFiles, { files: line.files.join(', ') })}
        />
      );
    case 'new':
      return (
        <div key="new" data-new-since="">
          <RuleLabel>
            <span className="text-accent-strong">{fill(THREAD.newSince, { when: sinceWords(line.since, times) })}</span>
          </RuleLabel>
        </div>
      );
    case 'card':
      return <CardRow key={line.message.id} message={line.message} />;
  }
}

/** The lines and cards that stand together before a turn, or after the last one. */
export const ThreadLines = memo(function ThreadLines({
  lines,
  name,
}: {
  lines: readonly ThreadLine[];
  name: string;
}): ReactNode {
  const times = useTimes();
  return lines.map((line) => lineOf(line, name, times));
});
