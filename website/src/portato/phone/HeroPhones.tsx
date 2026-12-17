import { conversations, chatModel, workModel } from '@/data/portato-run';
import { CommandMark } from '@dashboard/components/arc-x/brand-mark/brand-mark';
import { formatDuration } from '@dashboard/lib/format';
import type { TranscriptEntry } from '@dashboard/lib/types';
import { Check } from 'lucide-react';

import { commandOf, mergeAsk, waitingEntries, work } from '../work-parts';
import { Answer } from './markdown';
import { Bubble, Phone, ThreadScreen } from './Phone';
import styles from './phone.module.css';
import { Thought, Tool } from './screens';
import screens from './screens.module.css';

/** The recorded run's last answer. */
function answerOf(entries: readonly TranscriptEntry[]): string {
  for (let i = entries.length - 1; i >= 0; i -= 1) {
    const entry = entries[i];
    if (entry?.kind === 'assistant') return entry.text;
  }
  return '';
}

/** The folder's last part, as the phone names it. */
const folderName = (path: string): string => path.slice(path.lastIndexOf('/') + 1);

/** The conversation of the hero's Chat window on the phone: the same recorded answer, at its end. */
export function ChatPhone() {
  const { pdf } = conversations;
  return (
    <Phone>
      <ThreadScreen
        title={pdf.title}
        detail={chatModel.name}
        model={chatModel.name}
        effort={chatModel.thinking}
        placeholder="Message"
      >
        <div className={styles.whole}>
          <Answer text={answerOf(pdf.entries)} />
        </div>
      </ThreadScreen>
    </Phone>
  );
}

/** The run's thoughts and commands, one line each, as the phone app lists them. */
function Steps({ entries }: { entries: readonly TranscriptEntry[] }) {
  return entries.map((entry) => {
    if (entry.kind === 'user') return <Bubble key={entry.ts}>{entry.text}</Bubble>;
    if (entry.kind === 'thinking')
      return <Thought key={entry.ts}>Thought for {formatDuration((entry.endTs ?? entry.ts) - entry.ts)}</Thought>;
    if (entry.kind !== 'tool') return null;
    const waits = entry.status === 'pending';
    return (
      <span key={entry.ts} className={`${screens.rows} ${screens.oneLine}`}>
        <Tool icon={<CommandMark command={commandOf(entry)} />} verb={waits ? 'Running' : 'Ran'} waits={waits}>
          <code>{commandOf(entry)}</code>
        </Tool>
      </span>
    );
  });
}

/**
 * The conversation of the hero's Work window on the phone, at its end: the merge command that waits for an answer, or
 * the finished run.
 */
export function WorkPhone({ state }: { state: 'waiting' | 'done' }) {
  const waiting = state === 'waiting';
  return (
    <Phone>
      <ThreadScreen
        title={work.title}
        detail={folderName(work.folder)}
        work
        model={workModel.name}
        effort={workModel.thinking}
        placeholder={waiting ? 'Answer on the card above…' : 'Give the agent a task'}
        busy={waiting}
      >
        <div className={styles.steps}>
          <Steps entries={waiting ? waitingEntries : work.entries} />
        </div>
        {waiting ? (
          <div className={screens.ask}>
            <p className={screens.askTitle}>Run this command?</p>
            <p className={screens.askFolder}>in {work.folder}</p>
            <p className={screens.command}>{mergeAsk.command}</p>
            <div className={screens.buttons}>
              <span className={screens.button}>Deny</span>
              <span className={`${screens.button} ${screens.primary} ${styles.allow}`}>Allow once</span>
            </div>
            <p className={screens.always}>Always allow this command</p>
          </div>
        ) : (
          <>
            <div className={`${styles.whole} ${styles.report}`}>
              <Answer text={answerOf(work.entries)} />
            </div>
            <span className={styles.receipt}>
              <Check size={14} strokeWidth={2} />
              Allowed once
            </span>
          </>
        )}
      </ThreadScreen>
    </Phone>
  );
}
