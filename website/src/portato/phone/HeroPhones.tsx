import { conversations, chatModel, workModel } from '@/data/portato-run';
import type { TranscriptEntry } from '@dashboard/lib/types';

import { Answer } from './markdown';
import { Phone, ThreadScreen } from './Phone';
import styles from './phone.module.css';

/** The recorded run's last answer. */
function answerOf(entries: readonly TranscriptEntry[]): string {
  for (let i = entries.length - 1; i >= 0; i -= 1) {
    const entry = entries[i];
    if (entry?.kind === 'assistant') return entry.text;
  }
  return '';
}

/** `text` from its first line that starts with `start`: the thread is scrolled so that this line is its first whole one. */
function scrolledTo(text: string, start: string): string {
  const lines = text.split('\n');
  const at = lines.findIndex((line) => line.startsWith(start));
  return at < 0 ? text : lines.slice(at).join('\n');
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

/** The conversation of the hero's Work window on the phone, at its end. */
export function WorkPhone() {
  const { work } = conversations;
  return (
    <Phone>
      <ThreadScreen
        title={work.title}
        detail={folderName(work.folder)}
        work
        model={workModel.name}
        effort={workModel.thinking}
        placeholder="Reply. Bypass is on."
      >
        <div className={styles.whole}>
          <Answer text={scrolledTo(answerOf(work.entries), '- Pushed commit')} />
        </div>
      </ThreadScreen>
    </Phone>
  );
}
