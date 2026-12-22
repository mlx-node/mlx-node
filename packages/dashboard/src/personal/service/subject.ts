/** What a message of the user is about, and which of its words the user typed. */

import type { JobRow, MessageRow, PersonalStore, ThreadPrompt } from '../ports.js';
import { oneLine } from '../prompts.js';

export type Subject = { type: 'message'; message: MessageRow; job: JobRow | null } | { type: 'job'; job: JobRow };

const WORDS_MAX = 120;

/** `message:<id>` or `job:<id>`. Null also when it is gone: the user's words still go to the agent. */
export function subjectOf(store: PersonalStore, about: string | null): Subject | null {
  if (about === null) return null;
  const id = about.slice(about.indexOf(':') + 1);
  if (about.startsWith('job:')) {
    const job = store.job(id);
    return job === null ? null : { type: 'job', job };
  }
  const message = about.startsWith('message:') ? store.message(id) : null;
  if (message === null) return null;
  return { type: 'message', message, job: message.jobId === null ? null : store.job(message.jobId) };
}

/** The line above the user's message: "Which size?", "GPU prices". */
export function subjectWords(subject: Subject): string {
  const text = subject.type === 'job' ? subject.job.title : (subject.message.question ?? subject.message.title);
  return oneLine(text, WORDS_MAX);
}

/** The message without its pasted parts. Only typed words can allow something, so every copy of a part goes. */
export function typedWords({ text, pasted }: Pick<ThreadPrompt, 'text' | 'pasted'>): string {
  let typed = text;
  for (const part of [...pasted].sort((a, b) => b.length - a.length)) {
    if (part !== '') typed = typed.split(part).join('\n');
  }
  return typed.trim();
}
