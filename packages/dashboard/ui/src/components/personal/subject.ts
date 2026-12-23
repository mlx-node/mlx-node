import type { PersonalMessage } from '../../lib/personal/types';

/** What an answer of the user is about, as the host writes it above the sent message. */
export function subjectWords({ question, title }: Pick<PersonalMessage, 'question' | 'title'>): string {
  return question ?? title;
}
