/** Sends the notifications that are due. The store knows what has gone out, so none is lost and none comes twice. */

import { withoutMarkdown } from './output.js';
import type { MessageRow, PersonalNotices, PersonalStore } from './ports.js';

/** More of one kind than this come as one. */
const SINGLE_MAX = 2;

const idsOf = (messages: readonly MessageRow[]): string[] => messages.map((message) => message.id);

/** What a notification says under its title. */
export function bodyOf(message: MessageRow): string {
  const points = message.points.map((point) => point.text).join(' · ');
  return withoutMarkdown([points || message.text, message.question ?? ''].filter((part) => part !== '').join('\n'));
}

function tellEach(notices: PersonalNotices, messages: readonly MessageRow[]): void {
  for (const message of messages) {
    notices.tell({
      id: message.id,
      kind: message.kind,
      title: message.title,
      text: bodyOf(message),
      needsPerson: message.kind === 'reminder' || message.kind === 'problem' || message.question !== null,
      at: message.at,
    });
  }
}

function tellAsOne(notices: PersonalNotices, messages: readonly MessageRow[], now: number): void {
  const ids = idsOf(messages);
  notices.tellMany(ids.length, now, ids);
}

/** The messages of a night come as one notification, and so do more than two reminders that are late. */
export function sendDue(store: PersonalStore, notices: PersonalNotices, now: number): void {
  const due = store.dueNotices(now).filter((message) => message.state === 'open' && !message.read);
  if (due.length === 0) return;
  const held = due.filter((message) => message.notifyAt !== null && message.notifyAt > message.at);
  const late = due.filter((message) => !held.includes(message) && isLate(store, message));
  const asOne = held.length > 1 || held.length + late.length > SINGLE_MAX ? [...held, ...late] : [];
  const single = due.filter((message) => !asOne.includes(message));
  // Marked first, so a notification that fails to go out never comes again with each tick.
  if (asOne.length > 0) {
    store.notified(idsOf(asOne), now, true);
    tellAsOne(notices, asOne, now);
  }
  store.notified(idsOf(single), now);
  tellEach(notices, single);
}

function isLate(store: PersonalStore, message: MessageRow): boolean {
  return message.kind === 'reminder' && message.runId !== null && store.run(message.runId)?.cause === 'late';
}

/** `later` messages whose time came: open and unread again, and told again at the moment the user chose. */
export function sendReturned(store: PersonalStore, notices: PersonalNotices, now: number): void {
  const back = store.returnMessages(now);
  if (back.length === 0) return;
  store.notified(idsOf(back), now);
  if (back.length > SINGLE_MAX) tellAsOne(notices, back, now);
  else tellEach(notices, back);
}
