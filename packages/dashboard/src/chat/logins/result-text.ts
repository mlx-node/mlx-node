/**
 * The text of an `mlx_logins` tool result: one JSON line, written only here. A list is the logins' ids, titles and
 * usernames; a fill is `ok` with the parts filled, the host and the title, or `ok: false` with a reason. No result
 * holds a value: the answers it is written from cannot carry one.
 */

import type { FillLoginResult, ListLoginsAnswer, LoginReason, LoginsFailure } from './broker-wire.js';

/** JSON with U+2028 and U+2029 escaped too, so a title can never break the line for a reader that splits on them. */
export function oneJsonLine(value: unknown): string {
  return JSON.stringify(value).split('\u2028').join('\\u2028').split('\u2029').join('\\u2029');
}

export function formatFailureText(reason: LoginReason): string {
  const failure: LoginsFailure = { ok: false, reason };
  return oneJsonLine(failure);
}

/** `[{"id":…,"title":…,"username":…}]`, or the failure. */
export function formatListText(answer: ListLoginsAnswer): string {
  if (!Array.isArray(answer)) return formatFailureText(answer.reason);
  return oneJsonLine(answer.map((login) => ({ id: login.id, title: login.title, username: login.username })));
}

/** `{"ok":true,"filled":[…],"site":…,"title":…}`, or the failure. */
export function formatFillText(answer: FillLoginResult): string {
  if (!answer.ok) return formatFailureText(answer.reason);
  return oneJsonLine({ ok: true, filled: [...answer.filled], site: answer.site, title: answer.title });
}
