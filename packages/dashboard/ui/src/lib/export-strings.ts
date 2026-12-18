/** Export for debug: the sheet's words. */

import type { ExportGroup, FindingKind } from '../../../src/export/types.js';

export const EXPORT = {
  menu: 'Export for debug…',
  menuNote: 'A zip of this conversation for a bug report',
  sessionMenu: 'Session actions',
  palette: 'Export for debug…',
  title: 'Export for debug',
  description: 'A zip of this conversation for a bug report.',
  progress: 'Export steps',
  stepCount: 'Step {n} of {count}',
  steps: { contents: 'Contents', review: 'Review', save: 'Save' },
  reading: 'Reading the session…',
  readFailed: 'Could not read this session.',
  tryAgain: 'Try again',
  cancel: 'Cancel',
  back: 'Back',
  next: 'Continue',
  save: 'Save zip',
  saving: 'Saving…',
  done: 'Done',
  contentsHint: 'Pick what goes into the zip.',
  none: 'None in this session',
  groups: {
    conversation: { label: 'Conversation', note: 'Messages, tool calls, results' },
    metrics: { label: 'Metrics', note: 'Per turn: prefill, decode, tok/s, tokens' },
    trace: { label: 'Engine trace', note: 'Phases, errors, timings, no text' },
    agent: { label: 'Agent internals', note: 'System prompt, context, events, rewinds' },
    terminal: { label: 'Command output', note: 'Terminal logs of Work' },
    subagents: { label: 'Subagents', note: '{n} child sessions' },
    setup: { label: 'Setup', note: 'Portato, OS, chip, memory, model and context window' },
    pictures: { label: 'Pictures', note: '{n} images and browser screenshots (pixels not redacted)' },
  } satisfies Record<ExportGroup, { label: string; note: string }>,
  warning: 'This file holds your whole conversation. Read it before you share it.',
  notAll: 'These checks cannot find everything. Only you can tell what is private.',
  layers: {
    secrets: 'Keys and tokens the app holds',
    secretsNote: 'Always taken out',
    secretsUnknown: 'Some could not be read',
    keysUnknown: "Could not read the app's keys. Check the file for keys before you share it.",
    rules: 'Found by rules',
    rulesNote: 'Taken out unless you keep them',
    personal: 'Personal data scan',
    personalWhat: 'People, emails, phones, addresses. It does not look for keys or tokens: the two checks above do.',
    personalOff: 'Not installed',
    personalOffNote: 'It needs the privacy filter model in your models folder.',
    personalNa: 'Not available',
    personalNaNote: 'The privacy filter model is installed, but this app version cannot run it from the Control Panel.',
    models: 'Models page',
    check: 'Ask the model to check',
    checkNote: 'Sends the readable transcript to the loaded model on {device}. Nothing is added to the conversation.',
    checkModel: 'It uses {model}.',
    checkNoModel: 'No chat model is loaded. Load one to use this check.',
    checking: 'Checking with {model}…',
    checkingPart: 'Checking part {n} of {count} with {model}…',
    checkNone: 'The model found nothing more.',
    checkFound: 'The model found {n} more.',
    checkShare: 'It read {n}% of the readable transcript, not the raw records, agent files or command output.',
    checkFailed: 'The model check did not finish.',
    stop: 'Stop',
  },
  review: {
    label: 'Findings',
    empty: 'Nothing found in the picked contents.',
    redacted: 'Redacted',
    keep: 'Keep',
    locked: 'Always redacted',
    keepAll: 'Keep all',
    redactAll: 'Redact all',
    more: '{n} more are redacted and not listed.',
    count: '{n} places',
    agentWhere: 'Message {n}, by the model',
    agentNoWhere: 'By the model',
  },
  saved: 'Saved',
  savedTo: 'Saved to Downloads',
  size: '{size}',
  reveal: 'Show in {files}',
  issue: 'Open an issue',
  attach: 'Attach the zip to the issue.',
  saveFailed: 'Could not save the zip.',
  expired: 'This export is too old. Open it again.',
  revealFailed: 'Could not show the file.',
} as const;

export const ISSUE_URL = 'https://github.com/mlx-node/mlx-node/issues/new';

export const KIND_LABELS: Record<FindingKind, string> = {
  secret: 'App key or token',
  token: 'Token',
  secret_field: 'Secret field',
  email: 'Email',
  url_credentials: 'Login in a link',
  home: 'Home folder',
  user: 'User name',
  host: 'Computer name',
  path: 'Private path',
  name: 'Name',
  codename: 'Code name',
  hostname: 'Host name',
  code: 'Code',
  other: 'Other',
};

export function fillCount(text: string, n: number): string {
  return text.split('{n}').join(String(n));
}

/** `text` with each `{name}` put in from `values`. */
export function fill(text: string, values: Record<string, string | number>): string {
  let out = text;
  for (const [name, value] of Object.entries(values)) out = out.split(`{${name}}`).join(String(value));
  return out;
}
