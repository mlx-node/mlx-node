/** Export for debug: the API shapes, read by the host and by the page. */

import type { AgentKind, FindingKind } from './detect.js';

export type { AgentKind, FindingKind } from './detect.js';

/** The contents a user picks, in the order the sheet lists them. */
export const EXPORT_GROUPS = [
  'conversation',
  'metrics',
  'trace',
  'agent',
  'terminal',
  'subagents',
  'setup',
  'pictures',
] as const;

export type ExportGroup = (typeof EXPORT_GROUPS)[number];

/** Picked when the sheet opens: all but the pictures. */
export const DEFAULT_GROUPS: readonly ExportGroup[] = EXPORT_GROUPS.filter((group) => group !== 'pictures');

export function isExportGroup(value: unknown): value is ExportGroup {
  return typeof value === 'string' && (EXPORT_GROUPS as readonly string[]).includes(value);
}

export interface ExportGroupInfo {
  id: ExportGroup;
  /** Bytes before redaction. */
  bytes: number;
  files: number;
}

/** One finding of the scan, as the review list shows it. */
export interface ExportFinding {
  id: string;
  kind: FindingKind;
  /** `Message 3`, `Command 2`, `agent/system_prompt.txt`, … */
  where: string;
  /** Text around it, the value masked between U+0001 and U+0002, other findings in their placeholders. */
  preview: string;
  count: number;
  /** The contents of each file it is in: it is in the zip when every content of one of them is picked. */
  groups: ExportGroup[][];
  /** A key or token the app holds: always redacted. */
  locked: boolean;
}

/**
 * The privacy-filter layer: personal data only (people, emails, phones, addresses). It never stands in for the key and
 * rule layers, which run whether or not it is there. It needs the native addon, which the Control Panel process never
 * loads.
 */
export type PersonalScan = { status: 'not-installed' } | { status: 'not-available' };

/** `POST /api/sessions/:id/export/scan`. */
export interface ExportScanResponse {
  snapshot: string;
  sessionId: string;
  groups: ExportGroupInfo[];
  subagents: number;
  pictures: number;
  findings: ExportFinding[];
  /** Findings past the list's length. They stay redacted. */
  moreFindings: number;
  personal: PersonalScan;
  /** The session's model, from its files; null when they name none. */
  model: string | null;
  /** `complete`: every key and token the app holds was read, so all of them are taken out. */
  keys: { complete: boolean };
  /** The model "Ask the model to check" uses (the session's when it is loaded, else a loaded chat model); null: none. */
  check: { model: string | null };
}

/** One row the model check named, as the page sends it back to be redacted. */
export interface ExportExtra {
  text: string;
  kind: AgentKind;
}

/** A model check that ran: its model and the share of the text it read (0 to 1). */
export interface ExportCheckRun {
  model: string;
  share: number;
}

/** `POST /api/sessions/:id/export`. `keep`: finding ids to leave as they are. `check`: null when none ran. */
export interface ExportSaveBody {
  snapshot: string;
  contents: ExportGroup[];
  keep: string[];
  extra: ExportExtra[];
  check: ExportCheckRun | null;
}

export interface ExportSaveResponse {
  path: string;
  name: string;
  bytes: number;
  /** Replacements made, per kind. */
  redactions: Partial<Record<FindingKind, number>>;
  /** The app can show the file in Finder (`POST /api/app/reveal`). */
  canReveal: boolean;
  /** Every key and token the app holds was read again at the save and taken out. */
  keysComplete: boolean;
}

/** One row a model check named. `message`: the message it named, null when none. */
export interface ExportCheckRow {
  message: number | null;
  kind: AgentKind;
  text: string;
}

/** `POST /api/sessions/:id/export/check {snapshot}`. */
export interface ExportCheckStarted {
  check: string;
}

/** `GET /api/sessions/:id/export/check/:check`. `share`: how much of the text was read, 0 to 1. */
export type ExportCheckState =
  | { state: 'running'; model: string; done: number; parts: number }
  | { state: 'done'; model: string; rows: ExportCheckRow[]; share: number }
  | { state: 'failed'; model: string; message: string };

/** `reason` of the export routes' errors. */
export const NO_REVEAL = 'no-reveal';
export const EXPORT_EXPIRED = 'export-expired';
export const EXPORT_TOO_LARGE = 'export-too-large';
export const CHECK_NO_MODEL = 'no-model';

/** The longest list the scan sends. */
export const FINDINGS_SHOWN_MAX = 2_000;
/** The most rows the model check may add, and the longest text of one. */
export const EXTRA_MAX = 200;
export const EXTRA_TEXT_MAX = 200;
