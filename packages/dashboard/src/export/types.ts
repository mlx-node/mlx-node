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
  /** The conversation's agent now: loaded in a running process, and whether a turn runs. */
  agent: { live: boolean; busy: boolean };
}

/** One row the agent's check named, as the page sends it back to be redacted. */
export interface ExportExtra {
  text: string;
  kind: AgentKind;
}

/** `POST /api/sessions/:id/export`. `keep`: finding ids to leave as they are. */
export interface ExportSaveBody {
  snapshot: string;
  contents: ExportGroup[];
  keep: string[];
  extra: ExportExtra[];
}

export interface ExportSaveResponse {
  path: string;
  name: string;
  bytes: number;
  /** Replacements made, per kind. */
  redactions: Partial<Record<FindingKind, number>>;
  /** The app can show the file in Finder (`POST /api/app/reveal`). */
  canReveal: boolean;
}

/** `reason` of the export routes' errors. */
export const NO_REVEAL = 'no-reveal';
export const EXPORT_EXPIRED = 'export-expired';
export const EXPORT_TOO_LARGE = 'export-too-large';

/** The longest list the scan sends. */
export const FINDINGS_SHOWN_MAX = 2_000;
/** The most rows the agent's check may add, and the longest text of one. */
export const EXTRA_MAX = 200;
export const EXTRA_TEXT_MAX = 200;
