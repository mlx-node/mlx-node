/** The third-party license list: its file shape (written by `ui/third-party-licenses.ts` at build) and the list logic. */

export const LICENSES_FILE = 'third-party-licenses.json';
export const NOTICES_FILE = 'third-party-notices.txt';

/** The order of the page and the notices file: the third-party list first, the app's own license last. */
export const GROUP_IDS = ['interface', 'fonts', 'grammars', 'adapted', 'runtime', 'engine', 'portato'] as const;
export type GroupId = (typeof GROUP_IDS)[number];

export interface LicenseEntry {
  name: string;
  version?: string;
  /** The declared SPDX id or expression; a plain name when there is none ("Arc Pro license"). */
  license: string;
  /** https only. */
  homepage?: string;
  /** https only. */
  source?: string;
  /** https only: the terms of a license that has no inline text. */
  terms?: string;
  note?: string;
  /** Indexes into `LicenseData.texts`. */
  texts: number[];
  /** A notices file shipped in the app instead of inline text. */
  file?: string;
}

export interface LicenseGroup {
  id: GroupId;
  entries: LicenseEntry[];
}

export interface LicenseData {
  schema: 1;
  app: { name: string; version: string };
  groups: LicenseGroup[];
  texts: string[];
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

function isGroupId(value: unknown): value is GroupId {
  return typeof value === 'string' && (GROUP_IDS as readonly string[]).includes(value);
}

/** True for an absolute `https:` URL. */
export function isHttpsUrl(value: string): boolean {
  if (!URL.canParse(value)) return false;
  return new URL(value).protocol === 'https:';
}

function optionalText(value: unknown): string | undefined | null {
  if (value === undefined) return undefined;
  return typeof value === 'string' && value.length > 0 ? value : null;
}

function optionalLink(value: unknown): string | undefined | null {
  const text = optionalText(value);
  if (text === undefined || text === null) return text;
  return isHttpsUrl(text) ? text : null;
}

function readEntry(value: unknown, textCount: number): LicenseEntry | null {
  if (!isRecord(value)) return null;
  const { name, license, texts } = value;
  if (typeof name !== 'string' || name.length === 0) return null;
  if (typeof license !== 'string' || license.length === 0) return null;
  if (!Array.isArray(texts)) return null;
  const indexes: number[] = [];
  for (const index of texts) {
    if (typeof index !== 'number' || !Number.isInteger(index) || index < 0 || index >= textCount) return null;
    indexes.push(index);
  }
  const version = optionalText(value.version);
  const homepage = optionalLink(value.homepage);
  const source = optionalLink(value.source);
  const terms = optionalLink(value.terms);
  const note = optionalText(value.note);
  const file = optionalText(value.file);
  if (version === null || homepage === null || source === null || terms === null || note === null || file === null) {
    return null;
  }
  const entry: LicenseEntry = { name, license, texts: indexes };
  if (version !== undefined) entry.version = version;
  if (homepage !== undefined) entry.homepage = homepage;
  if (source !== undefined) entry.source = source;
  if (terms !== undefined) entry.terms = terms;
  if (note !== undefined) entry.note = note;
  if (file !== undefined) entry.file = file;
  return entry;
}

/** The parsed file when it has the expected shape, else null. Links that are not `https:` reject the whole file. */
export function readLicenseData(value: unknown): LicenseData | null {
  if (!isRecord(value) || value.schema !== 1) return null;
  const { app, groups, texts } = value;
  if (!isRecord(app) || typeof app.name !== 'string' || typeof app.version !== 'string') return null;
  if (!Array.isArray(texts) || !texts.every((text) => typeof text === 'string')) return null;
  if (!Array.isArray(groups)) return null;
  const seen = new Set<GroupId>();
  const out: LicenseGroup[] = [];
  for (const group of groups) {
    if (!isRecord(group) || !isGroupId(group.id) || seen.has(group.id) || !Array.isArray(group.entries)) return null;
    seen.add(group.id);
    const entries: LicenseEntry[] = [];
    for (const raw of group.entries) {
      const entry = readEntry(raw, texts.length);
      if (entry === null) return null;
      entries.push(entry);
    }
    out.push({ id: group.id, entries });
  }
  return { schema: 1, app: { name: app.name, version: app.version }, groups: out, texts: texts as string[] };
}

/** Lower-case words of a query, split on whitespace. */
export function queryWords(query: string): string[] {
  const words: string[] = [];
  let word = '';
  for (const char of query.toLowerCase()) {
    if (char === ' ' || char === '\t' || char === '\n' || char === '\r') {
      if (word.length > 0) words.push(word);
      word = '';
    } else {
      word += char;
    }
  }
  if (word.length > 0) words.push(word);
  return words;
}

function haystack(entry: LicenseEntry): string {
  return `${entry.name} ${entry.version ?? ''} ${entry.license}`.toLowerCase();
}

/** The groups with only the entries that hold every word and, unless `license` is 'all', use that license. */
export function filterGroups(data: LicenseData, words: readonly string[], license: string): LicenseGroup[] {
  const out: LicenseGroup[] = [];
  for (const group of data.groups) {
    const entries = group.entries.filter((entry) => {
      if (license !== 'all' && entry.license !== license) return false;
      if (words.length === 0) return true;
      const text = haystack(entry);
      return words.every((word) => text.includes(word));
    });
    if (entries.length > 0) out.push({ id: group.id, entries });
  }
  return out;
}

export interface LicenseCount {
  license: string;
  count: number;
}

/** How many entries use each license, most used first, then by name. */
export function licenseCounts(data: LicenseData): LicenseCount[] {
  const counts = new Map<string, number>();
  for (const group of data.groups) {
    for (const entry of group.entries) counts.set(entry.license, (counts.get(entry.license) ?? 0) + 1);
  }
  return [...counts]
    .map(([license, count]) => ({ license, count }))
    .sort((a, b) => b.count - a.count || a.license.localeCompare(b.license, 'en'));
}

/** Every entry of every group. */
export function entryCount(groups: readonly LicenseGroup[]): number {
  let count = 0;
  for (const group of groups) count += group.entries.length;
  return count;
}

/** A key that is unique inside the list. */
export function entryKey(group: GroupId, entry: LicenseEntry): string {
  return `${group}/${entry.name}@${entry.version ?? ''}`;
}
