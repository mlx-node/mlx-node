/**
 * MAIN's raw page facts and walk as the text the model reads. The list is ordered in groups (items new since the last
 * list of the same document, then visible, below and above the visible area), each in document order with a section
 * line where the section changes; paging and `find` run on that one ordered list. A later page of a list counts new
 * items from the walk its first page did, so its offset points into the same order. Each text is cut to whole lines
 * under its byte cap. Every line is written by the `result-text` writers, so a page name can never fake a ref or a head
 * line.
 */

import { withoutEdgeWords } from '../agent/address-ledger.js';
import type { BrowserCall } from '../browser/args.js';
import type { AgentTabRead, PageEvent, PageFacts, Walk, WalkItem } from '../browser/main-wire.js';
import {
  ACT_LIST_MAX_BYTES,
  controlLine,
  formatErrorText,
  formatPageText,
  formatReadText,
  formatShotText,
  frameLine,
  headingLine,
  LIST_MAX_BYTES,
  MARKER_LINES,
  messageLine,
  READ_MAX_BYTES,
  READ_MAX_CHARS,
  sectionLine,
  SENT_CODES,
  type BrowserChange,
  type BrowserDid,
  type BrowserErrorCode,
  type BrowserPagePart,
  type BrowserTextPart,
  parseBrowserResultText,
} from '../browser/result-text.js';
import { htmlTextWithCut } from '../web/html-text.js';
import { capBytes, capChars, cleanText, collapseBlankLines, PAGE_MAX_CHARS } from '../web/normalize.js';

/** Below this many characters the page's Markdown missed the text (a canvas app, an odd layout): `innerText` is used. */
export const READ_FALLBACK_CHARS = 200;

type Group = 'new' | 'v' | 'b' | 'a';

const GROUP_MARKERS: Readonly<Record<Group, string>> = {
  new: MARKER_LINES.new,
  v: MARKER_LINES.visible,
  b: MARKER_LINES.below,
  a: MARKER_LINES.above,
};

interface Entry {
  line: string;
  group: Group;
  sec: number;
}

export interface RefInfo {
  role: string;
  name: string;
  /** A list of options (a native select): `browser_type` picks one. */
  select?: true;
}

/** The list cap of a tool's page result: open, snapshot and back list more than an act does. */
export function listMaxBytes(tool: BrowserCall['tool']): number {
  return tool === 'browser_open' || tool === 'browser_snapshot' || tool === 'browser_back'
    ? LIST_MAX_BYTES
    : ACT_LIST_MAX_BYTES;
}

export function isWebUrl(text: string): boolean {
  try {
    const url = new URL(text);
    return url.protocol === 'http:' || url.protocol === 'https:';
  } catch {
    return false;
  }
}

function controlRefs(walk: Walk): Set<number> {
  const refs = new Set<number>();
  for (const item of walk.items) if (item.t === 'c') refs.add(item.ref);
  return refs;
}

function sameDocument(walk: Walk | null, prev: Walk | null): prev is Walk {
  return walk !== null && prev !== null && walk.doc === prev.doc;
}

function itemLine(item: WalkItem, fresh: boolean): string {
  switch (item.t) {
    case 'c':
      return controlLine({
        ref: item.ref,
        role: item.role,
        name: item.name,
        hint: item.hint,
        value: item.value,
        options: item.options,
        more: item.more,
        states: item.states,
        fresh,
      });
    case 'h':
      return headingLine(item.level, item.text);
    case 'm':
      return messageLine(item.role, item.text);
    case 'f':
      return frameLine(item.name);
  }
}

/** The items of the walk in list order; a control new since `since` (same document) is listed once, under `new`. */
function orderedEntries(walk: Walk, since: Walk | null): Entry[] {
  const seen = sameDocument(walk, since) ? controlRefs(since) : null;
  const isNew = (item: WalkItem): boolean => seen !== null && item.t === 'c' && !seen.has(item.ref);
  const entries: Entry[] = [];
  for (const item of walk.items) {
    if (isNew(item)) entries.push({ line: itemLine(item, true), group: 'new', sec: item.sec });
  }
  for (const pos of ['v', 'b', 'a'] as const) {
    for (const item of walk.items) {
      if (item.pos === pos && !isNew(item)) entries.push({ line: itemLine(item, false), group: pos, sec: item.sec });
    }
  }
  return entries;
}

/** Every word, case-insensitive, is in the text. */
function hasWords(text: string, words: readonly string[]): boolean {
  const lower = text.toLowerCase();
  return words.every((word) => lower.includes(word));
}

function splitWords(find: string): string[] {
  const words: string[] = [];
  let word = '';
  for (const ch of find.toLowerCase()) {
    if (ch.trim() === '') {
      if (word !== '') words.push(word);
      word = '';
    } else word += ch;
  }
  if (word !== '') words.push(word);
  return words;
}

/** The list lines of `entries`, with group markers and section lines; `ends[k]` = lines through the k-th entry. */
function renderEntries(entries: readonly Entry[], walk: Walk): { lines: string[]; ends: number[] } {
  const sections = new Map(walk.sections.map((s) => [s.id, s]));
  const lines: string[] = [];
  const ends: number[] = [0];
  let group: Group | null = null;
  let sec = -1;
  for (const entry of entries) {
    if (entry.group !== group) {
      group = entry.group;
      sec = -1;
      lines.push(GROUP_MARKERS[group]);
    }
    if (entry.sec !== sec) {
      sec = entry.sec;
      const section = sec === 0 ? undefined : sections.get(sec);
      if (section !== undefined) lines.push(sectionLine(section.role, section.name));
    }
    lines.push(entry.line);
    ends.push(lines.length);
  }
  return { lines, ends };
}

function byteLength(text: string): number {
  return Buffer.byteLength(text, 'utf8');
}

/**
 * The largest count of entries (at least one) whose text fits `maxBytes`, and that text. The size grows with the
 * count, so a binary search finds it.
 */
function fitCount(available: number, render: (count: number) => string, maxBytes: number): string {
  let low = 1;
  let best = render(1);
  if (byteLength(best) > maxBytes) return best;
  let high = available;
  while (low < high) {
    const mid = Math.ceil((low + high) / 2);
    const text = render(mid);
    if (byteLength(text) <= maxBytes) {
      low = mid;
      best = text;
    } else high = mid - 1;
  }
  return best;
}

export interface ListView {
  walk: Walk | null;
  /** The walk new items count from: the last list, or for a later page the walk its first page counted from. */
  newSince: Walk | null;
  offset: number;
  find: string | null;
}

/**
 * One page of the list under `maxBytes`, written by `write(part, lines)`. With `find` the items are those whose line
 * holds every word and `offset` is not used (the part line has no place for it).
 */
function fitList(view: ListView, maxBytes: number, write: (part: BrowserPagePart, lines: string[]) => string): string {
  if (view.walk === null) return write({ kind: 'none' }, []);
  const walk = view.walk;
  let entries = orderedEntries(walk, view.newSince);
  if (view.find !== null) {
    const words = splitWords(view.find);
    entries = entries.filter((e) => hasWords(e.line, words));
    const find = view.find;
    const matches = entries.length;
    if (matches === 0) return write({ kind: 'find', words: find, matches: 0, shown: 0 }, []);
    const { lines, ends } = renderEntries(entries, walk);
    return fitCount(
      matches,
      (count) => write({ kind: 'find', words: find, matches, shown: count }, lines.slice(0, ends[count])),
      maxBytes,
    );
  }
  const total = entries.length;
  if (total === 0) return write({ kind: 'none' }, []);
  const start = Math.min(Math.max(0, Math.trunc(view.offset)), total - 1);
  const { lines, ends } = renderEntries(entries.slice(start), walk);
  return fitCount(
    total - start,
    (count) =>
      write({ kind: 'items', from: start + 1, to: start + count, total, cut: walk.cut }, lines.slice(0, ends[count])),
    maxBytes,
  );
}

function eventChange(event: PageEvent): BrowserChange {
  switch (event.kind) {
    case 'alert':
    case 'confirm':
    case 'prompt':
      return { kind: event.kind, text: event.text };
    case 'window':
      return { kind: event.opened ? 'window-opened' : 'window-blocked' };
    case 'form-window':
      return { kind: 'form-window-blocked' };
    case 'download':
      return { kind: 'download-blocked', file: event.file };
    case 'file-picker':
      return { kind: 'file-picker-blocked' };
    case 'blocked':
      return { kind: 'address-blocked' };
  }
}

function messages(walk: Walk): Array<{ role: string; text: string }> {
  const out: Array<{ role: string; text: string }> = [];
  for (const item of walk.items) if (item.t === 'm') out.push({ role: item.role, text: item.text });
  return out;
}

/**
 * The `changed:` facts of a result: a new page, or what changed on the same page (address, title, items new and gone,
 * new messages, a dialog), then what the page did (dialogs answered, windows, downloads, blocked addresses).
 */
export function pageChanges(facts: PageFacts, walk: Walk | null, prev: Walk | null): BrowserChange[] {
  const events = facts.events.map(eventChange);
  const newDocument = facts.newDocument || (walk !== null && prev !== null && walk.doc !== prev.doc);
  if (newDocument) return [{ kind: 'new-page' }, ...events];
  const same: BrowserChange[] = [];
  if (facts.urlChanged) same.push({ kind: 'address-changed' });
  if (facts.titleChanged) same.push({ kind: 'title-changed' });
  if (sameDocument(walk, prev) && walk !== null) {
    const now = controlRefs(walk);
    const before = controlRefs(prev);
    let added = 0;
    let gone = 0;
    for (const ref of now) if (!before.has(ref)) added += 1;
    for (const ref of before) if (!now.has(ref)) gone += 1;
    if (added > 0) same.push({ kind: 'new-items', count: added });
    if (gone > 0) same.push({ kind: 'items-gone', count: gone });
    const old = new Set(messages(prev).map((m) => `${m.role}\0${m.text}`));
    for (const m of messages(walk)) if (!old.has(`${m.role}\0${m.text}`)) same.push({ kind: 'message', text: m.text });
    if (walk.modal !== null && walk.modal !== prev.modal) same.push({ kind: 'dialog-opened', name: walk.modal });
    else if (walk.modal === null && prev.modal !== null) same.push({ kind: 'dialog-closed' });
  }
  return same.length === 0 ? events : [{ kind: 'same-page' }, ...same, ...events];
}

/** The `did:` of a call that ran: names come from MAIN's target, else the newest list's refs. */
export function didFor(call: BrowserCall, facts: PageFacts, refs: (ref: number) => RefInfo | null): BrowserDid {
  const target = (ref: string): { ref: number; role: string; name: string } => {
    const n = Number(ref.slice(1));
    if (facts.target !== null && facts.target.ref === n) return facts.target;
    const info = refs(n);
    return { ref: n, role: info?.role ?? 'clickable', name: info?.name ?? '' };
  };
  switch (call.tool) {
    case 'browser_open':
      return { kind: 'opened', url: facts.url };
    case 'browser_click':
      return { kind: 'clicked', ...target(call.ref) };
    case 'browser_type': {
      const t = target(call.ref);
      if (facts.picked !== null) {
        return { kind: 'picked', option: facts.picked, ...t, role: 'combobox', pressed: facts.pressed };
      }
      let chars = 0;
      for (const _ of call.text) chars += 1;
      return { kind: 'typed', chars, ...t, pressed: facts.pressed };
    }
    case 'browser_press':
      return { kind: 'pressed', key: call.key };
    case 'browser_scroll':
      return { kind: 'scrolled', direction: call.direction };
    case 'browser_back':
      return facts.stayed ? { kind: 'stayed' } : { kind: 'went-back' };
    case 'browser_snapshot':
    case 'browser_read':
    case 'browser_screenshot':
      return { kind: 'listed' };
  }
}

/** Page events print last in `changed:`; when the head alone passes the cap they go from the end until it fits. */
function dropEvents(changes: BrowserChange[]): BrowserChange[] | null {
  const last = changes.length - 1;
  const kind = last >= 0 ? changes[last]!.kind : null;
  const isEvent =
    kind === 'alert' ||
    kind === 'confirm' ||
    kind === 'prompt' ||
    kind === 'window-opened' ||
    kind === 'window-blocked' ||
    kind === 'form-window-blocked' ||
    kind === 'address-blocked' ||
    kind === 'download-blocked' ||
    kind === 'file-picker-blocked';
  return isEvent ? changes.slice(0, last) : null;
}

/** BROWSER_PAGE of one result under `maxBytes`; `prev`: the last list, for `changed:`. */
export function pageText(
  input: ListView & { did: BrowserDid; facts: PageFacts; prev: Walk | null; maxBytes: number },
): string {
  let changed = pageChanges(input.facts, input.walk, input.prev);
  for (;;) {
    const changes = changed;
    const text = fitList(input, input.maxBytes, (part, lines) =>
      formatPageText({
        did: input.did,
        changed: changes,
        url: input.facts.url,
        title: input.facts.title,
        loading: input.facts.loading,
        part,
        lines,
      }),
    );
    const fewer = byteLength(text) > input.maxBytes ? dropEvents(changed) : null;
    if (fewer === null) return text;
    changed = fewer;
  }
}

/** BROWSER_ERROR; the codes that end with a fresh list get one under the act cap. */
export function errorText(
  code: BrowserErrorCode,
  reason: string | null,
  list: (ListView & { facts: PageFacts }) | null = null,
): string {
  if (list === null || !isWebUrl(list.facts.url)) return formatErrorText(code, reason);
  const { facts } = list;
  return fitList({ ...list, offset: 0, find: null }, ACT_LIST_MAX_BYTES, (part, lines) =>
    formatErrorText(code, reason, { url: facts.url, title: facts.title, part, lines }),
  );
}

function paragraphs(text: string): string[] {
  const out: string[] = [];
  let lines: string[] = [];
  for (const line of text.split('\n')) {
    if (line.trim() === '') {
      if (lines.length > 0) out.push(lines.join('\n'));
      lines = [];
    } else lines.push(line);
  }
  if (lines.length > 0) out.push(lines.join('\n'));
  return out;
}

function capRead(text: string): string {
  return capBytes(capChars(text, READ_MAX_CHARS), READ_MAX_BYTES);
}

/**
 * The page as Markdown, cleaned and cut like a `web_fetch` page: its part from `offset`, or the paragraphs with `find`.
 * Its links are the addresses the tab goes to: resolved against the document's base, fragment kept. A text cut before
 * the end of the page (MAIN cut the HTML or text it came from, the converter stopped at its work cap, or it passed
 * `PAGE_MAX_CHARS`) ends before the word the cut may have split, and its last part says the rest was not read. So does
 * a find body whose one paragraph passed the read cap: the agent may keep the result shortened, so no reader of it can
 * tell the cut from its length.
 */
export function readPart(
  read: AgentTabRead,
  offset: number,
  find: string | null,
): { part: BrowserTextPart; body: string } {
  const converted = htmlTextWithCut(read.html, read.base, { utf8: read.utf8 });
  let markdown = converted.text;
  let cut = read.htmlCut || converted.cut;
  if (markdown.trim().length < READ_FALLBACK_CHARS) {
    markdown = read.text;
    cut = read.textCut;
  }
  const clean = collapseBlankLines(cleanText(markdown)).trim();
  const capped = capChars(clean, PAGE_MAX_CHARS);
  if (capped.length < clean.length) cut = true;
  const whole = cut ? withoutEdgeWords(capped, false, true) : capped;
  if (find !== null) {
    const words = splitWords(find);
    const kept = paragraphs(whole).filter((p) => hasWords(p, words));
    let body = '';
    let shown = 0;
    for (const p of kept) {
      const next = body === '' ? p : `${body}\n\n${p}`;
      if (capRead(next) !== next) {
        if (shown === 0) {
          body = withoutEdgeWords(capRead(p), false, true);
          shown = 1;
        }
        break;
      }
      body = next;
      shown += 1;
    }
    return { part: { kind: 'find', words: find, paragraphs: kept.length, shown }, body };
  }
  let start = Math.min(Math.max(0, Math.trunc(offset)), whole.length);
  const at = whole.charCodeAt(start);
  // An offset the model chose may fall inside a surrogate pair.
  if (start > 0 && at >= 0xdc00 && at <= 0xdfff) start -= 1;
  const body = capRead(whole.slice(start));
  return { part: { kind: 'chars', start, end: start + body.length, total: whole.length, cut }, body };
}

/** BROWSER_TEXT: the read part the model reads. */
export function readText(facts: PageFacts, read: AgentTabRead, offset: number, find: string | null): string {
  const { part, body } = readPart(read, offset, find);
  return formatReadText({ url: facts.url, title: facts.title, part, body });
}

/**
 * One address-ledger add of a browser result: a page address, or a read part's body; `headCut` when the part starts
 * past character 0, so its first line may begin inside a link's label.
 */
export type LedgerAdd = { url: string } | { text: string; headCut: boolean };

/**
 * What the agent's `use_tool` writes after a result it cut at its MCP output cap (`mcp_truncate.rs`), the stored
 * result's only mark of that cut: the part line still names the end it had.
 */
const AGENT_CUT_NOTE = '\n\n[MCP output truncated: ';

/**
 * Whether a read part's body was cut out of the page text at its start or its end. A page part names its start, and
 * says `next offset` only before the end of the text, which itself ends before a word a cut of the page split; a find
 * body ends before the word its cut split ({@link readPart}).
 */
function readCuts(part: string): { head: boolean; tail: boolean } {
  if (!part.startsWith('characters ')) return { head: false, tail: false };
  return {
    head: !part.startsWith('characters 0-'),
    tail: !part.endsWith('; end of page') && !part.endsWith('; rest of page not read'),
  };
}

/**
 * What one result text adds to the session's address ledger: the page address it shows whole (a cut one ends with
 * `…`), and a read part's body without a word a cut touches, the agent's cut of a kept result too
 * ({@link AGENT_CUT_NOTE}); nothing for a step sent before the user took over or stopped. The live call and a reload or
 * rewind both read the text the model got through this, so a ledger rebuilt from the kept results holds exactly what
 * the live one did.
 */
export function ledgerAdds(text: string): LedgerAdd[] {
  const result = parseBrowserResultText(text);
  if (result === null || (result.kind === 'error' && SENT_CODES.includes(result.code))) return [];
  const url = result.kind === 'error' ? (result.page?.url ?? null) : result.url;
  const adds: LedgerAdd[] = [];
  if (url !== null && !url.endsWith('…')) adds.push({ url });
  if (result.kind === 'text') {
    const cuts = readCuts(result.part);
    const agentCut = result.body.indexOf(AGENT_CUT_NOTE);
    const kept = agentCut === -1 ? result.body : result.body.slice(0, agentCut);
    const body = withoutEdgeWords(kept, cuts.head, cuts.tail || agentCut !== -1);
    if (body !== '') adds.push({ text: body, headCut: cuts.head });
  }
  return adds;
}

export function shotText(facts: PageFacts, image: { width: number; height: number }): string {
  return formatShotText({ url: facts.url, title: facts.title, width: image.width, height: image.height });
}
