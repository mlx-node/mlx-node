/**
 * MAIN's raw page facts and walk as the text the model reads. The list is ordered in groups (items new since the last
 * list of the same document, then visible, below and above the visible area), each in document order with a section
 * line where the section changes; paging and `find` run on that one ordered list. A later page of a list counts new
 * items from the walk its first page did, so its offset points into the same order. Each text is cut to whole lines
 * under its byte cap. Every line is written by the `result-text` writers, so a page name can never fake a ref or a head
 * line.
 */

import { isAddressEnd, unescapeRead, withoutEdgeWords } from '../agent/address-ledger.js';
import { isLoopbackHostname, type BrowserCall } from '../browser/args.js';
import type { AgentTabRead, PageEvent, PageFacts, Walk, WalkItem } from '../browser/main-wire.js';
import {
  ACT_LIST_MAX_BYTES,
  controlLine,
  coveredReason,
  formatErrorText,
  formatPageText,
  formatReadText,
  formatShotText,
  frameLine,
  headingLine,
  isBrowserReason,
  LIST_MAX_BYTES,
  MARKER_LINES,
  messageLine,
  parseBrowserDid,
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
import type { ChatMode } from '../types.js';
import { stepsText } from '../web/html-text.js';
import { capBytes, capChars, cleanText, collapseBlankLines, PAGE_MAX_CHARS } from '../web/normalize.js';
import { fetchAllowed, MAX_FETCH_URL_CHARS } from '../web/url-policy.js';

type Group = 'new' | 'v' | 'b' | 'a';

type Control = Extract<WalkItem, { t: 'c' }>;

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
  /** The control the line shows; null for a heading, message or frame line. */
  control: Control | null;
}

export interface RefInfo {
  role: string;
  name: string;
  /** A list of options (a native select): `browser_type` picks one. */
  select?: true;
}

/** A result text, and the refs it showed the model: each as the walk item its line or reason was written from. */
export interface ShownText {
  text: string;
  refs: ReadonlyMap<number, RefInfo>;
}

function refInfo(item: Control): RefInfo {
  return { role: item.role, name: item.name, ...(item.options === null ? {} : { select: true }) };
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
  const entry = (item: WalkItem, group: Group): Entry => ({
    line: itemLine(item, group === 'new'),
    group,
    sec: item.sec,
    control: item.t === 'c' ? item : null,
  });
  for (const item of walk.items) if (isNew(item)) entries.push(entry(item, 'new'));
  for (const pos of ['v', 'b', 'a'] as const) {
    for (const item of walk.items) if (item.pos === pos && !isNew(item)) entries.push(entry(item, pos));
  }
  return entries;
}

/** Every word, case-insensitive, is in the text. */
function hasWords(text: string, words: readonly string[]): boolean {
  const lower = text.toLowerCase();
  return words.every((word) => lower.includes(word));
}

/**
 * Every word, case-insensitive, is in a read's text as written or read without the `\` of each escape: a link label
 * `[\[12\]](…)` holds `[12]`, and a code line `r"\[x\]"` its own text.
 */
function hasReadWords(text: string, words: readonly string[]): boolean {
  const lower = text.toLowerCase();
  const plain = unescapeRead(lower).plain;
  return words.every((word) => lower.includes(word) || plain.includes(word));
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
function fitCount(
  available: number,
  render: (count: number) => string,
  maxBytes: number,
): { text: string; count: number } {
  let low = 1;
  let best = render(1);
  if (byteLength(best) > maxBytes) return { text: best, count: 1 };
  let high = available;
  while (low < high) {
    const mid = Math.ceil((low + high) / 2);
    const text = render(mid);
    if (byteLength(text) <= maxBytes) {
      low = mid;
      best = text;
    } else high = mid - 1;
  }
  return { text: best, count: low };
}

/** The controls of the first `count` entries: those the text shows. */
function shownControls(entries: readonly Entry[], count: number): Control[] {
  const shown: Control[] = [];
  for (const entry of entries.slice(0, count)) if (entry.control !== null) shown.push(entry.control);
  return shown;
}

export interface ListView {
  walk: Walk | null;
  /** The walk new items count from: the last list, or for a later page the walk its first page counted from. */
  newSince: Walk | null;
  offset: number;
  find: string | null;
}

/**
 * One page of the list under `maxBytes`, written by `write(part, lines)`, and the controls its lines show. With `find`
 * the items are those whose line holds every word and `offset` is not used (the part line has no place for it).
 */
function fitList(
  view: ListView,
  maxBytes: number,
  write: (part: BrowserPagePart, lines: string[]) => string,
): { text: string; shown: Control[] } {
  if (view.walk === null) return { text: write({ kind: 'none' }, []), shown: [] };
  const walk = view.walk;
  let entries = orderedEntries(walk, view.newSince);
  if (view.find !== null) {
    const words = splitWords(view.find);
    entries = entries.filter((e) => hasWords(e.line, words));
    const find = view.find;
    const matches = entries.length;
    if (matches === 0) return { text: write({ kind: 'find', words: find, matches: 0, shown: 0 }, []), shown: [] };
    const { lines, ends } = renderEntries(entries, walk);
    const fit = fitCount(
      matches,
      (count) => write({ kind: 'find', words: find, matches, shown: count }, lines.slice(0, ends[count])),
      maxBytes,
    );
    return { text: fit.text, shown: shownControls(entries, fit.count) };
  }
  const total = entries.length;
  if (total === 0) return { text: write({ kind: 'none' }, []), shown: [] };
  const start = Math.min(Math.max(0, Math.trunc(view.offset)), total - 1);
  const page = entries.slice(start);
  const { lines, ends } = renderEntries(page, walk);
  const fit = fitCount(
    total - start,
    (count) =>
      write({ kind: 'items', from: start + 1, to: start + count, total, cut: walk.cut }, lines.slice(0, ends[count])),
    maxBytes,
  );
  return { text: fit.text, shown: shownControls(page, fit.count) };
}

function shownRefs(shown: readonly Control[]): Map<number, RefInfo> {
  return new Map(shown.map((item) => [item.ref, refInfo(item)]));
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
        return { kind: 'picked', option: facts.picked, ...t, pressed: facts.pressed };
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
): ShownText {
  let changed = pageChanges(input.facts, input.walk, input.prev);
  for (;;) {
    const changes = changed;
    const { text, shown } = fitList(input, input.maxBytes, (part, lines) =>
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
    if (fewer === null) return { text, refs: shownRefs(shown) };
    changed = fewer;
  }
}

const COVERED_BY = 'covered by ';

/**
 * The cover a `not-clickable` reason names, when the error text shows that reason: the walk's item it was written from,
 * else the role and name the reason shows.
 */
function shownCover(code: BrowserErrorCode, reason: string | null, walk: Walk | null): [number, RefInfo] | null {
  if (code !== 'not-clickable' || reason === null || !isBrowserReason(code, reason)) return null;
  if (!reason.startsWith(COVERED_BY)) return null;
  // What follows the reason's first words is the target a `clicked` did writes.
  const cover = parseBrowserDid(`clicked ${reason.slice(COVERED_BY.length)}`);
  if (cover?.kind !== 'clicked') return null;
  for (const item of walk?.items ?? []) {
    if (item.t === 'c' && item.ref === cover.ref && coveredReason(item.ref, item.role, item.name) === reason) {
      return [item.ref, refInfo(item)];
    }
  }
  return [cover.ref, { role: cover.role, name: cover.name }];
}

/**
 * BROWSER_ERROR; the codes that end with a fresh list get one under the act cap. Its refs: the controls of the list
 * part shown, and the cover a shown `covered by` reason names.
 */
export function errorText(
  code: BrowserErrorCode,
  reason: string | null,
  list: (ListView & { facts: PageFacts }) | null = null,
): ShownText {
  if (list === null || !isWebUrl(list.facts.url)) return { text: formatErrorText(code, reason), refs: new Map() };
  const { facts } = list;
  const { text, shown } = fitList({ ...list, offset: 0, find: null }, ACT_LIST_MAX_BYTES, (part, lines) =>
    formatErrorText(code, reason, { url: facts.url, title: facts.title, part, lines }),
  );
  const refs = shownRefs(shown);
  const cover = shownCover(code, reason, list.walk);
  if (cover !== null && !refs.has(cover[0])) refs.set(cover[0], cover[1]);
  return { text, refs };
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

/** The lines a find excerpt keeps before and after each line with the words. */
const EXCERPT_LINES = 2;

/** A find piece: a paragraph or an excerpt of one, and what goes before it in a body after another piece. */
interface FindPiece {
  text: string;
  gap: string;
}

/**
 * A paragraph `find` kept, as the pieces of a find body: itself, or when it passes the read cap, its excerpts, so a
 * match past the cap is shown. An excerpt is a line with every word (else, when no line holds them all, with any of
 * them) and up to {@link EXCERPT_LINES} lines before and after it, whole lines, nearest first and each only while the
 * excerpt still fits the read cap, so long lines around a match never push it out; excerpts that overlap or touch
 * merge while they fit together, and each run of lines left out is a line `…` while the excerpt still fits, so a line
 * with the words that fits the cap alone is never cut.
 */
function findPieces(paragraph: string, words: readonly string[]): FindPiece[] {
  if (capRead(paragraph) === paragraph) return [{ text: paragraph, gap: '\n\n' }];
  const lines = paragraph.split('\n');
  let hits = lines.flatMap((line, i) => (hasReadWords(line, words) ? [i] : []));
  if (hits.length === 0) hits = lines.flatMap((line, i) => (words.some((w) => hasReadWords(line, [w])) ? [i] : []));
  const end = lines.length - 1;
  const chars = [0];
  const bytes = [0];
  for (const line of lines) {
    chars.push(chars[chars.length - 1]! + line.length + 1);
    bytes.push(bytes[bytes.length - 1]! + Buffer.byteLength(line, 'utf8') + 1);
  }
  // Lines `from`..`to` with a line `…` before and after where lines are left out (2 characters, 4 bytes each).
  const fits = (from: number, to: number): boolean => {
    const marks = (from > 0 ? 2 : 0) + (to < end ? 2 : 0);
    return (
      chars[to + 1]! - chars[from]! - 1 + marks <= READ_MAX_CHARS &&
      bytes[to + 1]! - bytes[from]! - 1 + 2 * marks <= READ_MAX_BYTES
    );
  };
  const spans: Array<{ from: number; to: number }> = [];
  for (const hit of hits) {
    let from = hit;
    let to = hit;
    let before = true;
    let after = true;
    for (let d = 1; d <= EXCERPT_LINES; d += 1) {
      if (before && hit - d >= 0) {
        if (fits(hit - d, to)) from = hit - d;
        else before = false;
      }
      if (after && hit + d <= end) {
        if (fits(from, hit + d)) to = hit + d;
        else after = false;
      }
    }
    const last = spans[spans.length - 1];
    if (last !== undefined && from <= last.to + 1) {
      if (fits(last.from, Math.max(last.to, to))) {
        last.to = Math.max(last.to, to);
        continue;
      }
      if (hit <= last.to) continue;
      from = last.to + 1;
    }
    spans.push({ from, to });
  }
  return spans.map(({ from, to }, k) => {
    let text = lines.slice(from, to + 1).join('\n');
    if (k === 0 && from > 0 && capRead(`…\n${text}`) === `…\n${text}`) text = `…\n${text}`;
    if (k === spans.length - 1 && to < end && capRead(`${text}\n…`) === `${text}\n…`) text = `${text}\n…`;
    return { text, gap: k === 0 ? '\n\n' : '\n…\n' };
  });
}

/**
 * A link destination a Work read writes: one `web_fetch` takes, or an `http:` or `https:` address on this machine, as
 * a Work tab opens it.
 */
function workLinkAllowed(href: string): boolean {
  if (fetchAllowed(href)) return true;
  if (href.length > MAX_FETCH_URL_CHARS) return false;
  let url: URL;
  try {
    url = new URL(href);
  } catch {
    return false;
  }
  return (
    (url.protocol === 'http:' || url.protocol === 'https:') &&
    url.username === '' &&
    url.password === '' &&
    isLoopbackHostname(url.hostname)
  );
}

/**
 * The page as Markdown, cleaned and cut like a `web_fetch` page: its part from `offset`, or the paragraphs with `find`.
 * MAIN walked the text and links from the live page; each link is the address the tab goes to, written when `web_fetch`
 * takes it or, in Work, when it is on this machine. A text cut before the
 * end of the page (MAIN cut its walk, or it passed `PAGE_MAX_CHARS`) ends before the word the cut may have split, and
 * its last part, and a find in it, say the rest was not read. A find body whose one paragraph passed the read cap
 * ends before the word its cut split too: the agent may keep the result shortened, so no reader of it can tell the cut
 * from its length. A part the read cap shortens ends where {@link partEnd} says, on a whole word, and the next part
 * starts there.
 */
export function readPart(
  read: AgentTabRead,
  offset: number,
  find: string | null,
  mode: ChatMode = 'chat',
): { part: BrowserTextPart; body: string } {
  let cut = read.cut;
  const steps = stepsText(read.steps, mode === 'work' ? workLinkAllowed : fetchAllowed);
  const clean = collapseBlankLines(cleanText(steps)).trim();
  const capped = capChars(clean, PAGE_MAX_CHARS);
  if (capped.length < clean.length) cut = true;
  const whole = cut ? withoutEdgeWords(capped, false, true) : capped;
  if (find !== null) {
    const words = splitWords(find);
    const kept = paragraphs(whole)
      .filter((p) => hasReadWords(p, words))
      .flatMap((p) => findPieces(p, words));
    let body = '';
    let shown = 0;
    for (const p of kept) {
      const next = body === '' ? p.text : `${body}${p.gap}${p.text}`;
      if (capRead(next) !== next) {
        if (shown === 0) {
          body = withoutEdgeWords(capRead(p.text), false, true);
          shown = 1;
        }
        break;
      }
      body = next;
      shown += 1;
    }
    return { part: { kind: 'find', words: find, paragraphs: kept.length, shown, cut }, body };
  }
  let start = Math.min(Math.max(0, Math.trunc(offset)), whole.length);
  const at = whole.charCodeAt(start);
  // An offset the model chose may fall inside a surrogate pair.
  if (start > 0 && at >= 0xdc00 && at <= 0xdfff) start -= 1;
  const rest = whole.slice(start);
  let body = capRead(rest);
  if (body.length < rest.length) body = rest.slice(0, partEnd(rest, body.length));
  return { part: { kind: 'chars', start, end: start + body.length, total: whole.length, cut }, body };
}

/** White space of a read: an address end but `<`, `>`, `"` and a back-tick, which a link's markup may hold. */
function isReadSpace(ch: string): boolean {
  return ch !== '<' && ch !== '>' && ch !== '"' && ch !== '`' && isAddressEnd(ch);
}

/**
 * Where a read part the cap shortened to `cap` characters of `rest` ends: at the last line end the cap reaches (the
 * character just past it too) with white space before it past the first character, so each line, and each link on
 * it, stays whole; else at the last white space it reaches, never inside a link's destination, which holds none; with
 * no white space past the first character (one word longer than the cap), at the cap.
 */
function partEnd(rest: string, cap: number): number {
  let first = 1;
  while (first <= cap && !isReadSpace(rest[first]!)) first += 1;
  if (first > cap) return cap;
  for (let i = cap; i > first; i -= 1) if (rest[i] === '\n') return i;
  let edge = cap;
  while (!isReadSpace(rest[edge]!)) edge -= 1;
  return edge;
}

/** BROWSER_TEXT: the read part the model reads. */
export function readText(
  facts: PageFacts,
  read: AgentTabRead,
  offset: number,
  find: string | null,
  mode: ChatMode = 'chat',
): string {
  const { part, body } = readPart(read, offset, find, mode);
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
 * Whether a read part's body was cut out of the page text at its start or inside a word at its end. A page part names
 * its start; one that says `next offset` ends on a whole word unless it holds no white space past its first character
 * ({@link partEnd}), and the text itself ends before a word a cut of the page split; a find body ends before the word
 * its cut split.
 */
function readCuts(part: string, body: string): { head: boolean; tail: boolean } {
  if (!part.startsWith('characters ')) return { head: false, tail: false };
  let edge = body.length - 1;
  while (edge > 0 && !isReadSpace(body[edge]!)) edge -= 1;
  return {
    head: !part.startsWith('characters 0-'),
    tail: edge === 0 && !part.endsWith('; end of page') && !part.endsWith('; rest of page not read'),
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
    const agentCut = result.body.indexOf(AGENT_CUT_NOTE);
    const kept = agentCut === -1 ? result.body : result.body.slice(0, agentCut);
    const cuts = readCuts(result.part, kept);
    const body = withoutEdgeWords(kept, cuts.head, cuts.tail || agentCut !== -1);
    if (body !== '') adds.push({ text: body, headCut: cuts.head });
  }
  return adds;
}

export function shotText(facts: PageFacts, image: { width: number; height: number }): string {
  return formatShotText({ url: facts.url, title: facts.title, width: image.width, height: image.height });
}
