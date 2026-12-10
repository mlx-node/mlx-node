/**
 * MAIN's reply to one agent-tab op, read field by field before anything formats it: exact keys, typed values, the
 * count caps of a walk and a read and `REPLY_MAX_CHARS` over all its strings together. Anything else is not a reply.
 */

import {
  READ_CHARS_MAX,
  READ_STEPS_MAX,
  READ_TAGS,
  REPLY_MAX_CHARS,
  SHOT_MAX_BYTES,
  WALK_ITEMS_MAX,
  WALK_SECTIONS_MAX,
  type AgentTabAnswer,
  type AgentTabErrorCode,
  type AgentTabRead,
  type AgentTabReply,
  type PageEvent,
  type PageFacts,
  type Pos,
  type ReadStep,
  type ReadTag,
  type Walk,
  type WalkItem,
} from '../browser/main-wire.js';

export const AGENT_TAB_ERROR_CODES: readonly AgentTabErrorCode[] = [
  'no-tab',
  'unknown-ref',
  'stale-ref',
  'not-clickable',
  'not-editable',
  'no-option',
  'blocked',
  'load-failed',
  'timeout',
  'user-control',
  'stopped',
  'hidden',
  'no-window',
  'page-changed',
  'failed',
  'sent-taken-over',
  'sent-stopped',
];

const EVENTS_MAX = 8;
/** A control's states and options: the walk sends at most 11 and 8; more is not a walk. */
const LIST_FIELD_MAX = 64;
const REASON_MAX_CHARS = 400;
/** Chromium's URL cap: the tab goes to no longer address, and MAIN sends no longer link. */
const HREF_MAX_CHARS = 2 * 1024 * 1024;

type Fields = Record<string, unknown>;

/** Counts the characters of every string read, and fails once they pass the cap. */
class Budget {
  used = 0;

  take(text: string): boolean {
    this.used += text.length;
    return this.used <= REPLY_MAX_CHARS;
  }
}

function exact(value: unknown, keys: readonly string[]): Fields | null {
  if (typeof value !== 'object' || value === null || Array.isArray(value)) return null;
  const own = Object.keys(value);
  if (own.length !== keys.length || !keys.every((k) => Object.hasOwn(value, k))) return null;
  return value as Fields;
}

function str(value: unknown, budget: Budget): value is string {
  return typeof value === 'string' && budget.take(value);
}

function strOrNull(value: unknown, budget: Budget): boolean {
  return value === null || str(value, budget);
}

function count(value: unknown): value is number {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 0;
}

function size(value: unknown): boolean {
  return typeof value === 'number' && Number.isFinite(value) && value >= 0;
}

function bool(value: unknown): value is boolean {
  return typeof value === 'boolean';
}

function strings(value: unknown, budget: Budget): boolean {
  return Array.isArray(value) && value.length <= LIST_FIELD_MAX && value.every((item: unknown) => str(item, budget));
}

function isPos(value: unknown): value is Pos {
  return value === 'v' || value === 'b' || value === 'a';
}

/** The byte count base64 `text` decodes to, or null when it is not base64. */
function base64Bytes(text: string): number | null {
  if (text === '' || text.length % 4 !== 0) return null;
  let pad = 0;
  for (let i = 0; i < text.length; i++) {
    const c = text.charCodeAt(i);
    if (c === 61) {
      pad += 1;
      continue;
    }
    if (pad > 0) return null;
    const ok = (c >= 65 && c <= 90) || (c >= 97 && c <= 122) || (c >= 48 && c <= 57) || c === 43 || c === 47;
    if (!ok) return null;
  }
  return pad <= 2 ? (text.length / 4) * 3 - pad : null;
}

function readEvent(value: unknown, budget: Budget): PageEvent | null {
  const kind = typeof value === 'object' && value !== null ? (value as Fields).kind : undefined;
  if (kind === 'alert' || kind === 'confirm' || kind === 'prompt') {
    const r = exact(value, ['kind', 'text']);
    return r !== null && str(r.text, budget) ? { kind, text: r.text } : null;
  }
  if (kind === 'window') {
    const r = exact(value, ['kind', 'url', 'opened']);
    return r !== null && str(r.url, budget) && bool(r.opened) ? { kind, url: r.url, opened: r.opened } : null;
  }
  if (kind === 'download') {
    const r = exact(value, ['kind', 'file']);
    return r !== null && str(r.file, budget) ? { kind, file: r.file } : null;
  }
  if (kind === 'file-picker') return exact(value, ['kind']) === null ? null : { kind };
  if (kind === 'blocked' || kind === 'form-window') {
    const r = exact(value, ['kind', 'url']);
    return r !== null && str(r.url, budget) ? { kind, url: r.url } : null;
  }
  return null;
}

function readTarget(value: unknown, budget: Budget): PageFacts['target'] | undefined {
  if (value === null) return null;
  const r = exact(value, ['ref', 'role', 'name']);
  if (r === null || !count(r.ref) || !str(r.role, budget) || !str(r.name, budget)) return undefined;
  return { ref: r.ref, role: r.role, name: r.name };
}

const PAGE_KEYS = [
  'url',
  'title',
  'loading',
  'newDocument',
  'urlChanged',
  'titleChanged',
  'target',
  'picked',
  'pressed',
  'stayed',
  'events',
] as const;

function readPage(value: unknown, budget: Budget): PageFacts | null {
  const r = exact(value, PAGE_KEYS);
  if (r === null) return null;
  if (!str(r.url, budget) || !str(r.title, budget)) return null;
  if (!bool(r.loading) || !bool(r.newDocument) || !bool(r.urlChanged) || !bool(r.titleChanged) || !bool(r.stayed))
    return null;
  const target = readTarget(r.target, budget);
  if (target === undefined || !strOrNull(r.picked, budget)) return null;
  if (r.pressed !== null && r.pressed !== 'Enter' && r.pressed !== 'Tab') return null;
  if (!Array.isArray(r.events) || r.events.length > EVENTS_MAX) return null;
  const events: PageEvent[] = [];
  for (const item of r.events as unknown[]) {
    const event = readEvent(item, budget);
    if (event === null) return null;
    events.push(event);
  }
  return {
    url: r.url,
    title: r.title,
    loading: r.loading,
    newDocument: r.newDocument,
    urlChanged: r.urlChanged,
    titleChanged: r.titleChanged,
    target,
    picked: r.picked as string | null,
    pressed: r.pressed,
    stayed: r.stayed,
    events,
  };
}

const CONTROL_KEYS = ['t', 'ref', 'role', 'name', 'hint', 'states', 'value', 'options', 'more', 'pos', 'sec'] as const;

function readItem(value: unknown, budget: Budget): WalkItem | null {
  const t = typeof value === 'object' && value !== null ? (value as Fields).t : undefined;
  if (t === 'c') {
    const r = exact(value, CONTROL_KEYS);
    if (r === null || !count(r.ref) || !str(r.role, budget) || !str(r.name, budget)) return null;
    if (!strOrNull(r.hint, budget) || !strings(r.states, budget) || !strOrNull(r.value, budget)) return null;
    if (r.options !== null && !strings(r.options, budget)) return null;
    if (!count(r.more) || !isPos(r.pos) || !count(r.sec)) return null;
    return {
      t,
      ref: r.ref,
      role: r.role,
      name: r.name,
      hint: r.hint as string | null,
      states: r.states as string[],
      value: r.value as string | null,
      options: r.options as string[] | null,
      more: r.more,
      pos: r.pos,
      sec: r.sec,
    };
  }
  if (t === 'h') {
    const r = exact(value, ['t', 'level', 'text', 'pos', 'sec']);
    if (r === null || !count(r.level) || r.level < 1 || r.level > 6 || !str(r.text, budget)) return null;
    return isPos(r.pos) && count(r.sec) ? { t, level: r.level, text: r.text, pos: r.pos, sec: r.sec } : null;
  }
  if (t === 'm') {
    const r = exact(value, ['t', 'role', 'text', 'pos', 'sec']);
    if (r === null || (r.role !== 'alert' && r.role !== 'status') || !str(r.text, budget)) return null;
    return isPos(r.pos) && count(r.sec) ? { t, role: r.role, text: r.text, pos: r.pos, sec: r.sec } : null;
  }
  if (t === 'f') {
    const r = exact(value, ['t', 'name', 'pos', 'sec']);
    if (r === null || !str(r.name, budget)) return null;
    return isPos(r.pos) && count(r.sec) ? { t, name: r.name, pos: r.pos, sec: r.sec } : null;
  }
  return null;
}

function readWalk(value: unknown, budget: Budget): Walk | null | undefined {
  if (value === null) return null;
  const r = exact(value, ['doc', 'vw', 'vh', 'modal', 'cut', 'sections', 'items']);
  if (r === null || !str(r.doc, budget) || r.doc.length > 64 || !size(r.vw) || !size(r.vh)) return undefined;
  if (!strOrNull(r.modal, budget) || !bool(r.cut)) return undefined;
  if (!Array.isArray(r.sections) || r.sections.length > WALK_SECTIONS_MAX) return undefined;
  if (!Array.isArray(r.items) || r.items.length > WALK_ITEMS_MAX) return undefined;
  const sections: Walk['sections'] = [];
  for (const item of r.sections as unknown[]) {
    const s = exact(item, ['id', 'role', 'name']);
    if (s === null || !count(s.id) || !str(s.role, budget) || !strOrNull(s.name, budget)) return undefined;
    sections.push({ id: s.id, role: s.role, name: s.name as string | null });
  }
  const items: WalkItem[] = [];
  for (const item of r.items as unknown[]) {
    const read = readItem(item, budget);
    if (read === null) return undefined;
    items.push(read);
  }
  return {
    doc: r.doc,
    vw: r.vw as number,
    vh: r.vh as number,
    modal: r.modal as string | null,
    cut: r.cut,
    sections,
    items,
  };
}

function isReadTag(value: unknown): value is ReadTag {
  return (READ_TAGS as readonly unknown[]).includes(value);
}

/** One step of a read, its text or link address counted into `chars`; null when it is not one. */
function readStep(value: unknown, budget: Budget, chars: { n: number }): ReadStep | null {
  const t = typeof value === 'object' && value !== null ? (value as Fields).t : undefined;
  if (t === 'text') {
    const r = exact(value, ['t', 's']);
    if (r === null || !str(r.s, budget)) return null;
    chars.n += r.s.length;
    return { t, s: r.s };
  }
  if (t === 'open' || t === 'close') {
    const r = exact(value, ['t', 'tag']);
    return r !== null && isReadTag(r.tag) ? { t, tag: r.tag } : null;
  }
  if (t === 'link') {
    const r = exact(value, ['t', 'href']);
    if (r === null || !str(r.href, budget) || r.href.length > HREF_MAX_CHARS) return null;
    chars.n += r.href.length;
    return { t, href: r.href };
  }
  if (t === 'unlink') return exact(value, ['t']) === null ? null : { t };
  return null;
}

function readRead(value: unknown, budget: Budget): AgentTabRead | null | undefined {
  if (value === null) return null;
  const r = exact(value, ['steps', 'cut']);
  if (r === null || !bool(r.cut) || !Array.isArray(r.steps) || r.steps.length > READ_STEPS_MAX) return undefined;
  const steps: ReadStep[] = [];
  const chars = { n: 0 };
  for (const item of r.steps as unknown[]) {
    const step = readStep(item, budget, chars);
    if (step === null || chars.n > READ_CHARS_MAX) return undefined;
    steps.push(step);
  }
  return { steps, cut: r.cut };
}

function readImage(value: unknown, budget: Budget): { data: string; width: number; height: number } | null | undefined {
  if (value === null) return null;
  const r = exact(value, ['data', 'width', 'height']);
  if (r === null || !str(r.data, budget)) return undefined;
  const decoded = base64Bytes(r.data);
  if (decoded === null || decoded > SHOT_MAX_BYTES) return undefined;
  if (!count(r.width) || !count(r.height)) return undefined;
  return { data: r.data, width: r.width, height: r.height };
}

/** A reply exactly as `main-wire.ts` shapes it, or null. */
export function readAgentTabReply(value: unknown): AgentTabReply | null {
  const budget = new Budget();
  const ok = typeof value === 'object' && value !== null ? (value as Fields).ok : undefined;
  if (ok === true) {
    const r = exact(value, ['ok', 'page', 'walk', 'read', 'image']);
    if (r === null) return null;
    const page = readPage(r.page, budget);
    const walk = page === null ? undefined : readWalk(r.walk, budget);
    const read = walk === undefined ? undefined : readRead(r.read, budget);
    const image = read === undefined ? undefined : readImage(r.image, budget);
    if (page === null || walk === undefined || read === undefined || image === undefined) return null;
    return { ok, page, walk, read, image };
  }
  if (ok === false) {
    const r = exact(value, ['ok', 'code', 'reason', 'page', 'walk']);
    if (r === null || !AGENT_TAB_ERROR_CODES.includes(r.code as AgentTabErrorCode)) return null;
    if ((r.code === 'sent-taken-over' || r.code === 'sent-stopped') && (r.reason !== null || r.walk !== null)) {
      return null;
    }
    if (r.reason !== null && (!str(r.reason, budget) || r.reason.length > REASON_MAX_CHARS)) return null;
    const page = r.page === null ? null : readPage(r.page, budget);
    if (r.page !== null && page === null) return null;
    const walk = readWalk(r.walk, budget);
    if (walk === undefined) return null;
    return { ok, code: r.code as AgentTabErrorCode, reason: r.reason as string | null, page, walk };
  }
  return null;
}

/** A tab number MAIN gave: from 1. */
function isTab(value: unknown): value is number {
  return typeof value === 'number' && Number.isSafeInteger(value) && value >= 1;
}

/**
 * An answer exactly as `main-wire.ts` shapes it: a reply {@link readAgentTabReply} reads, a boolean `admitted`, and
 * the tab the op ran on, which a reply with a walk must name.
 */
export function readAgentTabAnswer(value: unknown): AgentTabAnswer | null {
  const r = exact(value, ['reply', 'admitted', 'tab']);
  if (r === null || !bool(r.admitted) || (r.tab !== null && !isTab(r.tab))) return null;
  const reply = readAgentTabReply(r.reply);
  if (reply === null || (reply.walk !== null && r.tab === null)) return null;
  return { reply, admitted: r.admitted, tab: r.tab };
}
