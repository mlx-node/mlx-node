/**
 * Turns the engine's recorded answers (`crates/mlx-genui/fixtures/ui-<name>.json`) into the conversation events that
 * the iPhone demo replays (`apps/ios/PortatoKit/Sources/PortatoKit/Demo/Fixtures/ui-<name>.json`). The phone has no
 * engine: these events are what a host that builds views sends to a stream that asked for them.
 *
 *   oxnode packages/dashboard/scripts/dev/ui-fixtures.ts
 *
 * Each file is one list of events:
 *
 *   sync  seq 0   the prompts before the first answer, `ui: []`
 *   ops   seq 1…  one event per engine call: the transcript ops of the text (`push`, `text`, and `set` for a whole
 *                 text of an answer it already has) and the call's `ui` ops.
 *                 A call with no text change (an input, a sent press, the UI pass, the end of an answer) is a
 *                 ui-only event (`ops: []`). A call that changed nothing sends nothing. A prompt that the recording
 *                 does not hold is pushed in its own event before its answer.
 *   sync  last    the state after the last event, with the engine's `snapshot` as `ui`, at the seq of that event
 *
 * A settled screen reads the last `sync` only. A streaming screen starts from the first one and plays the rest.
 * Replaying every event after the first `sync` gives the last one.
 */

import { readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

import type { UiEntry, UiOp } from '@mlx-node/genui/types';

const ROOT = join(import.meta.dirname, '..', '..', '..', '..');
export const CRATE_DIR = join(ROOT, 'crates', 'mlx-genui', 'fixtures');
export const IOS_DIR = join(ROOT, 'apps', 'ios', 'PortatoKit', 'Sources', 'PortatoKit', 'Demo', 'Fixtures');

/** The clock of the recordings (`at` in the engine's fixtures). */
const AT = 1766300000000;

interface TextChange {
  entry: number;
  text?: string;
  append?: string;
  done: boolean;
}

interface Step {
  call: 'update' | 'input' | 'sent' | 'pass' | 'cut';
  args: unknown[];
  result: { ops?: UiOp[]; result?: { ops: UiOp[] } };
}

export interface Fixture {
  v: 1;
  name: string;
  about: string;
  entry: number;
  steps: Step[];
  snapshot: UiEntry[];
}

type Entry =
  | { kind: 'user'; ts: number; text: string; promptIndex: number }
  | { kind: 'assistant'; ts: number; text: string };

type TranscriptOp =
  | { op: 'push'; entry: Entry }
  | { op: 'text'; index: number; append: string }
  | { op: 'set'; index: number; entry: Entry };

export type FixtureEvent =
  | {
      type: 'sync';
      seq: number;
      entries: Entry[];
      turns: [];
      turn: null;
      interactions: [];
      notices: [];
      transcriptError: null;
      permissionMarks: [];
      runs: [];
      ui: UiEntry[];
    }
  | { type: 'ops'; seq: number; ops: TranscriptOp[]; ui?: UiOp[] };

/** The prompts of each recording: it holds only the answers. Entry 2 of `broken` is the visible text of Fix. */
const PROMPTS: Record<string, Record<number, string>> = {
  tokyo: { 0: 'Plan three days in Tokyo for me.' },
  genui: { 0: 'Plan a five day trip and help me pick a hotel.' },
  broken: { 0: 'Show the plan as a card.', 2: 'Fix the broken view in your last answer.' },
  budget: { 0: 'Help me with my monthly budget.' },
  widgets: {
    0: 'Show me the other parts.',
    2: 'How far is my setup?',
    4: 'Compare three small cameras for a hiking trip.',
  },
  parts: { 0: 'Plan five nights in Kyoto and help me pick a hotel.' },
  travel: { 0: 'Show me how the save button gets a busy state.', 2: 'Make a page for our three days in Kyoto.' },
  edits: { 0: 'Plan a short trip.', 2: 'What should I pack?' },
};

function sync(seq: number, entries: Entry[], ui: UiEntry[]): FixtureEvent {
  return {
    type: 'sync',
    seq,
    entries: entries.map((entry) => ({ ...entry })),
    turns: [],
    turn: null,
    interactions: [],
    notices: [],
    transcriptError: null,
    permissionMarks: [],
    runs: [],
    ui,
  };
}

function stepOps(step: Step): UiOp[] {
  const ops = step.call === 'sent' ? step.result.result?.ops : step.result.ops;
  if (ops === undefined) throw new Error(`a ${step.call} step without ops`);
  return ops;
}

/** The events of one recording. */
export function fixtureEvents(fixture: Fixture): FixtureEvent[] {
  const prompts = PROMPTS[fixture.name];
  if (prompts === undefined) throw new Error(`no prompts for the fixture ${fixture.name}`);
  const entries: Entry[] = [];
  let promptIndex = 0;
  const prompt = (index: number): Entry => {
    const text = prompts[index];
    if (text === undefined) throw new Error(`${fixture.name}: no prompt for entry ${index}`);
    return { kind: 'user', ts: AT + index * 1000, text, promptIndex: promptIndex++ };
  };
  const first = fixture.steps.flatMap((step) =>
    step.call === 'update' ? (step.args[0] as TextChange[]).filter((change) => change.text !== undefined) : [],
  )[0];
  if (first === undefined) throw new Error(`${fixture.name}: no answer`);
  while (entries.length < first.entry) entries.push(prompt(entries.length));
  const events: FixtureEvent[] = [sync(0, entries, [])];
  const send = (ops: TranscriptOp[], ui: UiOp[]): void => {
    if (ops.length === 0 && ui.length === 0) return;
    const seq = events.length;
    events.push(ui.length === 0 ? { type: 'ops', seq, ops } : { type: 'ops', seq, ops, ui });
  };
  for (const step of fixture.steps) {
    const ops: TranscriptOp[] = [];
    if (step.call === 'update') {
      for (const change of step.args[0] as TextChange[]) {
        if (change.text !== undefined && entries.length > change.entry) {
          if (entries[change.entry]?.kind !== 'assistant')
            throw new Error(`${fixture.name}: text for entry ${change.entry}`);
          const entry: Entry = { kind: 'assistant', ts: AT + change.entry * 1000, text: change.text };
          entries[change.entry] = entry;
          ops.push({ op: 'set', index: change.entry, entry: { ...entry } });
        } else if (change.text !== undefined) {
          const before: TranscriptOp[] = [];
          while (entries.length < change.entry) {
            const entry = prompt(entries.length);
            entries.push(entry);
            before.push({ op: 'push', entry: { ...entry } });
          }
          send(before, []);
          const entry: Entry = { kind: 'assistant', ts: AT + change.entry * 1000, text: change.text };
          entries.push(entry);
          ops.push({ op: 'push', entry: { ...entry } });
        } else if (change.append !== undefined && change.append !== '') {
          const entry = entries[change.entry];
          if (entry?.kind !== 'assistant') throw new Error(`${fixture.name}: text for entry ${change.entry}`);
          entry.text += change.append;
          ops.push({ op: 'text', index: change.entry, append: change.append });
        }
      }
    }
    send(ops, stepOps(step));
  }
  events.push(sync(events.length - 1, entries, fixture.snapshot));
  return events;
}

// MARK: Printing

/** The text width of a string as the formatter counts it: wide East Asian characters take two columns. */
function width(text: string): number {
  let columns = 0;
  for (const char of text) {
    const code = char.codePointAt(0) ?? 0;
    const isWide =
      (code >= 0x1100 && code <= 0x115f) ||
      (code >= 0x2e80 && code <= 0xa4cf) ||
      (code >= 0xac00 && code <= 0xd7a3) ||
      (code >= 0xf900 && code <= 0xfaff) ||
      (code >= 0xfe30 && code <= 0xfe4f) ||
      (code >= 0xff00 && code <= 0xff60) ||
      (code >= 0xffe0 && code <= 0xffe6) ||
      (code >= 0x1f300 && code <= 0x1faff) ||
      (code >= 0x20000 && code <= 0x3fffd);
    columns += isWide ? 2 : 1;
  }
  return columns;
}

type Doc =
  | string
  | { kind: 'line'; soft: boolean }
  | { kind: 'group'; parts: Doc[]; breaks: boolean }
  | { kind: 'indent'; parts: Doc[] }
  | { kind: 'fill'; parts: Doc[] };

const LINE: Doc = { kind: 'line', soft: false };
const SOFT: Doc = { kind: 'line', soft: true };
const PRINT_WIDTH = 120;

function joined(items: Doc[]): Doc[] {
  return items.flatMap((item, index) => (index === 0 ? [item] : [',', LINE, item]));
}

function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value);
}

/** The formatter keeps an array of objects (or of arrays) with more than one member each on one line per item. */
function breaksAlways(items: unknown[]): boolean {
  if (items.length < 2) return false;
  if (items.every((item) => isObject(item) && Object.keys(item).length > 1)) return true;
  return items.every((item) => Array.isArray(item) && item.length > 1);
}

/** A group breaks when one inside it breaks, as the formatter's `propagateBreaks` does. */
function hasBreak(parts: Doc[]): boolean {
  return parts.some((part) => {
    if (typeof part === 'string' || part.kind === 'line') return false;
    return part.kind === 'group' ? part.breaks : hasBreak(part.parts);
  });
}

function group(parts: Doc[], breaks = false): Doc {
  return { kind: 'group', parts, breaks: breaks || hasBreak(parts) };
}

function doc(value: unknown): Doc {
  if (Array.isArray(value)) {
    if (value.length === 0) return '[]';
    if (value.length > 1 && value.every((item) => typeof item === 'number')) {
      const parts = value.flatMap((item, index): Doc[] => {
        const text = index === value.length - 1 ? JSON.stringify(item) : `${JSON.stringify(item)},`;
        return index === 0 ? [text] : [LINE, text];
      });
      return group(['[', { kind: 'indent', parts: [SOFT, { kind: 'fill', parts }] }, SOFT, ']']);
    }
    return group(['[', { kind: 'indent', parts: [SOFT, ...joined(value.map(doc))] }, SOFT, ']'], breaksAlways(value));
  }
  if (isObject(value)) {
    const keys = Object.keys(value);
    if (keys.length === 0) return '{}';
    const members = keys.map((key) => group([JSON.stringify(key), ': ', doc(value[key])]));
    return group(['{', { kind: 'indent', parts: [LINE, ...joined(members)] }, LINE, '}']);
  }
  return JSON.stringify(value);
}

type Mode = 'flat' | 'break';
type Command = { indent: number; mode: Mode; doc: Doc };

/** Whether `next`, then what follows it up to the next line break, fits in `room` columns. */
function fits(next: Command, rest: Command[], room: number): boolean {
  const stack: Command[] = [next];
  let restAt = rest.length;
  let left = room;
  while (left >= 0) {
    let command = stack.pop();
    if (command === undefined) {
      if (restAt === 0) return true;
      command = rest[--restAt];
      if (command === undefined) return true;
    }
    const { indent, mode, doc: part } = command;
    if (typeof part === 'string') {
      left -= width(part);
    } else if (part.kind === 'line') {
      if (mode === 'break') return true;
      if (!part.soft) left -= 1;
    } else {
      const inner = part.kind === 'group' && part.breaks ? 'break' : mode;
      for (let i = part.parts.length - 1; i >= 0; i -= 1)
        stack.push({ indent, mode: inner, doc: part.parts[i] as Doc });
    }
  }
  return false;
}

/** The JSON text that the repo's formatter (Oxfmt, `vp fmt`) leaves as it is. */
export function printJson(value: unknown): string {
  let out = '';
  let column = 0;
  const stack: Command[] = [{ indent: 0, mode: 'break', doc: doc(value) }];
  while (stack.length > 0) {
    const command = stack.pop() as Command;
    const { indent, mode, doc: part } = command;
    if (typeof part === 'string') {
      out += part;
      column += width(part);
      continue;
    }
    switch (part.kind) {
      case 'line':
        if (mode === 'flat') {
          if (!part.soft) {
            out += ' ';
            column += 1;
          }
        } else {
          out = out.trimEnd() + '\n' + ' '.repeat(indent);
          column = indent;
        }
        break;
      case 'indent':
        for (let i = part.parts.length - 1; i >= 0; i -= 1)
          stack.push({ indent: indent + 2, mode, doc: part.parts[i] as Doc });
        break;
      case 'group': {
        const flat: Command = { indent, mode: 'flat', doc: part };
        const inner: Mode =
          mode === 'flat' ? 'flat' : !part.breaks && fits(flat, stack, PRINT_WIDTH - column) ? 'flat' : 'break';
        for (let i = part.parts.length - 1; i >= 0; i -= 1)
          stack.push({ indent, mode: inner, doc: part.parts[i] as Doc });
        break;
      }
      case 'fill': {
        if (mode === 'flat') {
          for (let i = part.parts.length - 1; i >= 0; i -= 1) stack.push({ indent, mode, doc: part.parts[i] as Doc });
          break;
        }
        const [content, separator, second] = part.parts;
        if (content === undefined) break;
        const room = PRINT_WIDTH - column;
        const flatFits = (parts: Doc[]): boolean =>
          fits({ indent, mode: 'flat', doc: { kind: 'group', parts, breaks: false } }, [], room);
        const contentFits = flatFits([content]);
        const at = (doc: Doc, flat: boolean): Command => ({ indent, mode: flat ? 'flat' : 'break', doc });
        if (separator === undefined) {
          stack.push(at(content, contentFits));
        } else if (second === undefined) {
          stack.push(at(separator, contentFits), at(content, contentFits));
        } else {
          const bothFit = flatFits([content, separator, second]);
          stack.push({ indent, mode, doc: { kind: 'fill', parts: part.parts.slice(2) } });
          stack.push(at(separator, bothFit), at(content, contentFits));
        }
        break;
      }
    }
  }
  return out + '\n';
}

/** The iPhone copy of one recording. */
export function fixtureFile(fixture: Fixture): string {
  return printJson(fixtureEvents(fixture));
}

export function fixtureNames(): string[] {
  return readdirSync(CRATE_DIR)
    .filter((name) => name.startsWith('ui-') && name.endsWith('.json'))
    .sort();
}

export function readFixture(file: string): Fixture {
  return JSON.parse(readFileSync(join(CRATE_DIR, file), 'utf8')) as Fixture;
}

function main(): void {
  for (const file of fixtureNames()) {
    const text = fixtureFile(readFixture(file));
    writeFileSync(join(IOS_DIR, file), text);
    console.log(`${file}: ${text.length} bytes`);
  }
}

if (import.meta.main) main();
