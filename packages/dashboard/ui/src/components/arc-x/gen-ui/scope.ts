import type { UiEvent, UiNode, UiTone, UiValue } from '@mlx-node/genui/types';
import { createContext, useContext, useSyncExternalStore, type ReactNode } from 'react';

import type { UiFenceRef, UiFenceState } from '../../../lib/ui-store';
import { isMoney, withUnit } from '../chart/value-format';

/** What the views of one conversation can do: send a message, set a value, build a view again. */
export interface UiAct {
  /** A `Button`, an `Option` or Fix: a message, queued while an answer runs. */
  send(text: string, event: UiEvent): void;
  /** A bound control moved. */
  input(ref: UiFenceRef, name: string, value: UiValue): void;
  /** Try again on a view the app builds for a marker. */
  pass(ref: UiFenceRef): void;
}

/** What a reader chose at each place of a view, by the ids of the nodes. All who draw the place hear of a new choice. */
export class Choices<V> {
  private readonly chosen = new Map<string, V>();
  private readonly listeners = new Set<() => void>();

  get(id: string): V | undefined {
    return this.chosen.get(id);
  }

  set(id: string, value: V): void {
    if (this.chosen.get(id) === value) return;
    this.chosen.set(id, value);
    for (const listener of Array.from(this.listeners)) listener();
  }

  readonly subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  };
}

export function useChoice<V>(choices: Choices<V>, id: string): V | undefined {
  return useSyncExternalStore(choices.subscribe, () => choices.get(id));
}

/** The choices in one view. The view in the chat and its page have the same ones. */
export interface UiChoices {
  /** The `Details` that a person opened or closed. */
  opened: Choices<boolean>;
  /** The step, the tab or the stop that a person picked in each `CodeSteps`, `Tabs` and `Route`. */
  steps: Choices<string>;
}

export const newChoices = (): UiChoices => ({ opened: new Choices(), steps: new Choices() });

/** Everything a part reads besides its own node. */
export interface UiScope extends UiChoices {
  fence: UiFenceState;
  /** Null until the view settled: its inputs and buttons wait until then. */
  ref: UiFenceRef | null;
  act: UiAct | undefined;
  /** The host's values with this page's moves the host has not confirmed on top. */
  values: Readonly<Record<string, UiValue>>;
  /** Buttons and options that sent. */
  sent: ReadonlySet<string>;
  /** Those that sent since this block is on the page, while their check shows. */
  fresh: ReadonlySet<string>;
  /** Seconds each part of the newest batch waits before it enters; a part that is not in it does not move. */
  delays: ReadonlyMap<string, number>;
  /** The view was on the page while its answer streamed. */
  watched: boolean;
  /** Its page is open and covers it. */
  covered: boolean;
  /** Inline Markdown, drawn as the answer draws its words. */
  markdown: (text: string) => ReactNode;
  /** The fence's text, for "Show source". */
  source: string;
}

export const UiScopeContext = createContext<UiScope | null>(null);

export function useUiScope(): UiScope {
  const scope = useContext(UiScopeContext);
  if (scope === null) throw new Error('A part of a view is drawn outside its block.');
  return scope;
}

/** The title of the card a part is in: a chart with the same title does not say it again. */
export const CardTitle = createContext<string | undefined>(undefined);

/** How the numbers of one place (a stat, a column, a chart) read. The phone reads them the same (`UiFormat`). */
export interface NumberStyle {
  /** All of them can be years, and they have no unit: 2026, not 2,026. */
  years: boolean;
  /** Money with cents: $1,580.50, not $1,580.5. */
  cents: boolean;
}

export function numberStyle(values: readonly unknown[], unit: string | undefined): NumberStyle {
  const numbers = values.filter((value): value is number => typeof value === 'number');
  return {
    years:
      numbers.length > 0 &&
      (unit ?? '') === '' &&
      numbers.every((value) => Number.isInteger(value) && value >= 1900 && value <= 2100),
    cents: isMoney(unit) && numbers.some((value) => !Number.isInteger(tidy(value))),
  };
}

const NUMBER = new Intl.NumberFormat('en-US', { maximumFractionDigits: 20 });
const CENTS = new Intl.NumberFormat('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const YEAR = new Intl.NumberFormat('en-US', { useGrouping: false });

/** `value` times ten to the `by`, on its decimal text, so 1.005 stays 1.005. */
function shifted(value: number, by: number): number {
  const [digits, exponent = '0'] = String(value).split('e');
  return Number(`${digits}e${Number(exponent) + by}`);
}

function roundAt(value: number, digits: number): number {
  return Math.sign(value) * shifted(Math.round(shifted(Math.abs(value), digits)), -digits);
}

/** Up to 4 decimals as they are; a longer tail is cut to 2, or to 3 digits under 1 (`tidy` in the engine's `format.rs`). */
function tidy(value: number): number {
  if (roundAt(value, 4) === value) return value;
  const size = Math.abs(value);
  return size >= 1 ? roundAt(value, 2) : roundAt(value, 2 - Math.floor(Math.log10(size)));
}

export function numberText(value: number, style: NumberStyle): string {
  if (style.years) return YEAR.format(value);
  return (style.cents ? CENTS : NUMBER).format(tidy(value));
}

/** A value with its unit, or as it is when the model wrote the unit into it ("$1,200" with unit "$"). */
export function withUnitOnce(text: string, unit: string | undefined): string {
  if (unit === undefined || text === '' || text.startsWith(unit) || text.endsWith(unit)) return text;
  return withUnit(text, unit);
}

/**
 * The reading of a `Stat` and the unit that stands after it: a currency sign is a part of the reading. The dash of a
 * value that failed has no unit.
 */
export function statReading(value: UiValue | undefined, unit: string | undefined): { text: string; unit?: string } {
  const text = typeof value === 'number' ? numberText(value, numberStyle([value], unit)) : shown(value);
  if (text === '—' || unit === undefined) return { text };
  if (isMoney(unit)) return { text: withUnitOnce(text, unit) };
  return text.endsWith(unit) ? { text } : { text, unit };
}

/** A number or a string as the view shows it; the phone shows the same. */
export function shown(value: UiValue | undefined): string {
  if (typeof value === 'number') return numberText(value, numberStyle([value], undefined));
  if (typeof value === 'string') return value;
  if (typeof value === 'boolean') return value ? 'Yes' : 'No';
  return '';
}

export function stringProp(node: UiNode, name: string): string | undefined {
  const value = node.props[name];
  return typeof value === 'string' && value !== '' ? value : undefined;
}

export function numberProp(node: UiNode, name: string): number | undefined {
  const value = node.props[name];
  return typeof value === 'number' && Number.isFinite(value) ? value : undefined;
}

export function flag(node: UiNode, name: string): boolean {
  return node.props[name] === true;
}

/** The words of an inline tag: its children, else the prop. */
export function words(node: UiNode, name = 'text'): string {
  if (node.text !== undefined && node.text !== '') return node.text;
  return shown(node.props[name]);
}

/** The five tones a view may name; any other word is neutral. */
export function toneOf(value: UiValue | undefined): UiTone {
  return value === 'info' || value === 'success' || value === 'warning' || value === 'danger' ? value : 'neutral';
}

/** The kids of a node that draw, optionally only those of one tag. */
export function kidsOf(nodes: ReadonlyMap<string, UiNode>, node: UiNode, tag?: string): UiNode[] {
  const out: UiNode[] = [];
  for (const id of node.kids ?? []) {
    const kid = nodes.get(id);
    if (kid === undefined || kid.hidden === true) continue;
    if (tag === undefined || kid.tag === tag) out.push(kid);
  }
  return out;
}

/** One option of a `Select` or a `Segmented`: a string, or `{label, value}`. */
export interface UiOption {
  label: string;
  value: UiValue;
}

export function optionsOf(node: UiNode): UiOption[] {
  const list = node.props.options;
  if (!Array.isArray(list)) return [];
  const out: UiOption[] = [];
  for (const option of list) {
    if (typeof option === 'string') {
      out.push({ label: option, value: option });
      continue;
    }
    if (option === null || typeof option !== 'object' || Array.isArray(option)) continue;
    const value = option.value;
    if (value === undefined || value === null) continue;
    const label = option.label;
    out.push({ label: label === undefined || label === null ? shown(value) : shown(label), value });
  }
  return out;
}

/** The event a Button or an Option sends. */
export function sendEvent(ref: UiFenceRef, node: string): UiEvent {
  return { entry: ref.entry, ordinal: ref.ordinal, key: ref.key, node, kind: 'send' };
}
