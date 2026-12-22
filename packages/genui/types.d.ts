/**
 * The wire and store types of the generated UI (docs/intelligent-ui.md 7.2, 9.3, 12). The engine
 * (`crates/mlx-genui/src/wire.rs`) sends and takes exactly these shapes; the host and the page import them from here.
 */

export type UiValue = null | boolean | number | string | UiValue[] | { [key: string]: UiValue };
export type UiTone = 'neutral' | 'info' | 'success' | 'warning' | 'danger';

export interface UiNode {
  id: string;
  /** A catalog tag (section 5), or 'Group' (draw the kids only), or 'Broken' (props.reason: string). */
  tag: string;
  props: { [name: string]: UiValue };
  /** Containers only. */
  kids?: string[];
  /** Inline tags only (section 5.1). */
  text?: string;
  /** Phase 3: `when` is falsy. The client skips the node and its kids. */
  hidden?: true;
}

export type UiErrorCode = 'syntax' | 'limit' | 'expr' | 'name' | 'prop' | 'state' | 'required';

export interface UiError {
  line: number;
  col: number;
  code: UiErrorCode;
  message: string;
}

export type UiFenceStatus = 'streaming' | 'settled' | 'broken' | 'waiting' | 'failed';

export interface UiFenceMeta {
  kind: 'inline' | 'pass';
  /** 'waiting' and 'failed': pass fences only. */
  status: UiFenceStatus;
  /** The first 32 UTF-16 units of the fence body (the marker body for a pass fence). */
  head: string;
  roots: string[];
  /** At most 20, then one `limit` error "N more errors". */
  errors: UiError[];
  /** Once settled: the state names that an expression reads. A control of any other name changes nothing else. */
  reads?: string[];
  /** Present once settled. */
  key?: string;
  /** Pass fences with an error: the pass text, for "Show source". */
  source?: string;
}

export interface UiLive {
  values: { [name: string]: UiValue };
  /** Ids of the Button and Option nodes that sent. */
  sent: string[];
  /** Per client id, the `n` of the last input the host applied (at most 8 clients), so a client drops its echo. */
  echo?: { [client: string]: number };
}

export type UiOp =
  | { op: 'fence'; e: number; f: number; meta: UiFenceMeta }
  | { op: 'node'; e: number; f: number; node: UiNode }
  | { op: 'text'; e: number; f: number; id: string; append: string }
  | { op: 'kids'; e: number; f: number; id: string; append: string[] }
  | { op: 'del'; e: number; f: number; ids: string[] }
  | { op: 'live'; e: number; f: number; live: UiLive }
  /** Fences with ordinal >= from of entry e are gone (from 0: every fence of the entry). */
  | { op: 'drop'; e: number; from: number }
  /** Every entry >= from is gone. */
  | { op: 'cut'; from: number };

/** `nodes` lists parents before their children. */
export interface UiFence {
  f: number;
  meta: UiFenceMeta;
  nodes: UiNode[];
  live?: UiLive;
}

export interface UiEntry {
  e: number;
  fences: UiFence[];
}

export interface UiStoredPass {
  text: string;
  status: 'settled' | 'failed';
  rounds: number;
  model: string;
  at: number;
}

export interface UiStoredFence {
  /** `<entry>:<ordinal>:<hash>` (section 2). */
  key: string;
  values?: { [name: string]: UiValue };
  /** Node ids of the Buttons and Options that sent. */
  sent?: string[];
  /** Pass fences: the pass result (section 14). Written by the pass runner; engine records never carry it. */
  pass?: UiStoredPass;
  /** Last change, ms since the epoch. */
  at: number;
}

export interface UiStoredFile {
  v: 1;
  fences: { [key: string]: UiStoredFence };
}

export interface UiTextChange {
  entry: number;
  /** Text added at the end since the last call. */
  append?: string;
  /** The whole text. Wins over `append`. Required the first time an entry is seen. */
  text?: string;
  /** The entry left `Conversation.open`. */
  done: boolean;
}

export interface UiInput {
  entry: number;
  ordinal: number;
  key: string;
  /** A state name that at least one control of the fence binds. */
  name: string;
  value: UiValue;
  /** A random id per page store or phone UiStore, at most 64 characters. */
  client: string;
  /** Rises by one per input of this client. */
  n: number;
}

export interface UiEvent {
  entry: number;
  ordinal: number;
  key: string;
  /** The Button or Option node id; "" for Fix. */
  node: string;
  kind: 'send' | 'fix';
}

/** Why the engine did not apply a call: a wrong key or fence, a fence still streaming, a value no control takes. */
export type UiRefusal = 'ui-stale' | 'ui-not-ready' | 'bad-input';

export interface UiResult {
  ops: UiOp[];
  /** Fences whose stored record changed: the host writes them (section 12.2). */
  store?: UiStoredFence[];
  /** Marker fences that settled with no stored pass result (section 14). */
  asks?: UiPassAsk[];
  /** `input`, `pass` and `passFailed` only: the call changed nothing. */
  refused?: UiRefusal;
}

export interface UiPassAsk {
  entry: number;
  ordinal: number;
  key: string;
  intent: string;
  data: UiValue;
  /** Up to 4,000 UTF-16 units of the answer text before the marker. */
  context: string;
}

export interface UiSentResult {
  result: UiResult;
  /** The hidden note text, or null when the fence has no values (a send) or the event is stale. */
  note: string | null;
  stale: boolean;
}
