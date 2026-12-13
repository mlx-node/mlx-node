/**
 * Runs a real sandboxed preload (`src/preload/*.cts`) in a test. Vite does not compile `.cts`, so oxc-node strips the
 * types and turns its imports and exports into calls this loader answers, and `node:vm` runs it in this realm. The
 * only module it can import is the `electron` the test hands in: any other import throws, as a relative `require`
 * does in a sandboxed preload. `document`, `window`, `MutationObserver`, `ResizeObserver` and `IntersectionObserver`
 * are what the test passes, `undefined` by default, so the preload's DOM half stays off unless a test plays the page.
 * `HTMLFormElement` and `Element` are this file's {@link FakeForm} and {@link FakeElement}.
 */

import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { runInThisContext } from 'node:vm';

import { transformModuleRunner } from '@oxc-node/core';

import type { FieldInfo } from '../src/preload/frame.cjs';

export type FramePreload = typeof import('../src/preload/frame.cjs');

export interface PreloadScope {
  electron: unknown;
  document?: unknown;
  window?: unknown;
  MutationObserver?: unknown;
  ResizeObserver?: unknown;
  IntersectionObserver?: unknown;
}

const RUNNER_NAMES = [
  '__vite_ssr_import__',
  '__vite_ssr_dynamic_import__',
  '__vite_ssr_exports__',
  '__vite_ssr_exportAll__',
  '__vite_ssr_import_meta__',
] as const;

/** Runs `src/preload/<name>.cts` once and returns its exports. */
export function loadPreload<T>(name: 'frame' | 'index', scope: PreloadScope): T {
  const file = fileURLToPath(new URL(`../src/preload/${name}.cts`, import.meta.url));
  // A `.ts` name: oxc-node compiles ES module syntax only in a file it may treat as an ES module.
  const { code, esm } = transformModuleRunner(`${file.slice(0, -'.cts'.length)}.preload.ts`, readFileSync(file), true);
  if (!esm) throw new Error(`${name}.cts did not compile as a module`);
  const exports: Record<string, unknown> = {};
  const load = (specifier: string): unknown => {
    if (specifier !== 'electron') throw new Error(`a sandboxed preload cannot import ${specifier}`);
    return scope.electron;
  };
  const refuse = (specifier: string): never => {
    throw new Error(`a sandboxed preload cannot import ${specifier}`);
  };
  const globals = [
    'document',
    'window',
    'MutationObserver',
    'ResizeObserver',
    'IntersectionObserver',
    'HTMLFormElement',
    'Element',
  ];
  const run = runInThisContext(`(function (${[...RUNNER_NAMES, ...globals].join(', ')}) {"use strict";\n${code}\n})`, {
    filename: file,
  }) as (...args: unknown[]) => void;
  const exportAll = (): never => {
    throw new Error('a sandboxed preload cannot re-export a module');
  };
  run(
    load,
    refuse,
    exports,
    exportAll,
    { url: `file://${file}` },
    scope.document,
    scope.window,
    scope.MutationObserver,
    scope.ResizeObserver,
    scope.IntersectionObserver,
    FakeForm,
    FakeElement,
  );
  return exports as T;
}

/** What a preload hands `contextBridge.executeInMainWorld`. */
export interface MainWorldScript {
  func: (...args: unknown[]) => unknown;
  args?: unknown[];
}

/**
 * An `electron` whose `ipcRenderer` records every send and keeps every listener, and whose `contextBridge` keeps every
 * script handed to `executeInMainWorld` without running it.
 */
export function fakeElectron(): {
  electron: unknown;
  sent: Array<{ channel: string; args: unknown[] }>;
  listeners: Map<string, (event: unknown, ...args: unknown[]) => void>;
  mainWorld: MainWorldScript[];
} {
  const sent: Array<{ channel: string; args: unknown[] }> = [];
  const listeners = new Map<string, (event: unknown, ...args: unknown[]) => void>();
  const mainWorld: MainWorldScript[] = [];
  const ipcRenderer = {
    send: (channel: string, ...args: unknown[]): void => {
      sent.push({ channel, args });
    },
    on: (channel: string, listener: (event: unknown, ...args: unknown[]) => void): unknown => {
      listeners.set(channel, listener);
      return ipcRenderer;
    },
  };
  const contextBridge = {
    executeInMainWorld: (script: MainWorldScript): void => {
      mainWorld.push(script);
    },
  };
  return { electron: { ipcRenderer, contextBridge }, sent, listeners, mainWorld };
}

/**
 * Runs a main-world script as Electron does: rebuilt from its source alone, so it can reach nothing of the file that
 * made it, with `world` as the page's `window` and copies of its arguments.
 */
export function runInMainWorld(script: MainWorldScript, world: unknown): unknown {
  const rebuild = runInThisContext(`(function (window) {"use strict"; return (${script.func.toString()}); })`) as (
    window: unknown,
  ) => (...args: unknown[]) => unknown;
  return rebuild(world)(...structuredClone(script.args ?? []));
}

/** A page's main world with `navigator.credentials` and `PublicKeyCredential`, for {@link runInMainWorld}. */
export interface PasskeyWorld {
  window: unknown;
  /** What the page's own `credentials.get` and `create` were called with, in order. */
  calls: Array<{ op: 'get' | 'create'; self: unknown; args: unknown[] }>;
  /** What the wrapper posted to the page's window, each a structured clone, with its target origin. */
  posted: Array<{ message: unknown; target: unknown }>;
  credentials: { get(...args: unknown[]): unknown; create(...args: unknown[]): unknown };
  /** The page's own `PublicKeyCredential`. */
  credential: {
    isConditionalMediationAvailable(): Promise<boolean>;
    getClientCapabilities(): Promise<Record<string, boolean>>;
  };
}

/**
 * A main world whose `credentials.get` and `create` answer with `answer` (a promise, or a throw), and whose
 * `postMessage` hands each message to `deliver` too.
 */
export function passkeyWorld(
  answer: (op: 'get' | 'create', args: unknown[]) => unknown,
  deliver: (message: unknown) => void = () => undefined,
): PasskeyWorld {
  const calls: PasskeyWorld['calls'] = [];
  const posted: PasskeyWorld['posted'] = [];
  class CredentialsContainer {
    get(...args: unknown[]): unknown {
      calls.push({ op: 'get', self: this, args });
      return answer('get', args);
    }
    create(...args: unknown[]): unknown {
      calls.push({ op: 'create', self: this, args });
      return answer('create', args);
    }
  }
  class PublicKeyCredential {
    static isConditionalMediationAvailable(): Promise<boolean> {
      return Promise.resolve(true);
    }
    static getClientCapabilities(): Promise<Record<string, boolean>> {
      return Promise.resolve({ conditionalGet: true, passkeyPlatformAuthenticator: true });
    }
  }
  const credentials = new CredentialsContainer();
  const window = {
    navigator: { credentials },
    PublicKeyCredential,
    postMessage(message: unknown, target: unknown): void {
      const copy = structuredClone(message);
      posted.push({ message: copy, target });
      deliver(copy);
    },
  };
  return { window, calls, posted, credentials, credential: PublicKeyCredential };
}

/** The real `frame.cts`, with no page: only its pure rules run. */
export function loadFramePreload(): FramePreload {
  return loadPreload<FramePreload>('frame', { electron: fakeElectron().electron });
}

/**
 * One `<input>` the fill handler sees: what `fieldOf` reads, a log of what is done to it, and its text, which `value`
 * reads and writes and `typed` sets as the page would without logging.
 */
export interface FakeInput {
  info: FieldInfo;
  log: string[];
  typed: string;
  /** How often `value` was read. */
  reads: number;
}

export function fakeInput(info: FieldInfo): FakeInput & Record<string, unknown> {
  const log: string[] = [];
  return {
    typed: '',
    reads: 0,
    info,
    log,
    localName: 'input',
    type: info.type,
    name: info.name,
    id: info.id,
    placeholder: info.placeholder,
    maxLength: info.maxLength,
    readOnly: info.readOnly,
    form: null,
    labels: null,
    getAttribute: (name: string) => (name === 'autocomplete' ? info.autocomplete : null),
    getBoundingClientRect: () => ({ width: info.visible ? 100 : 0, height: 20 }),
    checkVisibility: () => info.visible,
    matches: (selector: string) => selector === ':disabled' && info.disabled,
    click: () => log.push('click'),
    focus: () => log.push('focus'),
    get value(): string {
      this.reads += 1;
      return this.typed;
    },
    set value(text: string) {
      log.push(`value=${text}`);
      this.typed = text;
    },
    dispatchEvent: (event: Event) => {
      log.push(`${event.type}${event.bubbles ? ' bubbles' : ''}`);
      return true;
    },
  };
}

/** A listener as an `EventTarget` keeps it. */
interface Listening {
  type: string;
  listener: (event: FakeEvent) => void;
  capture: boolean;
  removed: boolean;
}

/** An `EventTarget` of the fake page: its listeners in the order they were added, as the DOM keeps them. */
export class FakeTarget {
  readonly listening: Listening[] = [];

  addEventListener(
    type: string,
    listener: (event: FakeEvent) => void,
    options?: boolean | { capture?: boolean },
  ): void {
    const capture = typeof options === 'boolean' ? options : options?.capture === true;
    const known = this.listening.some(
      (one) => one.type === type && one.listener === listener && one.capture === capture,
    );
    if (!known) this.listening.push({ type, listener, capture, removed: false });
  }

  removeEventListener(
    type: string,
    listener: (event: FakeEvent) => void,
    options?: boolean | { capture?: boolean },
  ): void {
    const capture = typeof options === 'boolean' ? options : options?.capture === true;
    const at = this.listening.findIndex(
      (one) => one.type === type && one.listener === listener && one.capture === capture,
    );
    if (at < 0) return;
    (this.listening[at] as Listening).removed = true;
    this.listening.splice(at, 1);
  }

  /** The listeners of `type`, in order, with whether each listens in the capture phase. */
  listenersOf(type: string): Array<{ listener: (event: FakeEvent) => void; capture: boolean }> {
    return this.listening.filter((one) => one.type === type).map(({ listener, capture }) => ({ listener, capture }));
  }
}

/** `FormData` as far as a submission and the frame preload use it: its entries in order. */
export class FakeFormData {
  constructor(readonly entries: Array<[string, string]>) {}

  has(name: string): boolean {
    return this.entries.some(([one]) => one === name);
  }

  set(name: string, value: string): void {
    const at = this.entries.findIndex(([one]) => one === name);
    if (at < 0) {
      this.entries.push([name, value]);
      return;
    }
    this.entries[at] = [name, value];
    for (let next = this.entries.length - 1; next > at; next -= 1) {
      if (this.entries[next]?.[0] === name) this.entries.splice(next, 1);
    }
  }
}

/** An event the fake page dispatches: what the frame preload and a page handler read of it. */
export interface FakeEvent {
  type: string;
  target: unknown;
  isTrusted: boolean;
  bubbles: boolean;
  cancelable: boolean;
  /** `Event.NONE` once the dispatch ended. */
  eventPhase: number;
  defaultPrevented: boolean;
  submitter?: unknown;
  formData?: FakeFormData;
  key?: string;
  preventDefault(): void;
  stopPropagation(): void;
  stopImmediatePropagation(): void;
}

export function fakeEvent(
  type: string,
  target: unknown,
  init: { isTrusted: boolean; bubbles: boolean; cancelable: boolean; submitter?: unknown; formData?: FakeFormData },
): FakeEvent {
  const event: FakeEvent = {
    type,
    target,
    ...init,
    eventPhase: Event.NONE,
    defaultPrevented: false,
    preventDefault() {
      if (event.cancelable) event.defaultPrevented = true;
    },
    stopPropagation() {},
    stopImmediatePropagation() {},
  };
  return event;
}

/**
 * Dispatches `event` along `path` (the window first, the target last) as the DOM does: capture listeners from the
 * window down, the target's capture then other listeners, then, for an event that bubbles, other listeners back up.
 * Each target's listeners are those it has when the event reaches it; one removed meanwhile is skipped. A stop ends
 * the path after the current target, an immediate stop at once.
 */
export function dispatch(path: readonly FakeTarget[], event: FakeEvent): void {
  let stop = false;
  let immediate = false;
  event.stopPropagation = () => {
    stop = true;
  };
  event.stopImmediatePropagation = () => {
    stop = true;
    immediate = true;
  };
  const invoke = (node: FakeTarget, phase: number, capture: boolean): void => {
    if (stop) return;
    event.eventPhase = phase;
    // The list as the event reaches the node: one added now waits for the next event.
    for (const one of node.listening.slice()) {
      if (one.removed || one.type !== event.type || one.capture !== capture) continue;
      one.listener(event);
      if (immediate) return;
    }
  };
  const target = path.at(-1);
  if (target === undefined) throw new Error('no target');
  const around = path.slice(0, -1);
  for (const node of around) invoke(node, Event.CAPTURING_PHASE, true);
  invoke(target, Event.AT_TARGET, true);
  invoke(target, Event.AT_TARGET, false);
  if (event.bubbles) for (const node of [...around].reverse()) invoke(node, Event.BUBBLING_PHASE, false);
  event.eventPhase = Event.NONE;
}

/** The method `form`'s `method` attribute gives, as the DOM reads it: GET when absent or one it does not know. */
function methodOf(value: string | null, missing: string): string {
  if (value === null) return missing;
  const known = value.toLowerCase();
  return known === 'get' || known === 'post' || known === 'dialog' ? known : 'get';
}

/** An element of the fake page as far as the DOM's prototypes read one: its document and its attributes. */
export class FakeElement extends FakeTarget {
  readonly #attributes = new Map<string, string>();
  readonly #document: unknown;

  constructor(ownerDocument: unknown) {
    super();
    this.#document = ownerDocument;
  }

  get ownerDocument(): unknown {
    return this.#document;
  }

  getAttribute(name: string): string | null {
    return this.#attributes.get(name) ?? null;
  }

  setAttribute(name: string, value: string): void {
    this.#attributes.set(name, value);
  }

  removeAttribute(name: string): void {
    this.#attributes.delete(name);
  }
}

/**
 * A `<form>` of the fake page: an event target, its `method` attribute (POST unless given), and its controls. `method`,
 * `getAttribute` and `ownerDocument` live on the prototypes, as the DOM's do, so a control named for one
 * ({@link nameControl}) hides it.
 */
export class FakeForm extends FakeElement {
  readonly #controls: unknown[] = [];

  constructor(
    readonly name: string,
    ownerDocument: unknown,
  ) {
    super(ownerDocument);
  }

  /** Its controls, in order; the browser's submission reads them here, whatever a control's name hides. */
  get elements(): unknown[] {
    return this.#controls;
  }

  /** `method` as the DOM reads it from the attribute. */
  get method(): string {
    return methodOf(FakeElement.prototype.getAttribute.call(this, 'method'), 'get');
  }
}

/** What the browser reads of `form` when it submits it, whatever its controls' names hide. */
function browserReads(form: FakeForm): { method: string; controls: unknown[] } {
  const get = (name: 'method' | 'elements'): unknown =>
    Object.getOwnPropertyDescriptor(FakeForm.prototype, name)?.get?.call(form);
  return { method: get('method') as string, controls: get('elements') as unknown[] };
}

export function fakeForm(name: string, ownerDocument: unknown, method: string | null = 'post'): FakeForm {
  const form = new FakeForm(name, ownerDocument);
  if (method !== null) form.setAttribute('method', method);
  return form;
}

/**
 * The page gives `form` a control named `name`: as the DOM does, `form[name]` is now that control, in every world,
 * ahead of the form's own properties (`method`, `getAttribute`, `elements`, ...).
 */
export function nameControl(form: FakeForm, name: string, control: unknown): void {
  Object.defineProperty(form, name, { value: control, configurable: true, enumerable: false });
}

/**
 * A control of `form` that `closest` finds itself: a submit `<button>` unless told otherwise, with a `formmethod`
 * attribute when given (`formMethod` as the DOM reads it: empty when absent).
 */
export function fakeButton(
  form: FakeForm,
  {
    localName = 'button',
    type = 'submit',
    formmethod = null,
  }: { localName?: string; type?: string; formmethod?: string | null } = {},
): Record<string, unknown> {
  const button: Record<string, unknown> = {
    localName,
    type,
    form,
    formMethod: formmethod === null ? '' : methodOf(formmethod, ''),
    getAttribute: (attribute: string): string | null => (attribute === 'formmethod' ? formmethod : null),
  };
  button.closest = () => button;
  // `form.elements` leaves out an image button.
  if (!(localName === 'input' && type === 'image')) browserReads(form).controls.push(button);
  return button;
}

/** Where a submission went: its method, and the entries the page address or the body carries. */
export interface FakeNavigation {
  method: string;
  entries: Array<[string, string]>;
}

/**
 * The browser's submission of `form` by `submitter` (null for none): its trusted `submit` event along `path`; then,
 * unless a handler cancelled it, the method (the submitter's `formmethod`, else the form's) is read, and the `formdata`
 * event carries the entries of the form's named inputs, as the page's handlers leave them. A page's own
 * `dispatchEvent` (`isTrusted` false) submits nothing.
 */
export function submitForm(
  path: readonly FakeTarget[],
  form: FakeForm,
  submitter: unknown,
  isTrusted = true,
): { event: FakeEvent; navigation: FakeNavigation | null } {
  const event = fakeEvent('submit', form, { isTrusted, bubbles: true, cancelable: true, submitter });
  dispatch(path, event);
  if (!isTrusted || event.defaultPrevented) return { event, navigation: null };
  const own = (submitter as { formMethod?: string } | null)?.formMethod ?? '';
  const read = browserReads(form);
  const method = own === '' ? read.method : own;
  if (method === 'dialog') return { event, navigation: null };
  const entries: Array<[string, string]> = [];
  for (const element of read.controls) {
    const input = element as Partial<FakeInput> & { name?: unknown; localName?: unknown };
    if (input.localName !== 'input' || typeof input.name !== 'string' || input.name === '') continue;
    entries.push([input.name, input.typed ?? '']);
  }
  const formData = new FakeFormData(entries);
  dispatch(path, fakeEvent('formdata', form, { isTrusted: true, bubbles: false, cancelable: false, formData }));
  return { event, navigation: { method, entries: formData.entries } };
}
