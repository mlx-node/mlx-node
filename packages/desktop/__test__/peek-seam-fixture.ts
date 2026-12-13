/**
 * The whole Peek sign-in chain in one process, for seam tests: the dashboard's real `PeekService` and
 * `PasswordBookService` (a temp book file) post their calls as the Control Panel does; MAIN's real readers and broker
 * route them, the `mlx-onepassword` ones to the real host over the real helper (fake SDK) and the `mlx-peek` ones to the
 * real coordinator; the real Electron glue (`peek-signin-electron.ts`, over fake `WebContents` and `WebFrameMain`)
 * carries the frame's reports and answers in and the snapshots out; and the real `frame.cts` plays the page, over fake
 * inputs. Every hop between processes crosses a `structuredClone`, and a frame's message an IPC turn. The real
 * `@1password/sdk` is never loaded here. A test that uses it fakes `setTimeout` and `Date` (not `setImmediate`) and calls
 * `cleanSeams()` after each test.
 */

import { EventEmitter } from 'node:events';
import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { PasswordBookService, PeekService, type PeekRequest } from '@mlx-node/dashboard';
import type { WebContents, WebFrameMain } from 'electron';
import { expect } from 'vite-plus/test';

import { readPeekSnapshot, type PeekSnapshot } from '../../dashboard/ui/src/lib/peek-types.js';
import {
  ONEPASSWORD_CALL_MESSAGE,
  ONEPASSWORD_REPLY_MESSAGE,
  PEEK_CALL_MESSAGE,
  PEEK_KEPT_MESSAGE,
  PEEK_REPLY_MESSAGE,
  readOnePasswordReplyPost,
  readPeekReplyPost,
} from '../src/control-panel/liveness.js';
import { createControlPanelBroker, type BrokerEvent, type BrokerPort } from '../src/main/broker.js';
import { createOnePasswordHost } from '../src/main/onepassword-host.js';
import { attachGuest, pushSnapshot } from '../src/main/peek-signin-electron.js';
import { createPeekSignin } from '../src/main/peek-signin.js';
import { createOnePasswordHelper, type HelperClient, type HelperSdk } from '../src/onepassword/helper.js';
import { WEB_SIGNIN_CHANNEL } from '../src/onepassword/peek-protocol.js';
import { readHelperCall } from '../src/onepassword/protocol.js';
import type { FieldInfo } from '../src/preload/frame.cjs';
import {
  fakeButton,
  type FakeEvent,
  fakeForm,
  fakeInput,
  FakeTarget,
  type FramePreload,
  loadPreload,
  type MainWorldScript,
  type PasskeyWorld,
  passkeyWorld,
  runInMainWorld,
  submitForm,
} from './frame-preload-load.js';

export const PASSWORD = 'S3CRET-pw-77c1';
/** What the fake SDK's `Secrets.generatePassword` makes. */
export const MADE_PASSWORD = 'S3CRET-made-3f2e';

class DesktopSessionExpiredError extends Error {}
class RateLimitExceededError extends Error {}
class AuthExpiredError extends Error {}
class FakeAuth {
  constructor(readonly accountName: string) {}
}

const site = (url: string, autofillBehavior: string) => ({ url, label: 'website', autofillBehavior });

const ITEMS = [
  {
    id: 'github',
    title: 'GitHub',
    category: 'Login',
    vaultId: 'v1',
    websites: [site('https://github.com', 'AnywhereOnWebsite')],
    fields: [
      { id: 'username', title: 'username', fieldType: 'Text', value: 'octo' },
      { id: 'password', title: 'password', fieldType: 'Concealed', value: PASSWORD },
    ],
  },
  {
    id: 'github-work',
    title: 'GitHub work',
    category: 'Login',
    vaultId: 'v1',
    websites: [site('https://github.com', 'AnywhereOnWebsite')],
    fields: [
      { id: 'username', title: 'username', fieldType: 'Text', value: 'octo@example.com' },
      { id: 'password', title: 'password', fieldType: 'Concealed', value: PASSWORD },
      {
        id: 'otp',
        title: 'one-time password',
        fieldType: 'Totp',
        value: 'S3CRET-uri',
        details: { type: 'Otp', content: { code: 'S3CRET-482913' } },
      },
    ],
  },
  {
    id: 'linear',
    title: 'Linear',
    category: 'Login',
    vaultId: 'v1',
    websites: [site('https://linear.app', 'ExactDomain')],
    fields: [
      { id: 'username', title: 'username', fieldType: 'Text', value: 'octo' },
      { id: 'password', title: 'password', fieldType: 'Concealed', value: PASSWORD },
    ],
  },
];

function fakeHelper() {
  /** What `items.create` was given, as the SDK would keep it. */
  const creates: unknown[] = [];
  /** What `items.create` throws once it kept the item; null: it answers the item. */
  const createFails: { error: unknown } = { error: null };
  const client: HelperClient = {
    vaults: { list: () => Promise.resolve([{ id: 'v1', title: 'Personal', vaultType: 'personal' }]) },
    items: {
      list: (vaultId) =>
        Promise.resolve(
          ITEMS.filter((item) => item.vaultId === vaultId).map(({ fields: _fields, ...overview }) =>
            structuredClone(overview),
          ),
        ),
      get: (vaultId, itemId) => {
        const item = ITEMS.find((one) => one.vaultId === vaultId && one.id === itemId);
        if (item === undefined) return Promise.reject(new Error('not found'));
        return Promise.resolve({ ...structuredClone(item), sections: [], notes: '', tags: [], version: 1, files: [] });
      },
      getAll: (vaultId, itemIds) =>
        Promise.resolve({
          individualResponses: itemIds.map((itemId) => {
            const item = ITEMS.find((one) => one.vaultId === vaultId && one.id === itemId);
            if (item === undefined) return { error: { type: 'itemNotFound' } };
            return { content: { ...structuredClone(item), sections: [], notes: '', tags: [], version: 1, files: [] } };
          }),
        }),
      create: (params) => {
        creates.push(structuredClone(params));
        if (createFails.error !== null) return Promise.reject(createFails.error);
        const { vaultId, title } = params as { vaultId: string; title: string };
        return Promise.resolve({
          id: `new${creates.length}`,
          vaultId,
          title,
          category: 'Login',
          fields: [],
          version: 1,
        });
      },
      put: () => Promise.reject(new Error('no put here')),
    },
  };
  const sdk: HelperSdk<FakeAuth> = {
    createClient: () => Promise.resolve(client),
    DesktopAuth: FakeAuth,
    DesktopSessionExpiredError,
    RateLimitExceededError,
    AuthExpiredError,
    Secrets: { generatePassword: () => ({ password: MADE_PASSWORD }) },
  };
  const helper = createOnePasswordHelper({
    loadSdk: () => Promise.resolve(sdk),
    integrationVersion: '0.0.0',
    now: () => Date.now(),
  });
  return { helper, creates, createFails };
}

/** GitHub's sign-in form, as the page's inputs show it. */
export const GITHUB_FIELDS: FieldInfo[] = [
  {
    type: 'text',
    secret: false,
    autocomplete: 'username',
    name: 'login',
    id: 'login_field',
    label: '',
    placeholder: '',
    maxLength: -1,
    visible: true,
    readOnly: false,
    disabled: false,
    form: 0,
    getForm: false,
  },
  {
    type: 'password',
    secret: true,
    autocomplete: 'current-password',
    name: 'password',
    id: 'password',
    label: '',
    placeholder: '',
    maxLength: -1,
    visible: true,
    readOnly: false,
    disabled: false,
    form: 0,
    getForm: false,
  },
];

const dirs: string[] = [];

/** Removes the book folders of every seam made since the last call. */
export function cleanSeams(): void {
  for (const dir of dirs.splice(0)) rmSync(dir, { recursive: true, force: true });
}

export const turn = (): Promise<void> => new Promise((resolve) => setImmediate(resolve));

export async function until(check: () => boolean): Promise<void> {
  for (let i = 0; i < 500; i += 1) {
    if (check()) return;
    await turn();
  }
  throw new Error('condition never held');
}

type MessageListener = (event: { source: unknown; origin: string; data: unknown }) => void;

/**
 * The page in one frame of a Peek guest: the real `frame.cts`, over fake inputs at `origin`, all of them in one form.
 */
function page(origin: string, fields: FieldInfo[], toMain: (channel: string, payload: unknown) => void) {
  const listeners = new Map<string, (event: unknown, payload: unknown) => void>();
  const shows: Array<(event: { persisted: boolean }) => void> = [];
  const messages: MessageListener[] = [];
  const scripts: MainWorldScript[] = [];
  const document = Object.assign(new FakeTarget(), {
    readyState: 'loading',
    querySelectorAll: (selector: string): unknown[] => {
      if (selector === 'input') return inputs;
      return selector === 'button, input' ? [...inputs, button] : [];
    },
  });
  /** A form that declares POST, as a sign-in form does. */
  const form = fakeForm('form', document);
  const inputs = fields.map((info) => Object.assign(fakeInput(info), { form }));
  form.elements.push(...inputs);
  /** The form's Sign in button, whose `closest` finds itself. */
  const button = fakeButton(form);
  const electron = {
    ipcRenderer: {
      send: (channel: string, payload: unknown): void => toMain(channel, payload),
      on: (channel: string, listener: (event: unknown, payload: unknown) => void): void => {
        listeners.set(channel, listener);
      },
    },
    contextBridge: {
      executeInMainWorld: (script: MainWorldScript): void => {
        scripts.push(script);
      },
    },
  };
  const window = Object.assign(new FakeTarget(), { location: { origin } });
  const windowListen = window.addEventListener.bind(window);
  window.addEventListener = (type, listener, options) => {
    if (type === 'pageshow') shows.push(listener as unknown as (event: { persisted: boolean }) => void);
    if (type === 'message') messages.push(listener as unknown as MessageListener);
    windowListen(type, listener, options);
  };
  /** Calls the document's listeners of `type` with `event`. */
  const tell = (type: string, event: Record<string, unknown>): void => {
    for (const { listener } of document.listenersOf(type)) listener(event as unknown as FakeEvent);
  };
  loadPreload<FramePreload>('frame', { electron, document, window });
  const post = (source: unknown, from: string, data: unknown): void => {
    for (const listener of messages) listener({ source, origin: from, data: structuredClone(data) });
  };
  return {
    inputs,
    /** The `<form>` of every input: a test sets its `method` attribute. */
    form,
    /**
     * The page's own world, where the frame preload's passkey watch runs; what it posts reaches this frame's window.
     * `answer` is what the page's `credentials.get` and `create` give.
     */
    pageWorld(answer: (op: 'get' | 'create', args: unknown[]) => unknown): PasskeyWorld {
      const [script] = scripts;
      if (script === undefined || scripts.length !== 1)
        throw new Error('the frame preload ran no single main-world script');
      const world = passkeyWorld(answer, (data) => post(window, origin, data));
      runInMainWorld(script, world.window);
      return world;
    },
    /** Another window (`source`, at `from`) posts this frame's window a message. */
    postFrom: post,
    /** MAIN → this frame. */
    deliver: (channel: string, payload: unknown): void => {
      listeners.get(channel)?.({}, payload);
    },
    /** The page comes back from the back-forward cache: the frame reports its forms. */
    show(): void {
      for (const listener of shows) listener({ persisted: true });
    },
    /** The person presses Sign in: the button is clicked, and the form is submitted. */
    submit(): void {
      tell('click', { target: button, isTrusted: true });
      submitForm([window, document, form], form, button);
    },
    /** The page's script submits the form again by itself (`requestSubmit()`): its submit event is trusted too. */
    submitAgain(): void {
      submitForm([window, document, form], form, null);
    },
    /** The person types `text` into input `at`. */
    type(at: number, text: string): void {
      const input = inputs[at];
      if (input === undefined) throw new Error(`no input ${at}`);
      input.typed = text;
      tell('input', { target: input, isTrusted: true });
    },
  };
}

type Page = ReturnType<typeof page>;

export function seam() {
  const dir = mkdtempSync(join(tmpdir(), 'mlx-peek-seam-'));
  dirs.push(dir);
  const bookPath = join(dir, 'password-book.json');
  const { helper, creates, createFails } = fakeHelper();
  const delay = (fn: () => void, ms: number): (() => void) => {
    const timer = setTimeout(fn, ms);
    return () => clearTimeout(timer);
  };
  const hostLogs: string[] = [];
  /** The helper's answers wait for this: 1Password still asking the person. */
  let answering: Promise<void> = Promise.resolve();
  let helperExit: (code: number | null) => void = () => {};
  const host = createOnePasswordHost({
    spawn: (events) => {
      helperExit = (code) => events.onExit(code);
      return {
        postMessage(message: unknown): void {
          const call = readHelperCall(structuredClone(message));
          if (call === null) return;
          const gate = answering;
          void helper.handle(call.request, call.deadline).then(async (reply) => {
            await gate;
            events.onMessage(structuredClone({ id: call.id, reply }));
          });
        },
        kill(): void {},
      };
    },
    now: () => Date.now(),
    delay,
    log: (line) => hostLogs.push(line),
  });
  const logs: string[] = [];
  let opened = 0;
  const signin = createPeekSignin({
    helper: (request) => host.call(request),
    now: () => Date.now(),
    delay,
    push: pushSnapshot,
    pushField: () => {},
    log: (line) => logs.push(line),
    openApp: () => {
      opened += 1;
    },
  });

  // The Control Panel's end of the parent port: what `control-panel/index.ts` posts and reads.
  const toPanel: unknown[] = [];
  const pending = new Map<string, (reply: unknown) => void>();
  let sayToMain: (message: unknown) => void = () => {
    throw new Error('the broker spawned no Control Panel');
  };
  const events: BrokerEvent[] = [];
  const port = (): BrokerPort => ({ close(): void {} });
  const broker = createControlPanelBroker<object>({
    spawn(handlers) {
      sayToMain = (message) => handlers.onMessage(structuredClone(message));
      const post = (message: unknown): void => {
        const copy = structuredClone(message);
        toPanel.push(copy);
        const reply = readOnePasswordReplyPost(copy) ?? readPeekReplyPost(copy);
        if (reply === undefined || reply === 'invalid') throw new Error('the panel got a message it cannot read');
        pending.get(reply.id)?.(reply.reply);
        pending.delete(reply.id);
      };
      return {
        sendPort(): void {},
        kill(): void {},
        forceKill(): void {},
        ping(): void {},
        sendAppUpdate(): void {},
        sendOnePasswordReply: (id, reply) => post({ type: ONEPASSWORD_REPLY_MESSAGE, id, reply }),
        sendPeekReply: (id, reply) => post({ type: PEEK_REPLY_MESSAGE, id, reply }),
        pid: () => 1,
      };
    },
    createChannel: () => ({ port1: port(), port2: port() }),
    sendToRenderer(): void {},
    isRendererAlive: () => true,
    report: (event) => events.push(event),
    engine(): void {},
    appUpdate(): void {},
    onePassword: (request) => host.call(request),
    peek: (request) => signin.call(request),
    record: () => null,
    now: () => Date.now(),
    delay: () => () => {},
  });
  broker.attach({});
  let calls = 0;
  const callMain = (type: string, request: unknown): Promise<unknown> =>
    new Promise((resolve) => {
      calls += 1;
      const id = String(calls);
      pending.set(id, resolve);
      sayToMain({ type, id, request });
    });
  const book = new PasswordBookService({
    storePath: bookPath,
    control: (request) => callMain(ONEPASSWORD_CALL_MESSAGE, request),
    accounts: () => Promise.resolve([{ id: 'Personal', label: 'Personal' }]),
  });
  const peek = new PeekService({
    book,
    control: (request: PeekRequest) => callMain(PEEK_CALL_MESSAGE, request),
    kept: (place) => sayToMain({ type: PEEK_KEPT_MESSAGE, ...place }),
  });

  // One Peek guest at github.com, its window, and its main frame, which runs the real frame preload.
  const snapshots: PeekSnapshot[] = [];
  const embedder = {
    isDestroyed: () => false,
    send: (channel: string, snapshot: unknown): void => {
      expect(channel).toBe(WEB_SIGNIN_CHANNEL);
      const read = readPeekSnapshot(structuredClone(snapshot));
      if (read === null) throw new Error('the page cannot read the snapshot');
      snapshots.push(read);
    },
  };
  const toFrame: Array<{ channel: string; payload: unknown }> = [];
  let frameDocument: Page | null = null;
  const mainFrame = {
    processId: 4,
    frameToken: 'token-1',
    origin: 'https://github.com',
    detached: false,
    parent: null,
    isDestroyed: () => false,
    send(channel: string, payload: unknown): void {
      const copy = structuredClone(payload);
      toFrame.push({ channel, payload: copy });
      setImmediate(() => frameDocument?.deliver(channel, copy));
    },
  };
  const ipc = new EventEmitter();
  let url = 'https://github.com/login';
  const guest = Object.assign(new EventEmitter(), {
    id: 7,
    ipc,
    isDestroyed: () => false,
    getTitle: () => 'Sign in to GitHub',
    getURL: () => url,
    mainFrame,
  });
  attachGuest(guest as unknown as WebContents, embedder as unknown as WebContents, signin);
  const load = (origin: string, fields: FieldInfo[]): Page =>
    page(origin, fields, (channel, payload) => {
      const copy = structuredClone(payload);
      setImmediate(() => ipc.emit(channel, { senderFrame: mainFrame as unknown as WebFrameMain }, copy));
    });
  const firstDocument = load('https://github.com', GITHUB_FIELDS);
  frameDocument = firstDocument;

  return {
    /** How often MAIN opened the 1Password app. */
    opened: () => opened,
    /** The helper's answers to the calls posted from now on wait until the returned release runs. */
    holdHelper(): () => void {
      let release: () => void = () => {};
      answering = new Promise((resolve) => (release = resolve));
      return () => {
        answering = Promise.resolve();
        release();
      };
    },
    /** The helper process exits now, whatever it still works on. */
    exitHelper(): void {
      helperExit(1);
    },
    /** From now on `items.create` keeps the item, then throws `error`. */
    failCreate(error: unknown): void {
      createFails.error = error;
    },
    /** The main frame commits a new document at `to`, over `fields`; its frame preload reports them on `show()`. */
    navigate(to: string, fields: FieldInfo[]): Page {
      url = to;
      mainFrame.origin = new URL(to).origin;
      guest.emit('did-navigate', {}, to);
      const next = load(mainFrame.origin, fields);
      frameDocument = next;
      return next;
    },
    /** The main frame goes to `to` within its document. */
    moveInPage(to: string): void {
      url = to;
      guest.emit('did-navigate-in-page', {}, to, true);
    },
    bookPath,
    host,
    hostLogs,
    /** What the fake SDK's `items.create` was given. */
    creates,
    signin,
    logs,
    events,
    toPanel,
    book,
    peek,
    snapshots,
    toFrame,
    frameDocument: firstDocument,
    guest,
  };
}
