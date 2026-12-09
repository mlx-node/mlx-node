/**
 * One agent tab's page over CDP (`webContents.debugger`, protocol 1.3): every op of section 4.4 of the spec, each CDP
 * command under a timer, the page agent in its isolated world, the settle after an act, and the page events an op
 * reports. Electron-free: the window code hands in the debugger and the guest as the two small interfaces below.
 */

import type {
  AgentTabErrorCode,
  AgentTabOp,
  AgentTabRead,
  AgentTabReply,
  BrowserKey,
  PageEvent,
  PageFacts,
  RefSeen,
  Walk,
  WalkItem,
} from '@mlx-node/dashboard';

import { type AgentNavigation, classifyAgentNavigation } from '../window-policy.js';
import { keyEvents, pageKeyOf } from './keys.js';
import {
  AGENT_WORLD,
  CAPTURE_WAIT_MS,
  CDP_COMMAND_MS,
  HIGHLIGHT_AFTER_MS,
  HIGHLIGHT_BEFORE_MS,
  HURRIED_SETTLE_MS,
  LOAD_WAIT_MS,
  NAVIGATION_START_MS,
  PAGE_EVENTS_MAX,
  QUIET_CAP_MS,
  QUIET_MS,
  READ_CHARS_MAX,
  READ_STEPS_MAX,
  READ_VISIT_MAX,
  READ_WALK_MS,
  REF_MAX,
  REPLY_MAX_CHARS,
  SHOT_MAX_BYTES,
  SHOT_QUALITY,
  SHOT_RETRY_QUALITY,
  SHOT_WIDTH_MAX,
  TITLE_MAX_CHARS,
  URL_MAX_CHARS,
  WALK_ITEMS_MAX,
  WALK_MAX_CHARS,
  WALK_SECTIONS_MAX,
  WALK_VISIT_MAX,
} from './limits.js';
import {
  type PageAgent,
  type PageCaps,
  pageAgent,
  type PageRead,
  type PointResult,
  type Target,
  type TypeResult,
} from './page-agent.js';

/** The debugger as the driver uses it: one command at a time, answered or rejected. */
export interface Cdp {
  send(method: string, params?: Record<string, unknown>): Promise<unknown>;
  /** A page write: sent at once, or rejected while the debugger is detached; it never waits for a recovery. */
  sendNow(method: string, params?: Record<string, unknown>): Promise<unknown>;
  /** Attached with the domains on: a debugger a crashed page took is back. */
  ready(): Promise<void>;
}

/** The guest's debugger as Electron gives it. */
export interface DebugTarget {
  /** Attached, or the guest is gone and every command fails on its own. */
  attached(): boolean;
  attach(): void;
  command(method: string, params?: Record<string, unknown>): Promise<unknown>;
}

/**
 * A crashed page can take the debugger with it; the next command attaches again and turns the domains back on. An
 * input never waits for that: by the time the setup ends, the focus and the checks it went out under may be gone.
 */
export function debuggerCdp(target: DebugTarget, start: () => Promise<void>): Cdp {
  let recovering: Promise<void> | null = null;
  const ready = (): Promise<void> => {
    if (recovering !== null) return recovering;
    if (target.attached()) return Promise.resolve();
    try {
      target.attach();
    } catch (error) {
      return Promise.reject(error instanceof Error ? error : new Error(String(error)));
    }
    recovering = start().finally(() => {
      recovering = null;
    });
    return recovering;
  };
  const sendNow = (method: string, params?: Record<string, unknown>): Promise<unknown> =>
    target.attached() ? target.command(method, params) : Promise.reject(new Error('the debugger is not attached'));
  return {
    send: (method, params) => {
      if (target.attached() || method.startsWith('Input.')) return sendNow(method, params);
      return ready().then(() => target.command(method, params));
    },
    sendNow,
    ready,
  };
}

/** The guest `webContents` as the driver uses it. */
export interface GuestPage {
  url(): string;
  title(): string;
  loading(): boolean;
  load(url: string): Promise<void>;
  canGoBack(): boolean;
  /** The address one step back, or null. */
  backUrl(): string | null;
  goBack(): void;
}

/** What the tab manager lends one op. */
export interface OpControl {
  /** The code that ends the op now, or null: `user-control` also once a Take over came since the op began. */
  gate(): 'stopped' | 'user-control' | null;
  /** The input reached the page; from now on the op finishes. */
  acted(): void;
  /** Stop, a Take over or an abort came since the op began, Hand back or not: its later waits last a second at most. */
  hurried(): boolean;
  /** What the agent is doing, for the agent bar. */
  action(verb: AgentActionVerb, target: string | null): void;
  /** Ask the SPA to focus the tab for a real key: the request id while its key guard is on, or null. */
  focus(): Promise<string | null>;
  keyDone(id: string): void;
  /** `Date.now()` by which the op must answer. */
  deadline: number;
  /** The tab's next ref, read and moved forward by the op. */
  next: number;
}

export type AgentActionVerb = 'open' | 'read' | 'click' | 'type' | 'pick' | 'press' | 'scroll' | 'screenshot' | 'back';

export interface Driver {
  /** Turn on the CDP domains the ops use. */
  start(): Promise<void>;
  run(op: AgentTabOp, control: OpControl): Promise<AgentTabReply>;
  /**
   * The reply of the running op at its deadline, while the op goes on: a Stop or a Take over as {@link run} answers
   * them, else `timeout`, which says so when the input went.
   */
  overdue(control: OpControl): AgentTabReply;
  /** Stop, a Take over or an abort may have crossed the running op: its wait under way ends in a second. */
  hurry(): void;
  /** A CDP event of the guest. */
  message(method: string, params: unknown): void;
  /** The main frame started a new document. */
  navigationStarted(): void;
  /**
   * The main frame committed a new document that is not an error page: after a crash, the user's Reload page. The
   * debugger stays attached with its domains on; only the page agent's world is new.
   */
  committed(): void;
  /** The guest stopped loading. */
  loadStopped(): void;
  /** A page event the window code saw: a pop-up, a download, a blocked address. */
  event(event: PageEvent): void;
  /** Drops the page events no op has reported yet. */
  dropEvents(): void;
  /** A navigation the policy refused. */
  blocked(url: string, why: Exclude<AgentNavigation, 'allow'>): void;
  crashed(): void;
  hideHighlight(): void;
  /** The agent drives the tab: only then is the page's file picker caught, so the user's own picker shows. */
  agentDrives(on: boolean): void;
}

export interface DriverDeps {
  cdp: Cdp;
  page: GuestPage;
  mode(): 'chat' | 'work';
  /** The app's dark scheme, for the highlight colour. */
  dark(): boolean;
}

class CdpTimeout extends Error {}

/** The page agent's caps, from `limits.ts`. */
export const PAGE_CAPS: PageCaps = {
  itemsMax: WALK_ITEMS_MAX,
  sectionsMax: WALK_SECTIONS_MAX,
  visitMax: WALK_VISIT_MAX,
  walkMaxChars: WALK_MAX_CHARS,
  readStepsMax: READ_STEPS_MAX,
  readCharsMax: READ_CHARS_MAX,
  readVisitMax: READ_VISIT_MAX,
  readWalkMs: READ_WALK_MS,
  urlMaxChars: URL_MAX_CHARS,
  titleMaxChars: TITLE_MAX_CHARS,
  refMax: REF_MAX,
};

/** Installs `globalThis.__mlx` in the isolated world and yields its document id. */
export function installExpression(): string {
  return `(() => { globalThis.__mlx = (${pageAgent.toString()})(window, ${JSON.stringify(PAGE_CAPS)}); return globalThis.__mlx.doc; })()`;
}

/** The characters of the facts' strings, as the Control Panel's reply reader counts them. */
function factsChars(page: PageFacts): number {
  let n = page.url.length + page.title.length + (page.picked?.length ?? 0);
  if (page.target !== null) n += page.target.role.length + page.target.name.length;
  for (const event of page.events) {
    if (event.kind === 'window' || event.kind === 'blocked' || event.kind === 'form-window') n += event.url.length;
    else if (event.kind === 'download') n += event.file.length;
    else if (event.kind !== 'file-picker') n += event.text.length;
  }
  return n;
}

function itemChars(item: WalkItem): number {
  if (item.t === 'h' || item.t === 'm') return item.text.length;
  if (item.t === 'f') return item.name.length;
  let n = item.role.length + item.name.length + (item.hint?.length ?? 0) + (item.value?.length ?? 0);
  for (const state of item.states) n += state.length;
  for (const option of item.options ?? []) n += option.length;
  return n;
}

/**
 * The reply within the Control Panel's limit over all its strings. The page agent cuts each string it reads and its
 * list to a share of the limit, and a read is cut to the room beside its facts; a list past the room its facts and
 * reason leave is cut here from its end, or left out when not even its sections fit.
 */
function fitReply(reply: AgentTabReply): AgentTabReply {
  const walk = reply.walk;
  if (walk === null) return reply;
  const room =
    REPLY_MAX_CHARS - (reply.page === null ? 0 : factsChars(reply.page)) - (reply.ok ? 0 : (reply.reason?.length ?? 0));
  let n = walk.doc.length + (walk.modal?.length ?? 0);
  for (const section of walk.sections) n += section.role.length + (section.name?.length ?? 0);
  let kept = 0;
  for (const item of walk.items) {
    const chars = itemChars(item);
    if (n + chars > room) break;
    n += chars;
    kept += 1;
  }
  if (kept === walk.items.length && n <= room) return reply;
  return { ...reply, walk: n > room ? null : { ...walk, cut: true, items: walk.items.slice(0, kept) } };
}

/**
 * A read cut to the reply's room beside its facts, whose URL can take up to 2 MiB of it: its steps while their texts
 * and link addresses fit, the last text cut to the room left. A link goes whole or not at all, since a cut address goes
 * elsewhere. A read cut here or by the page agent is flagged, so the Control Panel does not read its end as the end of
 * the page.
 */
function fitRead(read: PageRead, page: PageFacts): AgentTabRead {
  let room = Math.max(0, REPLY_MAX_CHARS - factsChars(page));
  const steps: AgentTabRead['steps'] = [];
  for (const step of read.steps) {
    const n = step.t === 'text' ? step.s.length : step.t === 'link' ? step.href.length : 0;
    if (n > room) {
      if (step.t === 'text' && room > 0) steps.push({ t: 'text', s: step.s.slice(0, room) });
      return { steps, cut: true };
    }
    room -= n;
    steps.push(step);
  }
  return { steps, cut: read.cut };
}

const BLOCK_REASON: Readonly<Record<Exclude<AgentNavigation, 'allow'>, string>> = {
  'not-https': 'not https',
  local: 'local address',
  'not-web': 'not a web address',
};

export function blockReason(why: Exclude<AgentNavigation, 'allow'>): string {
  return BLOCK_REASON[why];
}

/** A Chromium net error name as `ERR_` + A-Z 0-9 `_`, at most 64 characters; anything else is `ERR_FAILED`. */
export function netError(error: unknown): string {
  const code = (error as { code?: unknown } | null)?.code;
  if (typeof code !== 'string' || !code.startsWith('ERR_') || code.length < 5 || code.length > 64) return 'ERR_FAILED';
  for (let i = 4; i < code.length; i += 1) {
    const c = code.charCodeAt(i);
    if (!((c >= 65 && c <= 90) || (c >= 48 && c <= 57) || c === 95)) return 'ERR_FAILED';
  }
  return code;
}

/** The Control Panel's white space (result-text.ts `isSpace`). */
function isSpaceCode(code: number): boolean {
  return (
    code === 0x20 ||
    (code >= 0x09 && code <= 0x0d) ||
    code === 0x85 ||
    code === 0xa0 ||
    code === 0x1680 ||
    (code >= 0x2000 && code <= 0x200a) ||
    code === 0x2028 ||
    code === 0x2029 ||
    code === 0x202f ||
    code === 0x205f ||
    code === 0x3000
  );
}

/** The characters the Control Panel's lines leave out (result-text.ts `isRemoved`). */
function isRemovedCode(code: number): boolean {
  return (
    code <= 0x1f ||
    (code >= 0x7f && code <= 0x9f) ||
    code === 0x061c ||
    (code >= 0x200b && code <= 0x200f) ||
    (code >= 0x202a && code <= 0x202e) ||
    (code >= 0x2066 && code <= 0x2069) ||
    code === 0xfeff ||
    (code >= 0xd800 && code <= 0xdfff)
  );
}

/** A name as the Control Panel's lines show it (result-text.ts `cleanLine` at 80): at most 80 code points + `…`. */
function shownName(text: string): string {
  const max = 80;
  let out = '';
  let count = 0;
  let space = false;
  let cut = false;
  for (const ch of text) {
    const code = ch.codePointAt(0)!;
    if (isSpaceCode(code)) {
      space = true;
      continue;
    }
    if (isRemovedCode(code)) continue;
    if (space && out !== '') {
      if (count >= max) {
        cut = true;
        break;
      }
      out += ' ';
      count += 1;
    }
    space = false;
    if (count >= max) {
      cut = true;
      break;
    }
    out += ch;
    count += 1;
  }
  return cut ? `${out.trimEnd()}…` : out;
}

const LINE_ROLES = new Set([
  'button',
  'link',
  'textbox',
  'searchbox',
  'password',
  'checkbox',
  'radio',
  'switch',
  'combobox',
  'listbox',
  'menuitem',
  'menuitemcheckbox',
  'menuitemradio',
  'tab',
  'slider',
  'spinbutton',
  'treeitem',
  'option',
  'clickable',
]);

/** The `reason:` of a real key held back; the host's `BROWSER_ERROR_REASONS['not-clickable']` holds the same words. */
export const KEY_ELSEWHERE_REASON = "the focus may be in another site's frame";

/**
 * The `reason:` of a Tab the app declined the keyboard for (the user types in an app field, the tab is not in front,
 * Peek is hidden), which goes only as a real key; the host's `BROWSER_ERROR_REASONS['not-clickable']` holds the same
 * words.
 */
export const TAB_IN_APP_REASON = 'the app cannot give this tab the keyboard now; click the next item instead';
/** A Tab held back as the app keeps its focus; never a reply's reason. */
const IN_APP = 'in-app';

/**
 * The `reason:` of a click held back because Chromium's hit test found a node this world cannot reach, and of a click or
 * type whose target is a frame or embed, which would take it into its own document.
 */
export const CLICK_ELSEWHERE_REASON = "the click would land in another site's frame";

/** The `reason:` of a click held back because the page scrolled or resized while its point was checked. */
export const PAGE_MOVED_REASON = 'the page moved';
/** A release held back because another element than the target took the pointer capture; never a reply's reason. */
const CAPTURED = 'captured';

/** The `reason:` of a pick whose text fits more than one option; the host's `BROWSER_ERROR_REASONS['no-option']` holds the same words. */
export const OPTIONS_ALIKE_REASON = 'more than one option has this text';
/**
 * The `reason:` of `not-editable` for a text the field would change or drop, as a number field drops "1,25"; the host's
 * `BROWSER_ERROR_REASONS['not-editable']` holds the same words.
 */
export const TEXT_NOT_TAKEN_REASON = 'the field does not take this text';

/** The `reason:` of `not-editable` for a text longer than the field's `maxlength`, both in UTF-16 units. */
export function textTooLongReason(max: number, length: number): string {
  return `the field takes at most ${max} characters; the text has ${length}`;
}

/** The `reason:` of `not-editable` for a non-empty text shorter than the field's `minlength`, both in UTF-16 units. */
export function textTooShortReason(min: number, length: number): string {
  return `the field takes at least ${min} characters; the text has ${length}`;
}

/**
 * The `reason:` of every `timeout` whose input went, the driver's own or the op's deadline; the host's
 * `BROWSER_ERROR_REASONS.timeout` holds the same words.
 */
export const SENT_TIMEOUT_REASON = 'the step was sent, so it may have gone through';

/**
 * The `reason:` of a `timeout` whose input went before the page crashed, for the same reason a `timeout` is the code;
 * the host's `BROWSER_ERROR_REASONS.timeout` holds the same words.
 */
export const SENT_CRASH_REASON = 'the page crashed after the step was sent, so it may have gone through';

/**
 * The `reason:` of a covered target, as the Control Panel writes it (`coveredReason`): it shows no other form. A cover
 * no list line names is then clicked with the name this shows, which {@link shownName} lets match.
 */
export function coveredText(ref: number, role: string, name: string): string {
  const shown = shownName(name);
  return `covered by [e${ref}] ${LINE_ROLES.has(role) ? role : 'clickable'} ${shown === '' ? '(no name)' : JSON.stringify(shown)}`;
}

function originOf(url: string): string {
  try {
    return new URL(url).origin;
  } catch {
    return 'null';
  }
}

/** Raw bytes of a base64 text. */
function base64Bytes(data: string): number {
  let pad = 0;
  if (data.endsWith('==')) pad = 2;
  else if (data.endsWith('=')) pad = 1;
  return Math.floor((data.length * 3) / 4) - pad;
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, Math.max(0, ms)));
}

/**
 * A Chromium capture of a guest that is not drawn (a tab behind, a hidden window, an opaque app layer over it) never
 * answers. After {@link CAPTURE_WAIT_MS} this answers null (covered) and drops the late result.
 */
export function captureWithin(cdp: Cdp, params: Record<string, unknown>, ms: number): Promise<{ data: string } | null> {
  return new Promise((resolve, reject) => {
    let settled = false;
    const timer = setTimeout(() => {
      if (settled) return;
      settled = true;
      resolve(null);
    }, ms);
    cdp.send('Page.captureScreenshot', params).then(
      (result) => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        const data = (result as { data?: unknown } | null)?.data;
        if (typeof data === 'string') resolve({ data });
        else reject(new Error('no image data'));
      },
      (error: unknown) => {
        if (settled) return;
        settled = true;
        clearTimeout(timer);
        reject(error instanceof Error ? error : new Error(String(error)));
      },
    );
  });
}

interface Before {
  url: string;
  title: string;
  doc: string | null;
}

/**
 * A frame a gesture touched, as Chromium's hit test named it: `moved` once that frame commits another document or
 * goes, which no navigation count of the page shows.
 */
interface FrameWatch {
  id: string | null;
  moved: boolean;
}

/** The document an op checked: the site of its grant, the page agent's document id, the navigation count. */
interface Hold {
  origin: string;
  doc: string;
  at: number;
}

interface Viewport {
  pageX?: number;
  pageY?: number;
  clientWidth?: number;
  clientHeight?: number;
  scale?: number;
}

interface LayoutMetrics {
  cssLayoutViewport: { pageX: number; pageY: number; clientWidth?: number; clientHeight?: number };
  cssVisualViewport?: Viewport;
}

function sameViewport(a: Viewport | undefined, b: Viewport | undefined): boolean {
  return (
    a?.pageX === b?.pageX &&
    a?.pageY === b?.pageY &&
    a?.clientWidth === b?.clientWidth &&
    a?.clientHeight === b?.clientHeight &&
    a?.scale === b?.scale
  );
}

/** The same document-to-viewport mapping: no scroll, resize or zoom between the two reads. */
function sameView(a: LayoutMetrics, b: LayoutMetrics): boolean {
  return (
    sameViewport(a.cssLayoutViewport, b.cssLayoutViewport) && sameViewport(a.cssVisualViewport, b.cssVisualViewport)
  );
}

/** A list with the address and title of its document, read in the same evaluation. */
interface Seen {
  walk: Walk;
  url: string;
  title: string;
}

interface Extra {
  target?: { ref: number; role: string; name: string } | null;
  picked?: string | null;
  pressed?: 'Enter' | 'Tab' | null;
  stayed?: boolean;
}

export function createDriver(deps: DriverDeps): Driver {
  const { cdp, page } = deps;
  let world: { context: number; doc: string } | null = null;
  let events: PageEvent[] = [];
  let blockedWhy: Exclude<AgentNavigation, 'allow'> | null = null;
  let crashed = false;
  /** Renderer crashes so far: the user's reload clears `crashed`, never this. */
  let crashes = 0;
  let navigations = 0;
  /** Main-frame commits so far. */
  let commits = 0;
  /** Same-document navigations of the main frame so far, and that frame's id. */
  let inPage = 0;
  let mainFrame: string | null = null;
  let stops = 0;
  let stopsAtNavigation = 0;
  let navigationWaiters: Array<() => void> = [];
  let loadWaiters: Array<() => void> = [];
  /** Cuts each wait under way to {@link HURRIED_SETTLE_MS} once its op is hurried. */
  const hurries = new Set<() => void>();
  let highlightTimer: ReturnType<typeof setTimeout> | null = null;
  /** The running op's input went out. One op runs at a time: the tab manager starts the next once this one ends. */
  let inputSent = false;
  /** {@link crashes} when the running op began, and when its input went. */
  let crashesAtStart = 0;
  let crashesAtInput = 0;
  /** The page as the running op found it. */
  let opFrom: Before | null = null;
  let drives = false;
  let started = false;
  /** The frames of the gestures under way. */
  const watched = new Set<FrameWatch>();

  /** Sent in order before the op's later commands, which is enough: Chromium applies it as it comes (probed). */
  function catchPicker(): Promise<unknown> {
    return send('Page.setInterceptFileChooserDialog', { enabled: drives });
  }

  function acted(control: OpControl): void {
    if (!inputSent) crashesAtInput = crashes;
    inputSent = true;
    control.acted();
  }

  /** The page crashed after the running op's input went, whatever the user did with the tab since. */
  function crashedAfterInput(): boolean {
    return inputSent && crashes !== crashesAtInput;
  }

  /** The reason of the running op's `timeout`: that its input went, and the crash that came after it. */
  function sentReason(): string | null {
    if (!inputSent) return null;
    return crashedAfterInput() ? SENT_CRASH_REASON : SENT_TIMEOUT_REASON;
  }

  function send<T>(method: string, params: Record<string, unknown> = {}, ms = CDP_COMMAND_MS, now = false): Promise<T> {
    return new Promise<T>((resolve, reject) => {
      let settled = false;
      const timer = setTimeout(() => {
        if (settled) return;
        settled = true;
        reject(new CdpTimeout(method));
      }, ms);
      (now ? cdp.sendNow(method, params) : cdp.send(method, params)).then(
        (value) => {
          if (settled) return;
          settled = true;
          clearTimeout(timer);
          resolve(value as T);
        },
        (error: unknown) => {
          if (settled) return;
          settled = true;
          clearTimeout(timer);
          reject(error instanceof Error ? error : new Error(String(error)));
        },
      );
    });
  }

  interface EvalResult {
    result?: { value?: unknown; objectId?: string };
    exceptionDetails?: { text?: string; exception?: { description?: string } };
  }

  async function evaluateIn(
    context: number,
    expression: string,
    options: { byValue?: boolean; awaitPromise?: boolean; ms?: number; now?: boolean } = {},
  ): Promise<unknown> {
    const ms = options.ms ?? CDP_COMMAND_MS;
    const awaitPromise = options.awaitPromise === true;
    // The command's own `timeout` cuts this script in the page, and a reply past its wait is dropped. Never
    // `Runtime.terminateExecution`: it stops whatever script runs then, the page's own too (probed on Electron 45.5.0),
    // also after Stop or a Take over.
    const result = await send<EvalResult>(
      'Runtime.evaluate',
      {
        expression,
        contextId: context,
        returnByValue: options.byValue !== false,
        awaitPromise,
        ...(awaitPromise ? {} : { timeout: ms }),
      },
      ms + 500,
      options.now === true,
    ).catch((error: unknown) => {
      // Electron rejects a script its own timeout cut.
      if (error instanceof Error && error.message.includes('Execution was terminated')) {
        throw new CdpTimeout('Runtime.evaluate');
      }
      throw error;
    });
    if (result.exceptionDetails !== undefined) {
      const text = result.exceptionDetails.exception?.description ?? result.exceptionDetails.text ?? 'page error';
      if (text.includes('Execution was terminated')) throw new CdpTimeout('Runtime.evaluate');
      throw new Error(text);
    }
    return options.byValue === false ? (result.result?.objectId ?? null) : result.result?.value;
  }

  async function ensureWorld(): Promise<{ context: number; doc: string }> {
    if (world !== null) return world;
    const tree = await send<{ frameTree: { frame: { id: string } } }>('Page.getFrameTree');
    mainFrame = tree.frameTree.frame.id;
    const made = await send<{ executionContextId: number }>('Page.createIsolatedWorld', {
      frameId: tree.frameTree.frame.id,
      worldName: AGENT_WORLD,
    });
    const doc = await evaluateIn(made.executionContextId, installExpression());
    if (typeof doc !== 'string') throw new Error('the page agent did not start');
    world = { context: made.executionContextId, doc };
    return world;
  }

  function worldGone(error: unknown): boolean {
    const text = error instanceof Error ? error.message : '';
    return text.includes('Cannot find context') || text.includes('__mlx is not defined');
  }

  /** Runs one expression in the world; a world that died with its document is made again once. */
  async function call<T>(
    expression: string,
    options: { byValue?: boolean; awaitPromise?: boolean; ms?: number } = {},
  ): Promise<T> {
    for (let attempt = 0; ; attempt += 1) {
      const current = await ensureWorld();
      try {
        return (await evaluateIn(current.context, expression, options)) as T;
      } catch (error) {
        if (!worldGone(error) || attempt > 0) throw error;
        world = null;
      }
    }
  }

  function wake(list: Array<() => void>): void {
    for (const resolve of list) resolve();
  }

  /** True once `wake` comes, false after `ms`, or a second at most once the op is hurried. */
  function waitFor(wake: 'navigation' | 'load' | Promise<unknown>, ms: number, control: OpControl): Promise<boolean> {
    return new Promise((resolve) => {
      const length = control.hurried() ? Math.min(ms, HURRIED_SETTLE_MS) : ms;
      if (length <= 0) {
        resolve(false);
        return;
      }
      let done = false;
      let until = Date.now() + length;
      let timer: ReturnType<typeof setTimeout> | undefined;
      const finish = (value: boolean): void => {
        if (done) return;
        done = true;
        clearTimeout(timer);
        hurries.delete(cut);
        resolve(value);
      };
      const cut = (): void => {
        if (!control.hurried() || until - Date.now() <= HURRIED_SETTLE_MS) return;
        until = Date.now() + HURRIED_SETTLE_MS;
        clearTimeout(timer);
        timer = setTimeout(() => finish(false), HURRIED_SETTLE_MS);
      };
      timer = setTimeout(() => finish(false), length);
      hurries.add(cut);
      if (wake === 'navigation') navigationWaiters.push(() => finish(true));
      else if (wake === 'load') loadWaiters.push(() => finish(true));
      else void wake.then(() => finish(true));
    });
  }

  function pushEvent(event: PageEvent): void {
    if (events.length < PAGE_EVENTS_MAX) events.push(event);
  }

  function hideHighlight(): void {
    if (highlightTimer !== null) {
      clearTimeout(highlightTimer);
      highlightTimer = null;
    }
    void send('Overlay.hideHighlight').catch(() => undefined);
  }

  async function highlight(ref: number): Promise<void> {
    try {
      const objectId = await call<string | null>(`__mlx.el(${ref})`, { byValue: false });
      if (objectId === null) return;
      const c = deps.dark() ? { r: 190, g: 190, b: 190 } : { r: 53, g: 53, b: 53 };
      try {
        await send('Overlay.highlightNode', {
          objectId,
          highlightConfig: { contentColor: { ...c, a: 0.18 }, paddingColor: { ...c, a: 0.1 }, showInfo: false },
        });
      } finally {
        // The overlay holds the node itself; the handle would keep a node the page dropped alive.
        void send('Runtime.releaseObject', { objectId }).catch(() => undefined);
      }
    } catch {
      // The highlight is for the user's eyes; an act goes on without it.
    }
  }

  function hideLater(): void {
    if (highlightTimer !== null) clearTimeout(highlightTimer);
    highlightTimer = setTimeout(() => {
      highlightTimer = null;
      void send('Overlay.hideHighlight').catch(() => undefined);
    }, HIGHLIGHT_AFTER_MS);
  }

  function left(control: OpControl): number {
    return control.deadline - Date.now();
  }

  /**
   * The page's quiet, waited for like a load: Stop, Take over or an abort cuts the wait; a late answer is ignored. Only
   * a read of the world the op used, never retried, never terminated and never a new world: a cut wait lets the next
   * op start while this evaluate is out, and a late `Runtime.terminateExecution` would stop that op's script.
   */
  async function quiet(cap: number, control: OpControl): Promise<void> {
    const bounded = Math.max(0, Math.min(QUIET_CAP_MS, cap));
    const current = world;
    if (bounded <= 0 || current === null) return;
    const quieted = send(
      'Runtime.evaluate',
      {
        expression: `__mlx.quiet(${QUIET_MS}, ${bounded})`,
        contextId: current.context,
        returnByValue: true,
        awaitPromise: true,
      },
      bounded + 1_500,
      true,
    ).catch(() => undefined);
    await waitFor(quieted, left(control), control);
  }

  /** 300 ms to see a navigation start; a navigation waits for its load, the same page for quiet. */
  async function settle(from: number, control: OpControl): Promise<void> {
    const end = (): number =>
      control.hurried() ? Math.min(left(control), HURRIED_SETTLE_MS) : Math.max(0, left(control) - 500);
    if (navigations === from) await waitFor('navigation', Math.min(NAVIGATION_START_MS, end()), control);
    if (navigations !== from) {
      if (stops === stopsAtNavigation || page.loading()) {
        await waitFor('load', Math.min(LOAD_WAIT_MS, end()), control);
      }
      return;
    }
    await quiet(Math.min(QUIET_CAP_MS, end()), control);
  }

  /**
   * The page's list; null when its document is gone by the time the answer comes, since a list of the page before
   * would go out under the next page's address.
   */
  async function walk(control: OpControl): Promise<Seen | null> {
    const result = await call<{ walk: Walk; next: number; url: string; title: string }>(`__mlx.walk(${control.next})`);
    control.next = Math.max(control.next, result.next);
    if (world === null || world.doc !== result.walk.doc) return null;
    return { walk: result.walk, url: result.url, title: result.title };
  }

  function before(): Before {
    return { url: page.url(), title: page.title(), doc: world?.doc ?? null };
  }

  /** `seen`: the address and title the op read with what it reports, in place of the live ones. */
  function facts(from: Before, extra: Extra = {}, seen: { url: string; title: string } | null = null): PageFacts {
    const url = seen?.url ?? page.url();
    const title = seen?.title ?? page.title();
    // The tab's title of a page with no title is its address; the document's own is empty. Both must have changed.
    const titleChanged = title !== from.title && (seen === null || page.title() !== from.title);
    const taken = events;
    events = [];
    return {
      url,
      title,
      loading: page.loading(),
      newDocument: world !== null && world.doc !== from.doc,
      urlChanged: url !== from.url,
      titleChanged,
      target: extra.target ?? null,
      picked: extra.picked ?? null,
      pressed: extra.pressed ?? null,
      stayed: extra.stayed ?? false,
      events: taken,
    };
  }

  function ok(from: Before, seen: Seen | null, extra: Extra = {}): AgentTabReply {
    return { ok: true, page: facts(from, extra, seen), walk: seen?.walk ?? null, read: null, image: null };
  }

  /** The page as the op found it, and no events: once Stop or a Take over came, the live page may be the user's. */
  function heldFacts(from: Before): PageFacts {
    events = [];
    return {
      url: from.url,
      title: from.title,
      loading: false,
      newDocument: false,
      urlChanged: false,
      titleChanged: false,
      target: null,
      picked: null,
      pressed: null,
      stayed: false,
      events: [],
    };
  }

  function fail(code: AgentTabErrorCode, reason: string | null, from: Before | null, seen: Seen | null = null) {
    const held = code === 'user-control' || code === 'stopped' || code === 'sent-taken-over' || code === 'sent-stopped';
    const page = from === null ? null : held ? heldFacts(from) : facts(from, {}, seen);
    return { ok: false as const, code, reason, page, walk: seen?.walk ?? null };
  }

  /** An error the model fixes from a fresh list; as for a snapshot, none once Stop or a Take over came. */
  async function failWithList(code: AgentTabErrorCode, reason: string | null, from: Before, control: OpControl) {
    const refused = overtaken(from, control);
    if (refused !== null) return refused;
    let seen: Seen | null = null;
    try {
      seen = await walk(control);
    } catch {
      seen = null;
    }
    return overtaken(from, control) ?? fail(code, reason, from, seen);
  }

  /**
   * Right before an input: why it must not go, or null. Nothing may wait between this check and the input. `begun`: a
   * navigation that started and has not committed does not count, as for the key up of a key down that submitted a
   * form: the key's document is still the one the key down went to.
   */
  function recheck(hold: Hold, control: OpControl, begun = false): AgentTabErrorCode | null {
    const gate = control.gate();
    if (gate !== null) return gate;
    if (left(control) <= 0) return 'timeout';
    const same = (begun || navigations === hold.at) && world !== null && world.doc === hold.doc;
    return same && originOf(page.url()) === hold.origin ? null : 'page-changed';
  }

  /**
   * A page write. The debugger comes back and the world is found first; then the checks against `hold` (taken when
   * the op began) and the write go with nothing between. It never waits behind a recovery and never goes again into a
   * new document. `act`: the write is the op's act, not a step before it.
   */
  async function write<T>(
    expression: string,
    hold: { origin: string; at: number },
    control: OpControl,
    act = true,
  ): Promise<{ wrote: T } | { why: AgentTabErrorCode }> {
    await cdp.ready();
    const current = await ensureWorld();
    const why = recheck({ ...hold, doc: current.doc }, control);
    if (why !== null) return { why };
    if (act) acted(control);
    try {
      return { wrote: (await evaluateIn(current.context, expression, { now: true })) as T };
    } catch (error) {
      if (worldGone(error)) return { why: 'page-changed' };
      throw error;
    }
  }

  /**
   * Whether a real key, which goes to the focused frame, stays in a document of the page's own origin: the world that
   * named the focused element, or null when the focus is in another site's frame, inside a closed shadow root (where
   * such a frame could be), cannot be told, or is no longer on `typed`. A focus in a same-origin frame names that
   * frame in `frame`, whose document the key must keep.
   */
  async function keyStaysHere(typed: number | undefined, frame: FrameWatch): Promise<number | null> {
    try {
      const current = await ensureWorld();
      const objectId = await evaluateIn(current.context, `__mlx.keyTarget(${typed ?? ''})`, { byValue: false });
      if (typeof objectId !== 'string') return null;
      try {
        const described = await send<{ node?: { shadowRoots?: Array<{ shadowRootType?: string }> } }>(
          'DOM.describeNode',
          { objectId, depth: 0 },
        );
        if ((described.node?.shadowRoots ?? []).some((root) => root.shadowRootType === 'closed')) return null;
        const owner = await send<EvalResult>('Runtime.callFunctionOn', {
          objectId,
          functionDeclaration: 'function () { return this.ownerDocument.defaultView.frameElement; }',
          returnByValue: false,
        });
        const ownerId = owner.result?.objectId;
        if (ownerId === undefined) return current.context;
        try {
          const node = await send<{ node?: { frameId?: string } }>('DOM.describeNode', { objectId: ownerId, depth: 0 });
          frame.id = node.node?.frameId ?? null;
          return frame.id === null ? null : current.context;
        } finally {
          void send('Runtime.releaseObject', { objectId: ownerId }).catch(() => undefined);
        }
      } finally {
        void send('Runtime.releaseObject', { objectId }).catch(() => undefined);
      }
    } catch {
      return null;
    }
  }

  /**
   * Where the focus is against the element {@link keyStaysHere} checked ({@link PageAgent.keyStill}); `focused` only in
   * a document that owns the focus: a real key goes to the tab the window has focused, also another site's tab the user
   * clicked into. A document that lost the focus cannot tell where its key would go, also in a window that is not
   * active: a switch to another tab and then out of the app leaves that tab focused (probed on Electron 45.5.0), while a
   * focus ask made in an inactive window gives the page the focus.
   */
  async function keyStill(context: number): Promise<ReturnType<PageAgent['keyStill']> | null> {
    try {
      return (await evaluateIn(context, '__mlx.keyStill()', { now: true })) as ReturnType<PageAgent['keyStill']>;
    } catch {
      return null;
    }
  }

  /**
   * Whether a key as page events may go: Chromium finds no closed shadow root, which the page agent cannot see into, on
   * the focused element the page agent names for it ({@link PageAgent.keyHosts}); false when that cannot be told.
   */
  async function keyClear(context: number): Promise<boolean> {
    try {
      const listId = await evaluateIn(context, '__mlx.keyHosts()', { byValue: false });
      if (typeof listId !== 'string') return false;
      const ids: string[] = [];
      try {
        const listed = await send<{ result?: Array<{ name: string; value?: { objectId?: string; value?: unknown } }> }>(
          'Runtime.getProperties',
          { objectId: listId, ownProperties: true },
        );
        let length = -1;
        for (const property of listed.result ?? []) {
          const id = property.value?.objectId;
          if (property.name === 'length') length = Number(property.value?.value);
          else if (id !== undefined && property.name === String(ids.length)) ids.push(id);
        }
        if (ids.length !== length) return false;
        const nodes = await Promise.all(
          ids.map((objectId) =>
            send<{ node?: { shadowRoots?: Array<{ shadowRootType?: string }> } }>('DOM.describeNode', {
              objectId,
              depth: 0,
            }),
          ),
        );
        return nodes.every(
          (described) => !(described.node?.shadowRoots ?? []).some((root) => root.shadowRootType === 'closed'),
        );
      } finally {
        for (const objectId of [listId, ...ids])
          void send('Runtime.releaseObject', { objectId }).catch(() => undefined);
      }
    } catch {
      return false;
    }
  }

  /**
   * Sends the key to the document of `hold`: null once it went, else why it did not; `refused` when the page events
   * could not send it the way the browser's own key would, and {@link IN_APP} for a Tab the app declined the focus
   * for. `typed`: the ref a type wrote into, which the focus must still be on, since the page's input handlers can move
   * it into another form.
   */
  async function key(
    name: BrowserKey,
    hold: Hold,
    control: OpControl,
    typed?: number,
  ): Promise<AgentTabErrorCode | 'refused' | typeof IN_APP | null> {
    const ref = typed === undefined ? '' : `, ${typed}`;
    await cdp.ready();
    const id = await control.focus();
    if (id !== null) {
      const events = keyEvents(name);
      const frames: FrameWatch[] = [{ id: null, moved: false }];
      watched.add(frames[0]!);
      const moved = (): boolean => frames.some((frame) => frame.moved);
      let sent = 0;
      try {
        let context = await keyStaysHere(typed, frames[0]!);
        for (const params of events) {
          // The focus is asked again before each event. CDP cannot check and send at once: the page can still
          // move the focus in the one round trip between this answer and the event's arrival.
          let place = context === null ? null : await keyStill(context);
          if (sent > 0 && place === 'moved') {
            // The key down moved the focus, as a Tab does: Chromium sends the key up to the element it moved to,
            // which must pass the checks the key down passed, its frame watched too.
            const frame: FrameWatch = { id: null, moved: false };
            frames.push(frame);
            watched.add(frame);
            context = await keyStaysHere(undefined, frame);
            place = context === null ? null : await keyStill(context);
          }
          const why = recheck(hold, control, sent > 0);
          if (sent > 0) {
            if (why !== null || place !== 'focused' || moved()) break;
          } else {
            if (why !== null) return why;
            if (place !== 'focused') return 'not-clickable';
            if (moved()) return 'page-changed';
            acted(control);
          }
          await send('Input.dispatchKeyEvent', params);
          sent += 1;
        }
      } finally {
        for (const frame of frames) watched.delete(frame);
        control.keyDone(id);
      }
      // A key down whose key up was held back, as the focus left, or an ack that came with another document on the
      // page or in a focused frame, leaves the key half sent or its reach unknown: it may have done something, it is
      // not a pressed key.
      return sent === events.length && world !== null && world.doc === hold.doc && !moved() ? null : 'timeout';
    }
    if (name === 'Tab' || name === 'Shift+Tab') return IN_APP;
    await cdp.ready();
    const current = await ensureWorld();
    if (!(await keyClear(current.context))) return 'refused';
    const why = recheck(hold, control);
    if (why !== null) return why;
    acted(control);
    // Not `call`: a retry would press on whatever document replaced this one.
    const sent = (await evaluateIn(current.context, `__mlx.pageKey(${JSON.stringify(pageKeyOf(name))}${ref})`, {
      now: true,
    })) as { done?: unknown } | null;
    return sent?.done === 'refused' ? 'refused' : null;
  }

  function target(ref: number, t: Target): { ref: number; role: string; name: string } {
    return { ref, role: t.role, name: t.name };
  }

  /** The same control by role and whole name: the name shown is cut, and two cut names can match. */
  function sameTarget(a: Target, b: Target): boolean {
    return a.role === b.role && a.name === b.name && a.whole === b.whole;
  }

  async function open(url: string, control: OpControl): Promise<AgentTabReply> {
    const from = before();
    control.action('open', originOf(url) === 'null' ? null : new URL(url).host);
    const gate = control.gate();
    if (gate !== null) return fail(gate, null, from);
    if (left(control) <= 0) return fail('timeout', null, from);
    acted(control);
    blockedWhy = null;
    crashed = false;
    world = null;
    const at = commits;
    const load = page.load(url).then(
      () => null,
      (error: unknown) => error,
    );
    const loaded = await waitFor(load, Math.min(LOAD_WAIT_MS, left(control) - 1_000), control);
    const outcome = loaded ? await load : 'slow';
    if (blockedWhy !== null) return fail('blocked', blockReason(blockedWhy), from);
    // The page is still the one before: its list is not the address asked for, which may still come.
    if (outcome === 'slow' && commits === at) return fail('timeout', null, from);
    if (outcome !== null && outcome !== 'slow') {
      // An abort after the commit is the page going on to another address; before it (a download, a 204, another
      // navigation) the page is still the one before.
      const code = netError(outcome);
      if (code !== 'ERR_ABORTED' || commits === at) return fail('load-failed', code, from);
    }
    return after(from, control);
  }

  async function back(control: OpControl): Promise<AgentTabReply> {
    const from = before();
    control.action('back', null);
    if (!page.canGoBack()) {
      const seen = await walk(control);
      return overtaken(from, control) ?? ok(from, seen, { stayed: true });
    }
    const to = page.backUrl();
    const verdict = to === null ? 'not-web' : classifyAgentNavigation(to, deps.mode());
    if (verdict !== 'allow') return fail('blocked', blockReason(verdict), from);
    const gate = control.gate();
    if (gate !== null) return fail(gate, null, from);
    if (left(control) <= 0) return fail('timeout', null, from);
    acted(control);
    const at = navigations;
    const moved = commits + inPage;
    blockedWhy = null;
    page.goBack();
    await settle(at, control);
    if (blockedWhy !== null) return fail('blocked', blockReason(blockedWhy), from);
    // Still on the entry before: its list is not the page gone back to, which may still come.
    if (commits + inPage === moved) return fail('timeout', null, from);
    return after(from, control);
  }

  async function scroll(direction: 'down' | 'up', control: OpControl): Promise<AgentTabReply> {
    const from = before();
    control.action('scroll', direction);
    const hold = { origin: originOf(from.url), at: navigations };
    const done = await write('__mlx.scroll(' + JSON.stringify(direction) + ')', hold, control);
    if ('why' in done) {
      return done.why === 'page-changed' ? failWithList(done.why, null, from, control) : fail(done.why, null, from);
    }
    await quiet(Math.min(QUIET_CAP_MS, left(control) - 500), control);
    return after(from, control);
  }

  /**
   * The op is done; once Stop or a Take over came it reads nothing more, since the page may now be the user's. A list
   * whose document went before it came is left out.
   */
  async function after(from: Before, control: OpControl, extra: Extra = {}): Promise<AgentTabReply> {
    const early = overtaken(from, control);
    if (early !== null) return early;
    const seen = await walk(control);
    return overtaken(from, control) ?? ok(from, seen, extra);
  }

  /**
   * Once Stop or a Take over came, an op whose input has not gone ends with that code (Hand back sends it again); one
   * whose input went says so, since it may have gone through. Either shows only the page the op started on.
   */
  function overtaken(from: Before, control: OpControl): AgentTabReply | null {
    const gate = control.gate();
    if (gate === null) return null;
    if (!inputSent) return fail(gate, null, from);
    return fail(gate === 'stopped' ? 'sent-stopped' : 'sent-taken-over', null, from);
  }

  async function screenshot(control: OpControl): Promise<AgentTabReply> {
    const from = before();
    control.action('screenshot', null);
    const info = await call<{ visibility: string; dpr: number }>('__mlx.info()');
    if (info.visibility === 'hidden') return fail('hidden', null, from);
    hideHighlight();
    const doc = world?.doc ?? null;
    const metrics = await send<{
      cssVisualViewport: { pageX: number; pageY: number; clientWidth: number; clientHeight: number };
    }>('Page.getLayoutMetrics');
    const seen = { url: page.url(), title: page.title() };
    // A capture shows the document drawn when it runs, maybe one that committed after the layout read.
    const moved = (): boolean => doc === null || world === null || world.doc !== doc || page.url() !== seen.url;
    const view = metrics.cssVisualViewport;
    const fit = view.clientWidth > 0 ? Math.min(1, SHOT_WIDTH_MAX / view.clientWidth) : 1;
    const dpr = info.dpr > 0 ? info.dpr : 1;
    const clip = { x: view.pageX, y: view.pageY, width: view.clientWidth, height: view.clientHeight, scale: fit / dpr };
    let refused = overtaken(from, control);
    if (refused !== null) return refused;
    let shot = await captureWithin(cdp, { format: 'jpeg', quality: SHOT_QUALITY, clip }, CAPTURE_WAIT_MS);
    if (shot === null) return fail('hidden', 'the tab is covered', from);
    if (moved()) return failWithList('page-changed', null, from, control);
    if (base64Bytes(shot.data) > SHOT_MAX_BYTES) {
      refused = overtaken(from, control);
      if (refused !== null) return refused;
      shot = await captureWithin(cdp, { format: 'jpeg', quality: SHOT_RETRY_QUALITY, clip }, CAPTURE_WAIT_MS);
      if (shot === null) return fail('hidden', 'the tab is covered', from);
      if (moved()) return failWithList('page-changed', null, from, control);
      if (base64Bytes(shot.data) > SHOT_MAX_BYTES) return fail('failed', 'image too large', from);
    }
    refused = overtaken(from, control);
    if (refused !== null) return refused;
    const data = shot.data;
    return {
      ok: true,
      page: facts(from, {}, seen),
      walk: null,
      read: null,
      image: { data, width: Math.round(view.clientWidth * fit), height: Math.round(view.clientHeight * fit) },
    };
  }

  /**
   * Where a press at `at` lands, as Chromium's own hit test finds it: past closed shadow roots, whose frames the page
   * agent cannot see. That node goes back to the page agent to be checked as a hit of the target; the press goes to
   * the spot tested, under half a pixel from `at`, since the hit test takes whole document pixels. A reason when the
   * node is in a document this world cannot reach (another site's frame), or when the last commands before the press,
   * a second hit test and a second layout read sent together, no longer find the node checked or find the page
   * scrolled or resized: the hit test takes document pixels, the press viewport pixels. The result, with the target's
   * role and name, is the check sent after those two. `held`: the mouse is down, and the release follows: last comes
   * the check that no other element took the pointer capture, as Chromium sends the release there.
   */
  async function landing(
    ref: number,
    at: { x: number; y: number },
    control: OpControl,
    frame: FrameWatch,
    held = false,
  ): Promise<PointResult | typeof CLICK_ELSEWHERE_REASON | typeof PAGE_MOVED_REASON | typeof CAPTURED> {
    const current = world;
    if (current === null) return CLICK_ELSEWHERE_REASON;
    const metrics = await send<LayoutMetrics>('Page.getLayoutMetrics');
    const scrolled = metrics.cssLayoutViewport;
    const docX = Math.round(at.x + scrolled.pageX);
    const docY = Math.round(at.y + scrolled.pageY);
    const spot = { x: docX, y: docY, includeUserAgentShadowDOM: false };
    const found = await send<{ backendNodeId: number; frameId?: string }>('DOM.getNodeForLocation', spot);
    frame.id = found.frameId ?? null;
    const resolved = await send<{ object?: { objectId?: string } }>('DOM.resolveNode', {
      backendNodeId: found.backendNodeId,
      executionContextId: current.context,
    }).catch(() => null);
    const objectId = resolved?.object?.objectId;
    if (objectId === undefined) return CLICK_ELSEWHERE_REASON;
    const check = async (): Promise<PointResult> => {
      const result = await send<EvalResult>('Runtime.callFunctionOn', {
        objectId,
        functionDeclaration: 'function (ref, x, y, next) { return __mlx.hits(ref, x, y, next, this); }',
        arguments: [
          { value: ref },
          { value: docX - scrolled.pageX },
          { value: docY - scrolled.pageY },
          { value: control.next },
        ],
        returnByValue: true,
      });
      const value = result.result?.value as PointResult | undefined;
      if (result.exceptionDetails !== undefined || value === undefined) throw new Error('the hit check failed');
      control.next = Math.max(control.next, value.next);
      return value;
    };
    try {
      const point = await check();
      if (!point.ok) return point;
      // Chromium routes the press by coordinates: another site's frame that moved over the spot during the check above
      // would take it. Sent together, so no answer's round trip lies between the reads; the check goes again last, as
      // the page can give the same node another role or name, so another action, during the first one's round trip.
      const [again, still, last, away] = await Promise.all([
        send<{ backendNodeId: number; frameId?: string }>('DOM.getNodeForLocation', spot),
        send<LayoutMetrics>('Page.getLayoutMetrics'),
        check(),
        held
          ? send<EvalResult>('Runtime.callFunctionOn', {
              objectId,
              functionDeclaration: 'function (ref) { return __mlx.capturedAway(ref); }',
              arguments: [{ value: ref }],
              returnByValue: true,
            })
          : null,
      ]);
      if (again.backendNodeId !== found.backendNodeId || again.frameId !== found.frameId) {
        return CLICK_ELSEWHERE_REASON;
      }
      if (away !== null && (away.exceptionDetails !== undefined || away.result?.value !== false)) return CAPTURED;
      return sameView(metrics, still) ? last : PAGE_MOVED_REASON;
    } finally {
      void send('Runtime.releaseObject', { objectId }).catch(() => undefined);
    }
  }

  /**
   * Where the release of a press at `at` may go: the point as a last hit test finds it, still on the target pressed and
   * in the frame pressed, with the pointer capture on no other element; null when not, or when that cannot be told.
   * Chromium routes the release by coordinates, or to the element that holds the capture: a frame the press moved under
   * the pointer would take it, and so would the element a press handler gave the capture to.
   */
  async function releasePoint(
    ref: number,
    at: { x: number; y: number },
    pressed: Target,
    frameId: string | null,
    control: OpControl,
  ): Promise<{ x: number; y: number } | null> {
    const frame: FrameWatch = { id: null, moved: false };
    try {
      const point = await landing(ref, at, control, frame, true);
      if (typeof point === 'string' || !point.ok || frame.id !== frameId) return null;
      return sameTarget(point.target, pressed) ? { x: point.x, y: point.y } : null;
    } catch {
      return null;
    }
  }

  /**
   * After a release: no element but the target took the pointer capture as it came, which a capture in a closed shadow
   * root, or one taken after the last check, would; false when that cannot be told.
   */
  async function captureKept(): Promise<boolean> {
    const current = world;
    if (current === null) return false;
    try {
      return (await evaluateIn(current.context, '__mlx.releasedAway()')) === false;
    } catch {
      return false;
    }
  }

  /** The reply for a point that does not hit its target. */
  function missed(point: Exclude<PointResult, { ok: true }>, from: Before, control: OpControl) {
    if (point.error === 'gone') return failWithList('stale-ref', null, from, control);
    if (point.error === 'opaque') return failWithList('not-clickable', CLICK_ELSEWHERE_REASON, from, control);
    if (point.error === 'covered') {
      return failWithList('not-clickable', coveredText(point.by.ref, point.by.role, point.by.name), from, control);
    }
    return failWithList('not-clickable', point.error, from, control);
  }

  /**
   * The control measured is not the item the model was shown for its ref: another role, or a name that is neither its
   * whole name (a list's item) nor that name as a line shows it (a covered reason's cover, which no list names).
   */
  function renamed(point: PointResult, seen: RefSeen): boolean {
    if (!('target' in point)) return false;
    const { role, name } = point.target;
    return role !== seen.role || (name !== seen.name && shownName(name) !== seen.name);
  }

  /**
   * The checks before acting on a ref: issued, same site as the grant, still there, and still the item the model was
   * shown (`seen`); `doc` is the measured one. A target out of view is scrolled in as a checked page write, since a
   * measure goes again after a recovery.
   */
  async function aim(
    ref: number,
    seen: RefSeen | null,
    hold: { origin: string; at: number },
    from: Before,
    control: OpControl,
  ): Promise<AgentTabReply | { x: number; y: number; target: Target; doc: string }> {
    if (ref >= control.next) return failWithList('unknown-ref', null, from, control);
    if (originOf(page.url()) !== hold.origin || seen === null) return failWithList('page-changed', null, from, control);
    let point = await call<PointResult>(`__mlx.point(${ref}, ${control.next})`);
    control.next = Math.max(control.next, point.next);
    if (renamed(point, seen)) return failWithList('page-changed', null, from, control);
    if (!point.ok && point.error === 'offscreen') {
      const shown = await write(`__mlx.reveal(${ref})`, hold, control, false);
      if ('why' in shown) {
        return shown.why === 'page-changed'
          ? failWithList(shown.why, null, from, control)
          : fail(shown.why, null, from);
      }
      point = await call<PointResult>(`__mlx.point(${ref}, ${control.next}, true)`);
      control.next = Math.max(control.next, point.next);
      if (renamed(point, seen)) return failWithList('page-changed', null, from, control);
    }
    if (!point.ok) return missed(point, from, control);
    if (world === null) return failWithList('page-changed', null, from, control);
    return { x: point.x, y: point.y, target: point.target, doc: world.doc };
  }

  async function click(ref: number, seen: RefSeen | null, origin: string, control: OpControl): Promise<AgentTabReply> {
    const from = before();
    control.action('click', null);
    const at = navigations;
    const aimed = await aim(ref, seen, { origin, at }, from, control);
    if ('ok' in aimed) return aimed;
    const hold: Hold = { origin, doc: aimed.doc, at };
    const refuse = (why: AgentTabErrorCode): Promise<AgentTabReply> | AgentTabReply => {
      hideHighlight();
      return why === 'page-changed' ? failWithList(why, null, from, control) : fail(why, null, from);
    };
    control.action('click', aimed.target.name === '' ? null : aimed.target.name);
    await highlight(ref);
    await sleep(HIGHLIGHT_BEFORE_MS);
    const info = await call<{ visibility: string }>('__mlx.info()');
    const why = recheck(hold, control);
    if (why !== null) return refuse(why);
    const spot = { x: Math.round(aimed.x), y: Math.round(aimed.y) };
    const frame: FrameWatch = { id: null, moved: false };
    /** Where the next mouse event may go as the hit check `last` found it, or the reply when it may not go. */
    const clear = (last: PointResult | string): { x: number; y: number } | Promise<AgentTabReply> | AgentTabReply => {
      const now = recheck(hold, control);
      if (now !== null) return refuse(now);
      if (typeof last === 'string') {
        hideHighlight();
        return failWithList('not-clickable', last, from, control);
      }
      if (!last.ok) {
        hideHighlight();
        return missed(last, from, control);
      }
      // The frame the target was found in committed another document since: the event would go there.
      if (frame.moved) return refuse('page-changed');
      // The page may give the control another action under the same node since it was measured: the bar and the reply
      // name the measured one.
      if (!sameTarget(last.target, aimed.target)) return refuse('page-changed');
      return { x: last.x, y: last.y };
    };
    watched.add(frame);
    try {
      // A hidden guest never answers a mouse move; press and release still land.
      if (info.visibility !== 'hidden') {
        const over = clear(await landing(ref, spot, control, frame));
        if (!('x' in over)) return over;
        // No button is down yet: Chromium shows the page a move's `button` as held down (probed).
        await send('Input.dispatchMouseEvent', { type: 'mouseMoved', ...over, button: 'none', buttons: 0 });
      }
      const seen = await call<PointResult>(`__mlx.hits(${ref}, ${spot.x}, ${spot.y}, ${control.next})`);
      control.next = Math.max(control.next, seen.next);
      const last = clear(seen.ok ? await landing(ref, spot, control, frame) : seen);
      if (!('x' in last)) return last;
      const mouse = { x: last.x, y: last.y, button: 'left', clickCount: 1 };
      acted(control);
      const acked = await send('Input.dispatchMouseEvent', { type: 'mousePressed', ...mouse }).then(
        () => true,
        (error: unknown) => {
          if (error instanceof CdpTimeout) return false;
          throw error;
        },
      );
      // The release pairs a press that went out, acked or not, while its document is the page and its frame's
      // document is the one pressed, at a point a hit test still finds on the target pressed: else the pointer stays
      // down. A new document starts with none down, and must not get a lone release. The click is done only once both
      // were acknowledged with those documents still there: with no release, or one a new document met, no click event
      // may have run.
      const here = (): boolean => world !== null && world.doc === hold.doc && !frame.moved;
      let released = false;
      const end = here() ? await releasePoint(ref, mouse, aimed.target, frame.id, control) : null;
      if (end !== null && here()) {
        try {
          await send('Input.dispatchMouseEvent', { type: 'mouseReleased', ...mouse, ...end });
          released = here();
        } catch (error) {
          // A click handler that runs long holds the release's answer: the click may or may not have gone in.
          if (!(error instanceof CdpTimeout)) throw error;
        }
      }
      // Also ends the page agent's watch of a release that did not go.
      if (!(await captureKept())) released = false;
      if (!acked || !released) {
        hideHighlight();
        return fail('timeout', null, from);
      }
    } finally {
      watched.delete(frame);
    }
    hideLater();
    await settle(at, control);
    return after(from, control, { target: target(ref, aimed.target) });
  }

  async function type(
    ref: number,
    seen: RefSeen | null,
    text: string,
    press: 'Enter' | 'Tab' | null,
    origin: string,
    control: OpControl,
  ): Promise<AgentTabReply> {
    const from = before();
    control.action('type', null);
    const at = navigations;
    if (ref >= control.next) return failWithList('unknown-ref', null, from, control);
    if (originOf(page.url()) !== origin || seen === null) return failWithList('page-changed', null, from, control);
    await highlight(ref);
    await sleep(HIGHLIGHT_BEFORE_MS);
    const done = await write<TypeResult>(
      `__mlx.type(${ref}, ${JSON.stringify(text)}, ${control.next}, ${JSON.stringify(seen)})`,
      { origin, at },
      control,
    );
    if ('why' in done) {
      hideHighlight();
      return done.why === 'page-changed' ? failWithList(done.why, null, from, control) : fail(done.why, null, from);
    }
    const typed = done.wrote;
    const doc = world?.doc ?? null;
    if (!typed.ok) {
      hideHighlight();
      if (typed.error === 'gone') return failWithList('stale-ref', null, from, control);
      if (typed.error === 'renamed' || typed.error === 'behind')
        return failWithList('page-changed', null, from, control);
      if (typed.error === 'covered') {
        control.next = Math.max(control.next, typed.next);
        return missed(typed, from, control);
      }
      if (typed.error === 'disabled' || typed.error === 'hidden') {
        return failWithList('not-clickable', typed.error, from, control);
      }
      if (typed.error === 'opaque') return failWithList('not-clickable', CLICK_ELSEWHERE_REASON, from, control);
      if (typed.error === 'several') return fail('no-option', OPTIONS_ALIKE_REASON, from);
      if (typed.error === 'not-taken') return fail('not-editable', TEXT_NOT_TAKEN_REASON, from);
      if (typed.error === 'too-long') return fail('not-editable', textTooLongReason(typed.max, typed.length), from);
      if (typed.error === 'too-short') return fail('not-editable', textTooShortReason(typed.min, typed.length), from);
      return fail(typed.error, null, from);
    }
    control.action(typed.picked === null ? 'type' : 'pick', typed.picked ?? (typed.target.name || null));
    // The text is in: a key that may not go is left out of the reply, never answered as an error the host would
    // send again after Hand back. A pick sends none, also to a select that already held the focus.
    let pressed = typed.picked === null ? press : null;
    if (pressed !== null && (doc === null || (await key(pressed, { origin, doc, at }, control, ref)) !== null)) {
      pressed = null;
    }
    hideLater();
    await settle(at, control);
    return after(from, control, { target: target(ref, typed.target), picked: typed.picked, pressed });
  }

  async function pressKey(name: BrowserKey, origin: string, control: OpControl): Promise<AgentTabReply> {
    const from = before();
    control.action('press', name);
    if (originOf(page.url()) !== origin) return failWithList('page-changed', null, from, control);
    const gate = control.gate();
    if (gate !== null) return fail(gate, null, from);
    const at = navigations;
    const { doc } = await ensureWorld();
    const why = await key(name, { origin, doc, at }, control);
    if (why === 'refused') return failWithList('not-clickable', null, from, control);
    if (why === IN_APP) return failWithList('not-clickable', TAB_IN_APP_REASON, from, control);
    if (why === 'not-clickable') return failWithList(why, KEY_ELSEWHERE_REASON, from, control);
    if (why === 'page-changed') return failWithList(why, null, from, control);
    if (why !== null) return fail(why, null, from);
    await settle(at, control);
    return after(from, control);
  }

  async function runOp(op: AgentTabOp, control: OpControl): Promise<AgentTabReply> {
    switch (op.kind) {
      case 'open':
        return open(op.url, control);
      case 'snapshot': {
        const from = before();
        control.action('read', null);
        const seen = await walk(control);
        const stop = overtaken(from, control);
        if (stop !== null) return stop;
        return seen === null ? failWithList('page-changed', null, from, control) : ok(from, seen);
      }
      case 'read': {
        const from = before();
        control.action('read', null);
        const read = await call<PageRead>('__mlx.read()');
        const stop = overtaken(from, control);
        if (stop !== null) return stop;
        // A read of a document that is gone would pair its text and links with the next page's address.
        if (world === null || world.doc !== read.doc) return failWithList('page-changed', null, from, control);
        const page = facts(from, {}, read);
        return { ok: true, page, walk: null, read: fitRead(read, page), image: null };
      }
      case 'screenshot':
        return screenshot(control);
      case 'scroll':
        return scroll(op.direction, control);
      case 'back':
        return back(control);
      case 'click':
        return click(op.ref, op.seen, op.origin, control);
      case 'type':
        return type(op.ref, op.seen, op.text, op.press, op.origin, control);
      case 'press':
        return pressKey(op.key, op.origin, control);
      case 'release':
      case 'end':
      case 'close':
        return ok(before(), null);
    }
  }

  return {
    async start() {
      started = true;
      await send('Page.enable');
      await catchPicker();
      await send('DOM.enable');
      await send('Overlay.enable');
    },
    async run(op, control) {
      if (highlightTimer !== null) hideHighlight();
      inputSent = false;
      crashesAtStart = crashes;
      opFrom = null;
      if (crashed && op.kind !== 'open') return fail('load-failed', 'the page crashed', null);
      const from = before();
      opFrom = from;
      let reply: AgentTabReply;
      try {
        reply = await runOp(op, control);
      } catch (error) {
        // An input answered with an error, not an ack, may have gone through as one answered with nothing; so may one
        // the page crashed after.
        reply = fail(error instanceof CdpTimeout || inputSent ? 'timeout' : 'failed', null, null);
      }
      // Also the ways out that never ask the gate: blocked, load-failed, timeout, hidden.
      const end = overtaken(from, control);
      if (end !== null) return fitReply(end);
      // A reload of the crashed page can let the rest of the op go through on the new document, and its checks answer
      // as if the page had only changed: the crash stays the answer, whatever the op's last reply said.
      if (crashedAfterInput()) return fail('timeout', SENT_CRASH_REASON, null);
      if (!inputSent && crashes !== crashesAtStart) return fail('load-failed', 'the page crashed', null);
      if (reply.ok || reply.code !== 'timeout') return fitReply(reply);
      return fitReply({ ...reply, reason: sentReason() });
    },
    overdue(control) {
      const late = opFrom === null ? null : overtaken(opFrom, control);
      if (late !== null) return late;
      if (!inputSent && crashes !== crashesAtStart) return fail('load-failed', 'the page crashed', null);
      return fail('timeout', sentReason(), null);
    },
    hurry() {
      for (const cut of hurries) cut();
    },
    message(method, params) {
      const p = (params ?? {}) as Record<string, unknown>;
      if (method === 'Page.javascriptDialogOpening') {
        const kind = p.type;
        if (kind === 'alert' || kind === 'confirm' || kind === 'prompt') {
          pushEvent({ kind, text: (typeof p.message === 'string' ? p.message : '').slice(0, 200) });
        }
      } else if (method === 'Page.fileChooserOpened') {
        pushEvent({ kind: 'file-picker' });
      } else if (method === 'Page.frameNavigated') {
        const frame = p.frame as { id?: unknown; parentId?: unknown } | undefined;
        if (frame !== undefined && frame.parentId === undefined) {
          world = null;
          commits += 1;
          if (typeof frame.id === 'string') mainFrame = frame.id;
        }
        for (const watch of watched) if (frame !== undefined && watch.id === frame.id) watch.moved = true;
      } else if (method === 'Page.navigatedWithinDocument') {
        if (mainFrame !== null && p.frameId === mainFrame) inPage += 1;
      } else if (method === 'Page.frameDetached') {
        // Also a frame that went to another site: its new document is in another process.
        for (const watch of watched) if (watch.id === p.frameId) watch.moved = true;
      }
    },
    navigationStarted() {
      navigations += 1;
      stopsAtNavigation = stops;
      const waiting = navigationWaiters;
      navigationWaiters = [];
      wake(waiting);
    },
    committed() {
      crashed = false;
      world = null;
      commits += 1;
    },
    loadStopped() {
      stops += 1;
      const waiting = loadWaiters;
      loadWaiters = [];
      wake(waiting);
    },
    event(event) {
      pushEvent(event);
    },
    dropEvents() {
      events = [];
    },
    blocked(url, why) {
      blockedWhy = why;
      pushEvent({ kind: 'blocked', url: url.slice(0, 2_048) });
    },
    crashed() {
      crashed = true;
      crashes += 1;
      world = null;
    },
    hideHighlight,
    agentDrives(on) {
      if (on === drives) return;
      drives = on;
      if (started) void catchPicker().catch(() => undefined);
    },
  };
}
