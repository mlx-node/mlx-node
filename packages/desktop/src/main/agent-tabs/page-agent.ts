/**
 * The script MAIN runs in an agent tab's page, in the isolated world `mlx-agent`: it lists the page's items with refs,
 * finds the point to click, types with the native value setter, presses keys as page events, waits for the page to go
 * quiet, and reads the page. MAIN sends {@link pageAgent} as source (`Function.prototype.toString`), so its body reads
 * no name from outside itself; the page world never sees what it installs.
 */

import type { Pos, ReadStep, ReadTag, Walk, WalkItem } from '@mlx-node/dashboard';

/** A client rect in CSS px, relative to its own document's viewport. */
export interface Box {
  left: number;
  top: number;
  width: number;
  height: number;
}

/** How an element bounds what it holds, as {@link Measure.pane} reads it. */
export interface Pane {
  /**
   * Where it hides what it holds, in its own document's viewport: its padding box less scroll bars, on each axis whose
   * `overflow` is not `visible` (unbounded on the others); null when it hides nothing (no box, or an inline one).
   */
  clip: { left: number; top: number; right: number; bottom: number } | null;
  /** The computed `position`. */
  position: string;
  /** In the top layer (an open modal dialog or popover, the fullscreen element): nothing around it clips it. */
  top: boolean;
}

/** Layout reads. The page uses the real ones; tests pass a fake, since a DOM without layout has no boxes. */
export interface Measure {
  /** The first client rect with a size, or null. */
  box(el: Element): Box | null;
  /** A document's viewport size and scroll position. */
  view(doc: Document): { w: number; h: number; x: number; y: number };
  /** `checkVisibility()`, true where it does not exist. */
  shown(el: Element): boolean;
  /** The computed `cursor`. */
  cursor(el: Element): string;
  /** The element at a point of a document's or shadow root's viewport. */
  at(root: Document | ShadowRoot, x: number, y: number): Element | null;
  /** Scroll the element to the middle of the view. */
  reveal(el: Element): void;
  /** The element scrolls on the y axis. */
  scrolls(el: Element): boolean;
  /**
   * Chromium laid out what the node holds: a Range over its contents has a client rect. Light nodes a closed shadow
   * root has no slot for get none; a part `content-visibility: hidden` skips gets one for the Range all the same.
   */
  laid(node: Node): boolean;
  /**
   * The computed `display` and `content-visibility` of the element, or of its `part`; `breaks()`: its white space keeps
   * line breaks (`white-space-collapse` preserve, preserve-breaks or break-spaces: `white-space` pre, pre-wrap,
   * pre-line, break-spaces), so its text lays out a line break at each `\n`. Read only when asked: most elements hold
   * no text with one.
   */
  style(el: Element, part?: '::details-content'): { display: string; contentVisibility: string; breaks: () => boolean };
  pane(el: Element): Pane;
  /** The element is the containing block of its `fixed` descendants: a `transform`, `filter` or the like. */
  holdsFixed(el: Element): boolean;
}

/** The caps MAIN passes in from `limits.ts`. */
export interface PageCaps {
  itemsMax: number;
  sectionsMax: number;
  visitMax: number;
  /** The characters of all the strings of one walk, as the Control Panel counts them. */
  walkMaxChars: number;
  readStepsMax: number;
  /** The characters of one read's texts and link addresses together. */
  readCharsMax: number;
  readVisitMax: number;
  /** How long one read walks before it stops, cut. */
  readWalkMs: number;
  /** The page's address and title, cut where Chromium cuts its own. */
  urlMaxChars: number;
  titleMaxChars: number;
  /** The last ref the page agent issues: no reader takes a later one. */
  refMax: number;
}

/** One key for {@link PageAgent.pageKey}, from the key table in `keys.ts`. */
export interface PageKey {
  name: string;
  key: string;
  code: string;
  keyCode: number;
  shift: boolean;
}

export interface Target {
  role: string;
  /** Cut for the list and the reply. */
  name: string;
  /** A print of the role and the whole name, uncut: what MAIN compares to tell the same control. */
  whole: string;
}

export type PointResult =
  | { ok: true; x: number; y: number; target: Target; next: number }
  | { ok: false; error: 'gone'; next: number }
  | { ok: false; error: 'hidden' | 'disabled' | 'offscreen' | 'opaque'; target: Target; next: number }
  | { ok: false; error: 'covered'; by: { ref: number } & Target; target: Target; next: number };

export type TypeResult =
  | { ok: true; picked: string | null; target: Target }
  | { ok: false; error: 'gone' | 'renamed' | 'behind' }
  | { ok: false; error: 'too-long'; max: number; length: number; target: Target }
  | { ok: false; error: 'too-short'; min: number; length: number; target: Target }
  | {
      ok: false;
      error: 'not-editable' | 'disabled' | 'hidden' | 'no-option' | 'several' | 'not-taken' | 'opaque';
      target: Target;
    }
  | { ok: false; error: 'covered'; by: { ref: number } & Target; target: Target; next: number };

export interface PageRead {
  doc: string;
  url: string;
  title: string;
  steps: ReadStep[];
  /** A cap or the time ran out before the end of the part read. */
  cut: boolean;
}

export interface PageAgent {
  /** 16 hex, new for each document (each world). */
  doc: string;
  /** The list, with the address and title of its document read in the same run. */
  walk(next: number): { walk: Walk; next: number; url: string; title: string };
  el(ref: number): Element | null;
  /**
   * The point to click the target at, measured with no scroll: the middle of the part the user sees, inside the view
   * and every pane and frame that holds it; `offscreen` when it is not wholly in the view or a pane hides it all,
   * unless `revealed` (after {@link reveal}).
   */
  point(ref: number, next: number, revealed?: boolean): PointResult;
  /** Scrolls the target to the middle of the view: a page write. False when the ref is gone. */
  reveal(ref: number): boolean;
  /**
   * As {@link point} at a point it gave: the target is still the element there. `node`: the element Chromium's own hit
   * test found there, past closed shadow roots this world cannot enter.
   */
  hits(ref: number, x: number, y: number, next: number, node?: Node): PointResult;
  /**
   * Whether the mouse's release would go elsewhere than the target: an element this world reads, other than the target
   * or a plain part of it, holds the mouse's pointer capture, which a press handler can give to any element and which
   * Chromium sends the release and the click to wherever the pointer is; true also when that cannot be told. When
   * false, it watches the capture Chromium hands over as the release comes, for {@link releasedAway}.
   */
  capturedAway(ref: number): boolean;
  /**
   * After the release: whether Chromium handed the capture to an element other than the target or a plain part of it
   * (one in a closed shadow root, or one taken since {@link capturedAway}), so the release went there; true when no
   * watch was on. Ends the watch.
   */
  releasedAway(): boolean;
  /**
   * `next`: as for {@link point}, since a refusal can name what covers the field with a new ref. `seen`: the role and
   * name the model was shown for the ref; `renamed`, with nothing focused or written, when the field has others now.
   * `behind`, with nothing written, when the field is outside the dialog the list keeps to.
   */
  type(ref: number, text: string, next: number, seen: { role: string; name: string }): TypeResult;
  /**
   * A key as page events; never a Tab, which as page events moves no focus. Enter in a form's text field submits as the
   * browser's own Enter would, unless the page cancels its key down or key press (`keys`), and `none` when the form's
   * default button is disabled; `refused`, with no event sent, when the form has no submit button and more than one
   * field that takes Enter, where the browser would submit nothing and the page's own key handlers decide; also when
   * `typed` is given and the focus is no longer on it, for a focused element that may hold a closed shadow root and was
   * not named by the last {@link keyHosts}, and for a focused element a hit test does not find on top of several.
   * Any other key clicks or scrolls only where the browser's own would, and not once the page cancelled its events.
   */
  pageKey(key: PageKey, typed?: number): { done: 'submit' | 'keys' | 'none' | 'refused' };
  /**
   * The focused element when it may hold a closed shadow root, which this world sees as none, where the browser's own
   * key would go in. MAIN asks Chromium about it, and sends a key as page events only when it holds none.
   * {@link pageKey} refuses a key whose focused element the last call did not name.
   */
  keyHosts(): Element[];
  /**
   * The element a real key reaches, in this document or a frame of its own origin; null when the focus is in a frame
   * or embed this world cannot read, which a real key would reach instead. {@link keyStill} checks against it.
   * `typed`: the ref a type just wrote into; null, and `pageKey` refuses, once the page moved the focus off it or gave it
   * another role or name.
   */
  keyTarget(typed?: number): Element | null;
  /**
   * Where the focus is against the element the last {@link keyTarget} named, its typed field still in it: `moved` off
   * it; `changed` on it while the typed field left it or has another role or name; `blurred` on it in a document that
   * lost the focus (another tab, the app or another app took it; it keeps its active element), where a real key may go
   * elsewhere; `focused` on it, so a real key sent now reaches it.
   */
  keyStill(): 'focused' | 'blurred' | 'moved' | 'changed';
  quiet(ms: number, cap: number): Promise<boolean>;
  /** The page's text and links as read steps, with its id, address and title read in the same run. */
  read(): PageRead;
  info(): { visibility: string; hasFocus: boolean; vw: number; vh: number; dpr: number };
  scroll(direction: 'down' | 'up'): { moved: boolean };
}

/**
 * Self-contained: every helper and constant lives in this body. `measure` defaults to the page's own layout.
 */
export function pageAgent(
  win: Window & typeof globalThis,
  caps: PageCaps,
  measure?: Partial<Measure> | null,
): PageAgent {
  const document = win.document;
  /** One Range for {@link Measure.laid}: a new one per node costs a read about twice the time. */
  let range: Range | null = null;
  const real: Measure = {
    box(el) {
      const rects = el.getClientRects();
      for (let i = 0; i < rects.length; i += 1) {
        const r = rects[i]!;
        if (r.width > 0 && r.height > 0) return { left: r.left, top: r.top, width: r.width, height: r.height };
      }
      return null;
    },
    view(doc) {
      const w = doc.defaultView;
      return w === null
        ? { w: 0, h: 0, x: 0, y: 0 }
        : { w: w.innerWidth, h: w.innerHeight, x: w.scrollX, y: w.scrollY };
    },
    shown(el) {
      const check = (el as Element & { checkVisibility?: () => boolean }).checkVisibility;
      if (typeof check !== 'function' || check.call(el)) return true;
      // `display: contents` has no box of its own, so `checkVisibility` says false while its children show.
      const w = el.ownerDocument.defaultView;
      return w !== null && w.getComputedStyle(el).display === 'contents';
    },
    cursor(el) {
      const w = el.ownerDocument.defaultView;
      return w === null ? '' : w.getComputedStyle(el).cursor;
    },
    at(root, x, y) {
      return root.elementFromPoint(x, y);
    },
    reveal(el) {
      el.scrollIntoView({ block: 'center', inline: 'center', behavior: 'instant' });
    },
    scrolls(el) {
      const w = el.ownerDocument.defaultView;
      if (w === null || el.scrollHeight <= el.clientHeight + 1) return false;
      const y = w.getComputedStyle(el).overflowY;
      return y === 'auto' || y === 'scroll' || y === 'overlay';
    },
    laid(node) {
      const doc = node.ownerDocument;
      if (doc === null) return false;
      const over = doc === document ? (range ??= document.createRange()) : doc.createRange();
      over.selectNodeContents(node);
      // The first Range into a part `content-visibility: auto` skips can answer no rect, and the next one answers it
      // (probed on Electron 45.5.0).
      return over.getClientRects().length > 0 || over.getClientRects().length > 0;
    },
    style(el, part) {
      const w = el.ownerDocument.defaultView;
      if (w === null) return { display: 'none', contentVisibility: 'hidden', breaks: () => false };
      const style = w.getComputedStyle(el, part ?? null);
      const breaks = (): boolean => {
        // A DOM with no `white-space-collapse` has the `white-space` it stands for.
        const collapse = style.getPropertyValue('white-space-collapse');
        const ws = collapse === '' ? style.whiteSpace : '';
        return (
          collapse === 'preserve' ||
          collapse === 'preserve-breaks' ||
          collapse === 'break-spaces' ||
          ws === 'pre' ||
          ws === 'pre-wrap' ||
          ws === 'pre-line' ||
          ws === 'break-spaces'
        );
      };
      return { display: style.display, contentVisibility: style.contentVisibility, breaks };
    },
    pane(el) {
      const doc = el.ownerDocument;
      const w = doc.defaultView;
      if (w === null) return { clip: null, position: 'static', top: false };
      const style = w.getComputedStyle(el);
      let layer = doc.fullscreenElement === el;
      try {
        layer ||=
          (el.localName === 'dialog' && el.matches(':modal')) ||
          (el.hasAttribute('popover') && el.matches(':popover-open'));
      } catch {
        // A DOM without the selector.
      }
      const clips = (value: string): boolean =>
        value === 'hidden' || value === 'clip' || value === 'auto' || value === 'scroll' || value === 'overlay';
      const x = clips(style.overflowX);
      const y = clips(style.overflowY);
      const display = style.display;
      if ((!x && !y) || display === 'inline' || display === 'contents' || display === 'none')
        return { clip: null, position: style.position, top: layer };
      const r = el.getBoundingClientRect();
      // The rect is in the view's space, past every `transform: scale()` around; the client sizes are layout px.
      const width = (el as HTMLElement).offsetWidth;
      const height = (el as HTMLElement).offsetHeight;
      const sx = typeof width === 'number' && width > 0 ? r.width / width : 1;
      const sy = typeof height === 'number' && height > 0 ? r.height / height : 1;
      const left = r.left + el.clientLeft * sx;
      const top = r.top + el.clientTop * sy;
      return {
        clip: {
          left: x ? left : -Infinity,
          top: y ? top : -Infinity,
          right: x ? left + el.clientWidth * sx : Infinity,
          bottom: y ? top + el.clientHeight * sy : Infinity,
        },
        position: style.position,
        top: layer,
      };
    },
    holdsFixed(el) {
      const w = el.ownerDocument.defaultView;
      if (w === null) return false;
      const s = w.getComputedStyle(el);
      const contain = s.contain;
      const will = s.willChange;
      return (
        s.transform !== 'none' ||
        s.translate !== 'none' ||
        s.rotate !== 'none' ||
        s.scale !== 'none' ||
        s.perspective !== 'none' ||
        s.filter !== 'none' ||
        s.backdropFilter !== 'none' ||
        s.containerType !== 'normal' ||
        contain === 'strict' ||
        contain === 'content' ||
        contain.includes('paint') ||
        contain.includes('layout') ||
        will.includes('transform') ||
        will.includes('perspective') ||
        will.includes('filter')
      );
    },
  };
  const m: Measure = { ...real, ...measure };

  const CONTROL_ROLES = new Set([
    'button',
    'link',
    'textbox',
    'password',
    'searchbox',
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
  ]);
  const SECTION_ROLES = new Set([
    'banner',
    'navigation',
    'main',
    'complementary',
    'contentinfo',
    'search',
    'form',
    'region',
    'dialog',
    'alertdialog',
  ]);
  const KNOWN_ROLES = new Set([...CONTROL_ROLES, ...SECTION_ROLES, 'heading', 'alert', 'status']);
  const FROM_CONTENT = new Set([
    'button',
    'link',
    'checkbox',
    'radio',
    'switch',
    'menuitem',
    'menuitemcheckbox',
    'menuitemradio',
    'tab',
    'treeitem',
    'option',
    'heading',
    'clickable',
  ]);
  const EDITABLE_ROLES = new Set(['textbox', 'password', 'searchbox', 'combobox', 'spinbutton']);
  const SKIP_TAGS = new Set(['script', 'style', 'template', 'noscript', 'head', 'meta', 'link']);
  const NOT_CLICKABLE_TAGS = new Set(['label', 'td', 'th', 'tr', 'table', 'thead', 'tbody', 'body', 'html']);
  const TEXT_INPUT_TYPES = new Set(['', 'text', 'email', 'tel', 'url', 'password', 'search', 'number']);
  /** The input types HTML applies `maxlength` and `minlength` to. */
  const LIMITED_TYPES = new Set(['text', 'search', 'url', 'tel', 'email', 'password']);
  /** The input types of HTML's "field that blocks implicit submission". */
  const IMPLICIT_SUBMIT_TYPES = new Set([
    'text',
    'search',
    'tel',
    'url',
    'email',
    'password',
    'date',
    'month',
    'week',
    'time',
    'datetime-local',
    'number',
  ]);
  /** The input types HTML clicks on Enter and Space, as it does a button. */
  const BUTTON_INPUT_TYPES = new Set(['submit', 'reset', 'button', 'image']);
  const NAME_MAX = 200;
  const HINT_MAX = 48;
  const OPTIONS_SHOWN = 8;
  const FRAME_DEPTH_MAX = 2;
  /** Chromium's pointer id of the mouse, which CDP's mouse events move (probed on Electron 45.5.0). */
  const MOUSE_POINTER = 1;
  /** Elements one pointer capture scan reads at most: past it, where a release goes cannot be told. */
  const CAPTURE_SCAN_MAX = 400_000;
  /** Elements that hold a document of their own: one {@link deepHit} stops at holds a document it could not check. */
  const OPAQUE_TAGS = new Set(['iframe', 'frame', 'object', 'embed', 'fencedframe', 'portal']);
  /** The built-in elements `attachShadow` takes; custom elements take it too. */
  const SHADOW_HOST_TAGS = new Set([
    'article',
    'aside',
    'blockquote',
    'body',
    'div',
    'footer',
    'h1',
    'h2',
    'h3',
    'h4',
    'h5',
    'h6',
    'header',
    'main',
    'nav',
    'p',
    'section',
    'span',
  ]);

  const refOf = new WeakMap<Element, number>();
  const byRef = new Map<number, WeakRef<Element>>();

  function hex(): string {
    const bytes = new Uint8Array(8);
    const crypto = win.crypto as Crypto | undefined;
    if (crypto !== undefined && typeof crypto.getRandomValues === 'function') crypto.getRandomValues(bytes);
    else for (let i = 0; i < bytes.length; i += 1) bytes[i] = Math.floor(Math.random() * 256);
    let out = '';
    for (const b of bytes) out += (b < 16 ? '0' : '') + b.toString(16);
    return out;
  }

  /** The Control Panel's white space (result-text.ts `isSpace`), so a name is cut where the list shows it. */
  function isSpace(code: number): boolean {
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

  function blank(text: string): boolean {
    for (let i = 0; i < text.length; i += 1) if (!isSpace(text.charCodeAt(i))) return false;
    return true;
  }

  /** White space runs become one space, the ends are trimmed, and the text is cut at `max` characters. */
  function squash(text: string | null | undefined, max: number): string {
    if (text === null || text === undefined) return '';
    let out = '';
    let space = false;
    for (let i = 0; i < text.length && out.length < max; i += 1) {
      const code = text.charCodeAt(i);
      if (isSpace(code)) {
        space = true;
        continue;
      }
      if (space && out !== '') out += ' ';
      space = false;
      out += text[i];
    }
    return (out.length > max ? out.slice(0, max) : out).trimEnd();
  }

  function firstWord(text: string): string {
    let out = '';
    for (let i = 0; i < text.length; i += 1) {
      if (isSpace(text.charCodeAt(i))) {
        if (out !== '') break;
        continue;
      }
      out += text[i];
    }
    return out.toLowerCase();
  }

  function words(text: string): string[] {
    const out: string[] = [];
    let word = '';
    for (let i = 0; i < text.length; i += 1) {
      if (isSpace(text.charCodeAt(i))) {
        if (word !== '') out.push(word);
        word = '';
      } else {
        word += text[i];
      }
    }
    if (word !== '') out.push(word);
    return out;
  }

  /** The flat-tree children: an open shadow root's, a slot's assigned nodes (text too), else the element's own. */
  function kids(el: Element): ArrayLike<Node> {
    const root = el.shadowRoot;
    if (root !== null) return root.childNodes;
    if (el.localName === 'slot') {
      const assigned = (el as HTMLSlotElement).assignedNodes({ flatten: true });
      if (assigned.length > 0) return assigned;
    }
    return el.childNodes;
  }

  /** The flat-tree parent. */
  function up(node: Node): Element | null {
    const slot = (node as Element).assignedSlot;
    if (slot !== null && slot !== undefined) return slot;
    const parent = node.parentNode;
    if (parent === null) return null;
    if (parent.nodeType === 11) return (parent as ShadowRoot).host ?? null;
    return parent.nodeType === 1 ? (parent as Element) : null;
  }

  function attr(el: Element, name: string): string {
    return el.getAttribute(name) ?? '';
  }

  function inputType(el: Element): string {
    return el.localName === 'input' ? attr(el, 'type').toLowerCase() : '';
  }

  function hiddenByAttr(el: Element): boolean {
    return el.hasAttribute('hidden') || attr(el, 'aria-hidden') === 'true' || el.hasAttribute('inert');
  }

  /** The text of a subtree for a name: alt of images, title of svg, nothing hidden, `skip` left out. */
  function textOf(node: Node, skip: Element | null, out: { s: string }, max: number): void {
    if (out.s.length > max * 2) return;
    if (node.nodeType === 3) {
      out.s += node.nodeValue ?? '';
      return;
    }
    if (node.nodeType !== 1) return;
    const el = node as Element;
    if (el === skip) return;
    const tag = el.localName;
    if (SKIP_TAGS.has(tag) || hiddenByAttr(el) || !m.shown(el)) return;
    if (tag === 'img' || tag === 'area' || (tag === 'input' && inputType(el) === 'image')) {
      out.s += ` ${attr(el, 'alt')} `;
      return;
    }
    if (tag === 'svg') {
      const title = el.querySelector('title');
      if (title !== null) out.s += ` ${title.textContent ?? ''} `;
      return;
    }
    if (tag === 'input' || tag === 'textarea' || tag === 'select') return;
    out.s += ' ';
    const list = kids(el);
    for (let i = 0; i < list.length; i += 1) textOf(list[i]!, skip, out, max);
    out.s += ' ';
  }

  function text(el: Element, skip: Element | null = null, max = NAME_MAX): string {
    const out = { s: '' };
    const list = kids(el);
    for (let i = 0; i < list.length; i += 1) textOf(list[i]!, skip, out, max);
    return squash(out.s, max);
  }

  function roleOf(el: Element): string | null {
    const explicit = firstWord(attr(el, 'role'));
    if (KNOWN_ROLES.has(explicit)) return explicit;
    const tag = el.localName;
    switch (tag) {
      case 'a':
        return el.hasAttribute('href') ? 'link' : null;
      case 'button':
      case 'summary':
        return 'button';
      case 'input': {
        const type = inputType(el);
        if (type === 'button' || type === 'submit' || type === 'reset' || type === 'image') return 'button';
        if (type === 'checkbox') return 'checkbox';
        if (type === 'radio') return 'radio';
        if (type === 'range') return 'slider';
        if (type === 'number') return 'spinbutton';
        if (type === 'search') return 'searchbox';
        if (type === 'password') return 'password';
        if (type === '' || type === 'text' || type === 'email' || type === 'tel' || type === 'url') return 'textbox';
        return null;
      }
      case 'textarea':
        return 'textbox';
      case 'select': {
        const size = Number(attr(el, 'size'));
        return el.hasAttribute('multiple') || size > 1 ? 'listbox' : 'combobox';
      }
      case 'h1':
      case 'h2':
      case 'h3':
      case 'h4':
      case 'h5':
      case 'h6':
        return 'heading';
      case 'nav':
        return 'navigation';
      case 'main':
        return 'main';
      case 'aside':
        return 'complementary';
      case 'form':
        return 'form';
      case 'search':
        return 'search';
      case 'header':
      case 'footer': {
        let parent = up(el);
        while (parent !== null) {
          const name = parent.localName;
          if (name === 'article' || name === 'aside' || name === 'main' || name === 'nav' || name === 'section')
            return null;
          parent = up(parent);
        }
        return tag === 'header' ? 'banner' : 'contentinfo';
      }
      case 'section':
        return 'region';
      case 'dialog':
        return el.hasAttribute('open') ? 'dialog' : null;
      default: {
        const editable = attr(el, 'contenteditable').toLowerCase();
        if (
          el.hasAttribute('contenteditable') &&
          (editable === '' || editable === 'true' || editable === 'plaintext-only')
        )
          return 'textbox';
        return null;
      }
    }
  }

  function byId(el: Element, id: string): Element | null {
    const root = el.getRootNode() as Document | ShadowRoot;
    return typeof root.getElementById === 'function' ? root.getElementById(id) : el.ownerDocument.getElementById(id);
  }

  /** The label a section or dialog shows: `aria-labelledby`, `aria-label`, then `title`. */
  function labelOf(el: Element): string {
    const by = attr(el, 'aria-labelledby');
    if (by !== '') {
      let joined = '';
      for (const id of words(by)) {
        const target = byId(el, id);
        if (target !== null) joined += ` ${text(target)}`;
      }
      const name = squash(joined, NAME_MAX);
      if (name !== '') return name;
    }
    const label = squash(attr(el, 'aria-label'), NAME_MAX);
    if (label !== '') return label;
    return squash(attr(el, 'title'), NAME_MAX);
  }

  /** A small accessible-name subset, first non-empty: labelledby, aria-label, labels, alt, content, title, placeholder, button value. */
  function nameOf(el: Element, role: string, max = NAME_MAX): string {
    const by = attr(el, 'aria-labelledby');
    if (by !== '') {
      let joined = '';
      for (const id of words(by)) {
        const target = byId(el, id);
        if (target !== null) joined += ` ${text(target, null, max)}`;
      }
      const name = squash(joined, max);
      if (name !== '') return name;
    }
    const label = squash(attr(el, 'aria-label'), max);
    if (label !== '') return label;
    const labels = (el as HTMLInputElement).labels;
    if (labels !== null && labels !== undefined && labels.length > 0) {
      let joined = '';
      for (let i = 0; i < labels.length; i += 1) joined += ` ${text(labels[i]!, el, max)}`;
      const name = squash(joined, max);
      if (name !== '') return name;
    }
    const tag = el.localName;
    if (tag === 'img' || tag === 'area' || (tag === 'input' && inputType(el) === 'image')) {
      const alt = squash(attr(el, 'alt'), max);
      if (alt !== '') return alt;
    }
    if (FROM_CONTENT.has(role)) {
      const content = text(el, null, max);
      if (content !== '') return content;
    }
    const title = squash(attr(el, 'title'), max);
    if (title !== '') return title;
    const placeholder = squash(attr(el, 'placeholder') || attr(el, 'aria-placeholder'), max);
    if (placeholder !== '') return placeholder;
    if (tag === 'input') {
      const type = inputType(el);
      if (type === 'submit' || type === 'button' || type === 'reset') {
        const value = squash(attr(el, 'value'), max);
        if (value !== '') return value;
        if (type === 'submit') return 'Submit';
      }
    }
    return '';
  }

  function deepActive(doc: Document): Element | null {
    let active = doc.activeElement;
    while (active !== null && active.shadowRoot !== null && active.shadowRoot.activeElement !== null) {
      active = active.shadowRoot.activeElement;
    }
    return active;
  }

  function isDisabled(el: Element): boolean {
    try {
      if (el.matches(':disabled')) return true;
    } catch {
      // A DOM without the selector.
    }
    return (el as HTMLInputElement).disabled === true || attr(el, 'aria-disabled') === 'true';
  }

  function statesOf(el: Element, role: string): string[] {
    const states: string[] = [];
    const tag = el.localName;
    const type = inputType(el);
    if (tag === 'input' && (type === 'checkbox' || type === 'radio')) {
      const input = el as HTMLInputElement;
      states.push(input.indeterminate ? 'mixed' : input.checked ? 'checked' : 'unchecked');
    } else if (
      role === 'checkbox' ||
      role === 'radio' ||
      role === 'switch' ||
      role === 'menuitemcheckbox' ||
      role === 'menuitemradio'
    ) {
      const checked = attr(el, 'aria-checked');
      states.push(checked === 'true' ? 'checked' : checked === 'mixed' ? 'mixed' : 'unchecked');
    }
    const expanded = attr(el, 'aria-expanded');
    if (expanded === 'true') states.push('expanded');
    else if (expanded === 'false') states.push('collapsed');
    else if (tag === 'summary' && el.parentElement?.localName === 'details') {
      states.push(el.parentElement.hasAttribute('open') ? 'expanded' : 'collapsed');
    }
    if (attr(el, 'aria-selected') === 'true') states.push('selected');
    const pressed = attr(el, 'aria-pressed');
    if (pressed === 'true' || pressed === 'mixed') states.push('pressed');
    if (isDisabled(el)) states.push('disabled');
    if ((el as HTMLInputElement).required === true || attr(el, 'aria-required') === 'true') states.push('required');
    const invalid = attr(el, 'aria-invalid');
    if (invalid !== '' && invalid !== 'false') states.push('invalid');
    if (deepActive(el.ownerDocument) === el) states.push('focused');
    return states;
  }

  function optionLabel(option: HTMLOptionElement): string {
    return squash(option.label || option.text, NAME_MAX);
  }

  function valueOf(el: Element, role: string): { value: string | null; options: string[] | null; more: number } {
    const tag = el.localName;
    if (tag === 'select') {
      const select = el as HTMLSelectElement;
      const options: string[] = [];
      const picked: string[] = [];
      for (let i = 0; i < select.options.length; i += 1) {
        const option = select.options[i]!;
        const label = optionLabel(option);
        if (options.length < OPTIONS_SHOWN) options.push(label);
        if (option.selected) picked.push(label);
      }
      return {
        value: picked.length === 0 ? null : squash(picked.join(', '), NAME_MAX),
        options,
        more: Math.max(0, select.options.length - OPTIONS_SHOWN),
      };
    }
    if (tag === 'input' || tag === 'textarea') {
      if (
        role !== 'textbox' &&
        role !== 'password' &&
        role !== 'searchbox' &&
        role !== 'combobox' &&
        role !== 'spinbutton'
      )
        return { value: null, options: null, more: 0 };
      const value = (el as HTMLInputElement).value;
      if (value === '') return { value: null, options: null, more: 0 };
      // The native type, not the role: a page can give a password field any role.
      const secret = role === 'password' || inputType(el) === 'password';
      return { value: secret ? '(hidden)' : value.slice(0, NAME_MAX), options: null, more: 0 };
    }
    if (role === 'textbox' && el.hasAttribute('contenteditable')) {
      const value = text(el);
      return { value: value === '' ? null : value, options: null, more: 0 };
    }
    if (role === 'slider' || role === 'spinbutton' || role === 'combobox') {
      const value = squash(attr(el, 'aria-valuetext') || attr(el, 'aria-valuenow'), NAME_MAX);
      return { value: value === '' ? null : value, options: null, more: 0 };
    }
    return { value: null, options: null, more: 0 };
  }

  let next = 1;
  /** The element's ref, or null past the last one the readers take. */
  function assign(el: Element): number | null {
    const known = refOf.get(el);
    if (known !== undefined) return known;
    if (next > caps.refMax) return null;
    const ref = next;
    next += 1;
    refOf.set(el, ref);
    byRef.set(ref, new WeakRef(el));
    return ref;
  }

  function find(ref: number): Element | null {
    const el = byRef.get(ref)?.deref();
    return el !== undefined && el.isConnected ? el : null;
  }

  interface Ctx {
    sec: number;
    secName: string | null;
    dx: number;
    dy: number;
    sx: number;
    sy: number;
    depth: number;
    parentCursor: string;
  }

  /** The elements of a document, and of the open shadow roots in it, that match `selector`. */
  function deepAll(doc: Document, selector: string): Element[] {
    const found: Element[] = [];
    const look = (root: Document | ShadowRoot, depth: number): void => {
      const matched = root.querySelectorAll(selector);
      for (let i = 0; i < matched.length; i += 1) found.push(matched[i]!);
      if (depth >= 32) return;
      const all = root.querySelectorAll('*');
      for (let i = 0; i < all.length; i += 1) {
        const inner = all[i]!.shadowRoot;
        if (inner !== null) look(inner, depth + 1);
      }
    };
    look(doc, 0);
    return found;
  }

  function isModalDialog(el: Element): boolean {
    if (el.localName !== 'dialog' || !el.hasAttribute('open')) return false;
    try {
      return el.matches(':modal');
    } catch {
      // A DOM without the selector.
      return false;
    }
  }

  /**
   * The open modal dialogs of a document, in it or in an open shadow root of it. The one on top makes the rest of the
   * document inert, the others too; the page does not say which one that is.
   */
  function modals(doc: Document): Element[] {
    return deepAll(doc, 'dialog[open]').filter(isModalDialog);
  }

  /**
   * Of several dialogs, the only one a hit test at its own middle lands in; of nested ones it lands in, the innermost,
   * since a hit in a confirmation is in the dialog around it too. Undefined when that names not one.
   */
  function onTopOf(list: Element[]): Element | undefined {
    const landed = list.filter(landsIn);
    const inner = landed.filter((el) => !landed.some((other) => other !== el && within(el, other)));
    return inner.length === 1 ? inner[0] : undefined;
  }

  /** A hit test at the middle of the element's part in view lands in it or in what it holds. */
  function landsIn(el: Element): boolean {
    const at = middle(el);
    const hit = at === null ? null : deepHit(at.x, at.y);
    return hit !== null && within(el, hit);
  }

  /** The element or a frame around it is in a document with more than one open modal dialog. */
  function stacked(el: Element): boolean {
    let node: Element | null = el;
    for (let depth = 0; node !== null && depth < 8; depth += 1) {
      const doc: Document = node.ownerDocument;
      if (modals(doc).length > 1) return true;
      node = doc === document ? null : (doc.defaultView?.frameElement ?? null);
    }
    return false;
  }

  /** The element or one around it in the flat tree has `hidden`, `aria-hidden` or `inert`: the walk skips it. */
  function hiddenInTree(el: Element): boolean {
    for (let at: Element | null = el; at !== null; at = up(at)) if (hiddenByAttr(at)) return true;
    return false;
  }

  /**
   * The dialog the list keeps to, in the page or in an open shadow root of it (a web component's dialog): null when none
   * is open, undefined when several are open and none is known on top. A closed drawer kept mounted under a hidden or
   * inert wrapper is none. An aria-modal confirmation inside the top modal dialog is on top of it.
   */
  function activeModal(): Element | null | undefined {
    const found = deepAll(document, 'dialog[open], [aria-modal="true"]');
    const open: Element[] = [];
    for (const el of found) {
      const role = firstWord(attr(el, 'role'));
      if (attr(el, 'aria-modal') !== 'true' || (role !== 'dialog' && role !== 'alertdialog')) continue;
      if (!hiddenInTree(el) && visible(el) && m.box(el) !== null) open.push(el);
    }
    // The open modal dialog makes the rest inert. With several, the one a hit test at its own middle lands in, since
    // Chromium's keeps to the top one.
    const dialogs = found.filter(isModalDialog);
    if (dialogs.length === 0) return open.length <= 1 ? (open[0] ?? null) : onTopOf(open);
    const top = dialogs.length === 1 ? dialogs[0] : onTopOf(dialogs);
    if (top === undefined) return undefined;
    const inner = open.filter((el) => el !== top && within(top, el));
    if (inner.length === 0) return top;
    return inner.length === 1 ? inner[0] : onTopOf(inner);
  }

  /** The dialog the list keeps to ({@link activeModal}); null, so the list keeps the page, when none is known. */
  function findModal(): Element | null {
    return activeModal() ?? null;
  }

  function walk(start: number): { walk: Walk; next: number; url: string; title: string } {
    next = Math.max(next, start);
    const view = m.view(document);
    const vw = view.w;
    const vh = view.h;
    const items: WalkItem[] = [];
    const sections: Walk['sections'] = [];
    const reads = paneReads();
    let visited = 0;
    let cut = false;
    let chars = 0;

    /** Takes `n` characters from the walk's share of the reply; past it the walk is cut. */
    function fits(n: number): boolean {
      if (chars + n > caps.walkMaxChars) {
        cut = true;
        return false;
      }
      chars += n;
      return true;
    }

    function charsOf(item: WalkItem): number {
      if (item.t === 'h' || item.t === 'm') return item.text.length;
      if (item.t === 'f') return item.name.length;
      let n = item.role.length + item.name.length + (item.hint?.length ?? 0) + (item.value?.length ?? 0);
      for (const state of item.states) n += state.length;
      for (const option of item.options ?? []) n += option.length;
      return n;
    }

    /** A new section's id, or null when the list has no room for it. */
    function addSection(role: string, name: string | null): number | null {
      if (sections.length >= caps.sectionsMax || !fits(role.length + (name === null ? 0 : name.length))) return null;
      const id = sections.length + 1;
      sections.push({ id, role, name });
      return id;
    }

    function place(el: Element, ctx: Ctx): Pos | null {
      const b = m.box(el);
      if (b === null || b.width < 2 || b.height < 2) return null;
      if (b.left + ctx.sx + b.width <= 0 || b.top + ctx.sy + b.height <= 0) return null;
      const clip = clipOf(el, reads);
      const part = partIn(clip, b.left + ctx.dx, b.top + ctx.dy, b.width, b.height);
      // A pane around it hides it all: it shows once that pane scrolls to it.
      if (part === null) return b.top + ctx.dy + b.height > clip.b || b.left + ctx.dx + b.width > clip.r ? 'b' : 'a';
      if (part.l < vw && part.t < vh && part.r > 0 && part.b > 0) return 'v';
      if (part.t >= vh || part.l >= vw) return 'b';
      return 'a';
    }

    /** A null item is a control past the last ref: the list is cut there. */
    function push(item: WalkItem | null, at: number = items.length): void {
      if (item === null || items.length >= caps.itemsMax) {
        cut = true;
        return;
      }
      if (fits(charsOf(item))) items.splice(at, 0, item);
    }

    function hintOf(el: Element, ctx: Ctx): string | null {
      const parts: string[] = [];
      const name = attr(el, 'name');
      if (name !== '') parts.push(`name:${name}`);
      if (el.id !== '') parts.push(`id:${el.id}`);
      const type = attr(el, 'type');
      if (type !== '') parts.push(`type:${type}`);
      const testid = attr(el, 'data-testid');
      if (testid !== '') parts.push(`testid:${testid}`);
      if (ctx.secName !== null && ctx.secName !== '') parts.push(`in:${ctx.secName}`);
      const hint = squash(parts.join('; '), HINT_MAX);
      return hint === '' ? null : hint;
    }

    function control(el: Element, role: string, ctx: Ctx, pos: Pos): WalkItem | null {
      const ref = assign(el);
      if (ref === null) return null;
      const name = nameOf(el, role);
      const value = valueOf(el, role);
      return {
        t: 'c',
        ref,
        role,
        name,
        hint: name === '' ? hintOf(el, ctx) : null,
        states: statesOf(el, role),
        value: value.value,
        options: value.options,
        more: value.more,
        pos,
        sec: ctx.sec,
      };
    }

    function frame(el: Element, ctx: Ctx): void {
      const pos = place(el, ctx);
      if (pos === null) return;
      let doc: Document | null = null;
      try {
        doc = (el as HTMLIFrameElement).contentDocument;
      } catch {
        doc = null;
      }
      const own = squash(attr(el, 'title') || attr(el, 'name'), NAME_MAX);
      if (doc === null || doc.body === null || ctx.depth >= FRAME_DEPTH_MAX) {
        push({ t: 'f', name: own, pos, sec: ctx.sec });
        return;
      }
      const name = squash(doc.title, NAME_MAX) || own;
      const sec = addSection('frame', name === '' ? null : name) ?? ctx.sec;
      const b = m.box(el)!;
      const inner = m.view(doc);
      visit(doc.body, {
        sec,
        secName: name === '' ? ctx.secName : name,
        dx: ctx.dx + b.left + el.clientLeft,
        dy: ctx.dy + b.top + el.clientTop,
        sx: inner.x,
        sy: inner.y,
        depth: ctx.depth + 1,
        parentCursor: '',
      });
    }

    /** True when the subtree holds a kept control, so an outer clickable is not kept. */
    function visit(el: Element, ctx: Ctx): boolean {
      if (cut) return false;
      visited += 1;
      if (visited > caps.visitMax) {
        cut = true;
        return false;
      }
      const tag = el.localName;
      if (SKIP_TAGS.has(tag) || hiddenByAttr(el) || !m.shown(el)) return false;
      if (tag === 'iframe' || tag === 'frame') {
        frame(el, ctx);
        return false;
      }
      const role = roleOf(el);
      const cursor = m.cursor(el);
      let inner = ctx;
      if (role !== null && SECTION_ROLES.has(role)) {
        const name = labelOf(el);
        if (role !== 'region' || name !== '') {
          const id = addSection(role, name === '' ? null : name);
          if (id !== null) inner = { ...ctx, sec: id, secName: name === '' ? ctx.secName : name };
          else if (name !== '') inner = { ...ctx, secName: name };
        }
      }
      let found = false;
      if (role !== null && CONTROL_ROLES.has(role)) {
        const pos = place(el, ctx);
        if (pos !== null) {
          push(control(el, role, inner, pos));
          found = true;
        }
        if (tag === 'select' || tag === 'input' || tag === 'textarea') return found;
      } else if (role === 'heading') {
        const pos = place(el, ctx);
        const name = pos === null ? '' : nameOf(el, role);
        if (pos !== null && name !== '') {
          const raw = tag.length === 2 && tag[0] === 'h' ? Number(tag[1]) : Number(attr(el, 'aria-level')) || 2;
          // The Control Panel refuses a whole reply whose level is not a whole number 1-6 (`<hr role=heading>`, `2.5`).
          const level = Number.isFinite(raw) ? Math.min(6, Math.max(1, Math.trunc(raw))) : 2;
          push({ t: 'h', level, text: name, pos, sec: ctx.sec });
        }
      } else if (role === 'alert' || role === 'status') {
        const pos = place(el, ctx);
        const message = pos === null ? '' : text(el);
        if (pos !== null && message !== '') push({ t: 'm', role, text: message, pos, sec: ctx.sec });
      }
      const mark = items.length;
      const childCtx: Ctx = { ...inner, parentCursor: cursor };
      const list = kids(el);
      for (let i = 0; i < list.length && !cut; i += 1) {
        const child = list[i]!;
        if (child.nodeType === 1 && visit(child as Element, childCtx)) found = true;
      }
      if (!found && role === null && !cut && !NOT_CLICKABLE_TAGS.has(tag)) {
        const pointer = cursor === 'pointer' && ctx.parentCursor !== 'pointer';
        const focusable = el.hasAttribute('tabindex') && (el as HTMLElement).tabIndex >= 0;
        if (pointer || el.hasAttribute('onclick') || focusable) {
          const pos = place(el, ctx);
          if (pos !== null) {
            push(control(el, 'clickable', inner, pos), mark);
            found = true;
          }
        }
      }
      return found;
    }

    const modal = findModal();
    const modalName = modal === null ? null : labelOf(modal);
    chars = agent.doc.length + (modalName === null ? 0 : modalName.length);
    const start0 = modal ?? document.body ?? document.documentElement;
    const top: Ctx = { sec: 0, secName: null, dx: 0, dy: 0, sx: view.x, sy: view.y, depth: 0, parentCursor: '' };
    try {
      if (start0 !== null) visit(start0, top);
    } catch (error) {
      if (!(error instanceof RangeError)) throw error;
      cut = true;
    }
    return {
      walk: { doc: agent.doc, vw, vh, modal: modalName, cut, sections, items },
      next,
      url: win.location.href.slice(0, caps.urlMaxChars),
      title: document.title.slice(0, caps.titleMaxChars),
    };
  }

  function frameOffset(el: Element): { x: number; y: number } {
    let x = 0;
    let y = 0;
    let frame = el.ownerDocument.defaultView?.frameElement ?? null;
    for (let depth = 0; frame !== null && depth < 8 && el.ownerDocument !== document; depth += 1) {
      const b = m.box(frame);
      if (b !== null) {
        x += b.left + frame.clientLeft;
        y += b.top + frame.clientTop;
      }
      if (frame.ownerDocument === document) break;
      frame = frame.ownerDocument.defaultView?.frameElement ?? null;
    }
    return { x, y };
  }

  /** A part of the top document's viewport; unbounded sides are infinite. */
  interface Rect {
    l: number;
    t: number;
    r: number;
    b: number;
  }

  /** The panes one list or one measure read, each read once. */
  interface PaneReads {
    panes: Map<Element, Pane>;
    fixed: Map<Element, boolean>;
    /** Where an element hides what it holds, with every pane and frame around it. */
    inside: Map<Element, Rect>;
  }

  function paneReads(): PaneReads {
    return { panes: new Map(), fixed: new Map(), inside: new Map() };
  }

  function paneOf(el: Element, reads: PaneReads): Pane {
    let pane = reads.panes.get(el);
    if (pane === undefined) {
      pane = m.pane(el);
      reads.panes.set(el, pane);
    }
    return pane;
  }

  function holdsFixed(el: Element, reads: PaneReads): boolean {
    let holds = reads.fixed.get(el);
    if (holds === undefined) {
      holds = m.holdsFixed(el);
      reads.fixed.set(el, holds);
    }
    return holds;
  }

  /**
   * The element whose inside holds the element: its parent in the flat tree, or for an `absolute` or `fixed` one the
   * nearest that is its containing block; the frame around its document for one in the top layer or with none of
   * those, null in the top document.
   */
  function holderOf(el: Element, reads: PaneReads): Element | null {
    const doc = el.ownerDocument;
    const frame = doc === document ? null : (doc.defaultView?.frameElement ?? null);
    const own = paneOf(el, reads);
    if (own.top) return frame;
    const position = own.position;
    let at = up(el);
    for (let guard = 0; at !== null && guard < 4096; guard += 1) {
      if (position !== 'absolute' && position !== 'fixed') return at;
      if (position === 'absolute' && paneOf(at, reads).position !== 'static') return at;
      if (holdsFixed(at, reads)) return at;
      at = up(at);
    }
    return frame;
  }

  function cut(a: Rect, b: Rect): Rect {
    return { l: Math.max(a.l, b.l), t: Math.max(a.t, b.t), r: Math.min(a.r, b.r), b: Math.min(a.b, b.b) };
  }

  /**
   * Where the element hides what it holds: a frame's own view, else its pane's clip. The page's root and body clip
   * nothing: their `overflow` is the view's.
   */
  function ownClip(el: Element, reads: PaneReads): Rect {
    const open = { l: -Infinity, t: -Infinity, r: Infinity, b: Infinity };
    const doc = el.ownerDocument;
    if (el === doc.documentElement || el === doc.body) return open;
    const off = frameOffset(el);
    if (el.localName === 'iframe' || el.localName === 'frame') {
      let inner: Document | null = null;
      try {
        inner = (el as HTMLIFrameElement).contentDocument;
      } catch {
        inner = null;
      }
      const b = m.box(el);
      if (inner === null || b === null) return open;
      const view = m.view(inner);
      const l = b.left + el.clientLeft + off.x;
      const t = b.top + el.clientTop + off.y;
      return { l, t, r: l + view.w, b: t + view.h };
    }
    const clip = paneOf(el, reads).clip;
    return clip === null
      ? open
      : { l: clip.left + off.x, t: clip.top + off.y, r: clip.right + off.x, b: clip.bottom + off.y };
  }

  /**
   * Where the panes and same-origin frames that hold the element hide it, through open shadow roots: the part of the
   * top document's viewport it shows in once in view.
   */
  function clipOf(el: Element, reads: PaneReads): Rect {
    const chain: Element[] = [];
    let rect: Rect = { l: -Infinity, t: -Infinity, r: Infinity, b: Infinity };
    let at = holderOf(el, reads);
    for (let guard = 0; at !== null && guard < 4096; guard += 1) {
      const known = reads.inside.get(at);
      if (known !== undefined) {
        rect = known;
        break;
      }
      chain.push(at);
      at = holderOf(at, reads);
    }
    for (let i = chain.length - 1; i >= 0; i -= 1) {
      rect = cut(rect, ownClip(chain[i]!, reads));
      reads.inside.set(chain[i]!, rect);
    }
    return rect;
  }

  /** The part of a box inside `rect`; null when under a pixel of it is. */
  function partIn(rect: Rect, left: number, top: number, width: number, height: number): Rect | null {
    const part = cut(rect, { l: left, t: top, r: left + width, b: top + height });
    return part.r - part.l < 1 || part.b - part.t < 1 ? null : part;
  }

  function deepHit(x: number, y: number): Element | null {
    let hit = m.at(document, x, y);
    let dx = 0;
    let dy = 0;
    for (let guard = 0; hit !== null && guard < 32; guard += 1) {
      const root = hit.shadowRoot;
      if (root !== null) {
        const inner = m.at(root, x - dx, y - dy);
        if (inner !== null && inner !== hit) {
          hit = inner;
          continue;
        }
      }
      if (hit.localName === 'iframe' || hit.localName === 'frame') {
        let doc: Document | null = null;
        try {
          doc = (hit as HTMLIFrameElement).contentDocument;
        } catch {
          doc = null;
        }
        const b = doc === null ? null : m.box(hit);
        if (doc !== null && b !== null) {
          dx += b.left + hit.clientLeft;
          dy += b.top + hit.clientTop;
          const inner = m.at(doc, x - dx, y - dy);
          if (inner !== null) {
            hit = inner;
            continue;
          }
        }
      }
      break;
    }
    return hit;
  }

  function within(el: Element, hit: Element): boolean {
    let node: Element | null = hit;
    for (let guard = 0; node !== null && guard < 4096; guard += 1) {
      if (node === el) return true;
      node = up(node);
    }
    return false;
  }

  /** An element that takes a click as its own: a control, a field, a frame, or a focusable or scripted element. */
  function interactive(el: Element): boolean {
    const tag = el.localName;
    if (OPAQUE_TAGS.has(tag) || tag === 'button' || tag === 'select' || tag === 'textarea' || tag === 'label')
      return true;
    if (tag === 'summary') return true;
    if (tag === 'input') return inputType(el) !== 'hidden';
    if ((tag === 'a' || tag === 'area') && el.hasAttribute('href')) return true;
    if ((tag === 'video' || tag === 'audio') && el.hasAttribute('controls')) return true;
    if (tag === 'img' && el.hasAttribute('usemap')) return true;
    const role = roleOf(el);
    if (role !== null && CONTROL_ROLES.has(role)) return true;
    return el.hasAttribute('onclick') || (el.hasAttribute('tabindex') && (el as HTMLElement).tabIndex >= 0);
  }

  /**
   * `el` sits in `top`'s own shadow tree, at any depth: how `top` is built, not a control of its own. A frame there
   * still sends the click into its own document.
   */
  function builtInto(el: Element, top: Element): boolean {
    if (OPAQUE_TAGS.has(el.localName)) return false;
    let root = el.getRootNode();
    for (let guard = 0; root.nodeType === 11 && guard < 32; guard += 1) {
      const host = (root as ShadowRoot).host;
      if (host === top) return true;
      root = host.getRootNode();
    }
    return false;
  }

  /**
   * Whose click a hit is against `top`: true when the hit is `top` or a plain part of it; the innermost control between
   * them when there is one, since that control takes the click; null when the hit is not inside `top`.
   */
  function claim(top: Element, hit: Element): true | Element | null {
    let taker: Element | null = null;
    let node: Element | null = hit;
    for (let guard = 0; node !== null && guard < 4096; guard += 1) {
      if (node === top) return taker ?? true;
      if (taker === null && interactive(node) && !builtInto(node, top)) taker = node;
      node = up(node);
    }
    return null;
  }

  /** As {@link claim}, for the target and then each of its labels: a label's click goes to the target. */
  function claimOf(el: Element, hit: Element): true | Element | null {
    let taker = claim(el, hit);
    if (taker === true) return true;
    const labels = (el as HTMLInputElement).labels;
    for (let i = 0; labels !== null && labels !== undefined && i < labels.length; i += 1) {
      const own = claim(labels[i]!, hit);
      if (own === true) return true;
      taker ??= own;
    }
    return taker;
  }

  function targetOf(el: Element): Target {
    const role = roleOf(el);
    const shown = role !== null && CONTROL_ROLES.has(role) ? role : 'clickable';
    return { role: shown, name: nameOf(el, shown), whole: printOf(`${shown} ${nameOf(el, shown, Infinity)}`) };
  }

  /** A short print of a text that changes when any part of the text does, so MAIN compares uncut names. */
  function printOf(value: string): string {
    let a = 0x811c9dc5;
    let b = 0x9e3779b9;
    for (let i = 0; i < value.length; i += 1) {
      const code = value.charCodeAt(i);
      a = Math.imul(a ^ code, 0x01000193);
      b = Math.imul(b ^ code, 0x5bd1e995);
      b ^= b >>> 15;
    }
    return `${value.length}.${(a >>> 0).toString(16)}.${(b >>> 0).toString(16)}`;
  }

  function coverOf(hit: Element): Element {
    let node: Element | null = hit;
    for (let depth = 0; node !== null && depth < 12; depth += 1) {
      const role = roleOf(node);
      if (role !== null && (CONTROL_ROLES.has(role) || role === 'dialog' || role === 'alertdialog')) return node;
      node = up(node);
    }
    return hit;
  }

  function point(ref: number, start: number, revealed = false): PointResult {
    next = Math.max(next, start);
    const el = find(ref);
    if (el === null) return { ok: false, error: 'gone', next };
    const target = targetOf(el);
    // A frame or embed takes the click into its own document, maybe another site's; a covered reason still names it.
    if (OPAQUE_TAGS.has(el.localName)) return { ok: false, error: 'opaque', target, next };
    if (isDisabled(el)) return { ok: false, error: 'disabled', target, next };
    let node: Element | null = el;
    while (node !== null) {
      if (hiddenByAttr(node) && attr(node, 'aria-hidden') !== 'true')
        return { ok: false, error: 'hidden', target, next };
      node = up(node);
    }
    if (!m.shown(el)) return { ok: false, error: 'hidden', target, next };
    const view = m.view(document);
    const b = m.box(el);
    const off = frameOffset(el);
    if (b === null) return { ok: false, error: 'hidden', target, next };
    const at = middle(el);
    // A pane may clip a target in the view in part, which is clicked where it shows, or all, which waits on a reveal.
    const inView =
      at !== null &&
      b.left + off.x >= 0 &&
      b.top + off.y >= 0 &&
      b.left + off.x + b.width <= view.w &&
      b.top + off.y + b.height <= view.h;
    if (!inView && !revealed) return { ok: false, error: 'offscreen', target, next };
    if (at === null) return { ok: false, error: 'hidden', target, next };
    return pointAt(el, target, at.x, at.y);
  }

  /**
   * The middle of the element's part the user sees, in the top document's viewport: in the view and inside every pane
   * and frame that holds it; null when no part is.
   */
  function middle(el: Element): { x: number; y: number } | null {
    const b = m.box(el);
    if (b === null) return null;
    const view = m.view(document);
    const off = frameOffset(el);
    const shown = cut(clipOf(el, paneReads()), { l: 0, t: 0, r: view.w, b: view.h });
    const part = partIn(shown, b.left + off.x, b.top + off.y, b.width, b.height);
    return part === null ? null : { x: (part.l + part.r) / 2, y: (part.t + part.b) / 2 };
  }

  function pointAt(el: Element, target: Target, x: number, y: number, hit = deepHit(x, y)): PointResult {
    if (hit === null) return { ok: false, error: 'hidden', target, next };
    // A control inside the target or its label takes the click as its own: a link in a checkbox's label opens the
    // link. A frame inside them sends it into its own document, maybe another site's.
    const taker = claimOf(el, hit);
    if (taker === true) return { ok: true, x, y, target, next };
    const cover = taker ?? coverOf(hit);
    const ref = assign(cover);
    if (ref === null) return { ok: false, error: 'hidden', target, next };
    return { ok: false, error: 'covered', by: { ref, ...targetOf(cover) }, target, next };
  }

  function reveal(ref: number): boolean {
    const el = find(ref);
    // A target the user can no longer reach since it was measured is not worth a scroll; the measure after says why.
    if (el === null || isDisabled(el) || inert(el) || !m.shown(el) || m.box(el) === null) return false;
    m.reveal(el);
    return true;
  }

  function hits(ref: number, x: number, y: number, start: number, node?: Node): PointResult {
    next = Math.max(next, start);
    const el = find(ref);
    if (el === null) return { ok: false, error: 'gone', next };
    const target = targetOf(el);
    if (OPAQUE_TAGS.has(el.localName)) return { ok: false, error: 'opaque', target, next };
    if (isDisabled(el)) return { ok: false, error: 'disabled', target, next };
    if (node === undefined) return pointAt(el, target, x, y);
    return pointAt(el, target, x, y, node.nodeType === 1 ? (node as Element) : up(node));
  }

  /** The capture handed over at the release of the click under way, as {@link capturedAway} started to watch it. */
  let releaseWatch: { view: Window; listener: (event: Event) => void; away: boolean } | null = null;

  function releasedAway(): boolean {
    const watch = releaseWatch;
    releaseWatch = null;
    if (watch === null) return true;
    watch.view.removeEventListener('gotpointercapture', watch.listener, true);
    return watch.away;
  }

  function capturedAway(ref: number): boolean {
    releasedAway();
    const el = find(ref);
    if (el === null) return true;
    const scopes: Array<Document | ShadowRoot> = [document];
    let count = 0;
    for (let i = 0; i < scopes.length; i += 1) {
      const all = scopes[i]!.querySelectorAll('*');
      count += all.length;
      if (count > CAPTURE_SCAN_MAX) return true;
      for (let j = 0; j < all.length; j += 1) {
        const node = all[j]!;
        if (node.hasPointerCapture(MOUSE_POINTER) && claimOf(el, node) !== true) return true;
        if (node.shadowRoot !== null) scopes.push(node.shadowRoot);
        if (!OPAQUE_TAGS.has(node.localName)) continue;
        try {
          const inner = (node as HTMLIFrameElement).contentDocument ?? null;
          if (inner !== null) scopes.push(inner);
        } catch {
          // Another site's frame: the press of this document's target is not its pointer.
        }
      }
    }
    // Chromium fires `gotpointercapture` right before the release's pointerup, at the element it hands the capture to:
    // seen at its host when that sits in a closed shadow root.
    const view = el.ownerDocument.defaultView;
    if (view === null) return true;
    const watch = {
      view,
      away: false,
      listener: (event: Event): void => {
        const at = event.target as Element | null;
        if (at === null || at.nodeType !== 1 || claimOf(el, at) !== true) watch.away = true;
      },
    };
    view.addEventListener('gotpointercapture', watch.listener, true);
    releaseWatch = watch;
    return false;
  }

  function fire(el: Element, type: 'input' | 'change', textValue: string | null): void {
    const view = el.ownerDocument.defaultView ?? win;
    if (type === 'input') {
      const init = { bubbles: true, composed: true, inputType: 'insertReplacementText', data: textValue };
      el.dispatchEvent(
        typeof view.InputEvent === 'function' ? new view.InputEvent('input', init) : new view.Event('input', init),
      );
    } else {
      el.dispatchEvent(new view.Event('change', { bubbles: true }));
    }
  }

  /**
   * Inert or hidden as the user meets it: the element or one around it, through shadow roots and same-origin frames,
   * has `inert` or `hidden`, or sits outside its document's open modal dialog.
   */
  function inert(el: Element): boolean {
    let node: Element | null = el;
    for (let depth = 0; node !== null && depth < 8; depth += 1) {
      const doc: Document = node.ownerDocument;
      const open = modals(doc);
      const here = node;
      // Inside one of several, it is inert unless that one is on top, which only a hit test can tell.
      if (open.length > 0 && !open.some((modal) => within(modal, here))) return true;
      for (let at: Element | null = node; at !== null; at = up(at)) {
        if (at.hasAttribute('inert') || at.hasAttribute('hidden')) return true;
      }
      node = doc === document ? null : (doc.defaultView?.frameElement ?? null);
    }
    return false;
  }

  /**
   * Seen by the user: shown (`checkVisibility`, so no `display: none` or `content-visibility: hidden` around it), with a
   * computed `visibility` of visible, which keeps its box when hidden; and so is each same-origin frame around it.
   */
  function visible(el: Element): boolean {
    let node: Element | null = el;
    for (let depth = 0; node !== null && depth < 8; depth += 1) {
      if (!m.shown(node)) return false;
      const doc: Document = node.ownerDocument;
      const view = doc.defaultView;
      const seen = view === null ? 'visible' : view.getComputedStyle(node).visibility;
      if (seen === 'hidden' || seen === 'collapse') return false;
      node = doc === document ? null : (view?.frameElement ?? null);
    }
    return true;
  }

  /** Why the field of a type cannot take text now, or null. Asked right before each write. */
  function unusable(el: Element): 'gone' | 'not-editable' | 'disabled' | 'hidden' | null {
    if (!el.isConnected) return 'gone';
    const role = roleOf(el);
    const tag = el.localName;
    if (role === null || !(EDITABLE_ROLES.has(role) || (role === 'listbox' && tag === 'select'))) return 'not-editable';
    if (isDisabled(el) || (el as HTMLInputElement).readOnly === true) return 'disabled';
    if (tag !== 'select' && tag !== 'input' && tag !== 'textarea' && (el as HTMLElement).isContentEditable !== true)
      return 'not-editable';
    return inert(el) || !visible(el) || m.box(el) === null ? 'hidden' : null;
  }

  function refusal(why: 'gone' | 'not-editable' | 'disabled' | 'hidden', target: Target): TypeResult {
    return why === 'gone' ? { ok: false, error: 'gone' } : { ok: false, error: why, target };
  }

  /**
   * Why the field of a type is not the user's to type into now, past {@link unusable}: in a document with several
   * open modal dialogs, a hit test at its middle (Chromium's keeps to the top one) that does not land in it.
   */
  function underModal(el: Element, target: Target): TypeResult | null {
    if (!stacked(el)) return null;
    const at = middle(el);
    const point = at === null ? null : pointAt(el, target, at.x, at.y);
    if (point !== null && point.ok) return null;
    return point !== null && point.error === 'covered' ? point : refusal('hidden', target);
  }

  /**
   * The element is outside the dialog the list keeps to ({@link activeModal}), or several are open and none is known on
   * top: an aria-modal one makes nothing inert, and the user meets the dialog first.
   */
  function behindModal(el: Element): boolean {
    const modal = activeModal();
    if (modal === null) return false;
    if (modal === undefined) return true;
    let node: Element | null = el;
    for (let depth = 0; node !== null && depth < 8; depth += 1) {
      if (node.ownerDocument === document) return !within(modal, node);
      node = node.ownerDocument.defaultView?.frameElement ?? null;
    }
    return true;
  }

  /** Why the field cannot take text once its focus ran, or null: the focus must be on it. */
  function focused(el: Element, ref: number, target: Target): TypeResult | null {
    const why = unusable(el);
    if (why !== null) return refusal(why, target);
    const over = underModal(el, target);
    if (over !== null) return over;
    if (behindModal(el)) return { ok: false, error: 'behind' };
    // Chromium leaves the focus where it was for an inert field, and the page's focus handlers can move it on.
    return focusOn(deepActive(el.ownerDocument), ref) ? null : refusal('hidden', target);
  }

  /**
   * Whether the field would hold `value` as given: the browser sanitizes a set value by the field's type (a number
   * field drops "1,25", a text field drops line breaks). Asked of a field of the same kind outside the page, so the
   * live one is not touched.
   */
  function holdsAsGiven(el: Element, value: string): boolean {
    const doc = el.ownerDocument;
    try {
      const probe = doc.createElement(el.localName === 'textarea' ? 'textarea' : 'input') as HTMLInputElement;
      if (el.localName !== 'textarea') {
        probe.type = (el as HTMLInputElement).type;
        for (const name of ['multiple', 'min', 'max', 'step']) {
          const given = el.getAttribute(name);
          if (given !== null) probe.setAttribute(name, given);
        }
      }
      probe.value = value;
      return probe.value === value;
    } catch {
      return false;
    }
  }

  /**
   * The refusal of a text past the field's `maxlength`, or a non-empty one short of its `minlength`, counted in UTF-16
   * units as the browser counts: a script's set passes both limits, which the browser keeps to only for a person's edit.
   */
  function outOfLength(el: Element, value: string, target: Target): TypeResult | null {
    if (el.localName === 'input' && !LIMITED_TYPES.has((el as HTMLInputElement).type)) return null;
    const max = (el as HTMLInputElement).maxLength;
    if (Number.isInteger(max) && max >= 0 && value.length > max) {
      return { ok: false, error: 'too-long', max, length: value.length, target };
    }
    const min = (el as HTMLInputElement).minLength;
    if (Number.isInteger(min) && min > 0 && value !== '' && value.length < min) {
      return { ok: false, error: 'too-short', min, length: value.length, target };
    }
    return null;
  }

  function type(ref: number, value: string, start: number, seen: { role: string; name: string }): TypeResult {
    next = Math.max(next, start);
    typedAs = null;
    const el = find(ref);
    if (el === null) return { ok: false, error: 'gone' };
    const target = targetOf(el);
    if (target.role !== seen.role || target.name !== seen.name) return { ok: false, error: 'renamed' };
    if (OPAQUE_TAGS.has(el.localName)) return { ok: false, error: 'opaque', target };
    const why = unusable(el);
    if (why !== null) return refusal(why, target);
    const over = underModal(el, target);
    if (over !== null) return over;
    if (behindModal(el)) return { ok: false, error: 'behind' };
    const tag = el.localName;
    const view = el.ownerDocument.defaultView ?? win;
    if (tag === 'select') {
      const select = el as HTMLSelectElement;
      // Whole labels: two cut ones can be equal where the options are not.
      const want = squash(value, Infinity).toLowerCase();
      const labels: string[] = [];
      for (let i = 0; i < select.options.length; i += 1) {
        const option = select.options[i]!;
        labels.push(squash(option.label || option.text, Infinity).toLowerCase());
      }
      let matches: number[] = [];
      for (let i = 0; i < labels.length; i += 1) if (labels[i] === want) matches.push(i);
      if (matches.length === 0 && want !== '') {
        for (let i = 0; i < labels.length; i += 1) if (labels[i]!.startsWith(want)) matches.push(i);
      }
      if (matches.length === 0) return { ok: false, error: 'no-option', target };
      // The user cannot choose a disabled one, and another option in its place is not the one asked for.
      matches = matches.filter((i) => {
        const group = select.options[i]!.parentElement;
        return (
          !isDisabled(select.options[i]!) && !(group !== null && group.localName === 'optgroup' && isDisabled(group))
        );
      });
      if (matches.length === 0) return { ok: false, error: 'disabled', target };
      // Which of several the text means cannot be told.
      if (matches.length > 1) return { ok: false, error: 'several', target };
      const index = matches[0]!;
      const option = select.options[index]!;
      if (select.multiple) option.selected = true;
      else select.selectedIndex = index;
      fire(el, 'input', null);
      fire(el, 'change', null);
      return { ok: true, picked: optionLabel(option), target };
    }
    if (tag === 'input' || tag === 'textarea') {
      if (!holdsAsGiven(el, value)) return { ok: false, error: 'not-taken', target };
      const length = outOfLength(el, value, target);
      if (length !== null) return length;
      (el as HTMLElement).focus({ preventScroll: true });
      // The page's focus handlers ran in the call, and can take the field away from the user, or change its type or
      // its limits.
      const now = focused(el, ref, target);
      if (now !== null) return now;
      if (!holdsAsGiven(el, value)) return { ok: false, error: 'not-taken', target };
      const still = outOfLength(el, value, target);
      if (still !== null) return still;
      // A focus handler can rename the field (a placeholder cleared on focus): a key after the text checks the field
      // as the text went into it.
      const into = targetOf(el).whole;
      const proto = tag === 'textarea' ? view.HTMLTextAreaElement.prototype : view.HTMLInputElement.prototype;
      // The prototype's setter, not the element's own: React keeps its own `value` on the element and ignores a set
      // that goes through it.
      if (Object.getOwnPropertyDescriptor(proto, 'value')?.set !== undefined) Reflect.set(proto, 'value', value, el);
      else (el as HTMLInputElement).value = value;
      fire(el, 'input', value);
      fire(el, 'change', null);
      typedAs = { ref, whole: into };
      return { ok: true, picked: null, target };
    }
    if (el.hasAttribute('contenteditable')) {
      (el as HTMLElement).focus({ preventScroll: true });
      const now = focused(el, ref, target);
      if (now !== null) return now;
      const into = targetOf(el).whole;
      const doc = el.ownerDocument;
      let done = false;
      try {
        const selection = view.getSelection();
        if (selection !== null) {
          const range = doc.createRange();
          range.selectNodeContents(el);
          selection.removeAllRanges();
          selection.addRange(range);
        }
        done = typeof doc.execCommand === 'function' && doc.execCommand('insertText', false, value);
      } catch {
        done = false;
      }
      if (!done) {
        el.textContent = value;
        fire(el, 'input', value);
      }
      typedAs = { ref, whole: into };
      return { ok: true, picked: null, target };
    }
    return { ok: false, error: 'not-editable', target };
  }

  /** The focused element, through open shadow roots and same-origin frames; a frame or embed it cannot read stops it. */
  function activeDeep(): Element | null {
    let active = deepActive(document);
    for (let guard = 0; active !== null && OPAQUE_TAGS.has(active.localName) && guard < 8; guard += 1) {
      let doc: Document | null = null;
      try {
        doc = (active as HTMLIFrameElement).contentDocument ?? null;
      } catch {
        doc = null;
      }
      const inner = doc === null ? null : deepActive(doc);
      if (inner === null) break;
      active = inner;
    }
    return active;
  }

  let keyNamed: Element | null = null;
  let keyTyped: number | undefined;
  /** The field the last type wrote text into, with the role and whole name the reply names it by. */
  let typedAs: { ref: number; whole: string } | null = null;

  /** The focus is on the element of `ref`, or on the editing host it sits in. */
  function focusOn(active: Element | null, ref: number): boolean {
    const el = find(ref);
    if (el === null || active === null) return false;
    if (active === el) return true;
    return active.hasAttribute('contenteditable') && el.hasAttribute('contenteditable') && active.contains(el);
  }

  /**
   * As {@link focusOn} for the field of a type's key, which is also still the control the text went into by role and
   * whole name: the page can give it another one after the text went in.
   */
  function onTyped(active: Element | null, ref: number): boolean {
    const el = find(ref);
    return (
      focusOn(active, ref) &&
      el !== null &&
      typedAs !== null &&
      typedAs.ref === ref &&
      targetOf(el).whole === typedAs.whole
    );
  }

  function keyTarget(typed?: number): Element | null {
    keyNamed = keyFocus();
    keyTyped = typed;
    if (typed !== undefined && !onTyped(keyNamed, typed)) keyNamed = null;
    return keyNamed;
  }

  function keyStill(): 'focused' | 'blurred' | 'moved' | 'changed' {
    const at = keyFocus();
    if (keyNamed === null || at !== keyNamed) return 'moved';
    // The editing host can keep the focus while the page replaces or moves the typed field out of it.
    if (keyTyped !== undefined && !onTyped(at, keyTyped)) return 'changed';
    return document.hasFocus() ? 'focused' : 'blurred';
  }

  function keyFocus(): Element | null {
    const frames = new Set(['iframe', 'frame', 'object', 'embed', 'fencedframe', 'portal']);
    let doc: Document = document;
    for (let depth = 0; depth < 8; depth += 1) {
      const active = deepActive(doc);
      if (active === null) return null;
      if (!frames.has(active.localName)) return active;
      let inner: Document | null = null;
      try {
        inner = (active as HTMLIFrameElement).contentDocument ?? null;
      } catch {
        inner = null;
      }
      // `origin`, not `location.origin`: an about:blank frame has the page's origin and the location "null".
      if (inner === null || inner.defaultView === null || inner.defaultView.origin !== win.origin) return null;
      doc = inner;
    }
    return null;
  }

  function isTextField(el: Element | null): el is HTMLInputElement {
    return el !== null && el.localName === 'input' && TEXT_INPUT_TYPES.has(inputType(el));
  }

  /** An element this world sees with no shadow root that may hold a closed one: a name `attachShadow` takes. */
  function mayHideRoot(el: Element | null): el is Element {
    if (el === null || el.shadowRoot !== null) return false;
    const tag = el.localName;
    return SHADOW_HOST_TAGS.has(tag) || tag.includes('-');
  }

  /** The elements of the last {@link keyHosts}, which MAIN found to hold no closed shadow root before the key. */
  let keyChecked: Element[] | null = null;

  function keyHosts(): Element[] {
    const target = activeDeep() ?? document.body;
    const hosts = mayHideRoot(target) ? [target] : [];
    keyChecked = hosts;
    return hosts;
  }

  /**
   * A focused element no key of the user reaches now: natively disabled, inert or hidden. The page's own key handlers
   * at the body take the keys of a page with no focus, a modal dialog's page too.
   */
  function keyBlocked(el: Element): boolean {
    const doc = el.ownerDocument;
    if (el === doc.body || el === doc.documentElement) return false;
    let disabled = (el as HTMLInputElement).disabled === true;
    try {
      disabled = el.matches(':disabled');
    } catch {
      // A DOM without the selector.
    }
    // Under one of several open modal dialogs it is inert, which only a hit test tells.
    return disabled || inert(el) || !visible(el) || (stacked(el) && !landsIn(el));
  }

  /** One key event at `target`, as the browser's own key sends it: false when the page cancelled it. */
  function keyEvent(target: Element, type: 'keydown' | 'keypress' | 'keyup', key: PageKey): boolean {
    const view = target.ownerDocument.defaultView ?? win;
    const init = {
      key: key.key,
      code: key.code,
      keyCode: key.keyCode,
      which: key.keyCode,
      // Only Enter and Space get a key press: the character each types is its key code.
      charCode: type === 'keypress' ? key.keyCode : 0,
      shiftKey: key.shift,
      bubbles: true,
      cancelable: true,
      composed: true,
    };
    return target.dispatchEvent(new view.KeyboardEvent(type, init));
  }

  /** The form's default button (its first submit button in tree order), and the count of fields that take Enter. */
  function defaultButton(form: HTMLFormElement): {
    button: HTMLButtonElement | HTMLInputElement | null;
    fields: number;
  } {
    const owned = (form.getRootNode() as Document | ShadowRoot).querySelectorAll('button, input');
    let fields = 0;
    for (let i = 0; i < owned.length; i += 1) {
      const el = owned[i] as HTMLButtonElement | HTMLInputElement;
      if (el.form !== form) continue;
      const type = el.type.toLowerCase();
      if (type === 'submit' || type === 'image') return { button: el, fields };
      if (el.localName === 'input' && IMPLICIT_SUBMIT_TYPES.has(type)) fields += 1;
    }
    return { button: null, fields };
  }

  /**
   * Enter in `field` with HTML implicit submission, as Chromium runs it: a click on the form's default button, so its
   * `formaction` and the page's click handlers apply; nothing when that button is disabled; with no submit button, a
   * submit of the form itself only when one field takes Enter, else refused with no event sent. The submit comes at
   * the key press, between the key down and the key up, and not at all when the page cancels either or moves the
   * focus off the field, or `same` says a type's field is no longer the control it typed into. The key handlers can
   * move the field or the button: the form and its default button are found again after them, and a field that left
   * the form or the page is refused.
   */
  function submitImplicitly(
    field: HTMLInputElement,
    form: HTMLFormElement,
    key: PageKey,
    same: () => boolean,
  ): { done: 'submit' | 'none' | 'keys' | 'refused' } {
    const first = defaultButton(form);
    if (first.button === null && first.fields !== 1) return { done: 'refused' };
    let done: 'submit' | 'none' | 'keys' | 'refused' = 'keys';
    const inForm = (): boolean => field.isConnected && field.form === form;
    // The browser sends the rest of the key to where the page's handlers moved the focus, never to the field it left.
    const still = (): boolean => activeDeep() === field && !keyBlocked(field) && same();
    if (keyEvent(field, 'keydown', key)) {
      if (!inForm()) done = 'refused';
      else if (still() && keyEvent(field, 'keypress', key) && still()) {
        const { button, fields } = inForm() ? defaultButton(form) : { button: null, fields: 0 };
        if (button === null && fields !== 1) {
          done = 'refused';
        } else if (button === null) {
          form.requestSubmit();
          done = 'submit';
        } else {
          let disabled = button.disabled;
          try {
            disabled = button.matches(':disabled');
          } catch {
            // A DOM without the selector.
          }
          if (!disabled) button.click();
          done = disabled ? 'none' : 'submit';
        }
      }
    }
    if (still()) keyEvent(field, 'keyup', key);
    return { done };
  }

  /**
   * When the browser clicks `el` for this key, which goes by element and never by role: at the key down, Enter on a
   * link that is not being edited; at the key press, Enter on a button, an input button or the first summary of a
   * details; at the key up, Space on those and on a checkbox or a radio. A custom control handles its keys itself, and
   * a click here would run its action twice.
   */
  function activation(el: Element, key: PageKey): 'down' | 'press' | 'up' | null {
    const tag = el.localName;
    if (key.name === 'Enter' && (tag === 'a' || tag === 'area')) {
      return el.hasAttribute('href') && (el as HTMLElement).isContentEditable !== true ? 'down' : null;
    }
    if (key.name !== 'Enter' && key.name !== 'Space') return null;
    const at = key.name === 'Enter' ? 'press' : 'up';
    if (tag === 'button') return at;
    if (tag === 'input') {
      const type = inputType(el);
      const space = key.name === 'Space' && (type === 'checkbox' || type === 'radio');
      return BUTTON_INPUT_TYPES.has(type) || space ? at : null;
    }
    const details = el.parentElement;
    if (tag !== 'summary' || details === null || details.localName !== 'details') return null;
    for (let i = 0; i < details.children.length; i += 1) {
      if (details.children[i]!.localName === 'summary') return details.children[i] === el ? at : null;
    }
    return null;
  }

  function pageKey(key: PageKey, typed?: number): { done: 'submit' | 'keys' | 'none' | 'refused' } {
    const checked = keyChecked;
    keyChecked = null;
    const active = activeDeep();
    if (typed !== undefined && !onTyped(active, typed)) return { done: 'refused' };
    // The page's handlers between the events can give the typed field another role or name.
    const same = (): boolean => typed === undefined || onTyped(activeDeep(), typed);
    const target = active ?? document.body;
    // `document.body` is null in a document with no body. The focus in a document this world cannot read takes the
    // key there; page events here would go to the frame's element in this one.
    if (target !== null && (keyBlocked(target) || OPAQUE_TAGS.has(target.localName))) return { done: 'refused' };
    // Focus inside a closed shadow root shows here as its host, where page events would go instead.
    if (mayHideRoot(target) && (checked === null || !checked.includes(target))) return { done: 'refused' };
    if (key.name === 'Enter' && isTextField(active) && active.form !== null) {
      return submitImplicitly(active, active.form, key, same);
    }
    if (target === null) return { done: 'keys' };
    const at = activation(target, key);
    // The browser sends the rest of a key, and its click or scroll, to where the page's handlers moved the focus.
    const still = (): boolean => (activeDeep() ?? document.body) === target && !keyBlocked(target) && same();
    const down = keyEvent(target, 'keydown', key) && still();
    let go = down;
    // The click comes in its own phase, before the key up, whose handlers could change where it goes.
    if (go && at === 'down') (target as HTMLElement).click();
    // Enter and Space type a character, so a key press follows, but none once a link took the Enter at its key down.
    if (go && at !== 'down' && (key.name === 'Enter' || key.name === 'Space')) {
      go = keyEvent(target, 'keypress', key) && still();
      if (go && at === 'press') (target as HTMLElement).click();
    }
    const up = still() && keyEvent(target, 'keyup', key);
    // Space clicks at its key up, after a key down the page let through; a cancelled key press only keeps the scroll.
    if (at === 'up') {
      if (down && up && still()) (target as HTMLElement).click();
      return { done: 'keys' };
    }
    if (!go || at !== null) return { done: 'keys' };
    const tag = target.localName;
    const edits =
      isTextField(target) || tag === 'textarea' || tag === 'select' || target.hasAttribute('contenteditable');
    // Fields keep the keys they use (probed): Space in a date, time or file field; the page keys in a range.
    const keeps = key.name === 'Space' ? tag === 'input' : inputType(target) === 'range';
    if (!edits && !keeps) {
      const view = target.ownerDocument.defaultView ?? win;
      const page = view.innerHeight * 0.85;
      const scroller = target.ownerDocument.scrollingElement;
      if (key.name === 'PageDown' || key.name === 'Space') view.scrollBy({ top: page, behavior: 'instant' });
      else if (key.name === 'PageUp') view.scrollBy({ top: -page, behavior: 'instant' });
      else if (key.name === 'Home') view.scrollTo({ top: 0, behavior: 'instant' });
      else if (key.name === 'End' && scroller !== null)
        view.scrollTo({ top: scroller.scrollHeight, behavior: 'instant' });
    }
    return { done: 'keys' };
  }

  function quiet(ms: number, cap: number): Promise<boolean> {
    return new Promise((resolve) => {
      let timer: number | undefined;
      let ended = false;
      const end = (calm: boolean): void => {
        if (ended) return;
        ended = true;
        observer.disconnect();
        win.clearTimeout(timer);
        win.clearTimeout(capTimer);
        resolve(calm);
      };
      const observer = new win.MutationObserver(() => {
        win.clearTimeout(timer);
        timer = win.setTimeout(() => end(true), ms);
      });
      observer.observe(document, { subtree: true, childList: true, attributes: true, characterData: true });
      timer = win.setTimeout(() => end(true), ms);
      const capTimer = win.setTimeout(() => end(false), cap);
    });
  }

  const XHTML = 'http://www.w3.org/1999/xhtml';
  /** Elements a read leaves out with all inside them: not drawn as text, not the page's own text, or form values. */
  const READ_SKIP = new Set([
    ...SKIP_TAGS,
    'svg',
    'canvas',
    'iframe',
    'frame',
    'object',
    'embed',
    'nav',
    'footer',
    'textarea',
    'select',
  ]);
  /** The wire's `READ_TAGS`, which the Control Panel's reader holds a read to (a test pins them alike). */
  const READ_TAGS = new Set<string>([
    'address',
    'article',
    'aside',
    'blockquote',
    'dd',
    'details',
    'dialog',
    'div',
    'dl',
    'dt',
    'figcaption',
    'figure',
    'h1',
    'h2',
    'h3',
    'h4',
    'h5',
    'h6',
    'header',
    'hgroup',
    'hr',
    'li',
    'main',
    'ol',
    'p',
    'pre',
    'section',
    'table',
    'tbody',
    'tfoot',
    'thead',
    'tr',
    'ul',
    'br',
    'code',
    'td',
    'th',
  ]);
  /** A main part or article with less text than this missed the page's text: the body is read instead. */
  const PART_MIN_CHARS = 200;
  /**
   * The starts of a computed `display` Chromium lays out as a block-level box (a flex or grid item is blockified);
   * `-webkit-box` is a line clamp's, and `-webkit-inline-box` does not start with it.
   */
  const BLOCK_DISPLAYS = ['block', 'flex', 'grid', 'flow-root', 'list-item', 'table', '-webkit-box'];

  /** innerText puts a line break around a block-level box, where the words on either side do not join. */
  function blockLevel(display: string): boolean {
    for (const start of BLOCK_DISPLAYS) if (display.startsWith(start)) return true;
    return false;
  }

  /**
   * The page as steps for the Control Panel's Markdown, from the live flat tree as this world sees it: each text node
   * Chromium lays out (white space where its parent lays out), the start and end of each {@link READ_TAGS} element,
   * and each HTML `a` with an `href` as this world's `href` getter reads it, the address the tab goes to. An element of
   * {@link READ_SKIP} (an empty `div` when its box is block-level), or one not shown, is left out with all inside it;
   * so are closed shadow roots, frames, and what a
   * `content-visibility: hidden` part (a closed details past its summary, `hidden=until-found`) skips. The steps are
   * those of the first main part (`main` or `role="main"`), else the first `article`, else the body; one with too
   * little text gives the body's.
   */
  function read(): PageRead {
    const steps: ReadStep[] = [];
    let chars = 0;
    let visits = 0;
    let cut = false;
    const start = document.body ?? document.documentElement;
    // Inside a pre the Control Panel writes no break at a block's start or end, so a block-level box there gives a
    // `br` before the next text it holds, once text came before it in that pre.
    let pres = 0;
    let preWrote = false;
    let preBreak = false;
    const deadline = win.performance.now() + caps.readWalkMs;
    interface Part {
      from: number;
      to: number | null;
      whole: boolean;
    }
    const parts: { main: Part | null; article: Part | null } = { main: null, article: null };

    function push(step: ReadStep, n: number): boolean {
      if (cut || steps.length >= caps.readStepsMax || chars + n > caps.readCharsMax) {
        cut = true;
        return false;
      }
      steps.push(step);
      chars += n;
      return true;
    }

    /** A text past the room left goes in up to it, and the read is cut there. */
    function pushText(s: string): void {
      const room = caps.readCharsMax - chars;
      if (s.length <= room) push({ t: 'text', s }, s.length);
      else {
        if (room > 0) push({ t: 'text', s: s.slice(0, room) }, room);
        cut = true;
      }
    }

    /** A text whose white space keeps line breaks, outside a pre: a `br` at each `\n`, which innerText keeps. */
    function pushLines(s: string): void {
      let from = 0;
      for (let at = s.indexOf('\n'); at !== -1 && !cut; at = s.indexOf('\n', from)) {
        if (at > from) pushText(s.slice(from, at));
        push({ t: 'open', tag: 'br' }, 0);
        from = at + 1;
      }
      if (from < s.length && !cut) pushText(s.slice(from));
    }

    /**
     * `open`: the element's flat-tree parent lays out its children. Chromium lays out a part `content-visibility` skips
     * for a Range all the same, so a node with no box of its own (text, `display: contents`) is read only where it is
     * open, and laid out.
     */
    function visit(el: Element, open: boolean): void {
      visits += 1;
      if (visits > caps.readVisitMax || (visits % 512 === 0 && win.performance.now() > deadline)) {
        cut = true;
        return;
      }
      const tag = el.localName;
      if (!open || !m.shown(el)) return;
      const style = m.style(el);
      // A table cell of CSS is read as a `td`: innerText puts a tab after it, not a line break.
      const boxTag = style.display === 'table-cell' ? 'td' : 'div';
      if (READ_SKIP.has(tag)) {
        // Left out with what it holds, its block-level box still keeps the words on either side apart.
        if (blockLevel(style.display)) {
          if (pres > 0) preBreak = true;
          else if (push({ t: 'open', tag: boxTag }, 0)) push({ t: 'close', tag: boxTag }, 0);
        }
        return;
      }
      // With no box, its `content-visibility` does nothing: it lays out its children where its parent does.
      const boxless = style.display === 'contents';
      const lays = boxless || style.contentVisibility !== 'hidden';
      // A details lays out its first summary child itself, and the rest in its content part.
      let rest = lays;
      if (tag === 'details' && lays) {
        const part = m.style(el, '::details-content');
        rest = part.display !== 'none' && part.contentVisibility !== 'hidden';
      }
      const readTag = READ_TAGS.has(tag) ? (tag as ReadTag) : null;
      const blockBox = !boxless && blockLevel(style.display);
      const block = readTag ?? (blockBox && pres === 0 && el !== start ? boxTag : null);
      if (block !== null && !push({ t: 'open', tag: block }, 0)) return;
      if (pres > 0 && blockBox) preBreak = true;
      if (tag === 'pre') {
        if (pres === 0) {
          preWrote = false;
          preBreak = false;
        }
        pres += 1;
      }
      let linked = false;
      // An `a` holds no shadow root, so a Range over it covers its flat-tree children.
      if (tag === 'a' && el.namespaceURI === XHTML && el.hasAttribute('href') && (!boxless || m.laid(el))) {
        const href = (el as HTMLAnchorElement).href;
        if (href.length <= caps.urlMaxChars) {
          if (!push({ t: 'link', href }, href.length)) return;
          linked = true;
        }
      }
      let part: Part | null = null;
      if (parts.main === null && (tag === 'main' || el.getAttribute('role') === 'main')) {
        part = { from: steps.length, to: null, whole: false };
        parts.main = part;
      }
      if (parts.article === null && tag === 'article') {
        part ??= { from: steps.length, to: null, whole: false };
        parts.article = part;
      }
      const list = kids(el);
      let breaks: boolean | null = null;
      let summary = tag === 'details';
      for (let i = 0; i < list.length && !cut; i += 1) {
        const node = list[i]!;
        let here = rest;
        const child = node.nodeType === 1 ? (node as Element) : null;
        if (summary && child !== null && child.localName === 'summary' && child.namespaceURI === XHTML) {
          here = lays;
          summary = false;
        }
        if (child !== null) visit(child, here);
        else if (node.nodeType === 3 && node.nodeValue !== null && node.nodeValue !== '' && here) {
          // White space between flex, grid or block items has no box, and holds the space between their words.
          const space = blank(node.nodeValue);
          if (space || m.laid(node)) {
            if (pres > 0 && !space) {
              if (preBreak && preWrote) push({ t: 'open', tag: 'br' }, 0);
              preBreak = false;
              preWrote = true;
            }
            if (pres === 0 && node.nodeValue.includes('\n') && (breaks ??= style.breaks())) pushLines(node.nodeValue);
            else pushText(node.nodeValue);
          }
        }
      }
      if (tag === 'pre') pres -= 1;
      if (pres > 0 && blockBox) preBreak = true;
      if (part !== null) {
        part.to = steps.length;
        part.whole = !cut;
      }
      if (linked) push({ t: 'unlink' }, 0);
      if (block !== null) push({ t: 'close', tag: block }, 0);
    }

    try {
      if (start !== null) visit(start, true);
    } catch (error) {
      if (!(error instanceof RangeError)) throw error;
      cut = true;
    }
    let chosen = steps;
    let chosenCut = cut;
    const part = parts.main ?? parts.article;
    if (part !== null) {
      const slice = steps.slice(part.from, part.to ?? steps.length);
      let n = 0;
      for (const step of slice) if (step.t === 'text') n += step.s.trim().length;
      if (n >= PART_MIN_CHARS) {
        chosen = slice;
        chosenCut = !part.whole;
      }
    }
    return {
      doc: agent.doc,
      url: win.location.href.slice(0, caps.urlMaxChars),
      title: document.title.slice(0, caps.titleMaxChars),
      steps: chosen,
      cut: chosenCut,
    };
  }

  function info(): { visibility: string; hasFocus: boolean; vw: number; vh: number; dpr: number } {
    const view = m.view(document);
    return {
      visibility: document.visibilityState,
      hasFocus: document.hasFocus(),
      vw: view.w,
      vh: view.h,
      dpr: win.devicePixelRatio || 1,
    };
  }

  function scroll(direction: 'down' | 'up'): { moved: boolean } {
    const sign = direction === 'down' ? 1 : -1;
    const before = win.scrollY;
    win.scrollBy({ top: sign * 0.85 * win.innerHeight, behavior: 'instant' });
    if (win.scrollY !== before) return { moved: true };
    const view = m.view(document);
    let best: Element | null = null;
    let area = 0;
    let node = m.at(document, view.w / 2, view.h / 2);
    for (let guard = 0; node !== null && guard < 4096; guard += 1) {
      if (m.scrolls(node)) {
        const size = node.clientWidth * node.clientHeight;
        if (size > area) {
          best = node;
          area = size;
        }
      }
      node = up(node);
    }
    if (best === null) return { moved: false };
    const top = best.scrollTop;
    best.scrollBy({ top: sign * 0.85 * best.clientHeight, behavior: 'instant' });
    return { moved: best.scrollTop !== top };
  }

  const agent: PageAgent = {
    doc: hex(),
    walk,
    el: find,
    point,
    reveal,
    hits,
    capturedAway,
    releasedAway,
    type,
    pageKey,
    keyHosts,
    keyTarget,
    keyStill,
    quiet,
    read,
    info,
    scroll,
  };
  return agent;
}
