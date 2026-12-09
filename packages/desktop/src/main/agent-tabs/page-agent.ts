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
  /** The computed `display` and `content-visibility` of the element, or of its `part`. */
  style(el: Element, part?: '::details-content'): { display: string; contentVisibility: string };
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
  | { ok: false; error: 'hidden' | 'disabled' | 'offscreen'; target: Target; next: number }
  | { ok: false; error: 'covered'; by: { ref: number } & Target; target: Target; next: number };

export type TypeResult =
  | { ok: true; picked: string | null; target: Target }
  | { ok: false; error: 'gone' }
  | { ok: false; error: 'not-editable' | 'disabled' | 'hidden' | 'no-option' | 'several' | 'not-taken'; target: Target }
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
   * The point to click the target at, measured with no scroll: `offscreen` when it is not wholly in view, unless
   * `revealed` (after {@link reveal}), which takes the middle of the part in view.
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
   * (one in a shadow root but the target's own, which its host stands for, or one taken since {@link capturedAway}),
   * so the release went there; true when no watch was on. Ends the watch.
   */
  releasedAway(): boolean;
  /** `next`: as for {@link point}, since a refusal can name what covers the field with a new ref. */
  type(ref: number, text: string, next?: number): TypeResult;
  /**
   * A key as page events. Enter in a form's text field submits as the browser's own Enter would, unless the page
   * cancels its key down or key press (`keys`), and `none` when the form's default button is disabled; `refused`, with
   * no event sent, when the form has no submit button and more than one field that takes Enter, where the browser would
   * submit nothing and the page's own key handlers decide; also when `typed` is given and the focus is no longer on it,
   * for a Tab whose focus or next stop is in a document or shadow root this world cannot read, or meets an element
   * {@link keyHosts} did not name, or whose page has several modal dialogs open and none known on top, for any key whose
   * focused element may hold a closed shadow root and was not named by the last {@link keyHosts}, and for a focused
   * element a hit test does not find on top of several.
   * Any other key clicks or scrolls only where the browser's own would, and not once the page cancelled its events.
   */
  pageKey(key: PageKey, typed?: number): { done: 'focus' | 'submit' | 'keys' | 'none' | 'refused' };
  /**
   * The elements the key `name` (a key of `keys.ts`) as page events would meet that may hold a closed shadow root,
   * which this world sees as none, where the browser's own key would go in: the focused element, and for a Tab those it
   * passes and its next stop. MAIN asks Chromium about each, and sends the key only when none holds one. {@link pageKey}
   * refuses a key that meets an element the last call did not name.
   */
  keyHosts(name: string): Element[];
  /**
   * The element a real key reaches, in this document or a frame of its own origin; null when the focus is in a frame
   * or embed this world cannot read, which a real key would reach instead. {@link keyStill} checks against it.
   * `typed`: the ref a type just wrote into; null, and `pageKey` refuses, once the page moved the focus off it or gave it
   * another role or name.
   */
  keyTarget(typed?: number): Element | null;
  /**
   * Where the focus is against the element the last {@link keyTarget} named, its typed field still in it: `moved` off
   * it, or the typed field left it; `blurred` on it in a document that lost the focus (another tab, the app or another
   * app took it; it keeps its active element), where a real key may go elsewhere; `focused` on it, so a real key sent
   * now reaches it.
   */
  keyStill(): 'focused' | 'blurred' | 'moved';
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
      if (w === null) return { display: 'none', contentVisibility: 'hidden' };
      const style = w.getComputedStyle(el, part ?? null);
      return { display: style.display, contentVisibility: style.contentVisibility };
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
  /** The elements one Tab may pass that MAIN asks Chromium about; past it the Tab is refused. */
  const TAB_HOSTS_MAX = 128;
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

  function isSpace(code: number): boolean {
    return code === 32 || (code >= 9 && code <= 13) || code === 0xa0 || code === 0x2028 || code === 0x2029;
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

  /** The flat-tree children: an open shadow root's, a slot's assigned elements, else the element's own. */
  function kids(el: Element): ArrayLike<Node> {
    const root = el.shadowRoot;
    if (root !== null) return root.childNodes;
    if (el.localName === 'slot') {
      const assigned = (el as HTMLSlotElement).assignedElements({ flatten: true });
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
  function assign(el: Element): number {
    const known = refOf.get(el);
    if (known !== undefined) return known;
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

  /**
   * The open modal dialogs of a document, in it or in an open shadow root of it. The one on top makes the rest of the
   * document inert, the others too; the page does not say which one that is.
   */
  function modals(doc: Document): Element[] {
    const found: Element[] = [];
    const look = (root: Document | ShadowRoot, depth: number): void => {
      const dialogs = root.querySelectorAll('dialog[open]');
      for (let i = 0; i < dialogs.length; i += 1) {
        try {
          if (dialogs[i]!.matches(':modal')) found.push(dialogs[i]!);
        } catch {
          // A DOM without the selector.
        }
      }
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

  /**
   * The open modal dialog that makes the rest of a document inert. With several, the one a hit test at its own middle
   * lands in, since Chromium's keeps to the top one; undefined when that names not one.
   */
  function modalDialog(doc: Document): Element | null | undefined {
    const open = modals(doc);
    return open.length <= 1 ? (open[0] ?? null) : onTopOf(open);
  }

  /** Of several dialogs, the only one a hit test at its own middle lands in; undefined when not one. */
  function onTopOf(list: Element[]): Element | undefined {
    let top: Element | undefined;
    for (const el of list) {
      if (!landsIn(el)) continue;
      if (top !== undefined) return undefined;
      top = el;
    }
    return top;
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

  /** The dialog the list keeps to; null, so the list keeps the page, when several are open and none is known on top. */
  function findModal(): Element | null {
    const dialog = modalDialog(document);
    if (dialog !== null) return dialog ?? null;
    const marked = document.querySelectorAll('[aria-modal="true"]');
    const open: Element[] = [];
    for (let i = 0; i < marked.length; i += 1) {
      const el = marked[i]!;
      const role = firstWord(attr(el, 'role'));
      if ((role === 'dialog' || role === 'alertdialog') && !hiddenByAttr(el) && visible(el) && m.box(el) !== null)
        open.push(el);
    }
    return open.length <= 1 ? (open[0] ?? null) : (onTopOf(open) ?? null);
  }

  function walk(start: number): { walk: Walk; next: number; url: string; title: string } {
    next = Math.max(next, start);
    const view = m.view(document);
    const vw = view.w;
    const vh = view.h;
    const items: WalkItem[] = [];
    const sections: Walk['sections'] = [];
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
      const left = b.left + ctx.dx;
      const top = b.top + ctx.dy;
      if (left < vw && top < vh && left + b.width > 0 && top + b.height > 0) return 'v';
      if (top >= vh || left >= vw) return 'b';
      return 'a';
    }

    function push(item: WalkItem, at: number = items.length): void {
      if (items.length >= caps.itemsMax) {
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

    function control(el: Element, role: string, ctx: Ctx, pos: Pos): WalkItem {
      const name = nameOf(el, role);
      const value = valueOf(el, role);
      return {
        t: 'c',
        ref: assign(el),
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
      if (hit.localName === 'iframe') {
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
    const inView =
      b.left + off.x >= 0 &&
      b.top + off.y >= 0 &&
      b.left + off.x + b.width <= view.w &&
      b.top + off.y + b.height <= view.h;
    if (!inView && !revealed) return { ok: false, error: 'offscreen', target, next };
    const at = middle(el);
    if (at === null) return { ok: false, error: 'hidden', target, next };
    return pointAt(el, target, at.x, at.y);
  }

  /** The middle of the element's part in the view, in the top document's viewport; null when no part is in it. */
  function middle(el: Element): { x: number; y: number } | null {
    const b = m.box(el);
    if (b === null) return null;
    const view = m.view(document);
    const off = frameOffset(el);
    const left = Math.max(0, b.left + off.x);
    const top = Math.max(0, b.top + off.y);
    const right = Math.min(view.w, b.left + off.x + b.width);
    const bottom = Math.min(view.h, b.top + off.y + b.height);
    return right <= left || bottom <= top ? null : { x: (left + right) / 2, y: (top + bottom) / 2 };
  }

  function pointAt(el: Element, target: Target, x: number, y: number, hit = deepHit(x, y)): PointResult {
    if (hit === null) return { ok: false, error: 'hidden', target, next };
    // A control inside the target or its label takes the click as its own: a link in a checkbox's label opens the
    // link. A frame inside them sends it into its own document, maybe another site's.
    const taker = claimOf(el, hit);
    if (taker === true) return { ok: true, x, y, target, next };
    const cover = taker ?? coverOf(hit);
    const by = { ref: assign(cover), ...targetOf(cover) };
    return { ok: false, error: 'covered', by, target, next };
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
    // seen at its host, which holds no capture itself, when that sits in a shadow root. Only the target's own shadow
    // tree is the target; another's may hide a control that took the release.
    const view = el.ownerDocument.defaultView;
    if (view === null) return true;
    const watch = {
      view,
      away: false,
      listener: (event: Event): void => {
        const at = event.target as Element | null;
        if (at === null || at.nodeType !== 1 || claimOf(el, at) !== true) watch.away = true;
        else if (at !== el && !at.hasPointerCapture(MOUSE_POINTER)) watch.away = true;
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
    if (role === null || !EDITABLE_ROLES.has(role)) return 'not-editable';
    if (isDisabled(el) || (el as HTMLInputElement).readOnly === true) return 'disabled';
    const tag = el.localName;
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

  /** Why the field cannot take text once its focus ran, or null: the focus must be on it. */
  function focused(el: Element, ref: number, target: Target): TypeResult | null {
    const why = unusable(el);
    if (why !== null) return refusal(why, target);
    const over = underModal(el, target);
    if (over !== null) return over;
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

  function type(ref: number, value: string, start = 0): TypeResult {
    next = Math.max(next, start);
    typedAs = null;
    const el = find(ref);
    if (el === null) return { ok: false, error: 'gone' };
    const target = targetOf(el);
    const why = unusable(el);
    if (why !== null) return refusal(why, target);
    const over = underModal(el, target);
    if (over !== null) return over;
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
      (el as HTMLElement).focus({ preventScroll: true });
      // The page's focus handlers ran in the call, and can take the field away from the user, or change its type.
      const now = focused(el, ref, target);
      if (now !== null) return now;
      if (!holdsAsGiven(el, value)) return { ok: false, error: 'not-taken', target };
      const proto = tag === 'textarea' ? view.HTMLTextAreaElement.prototype : view.HTMLInputElement.prototype;
      // The prototype's setter, not the element's own: React keeps its own `value` on the element and ignores a set
      // that goes through it.
      if (Object.getOwnPropertyDescriptor(proto, 'value')?.set !== undefined) Reflect.set(proto, 'value', value, el);
      else (el as HTMLInputElement).value = value;
      fire(el, 'input', value);
      fire(el, 'change', null);
      typedAs = { ref, whole: target.whole };
      return { ok: true, picked: null, target };
    }
    if (el.hasAttribute('contenteditable')) {
      (el as HTMLElement).focus({ preventScroll: true });
      const now = focused(el, ref, target);
      if (now !== null) return now;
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
      typedAs = { ref, whole: target.whole };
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

  function keyStill(): 'focused' | 'blurred' | 'moved' {
    const at = keyFocus();
    // The editing host can keep the focus while the page replaces or moves the typed field out of it.
    if (keyNamed === null || at !== keyNamed || (keyTyped !== undefined && !onTyped(at, keyTyped))) return 'moved';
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

  /**
   * One place of the Tab order; `opaque`: it holds a document this world cannot read, where a Tab goes on inside;
   * `hides`: no stop, the place of a closed shadow root `el` may hold, whose stops would come here.
   */
  interface Stop {
    el: HTMLElement;
    at: number;
    opaque: boolean;
    hides?: boolean;
  }

  interface TabWalk {
    from: Element | null;
    /** `from`'s place in flat tree order; -1 when the walk did not meet it. */
    fromAt: number;
    count: number;
    /** The order could not be worked out: too deep or too large. */
    lost: boolean;
  }

  const TAB_KINDS =
    'a[href], area[href], button, input, select, textarea, iframe, summary, [tabindex], [contenteditable]';

  function tabKind(el: Element): boolean {
    try {
      return el.matches(TAB_KINDS);
    } catch {
      return false;
    }
  }

  /** Tab stops at the element itself. */
  function tabStop(el: Element): boolean {
    const tab = (el as HTMLElement).tabIndex;
    return (
      tabKind(el) && tab >= 0 && inputType(el) !== 'hidden' && !isDisabled(el) && visible(el) && m.box(el) !== null
    );
  }

  /**
   * The Tab order of one focus scope (a document, an open shadow root, a slot's elements), from its top nodes: stops
   * with a positive tabindex first, ascending, then the rest in tree order; each nested scope's own order in its
   * owner's place, a shadow root right after its host. Inert, hidden and `display: none` subtrees hold no stop.
   */
  function tabScope(tops: ArrayLike<Node>, walk: TabWalk, depth: number): Stop[] {
    const first: Array<{ tab: number; stops: Stop[] }> = [];
    const rest: Stop[][] = [];
    const add = (tab: number, stops: Stop[]): void => {
      if (stops.length === 0) return;
      if (tab > 0) first.push({ tab, stops });
      else rest.push(stops);
    };
    const visit = (node: Node): void => {
      if (node.nodeType !== 1 || walk.lost) return;
      const el = node as HTMLElement;
      const at = walk.count;
      walk.count += 1;
      if (at > caps.visitMax || depth > 32) walk.lost = true;
      if (el === walk.from) walk.fromAt = at;
      const tag = el.localName;
      if (walk.lost || SKIP_TAGS.has(tag) || el.hasAttribute('inert') || el.hasAttribute('hidden') || !m.shown(el))
        return;
      const owned = el.hasAttribute('tabindex') ? el.tabIndex : 0;
      if (OPAQUE_TAGS.has(tag)) {
        if (el.tabIndex < 0 || !visible(el) || m.box(el) === null) return;
        let doc: Document | null = null;
        try {
          doc = (el as HTMLIFrameElement).contentDocument ?? null;
        } catch {
          doc = null;
        }
        if (doc === null) {
          add(el.tabIndex, [{ el, at, opaque: true }]);
          return;
        }
        const modal = modalDialog(doc);
        // Several dialogs open and none known on top: the order cannot be worked out.
        if (modal === undefined) walk.lost = true;
        const inner = modal ?? doc.documentElement;
        if (inner !== null && !walk.lost) add(el.tabIndex, tabScope([inner], walk, depth + 1));
        return;
      }
      const root = el.shadowRoot;
      if (root !== null) {
        // A host with a negative tabindex keeps its shadow tree out of the order.
        if (owned < 0) return;
        const self: Stop[] = tabStop(el) && root.delegatesFocus !== true ? [{ el, at, opaque: false }] : [];
        add(owned, self.concat(tabScope(root.childNodes, walk, depth + 1)));
        return;
      }
      if (tag === 'slot') {
        if (owned >= 0) add(owned, tabScope(kids(el), walk, depth + 1));
        return;
      }
      const self: Stop[] = tabStop(el) ? [{ el, at, opaque: false }] : [];
      if (owned >= 0 && mayHideRoot(el)) self.push({ el, at, opaque: false, hides: true });
      if (self.length > 0) add(tabStop(el) ? el.tabIndex : owned, self);
      const list = el.childNodes;
      for (let i = 0; i < list.length; i += 1) visit(list[i]!);
    };
    for (let i = 0; i < tops.length; i += 1) visit(tops[i]!);
    first.sort((a, b) => a.tab - b.tab);
    const out: Stop[] = [];
    for (const entry of first) for (const stop of entry.stops) out.push(stop);
    for (const stops of rest) for (const stop of stops) out.push(stop);
    return out;
  }

  /**
   * Where Tab moves the focus from `from` in `order`: null when it holds no stop, undefined when this world cannot
   * work it out. Past the last stop it goes round to the first.
   */
  function stepFrom(order: Stop[], from: Element | null, fromAt: number, back: boolean): Stop | null | undefined {
    if (order.length === 0) return null;
    const wrap = back ? order[order.length - 1]! : order[0]!;
    if (from === null || from === document.body || from === document.documentElement) return wrap;
    const at = order.findIndex((stop) => stop.el === from && stop.hides !== true);
    if (at !== -1) return order[at + (back ? -1 : 1)] ?? wrap;
    const page = from === from.ownerDocument.body || from === from.ownerDocument.documentElement;
    // A frame's document with no focus of its own: Shift+Tab goes to its last stop, which this order does not mark.
    if (fromAt === -1 || (page && back)) return undefined;
    // An element that cannot hold the focus itself stands for a closed shadow root that holds it.
    if (!page && !tabKind(from) && (from as HTMLElement).isContentEditable !== true) return undefined;
    // Focused with no stop of its own (a negative tabindex): the next stop in tree order; going back, a closed shadow
    // root's stops come before its host's own.
    let near: Stop | null = null;
    for (const stop of order) {
      const after = stop.at > fromAt;
      if (after !== back && (near === null || (back ? stop.at >= near.at : stop.at < near.at))) near = stop;
    }
    return near ?? wrap;
  }

  /**
   * Where Tab moves the focus from `from`, as the browser's sequential focus navigation does, through same-origin
   * frames, open shadow roots and slots, and only inside an open modal dialog: `to` null when the page has no stop;
   * undefined when this world cannot work it out, since the focus or the next stop is in a document it cannot read,
   * or the focus is in a shadow root it cannot enter. `passed`: the elements on the way that may hold a closed shadow
   * root, whose stops the browser's own Tab would go to first.
   */
  function nextStop(from: Element | null, back: boolean): { to: HTMLElement | null; passed: Element[] } | undefined {
    if (from !== null && OPAQUE_TAGS.has(from.localName)) return undefined;
    const modal = modalDialog(document);
    if (modal === undefined) return undefined;
    const start = modal ?? document.documentElement;
    if (start === null) return { to: null, passed: [] };
    const walk: TabWalk = { from, fromAt: -1, count: 0, lost: false };
    let order: Stop[];
    try {
      order = tabScope([start], walk, 0);
    } catch (error) {
      if (!(error instanceof RangeError)) throw error;
      return undefined;
    }
    if (walk.lost) return undefined;
    const to = stepFrom(
      order.filter((stop) => stop.hides !== true),
      from,
      walk.fromAt,
      back,
    );
    if (to === undefined || to?.opaque === true) return undefined;
    const passed: Element[] = [];
    let here = stepFrom(order, from, walk.fromAt, back);
    while (here !== null && here !== undefined && here.hides === true && passed.length <= TAB_HOSTS_MAX) {
      passed.push(here.el);
      here = order[order.indexOf(here) + (back ? -1 : 1)] ?? (back ? order[order.length - 1]! : order[0]!);
    }
    // Too many to ask about, or the order with them reaches another stop: the way cannot be told.
    if (passed.length > TAB_HOSTS_MAX || here !== to) return undefined;
    return { to: to === null ? null : to.el, passed };
  }

  /** An element this world sees with no shadow root that may hold a closed one: a name `attachShadow` takes. */
  function mayHideRoot(el: Element | null): el is Element {
    if (el === null || el.shadowRoot !== null) return false;
    const tag = el.localName;
    return SHADOW_HOST_TAGS.has(tag) || tag.includes('-');
  }

  /**
   * A Tab from `from` as {@link nextStop} works it out, with the elements of it that may hold a closed shadow root,
   * where the browser's own Tab would go in: the focus, which stands for one that holds it, those passed on the way,
   * and the next stop.
   */
  function tabPlan(from: Element | null, back: boolean): { to: HTMLElement | null; hosts: Element[] } | undefined {
    const next = nextStop(from, back);
    if (next === undefined) return undefined;
    const hosts: Element[] = [];
    for (const el of [from, ...next.passed, next.to]) if (mayHideRoot(el) && !hosts.includes(el)) hosts.push(el);
    return { to: next.to, hosts };
  }

  /** The elements of the last {@link keyHosts}, which MAIN found to hold no closed shadow root before the key. */
  let keyChecked: Element[] | null = null;

  function keyHosts(name: string): Element[] {
    const active = activeDeep();
    const target = active ?? document.body;
    const hosts = mayHideRoot(target) ? [target] : [];
    if (name === 'Tab' || name === 'Shift+Tab') {
      for (const el of tabPlan(active, name === 'Shift+Tab')?.hosts ?? []) if (!hosts.includes(el)) hosts.push(el);
    }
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

  function pageKey(key: PageKey, typed?: number): { done: 'focus' | 'submit' | 'keys' | 'none' | 'refused' } {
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
    if (key.name === 'Tab' || key.name === 'Shift+Tab') {
      const back = key.name === 'Shift+Tab';
      // Only a plan whose elements MAIN checked for a closed shadow root this world cannot see into.
      const seen = (plan: ReturnType<typeof tabPlan>): plan is NonNullable<typeof plan> =>
        plan !== undefined && plan.hosts.every((el) => checked !== null && checked.includes(el));
      // A Tab whose next stop this world cannot work out goes nowhere: its events alone would move nothing.
      if (!seen(tabPlan(active, back))) return { done: 'refused' };
      // A page that cancels the key down keeps the focus where it is, as a focus trap does.
      const go = target === null || keyEvent(target, 'keydown', key);
      // Asked again: the key down's handlers can move the focus or change the page.
      const plan = go ? tabPlan(activeDeep(), back) : undefined;
      const to = seen(plan) ? plan.to : undefined;
      if (to !== null && to !== undefined) to.focus();
      if (target !== null) keyEvent(activeDeep() ?? target, 'keyup', key);
      return { done: go && to !== undefined ? 'focus' : 'keys' };
    }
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
    'form',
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
   * The page as steps for the Control Panel's Markdown, from the live flat tree as this world sees it: each text node
   * Chromium lays out, the start and end of each {@link READ_TAGS} element, and each HTML `a` with an `href` as this
   * world's `href` getter reads it, the address the tab goes to. An element of {@link READ_SKIP}, or one not shown, is
   * left out with all inside it; so are closed shadow roots, frames, and what a `content-visibility: hidden` part (a
   * closed details past its summary, `hidden=until-found`) skips. The steps are those of the first main part (`main`
   * or `role="main"`), else the first `article`, else the body; one with too little text gives the body's.
   */
  function read(): PageRead {
    const steps: ReadStep[] = [];
    let chars = 0;
    let visits = 0;
    let cut = false;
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

    function readKids(el: Element): ArrayLike<Node> {
      const root = el.shadowRoot;
      if (root !== null) return root.childNodes;
      if (el.localName === 'slot') {
        const assigned = (el as HTMLSlotElement).assignedNodes({ flatten: true });
        if (assigned.length > 0) return assigned;
      }
      return el.childNodes;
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
      if (!open || READ_SKIP.has(tag) || !m.shown(el)) return;
      const style = m.style(el);
      // With no box, its `content-visibility` does nothing: it lays out its children where its parent does.
      const boxless = style.display === 'contents';
      const lays = boxless || style.contentVisibility !== 'hidden';
      // A details lays out its first summary child itself, and the rest in its content part.
      let rest = lays;
      if (tag === 'details' && lays) {
        const part = m.style(el, '::details-content');
        rest = part.display !== 'none' && part.contentVisibility !== 'hidden';
      }
      const block = READ_TAGS.has(tag) ? (tag as ReadTag) : null;
      if (block !== null && !push({ t: 'open', tag: block }, 0)) return;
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
      const list = readKids(el);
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
        else if (node.nodeType === 3 && node.nodeValue !== null && node.nodeValue !== '' && here && m.laid(node)) {
          pushText(node.nodeValue);
        }
      }
      if (part !== null) {
        part.to = steps.length;
        part.whole = !cut;
      }
      if (linked) push({ t: 'unlink' }, 0);
      if (block !== null) push({ t: 'close', tag: block }, 0);
    }

    const start = document.body ?? document.documentElement;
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
