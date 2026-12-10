import { Window } from 'happy-dom';
import { describe, expect, it } from 'vite-plus/test';

import { readAgentTabReply } from '../../dashboard/src/chat/browser-host/reply.js';
import {
  type BrowserKey,
  type PageFacts,
  READ_TAGS,
  type Walk,
  type WalkItem,
} from '../../dashboard/src/chat/browser/main-wire.js';
import { cleanLine } from '../../dashboard/src/chat/browser/result-text.js';
import { stepsText } from '../../dashboard/src/chat/web/html-text.js';
import { PAGE_CAPS } from '../src/main/agent-tabs/driver.js';
import { pageKeyOf, type RealOnlyKey } from '../src/main/agent-tabs/keys.js';
import {
  type Box,
  type Measure,
  type PageAgent,
  type PageCaps,
  pageAgent,
  type PageRead,
} from '../src/main/agent-tabs/page-agent.js';

type PageWindow = globalThis.Window & typeof globalThis;

function parseBox(text: string): Box | null {
  if (text === 'none') return null;
  const [left, top, width, height] = text.split(',').map(Number) as [number, number, number, number];
  return { left, top, width, height };
}

/** Tags Chromium's own style sheet lays out as blocks, beside the READ_TAGS but `br` and `code`. */
const BLOCK_TAGS = new Set(['html', 'body', 'summary', 'fieldset', 'legend', 'nav', 'form', 'footer', 'search']);

/**
 * Layout from attributes: `data-box="left,top,width,height"` (default 10,10,100,20), `data-gone`, `data-cursor`,
 * `data-display` (default as Chromium's own style sheet has it), `data-cv` (its `content-visibility`). The element at a point is `hit`, or the one `at` keeps for that
 * document or shadow root, or what `hitAt` finds there. A pane: `data-clip="left,top,width,height"` (the box it clips
 * what it holds to), `data-position`, `data-holds-fixed`, `data-top` (in the top layer). A text node in `unlaid` gets no layout; a details' content part is laid out only while the
 * details is open, as Chromium's own style sheet does it (probed on Electron 45.5.0).
 */
function defaultDisplay(tag: string): string {
  if (tag === 'td' || tag === 'th') return 'table-cell';
  if (tag === 'br' || tag === 'code') return 'inline';
  return BLOCK_TAGS.has(tag) || (READ_TAGS as readonly string[]).includes(tag) ? 'block' : 'inline';
}

/**
 * The element's white space keeps line breaks, as Chromium computes it: happy-dom inherits `white-space` but gives a
 * `pre` none, and keeps `white-space-collapse` only where it is set.
 */
function keepsBreaks(el: Element): boolean {
  const style = (el.ownerDocument.defaultView as unknown as PageWindow).getComputedStyle(el);
  const collapse = style.getPropertyValue('white-space-collapse');
  if (collapse !== '') return collapse === 'preserve' || collapse === 'preserve-breaks' || collapse === 'break-spaces';
  return ['pre', 'pre-wrap', 'pre-line', 'break-spaces'].includes(style.whiteSpace);
}

function fakeMeasure() {
  const state = {
    hit: null as Element | null,
    /** When set, the element at a point of the top document, as what shows there. */
    hitAt: null as ((x: number, y: number) => Element | null) | null,
    at: new Map<unknown, Element>(),
    /** A document's viewport size, 1000x800 when not set. */
    views: new Map<unknown, { w: number; h: number }>(),
    revealed: [] as Element[],
    /** When set, how a reveal moves the element; else it lands at 10,300. */
    reveal: null as ((el: Element) => void) | null,
    scrollY: 0,
    unlaid: new Set<Node>(),
  };
  const measure: Measure = {
    box: (el) => {
      const box = el.getAttribute('data-box');
      return box === null ? { left: 10, top: 10, width: 100, height: 20 } : parseBox(box);
    },
    view: (doc) => ({ w: 1000, h: 800, ...state.views.get(doc), x: 0, y: state.scrollY }),
    shown: (el) => !el.hasAttribute('data-gone'),
    cursor: (el) => el.getAttribute('data-cursor') ?? 'auto',
    at: (root, x, y) => state.at.get(root) ?? (state.hitAt === null ? state.hit : state.hitAt(x, y)),
    reveal: (el) => {
      state.revealed.push(el);
      if (state.reveal === null) el.setAttribute('data-box', '10,300,100,20');
      else state.reveal(el);
    },
    pane: (el) => {
      const clip = parseBox(el.getAttribute('data-clip') ?? 'none');
      return {
        clip:
          clip === null
            ? null
            : { left: clip.left, top: clip.top, right: clip.left + clip.width, bottom: clip.top + clip.height },
        position: el.getAttribute('data-position') ?? 'static',
        top: el.hasAttribute('data-top'),
      };
    },
    holdsFixed: (el) => el.hasAttribute('data-holds-fixed'),
    scrolls: () => false,
    laid: (text) => !state.unlaid.has(text),
    style: (el, part) =>
      part === undefined
        ? {
            display: el.getAttribute('data-display') ?? defaultDisplay(el.localName),
            contentVisibility: el.getAttribute('data-cv') ?? 'visible',
            breaks: () => keepsBreaks(el),
          }
        : { display: 'block', contentVisibility: el.hasAttribute('open') ? 'visible' : 'hidden', breaks: () => false },
  };
  return { state, measure };
}

function page(html: string, caps: Partial<PageCaps> = {}) {
  const win = new Window({ url: 'https://example.com/' });
  win.document.body.innerHTML = html;
  const { state, measure } = fakeMeasure();
  const agent = pageAgent(win as unknown as PageWindow, { ...PAGE_CAPS, ...caps }, measure);
  const doc = win.document as unknown as Document;
  const q = <T extends Element = HTMLElement>(selector: string): T => doc.querySelector(selector) as unknown as T;
  return { win, doc, agent, state, q };
}

/** A target as the page agent names it; `whole` prints its role and uncut name. */
function shown(role: string, name: string) {
  return { role, name, whole: expect.any(String) };
}

/** A key as MAIN sends it: once Chromium found no closed shadow root on the elements the page agent named for it. */
function mainKey(agent: PageAgent, name: Exclude<BrowserKey, RealOnlyKey>, typed?: number) {
  agent.keyHosts();
  return agent.pageKey(pageKeyOf(name), typed);
}

type Control = Extract<WalkItem, { t: 'c' }>;

function controls(walk: Walk): Control[] {
  return walk.items.filter((item): item is Control => item.t === 'c');
}

/** The role and name the list shows for a ref, as a type carries them from the model. */
function seenOf(walk: Walk, ref: number): { role: string; name: string } {
  const item = controls(walk).find((c) => c.ref === ref);
  if (item === undefined) throw new Error(`e${ref} is not listed`);
  return { role: item.role, name: item.name };
}

function roles(agent: PageAgent): string[] {
  return controls(agent.walk(1).walk).map((c) => `${c.role}:${c.name}`);
}

describe('page agent source', () => {
  it('runs from its own source text, as MAIN sends it', () => {
    const win = new Window({ url: 'https://example.com/' });
    win.document.body.innerHTML = '<button>Go</button>';
    const { measure } = fakeMeasure();
    // oxlint-disable-next-line no-implied-eval -- MAIN sends the source text; this runs it the same way.
    const make = new Function('win', 'caps', 'measure', `return (${pageAgent.toString()})(win, caps, measure);`) as (
      ...args: unknown[]
    ) => PageAgent;
    const agent = make(win, PAGE_CAPS, measure);
    expect(agent.doc).toHaveLength(16);
    for (const ch of agent.doc) expect('0123456789abcdef').toContain(ch);
    expect(roles(agent)).toEqual(['button:Go']);
  });
});

describe('page agent walk', () => {
  it('A-3: cleans a name with the white space the Control Panel cleans, so a name is cut where the list shows it', () => {
    const spaces = '\u0085\u1680\u2000\u2009\u200A\u202F\u205F\u3000';
    const { agent } = page(
      `<button>${spaces}Pay${spaces}now${spaces}</button><button aria-label="${'a\u3000'.repeat(150)}">x</button>`,
    );
    expect(controls(agent.walk(1).walk).map((c) => c.name)).toEqual([
      cleanLine(`${spaces}Pay${spaces}now${spaces}`, 200),
      'a '.repeat(100).trimEnd(),
    ]);
  });

  it('reads roles from tags and from role attributes', () => {
    const { agent } = page(`
      <button>B</button>
      <a href="/x">L</a>
      <a>plain</a>
      <input type="text" aria-label="t">
      <input type="email" aria-label="e">
      <input type="password" aria-label="p">
      <input type="search" aria-label="s">
      <input type="number" aria-label="n">
      <input type="range" aria-label="r">
      <input type="checkbox" aria-label="c">
      <input type="radio" aria-label="o">
      <input type="submit" value="Send">
      <input type="hidden" name="h">
      <textarea aria-label="ta"></textarea>
      <select aria-label="one"><option>A</option></select>
      <select aria-label="many" multiple><option>A</option></select>
      <div contenteditable="true" aria-label="ed"></div>
      <div role="switch" aria-label="sw"></div>
      <div role="tab other">T</div>
      <details><summary>More</summary></details>
    `);
    expect(roles(agent)).toEqual([
      'button:B',
      'link:L',
      'textbox:t',
      'textbox:e',
      'password:p',
      'searchbox:s',
      'spinbutton:n',
      'slider:r',
      'checkbox:c',
      'radio:o',
      'button:Send',
      'textbox:ta',
      'combobox:one',
      'listbox:many',
      'textbox:ed',
      'switch:sw',
      'tab:T',
      'button:More',
    ]);
  });

  it('takes the name from labelledby, aria-label, label, alt, content, title, placeholder, then a button value', () => {
    const { agent } = page(`
      <span id="l1">From id</span>
      <button aria-labelledby="l1" aria-label="aria">content</button>
      <button aria-label="aria">content</button>
      <label for="f1">Label text</label><input id="f1" title="title" placeholder="ph">
      <a href="/i"><img alt="Logo"></a>
      <button title="Only title"></button>
      <input placeholder="Search here">
      <input type="submit">
      <input type="button" value="Press">
      <label>Wrapped <input type="checkbox"></label>
    `);
    expect(roles(agent)).toEqual([
      'button:From id',
      'button:aria',
      'textbox:Label text',
      'link:Logo',
      'button:Only title',
      'textbox:Search here',
      'button:Submit',
      'button:Press',
      'checkbox:Wrapped',
    ]);
  });

  it('lists states in a fixed order, and values', () => {
    const { agent, q } = page(`
      <input type="checkbox" aria-label="a" checked required>
      <input type="checkbox" aria-label="b" id="mixed">
      <button aria-expanded="true" aria-pressed="true">Menu</button>
      <button aria-expanded="false" disabled>Off</button>
      <div role="tab" aria-selected="true">Tab</div>
      <input aria-label="bad" aria-invalid="true" value="x" id="focus">
      <input type="password" aria-label="pw" value="secret">
      <select aria-label="pick">${Array.from({ length: 10 }, (_, i) => `<option>O${i}</option>`).join('')}</select>
    `);
    q<HTMLSelectElement>('select').selectedIndex = 2;
    q<HTMLInputElement>('#mixed').indeterminate = true;
    q<HTMLInputElement>('#focus').focus();
    const list = controls(agent.walk(1).walk);
    expect(list.map((c) => [c.name, c.states])).toEqual([
      ['a', ['checked', 'required']],
      ['b', ['mixed']],
      ['Menu', ['expanded', 'pressed']],
      ['Off', ['collapsed', 'disabled']],
      ['Tab', ['selected']],
      ['bad', ['invalid', 'focused']],
      ['pw', []],
      ['pick', []],
    ]);
    expect(list[5]!.value).toBe('x');
    expect(list[6]!.value).toBe('(hidden)');
    expect(list[7]!.value).toBe('O2');
    expect(list[7]!.options).toEqual(['O0', 'O1', 'O2', 'O3', 'O4', 'O5', 'O6', 'O7']);
    expect(list[7]!.more).toBe(2);
  });

  it('hides a filled password field whatever role the page gives it', () => {
    const { agent, doc } = page(`
      <input type="password" role="textbox" aria-label="as textbox">
      <input type="PASSWORD" role="searchbox" aria-label="as searchbox">
      <input type="password" role="combobox" aria-label="as combobox">
      <input type="password" role="spinbutton" aria-label="as spinbutton">
    `);
    for (const input of doc.querySelectorAll('input')) (input as HTMLInputElement).value = 'hunter2';
    const list = controls(agent.walk(1).walk);
    expect(list.map((c) => [c.name, c.value])).toEqual([
      ['as textbox', '(hidden)'],
      ['as searchbox', '(hidden)'],
      ['as combobox', '(hidden)'],
      ['as spinbutton', '(hidden)'],
    ]);
  });

  it('gives an unnamed control a hint of name, id, type, test id and section, at most 48 characters', () => {
    const { agent } = page(`
      <nav aria-label="Top"><input name="q" id="query" type="text" data-testid="search-box"></nav>
      <button aria-label="Named" name="n"></button>
    `);
    const walk = agent.walk(1).walk;
    const [field, named] = controls(walk);
    expect(field!.hint).toBe('name:q; id:query; type:text; testid:search-box;');
    expect(field!.hint!.length).toBeLessThanOrEqual(48);
    expect(named!.hint).toBeNull();
    expect(walk.sections).toEqual([{ id: 1, role: 'navigation', name: 'Top' }]);
    expect(field!.sec).toBe(1);
  });

  it('lists sections, headings and messages; a region only with a name', () => {
    const { agent } = page(`
      <header><a href="/">Home</a></header>
      <main>
        <h2>Title</h2>
        <div role="heading" aria-level="3">Sub</div>
        <section><button>In plain section</button></section>
        <section aria-label="Named"><button>In named</button></section>
        <article><header>not a banner</header></article>
        <div role="alert">Saved</div>
        <div role="status"></div>
      </main>
    `);
    const walk = agent.walk(1).walk;
    expect(walk.sections).toEqual([
      { id: 1, role: 'banner', name: null },
      { id: 2, role: 'main', name: null },
      { id: 3, role: 'region', name: 'Named' },
    ]);
    const shown = walk.items.map((item) =>
      item.t === 'c'
        ? `c:${item.name}@${item.sec}`
        : item.t === 'h'
          ? `h${item.level}:${item.text}`
          : item.t === 'm'
            ? `m:${item.text}`
            : 'f',
    );
    expect(shown).toEqual(['c:Home@1', 'h2:Title', 'h3:Sub', 'c:In plain section@2', 'c:In named@3', 'm:Saved']);
  });

  it('gives every heading a whole level 1-6, so the Control Panel takes the walk', () => {
    const { agent } = page(`
      <hr role="heading" aria-label="Rule">
      <div role="heading" aria-level="2.5">Half</div>
      <div role="heading" aria-level="0">Zero</div>
      <div role="heading" aria-level="9">Deep</div>
      <select aria-label="Pick"><option>a</option><option selected>b</option></select>
      <input aria-label="Name" required value="x">
      <div role="alert">Saved</div>
    `);
    const walk = agent.walk(1).walk;
    const levels = walk.items.flatMap((item) => (item.t === 'h' ? [`${item.text}:${item.level}`] : []));
    expect(levels).toEqual(['Rule:2', 'Half:2', 'Zero:2', 'Deep:6']);
    const facts = {
      url: 'https://example.com/',
      title: '',
      loading: false,
      newDocument: true,
      urlChanged: false,
      titleChanged: false,
      target: null,
      picked: null,
      pressed: null,
      stayed: false,
      events: [],
    };
    expect(readAgentTabReply({ ok: true, page: facts, walk, read: null, image: null })).not.toBeNull();
  });

  it('cuts a walk past its share of the reply, so the Control Panel takes the largest page facts beside it', () => {
    const options = Array.from(
      { length: 8 },
      (_, i) => `<option${i === 0 ? ' selected' : ''}>${i}${'o'.repeat(199)}</option>`,
    );
    const select = `<select aria-label="${'s'.repeat(200)}">${options.join('')}</select>`;
    const { agent } = page(select.repeat(3_000));
    const walk = agent.walk(1).walk;
    const base = 'https://example.com/?';
    const facts = {
      url: base + 'q'.repeat(2 * 1024 * 1024 - base.length),
      title: 't'.repeat(4_096),
      loading: false,
      newDocument: false,
      urlChanged: false,
      titleChanged: false,
      target: { ref: 1, role: 'combobox', name: 'n'.repeat(200) },
      picked: 'p'.repeat(200),
      pressed: null,
      stayed: false,
      events: Array.from({ length: 8 }, () => ({ kind: 'blocked', url: 'u'.repeat(2_048) })),
    };
    expect(readAgentTabReply({ ok: true, page: facts, walk, read: null, image: null })).not.toBeNull();
    expect(
      readAgentTabReply({ ok: false, code: 'not-clickable', reason: 'r'.repeat(400), page: facts, walk }),
    ).not.toBeNull();
    expect(walk.cut).toBe(true);
    expect(controls(walk).length).toBeGreaterThan(500);
  });

  it('finds clickables by pointer, onclick or tabindex, inner first, never a table cell', () => {
    const { agent } = page(`
      <div data-cursor="pointer" id="card">Card <span data-cursor="pointer">inner text</span></div>
      <div onclick="void 0">Clicky</div>
      <div tabindex="0">Focusable</div>
      <div tabindex="-1">Not focusable</div>
      <table><tr><td data-cursor="pointer">Cell</td></tr></table>
      <div data-cursor="pointer"><button>Real</button></div>
    `);
    expect(roles(agent)).toEqual([
      'clickable:Card inner text',
      'clickable:Clicky',
      'clickable:Focusable',
      'button:Real',
    ]);
  });

  it('places items in view, below or above, and skips hidden ones and ones off the page', () => {
    const { agent, state } = page(`
      <button>Seen</button>
      <button data-box="10,900,100,20">Below</button>
      <button data-box="10,-200,100,20">Above</button>
      <a href="#main" data-box="-9999,-9999,100,20">Skip link</a>
      <button data-box="none">No box</button>
      <button data-box="10,10,1,1">Tiny</button>
      <button data-gone>Invisible</button>
      <button hidden>Hidden</button>
      <div aria-hidden="true"><button>Aria hidden</button></div>
      <div inert><button>Inert</button></div>
    `);
    state.scrollY = 500;
    expect(controls(agent.walk(1).walk).map((c) => `${c.name}:${c.pos}`)).toEqual(['Seen:v', 'Below:b', 'Above:a']);
  });

  it('limits the list to an open modal', () => {
    const { agent } = page(`
      <button>Behind</button>
      <div role="dialog" aria-modal="true" aria-label="Sign in"><button>Close</button><input aria-label="Email"></div>
    `);
    const walk = agent.walk(1).walk;
    expect(walk.modal).toBe('Sign in');
    expect(controls(walk).map((c) => c.name)).toEqual(['Close', 'Email']);
  });

  it('R13 M2: a modal CSS visibility hid is no modal, and the list keeps the page', () => {
    const { agent } = page(`
      <button>Behind</button>
      <div role="dialog" aria-modal="true" aria-label="Sign in" style="visibility: hidden"><button>Close</button></div>
    `);
    const walk = agent.walk(1).walk;
    expect(walk.modal).toBeNull();
    expect(controls(walk).map((c) => c.name)).toContain('Behind');
  });

  it('R29 D-1: a closed drawer kept mounted under an aria-hidden, inert or visibility-hidden wrapper is no modal: the list shows the form, and type and pick work', () => {
    const DRAWER = '<div role="dialog" aria-modal="true" aria-label="Menu"><button>Close</button></div>';
    const FORM =
      '<form><input id="name" aria-label="Name"><select id="size" aria-label="Size"><option>M</option><option>S</option></select></form>';
    const closed: Array<[string, (p: ReturnType<typeof page>) => void]> = [
      [`<div aria-hidden="true">${DRAWER}</div>${FORM}`, () => undefined],
      [`<div inert>${DRAWER}</div>${FORM}`, () => undefined],
      [`<div style="visibility: hidden">${DRAWER}</div>${FORM}`, () => undefined],
      [
        `<div aria-hidden="true"><x-drawer></x-drawer></div>${FORM}`,
        (p) => {
          p.q('x-drawer').attachShadow({ mode: 'open' }).innerHTML = DRAWER;
        },
      ],
      [
        `<x-drawer>${DRAWER}</x-drawer>${FORM}`,
        (p) => {
          const root = p.q('x-drawer').attachShadow({ mode: 'open' });
          root.innerHTML = '<div aria-hidden="true"><slot></slot></div>';
          // As Chromium has it; happy-dom has no `assignedSlot`.
          Object.defineProperty(p.q('[role="dialog"]'), 'assignedSlot', { value: root.querySelector('slot') });
        },
      ],
    ];
    const seen = closed.map(([html, setup]) => {
      const p = page(html);
      setup(p);
      const walk = p.agent.walk(1).walk;
      const name = controls(walk).find((c) => c.name === 'Name');
      const size = controls(walk).find((c) => c.name === 'Size');
      if (name === undefined || size === undefined) return [html, walk.modal, 'not listed'];
      const typedName = p.agent.type(name.ref, 'Ada', 0, { role: name.role, name: name.name });
      const picked = p.agent.type(size.ref, 'S', 0, { role: size.role, name: size.name });
      return [
        html,
        walk.modal,
        typedName.ok ? 'ok' : typedName.error,
        picked.ok ? 'ok' : picked.error,
        p.q<HTMLInputElement>('#name').value,
        p.q<HTMLSelectElement>('#size').value,
      ];
    });
    expect(seen).toEqual(closed.map(([html]) => [html, null, 'ok', 'ok', 'Ada', 'S']));
  });

  it('R29 D-1: a mounted drawer once open keeps the list to itself and blocks the form behind it', () => {
    const p = page(
      '<div id="wrap" aria-hidden="true" inert style="visibility: hidden"><div role="dialog" aria-modal="true" aria-label="Menu"><button>Close</button></div></div><form><input id="name" aria-label="Name"></form>',
    );
    const name = controls(p.agent.walk(1).walk).find((c) => c.name === 'Name')!;
    const wrap = p.q('#wrap');
    wrap.removeAttribute('aria-hidden');
    wrap.removeAttribute('inert');
    wrap.style.removeProperty('visibility');
    expect(p.agent.type(name.ref, 'Ada', 0, { role: name.role, name: name.name })).toEqual({
      ok: false,
      error: 'behind',
    });
    expect(p.q<HTMLInputElement>('#name').value).toBe('');
    const walk = p.agent.walk(1).walk;
    expect([walk.modal, controls(walk).map((c) => c.name)]).toEqual(['Menu', ['Close']]);
  });

  it('keeps refs across walks, never reuses one, and starts at the tab next ref', () => {
    const { agent, doc } = page('<button id="a">A</button><button id="b">B</button>');
    const first = agent.walk(40);
    expect(controls(first.walk).map((c) => c.ref)).toEqual([40, 41]);
    expect(first.next).toBe(42);
    doc.getElementById('b')!.remove();
    const c = doc.createElement('button');
    c.textContent = 'C';
    doc.body.append(c);
    const second = agent.walk(first.next);
    expect(controls(second.walk).map((item) => [item.name, item.ref])).toEqual([
      ['A', 40],
      ['C', 42],
    ]);
    expect(second.next).toBe(43);
    expect(agent.el(41)).toBeNull();
  });

  it('cuts the list at the items cap', () => {
    const { agent } = page('<button>1</button><button>2</button><button>3</button><button>4</button>', { itemsMax: 3 });
    const walk = agent.walk(1).walk;
    expect(walk.cut).toBe(true);
    expect(walk.items).toHaveLength(3);
  });
});

describe('page agent read', () => {
  const NOTES = 'Notes for the trip to the coast. '.repeat(8);
  const FACTS: PageFacts = {
    url: 'https://example.com/',
    title: '',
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

  /** The read's texts and link addresses, each step on its own: `open:p`, `text:…`, `link:…`, `unlink`. */
  function stepsOf(read: PageRead): string[] {
    return read.steps.map((step) => {
      if (step.t === 'text') return `text:${step.s}`;
      if (step.t === 'link') return `link:${step.href}`;
      return step.t === 'unlink' ? 'unlink' : `${step.t}:${step.tag}`;
    });
  }

  it('reads text nodes as the DOM holds them, the READ_TAGS elements, and each HTML link as its href', () => {
    const { agent } = page('<h2>Title</h2><p>a &amp; <b>b</b> <a href="/x?q=1#top">go</a></p>');
    const read = agent.read();
    expect(stepsOf(read)).toEqual([
      'open:h2',
      'text:Title',
      'close:h2',
      'open:p',
      'text:a & ',
      'text:b',
      'text: ',
      'link:https://example.com/x?q=1#top',
      'text:go',
      'unlink',
      'close:p',
    ]);
    expect(read).toMatchObject({ url: 'https://example.com/', cut: false });
    expect(
      readAgentTabReply({ ok: true, page: FACTS, walk: null, read: { steps: read.steps, cut: read.cut }, image: null }),
    ).not.toBeNull();
  });

  it('opens a step for every wire READ_TAGS name and for no other element', () => {
    const { agent, doc } = page('<span>s</span><em>e</em><section-x>c</section-x><mtext>m</mtext>');
    for (const tag of READ_TAGS) doc.body.append(doc.createElement(tag));
    const opened = agent.read().steps.flatMap((step) => (step.t === 'open' ? [step.tag] : []));
    expect(new Set(opened)).toEqual(new Set(READ_TAGS));
  });

  it('reads no script, style, template, noscript, nav, footer, textarea, select, svg or frame text, and no link a script string holds', () => {
    const { agent, doc } = page(
      `<p>${NOTES}</p><script type="text/plain">var a = "<a href='https://evil.example/s'>s</a>";</script><style>p{}</style><template><p>https://evil.example/t</p></template><noscript>https://evil.example/n</noscript><nav>https://evil.example/nav</nav><footer>https://evil.example/f</footer><form><textarea>https://evil.example/ta</textarea><select><option>https://evil.example/opt</option></select></form><svg><a href="https://evil.example/svg"><text>x</text></a></svg><iframe></iframe>`,
    );
    const script = doc.createElement('script');
    script.type = 'text/plain';
    script.textContent = '</script><a href="https://evil.example/end">end</a>';
    doc.body.append(script);
    expect(stepsOf(agent.read()).join(' ')).not.toContain('evil.example');
  });

  it('B-2: reads the text and links inside a form, finds a main inside a form as the part, and still reads no textarea or select text', () => {
    const { agent } = page(
      `<form id="form1"><header>Site name</header><main><h1>Order 42</h1><p>${NOTES}</p><p>Total: <a href="/pay">$12.50</a></p><textarea>https://evil.example/ta</textarea><select><option>https://evil.example/opt</option></select></main></form>`,
    );
    const steps = stepsOf(agent.read());
    expect(steps).toContain('text:Order 42');
    expect(steps).toContain(`text:${NOTES}`);
    expect(steps).toContain('link:https://example.com/pay');
    expect(steps).toContain('text:$12.50');
    expect(steps).not.toContain('text:Site name');
    expect(steps.join(' ')).not.toContain('evil.example');
  });

  it('gives no link for an a of another namespace or one with no href; an empty href goes to the base', () => {
    const { agent, doc } = page(`<p>${NOTES}</p><p id="m"></p><p><a>no href</a></p><p><a href="">empty</a></p>`);
    for (const space of ['http://www.w3.org/1998/Math/MathML', 'http://www.w3.org/2000/svg']) {
      const a = doc.createElementNS(space, 'a');
      a.setAttribute('href', 'https://evil.example/ns');
      a.textContent = 'foreign';
      doc.querySelector('#m')!.append(a);
    }
    const steps = stepsOf(agent.read());
    expect(steps.filter((s) => s.startsWith('link:'))).toEqual(['link:https://example.com/']);
    expect(steps).toContain('text:foreign');
    expect(steps).toContain('text:no href');
  });

  it('leaves out a subtree not shown; the real measure keeps display:contents children', () => {
    const { agent } = page(
      `<p>${NOTES}</p><div data-gone><p>gone https://evil.example/g</p><a href="https://evil.example/a">a</a></div>`,
    );
    expect(stepsOf(agent.read()).join(' ')).not.toContain('evil.example');
    const win = new Window({ url: 'https://example.com/' });
    win.document.body.innerHTML = '<div style="display:contents"><p>kept</p></div><p style="display:none">gone</p>';
    // happy-dom lays out no text for a Range.
    const real = pageAgent(win as unknown as PageWindow, PAGE_CAPS, { laid: () => true }).read();
    expect(stepsOf(real)).toEqual(['open:div', 'open:p', 'text:kept', 'close:p', 'close:div']);
  });

  it('reads an open shadow root and the nodes a slot holds', () => {
    const { agent, doc } = page('<div id="host">light <b>slotted</b></div>');
    const root = doc.querySelector('#host')!.attachShadow({ mode: 'open' });
    root.innerHTML = '<p>in shadow <slot></slot></p>';
    expect(stepsOf(agent.read())).toEqual([
      'open:div',
      'open:p',
      'text:in shadow ',
      'text:light ',
      'text:slotted',
      'close:p',
      'close:div',
    ]);
  });

  it('R19 B-1: reads no light text a closed shadow root has no slot for, and the text it slots in', () => {
    const { agent, doc, state } = page(
      `<p>${NOTES}</p><x-card id="out">See https://evil.example/unslotted now <b data-gone>bold</b></x-card><x-card id="in">Slotted text</x-card>`,
    );
    for (const id of ['out', 'in']) {
      const root = doc.querySelector(`#${id}`)!.attachShadow({ mode: 'closed' });
      root.innerHTML = id === 'in' ? '<p>inner <slot></slot></p>' : '<p>inner</p>';
    }
    // Chromium lays out no light node a closed shadow root has no slot for, and `checkVisibility` says so of an element
    // (`data-gone`) (probed on Electron 45.5.0).
    for (const node of doc.querySelector('#out')!.childNodes) state.unlaid.add(node);
    const steps = stepsOf(agent.read());
    expect(steps.join(' ')).not.toContain('evil.example');
    expect(steps).toContain('text:Slotted text');
  });

  it('R19 B-1: reads the text after the summary of a details only while it is open', () => {
    const { agent, doc } = page(
      `<p>${NOTES}</p><details id="d"><summary>Terms</summary>See https://evil.example/details now<summary>Second</summary></details>`,
    );
    const closed = stepsOf(agent.read());
    expect(closed).toContain('text:Terms');
    expect(closed.join(' ')).not.toContain('evil.example');
    expect(closed).not.toContain('text:Second');
    doc.querySelector('#d')!.setAttribute('open', '');
    const open = stepsOf(agent.read());
    expect(open).toContain('text:See https://evil.example/details now');
    expect(open).toContain('text:Second');
  });

  it('R19 M1: keeps the white space between flex items, which Chromium lays out with no box, so their words do not join', () => {
    const { agent, doc, state } = page(
      `<p>${NOTES}</p><div id="row"><span>Home</span> <a href="/about">About</a></div>`,
    );
    // Probed on Electron 45.5.0: a Range over white space between flex, grid or block items has no client rect.
    state.unlaid.add(doc.querySelector('#row')!.childNodes[1]!);
    const steps = stepsOf(agent.read());
    expect(steps.slice(steps.indexOf('text:Home'))).toEqual([
      'text:Home',
      'text: ',
      'link:https://example.com/about',
      'text:About',
      'unlink',
      'close:div',
    ]);
  });

  it('S-3: reads the items of a flex row apart, as innerText does: a URL and the badge beside it are two lines, Home and About two links', () => {
    // Chromium gives a flex or grid item the computed display `block`.
    const row = (items: string): string => `<p>${NOTES}</p><div data-display="flex">${items}</div>`;
    const docs = page(
      row('<span data-display="block">https://example.com/docs</span><span data-display="block">Beta</span>'),
    );
    expect(stepsText(docs.agent.read().steps).split('\n\n').slice(1)).toEqual(['https://example.com/docs', 'Beta']);
    const links = page(row('<a data-display="block" href="/">Home</a><a data-display="block" href="/about">About</a>'));
    const steps = stepsOf(links.agent.read());
    expect(steps.slice(steps.indexOf('close:p') + 2)).toEqual([
      'open:div',
      'link:https://example.com/',
      'text:Home',
      'unlink',
      'close:div',
      'open:div',
      'link:https://example.com/about',
      'text:About',
      'unlink',
      'close:div',
      'close:div',
    ]);
    expect(stepsText(links.agent.read().steps).split('\n\n').slice(1)).toEqual([
      '[Home](https://example.com/)',
      '[About](https://example.com/about)',
    ]);
  });

  it('W-2: reads two line-clamped spans (display -webkit-box) as two lines; -webkit-inline-box joins them, as innerText does', () => {
    const tail = (display: string): string =>
      stepsText(
        page(
          `<p>${NOTES}</p><a href="/q3"><span data-display="${display}">Quarterly report</span><span data-display="${display}">Revenue grew</span></a>`,
        ).agent.read().steps,
      )
        .split('\n\n')
        .slice(1)
        .join('|');
    // A link label never holds a break: the rest of its text goes plain, as for any block box in it.
    expect(tail('-webkit-box')).toBe('[Quarterly report](https://example.com/q3)|Revenue grew');
    expect(tail('-webkit-box')).toBe(tail('block'));
    expect(tail('-webkit-inline-box')).toBe('[Quarterly reportRevenue grew](https://example.com/q3)');
  });

  it('S-3: keeps a URL split by inline markup whole; an empty block-level box still breaks it, as innerText does', () => {
    const tail = (html: string): string | undefined =>
      stepsText(page(`<p>${NOTES}</p>${html}`).agent.read().steps)
        .split('\n\n')
        .slice(1)
        .join('|');
    expect(tail('<p>See https://example.com/<b>docs</b>/v2 now</p>')).toBe('See https://example.com/docs/v2 now');
    expect(tail('<p>See https://example.com/docs<span data-display="block"></span>Beta</p>')).toBe(
      'See https://example.com/docs|Beta',
    );
    expect(
      tail(
        '<div data-display="table"><span data-display="table-cell">C1</span><span data-display="table-cell">C2</span></div>',
      ),
    ).toBe('C1 | C2 |');
  });

  it('S-3: writes a line break inside a pre between the block-level boxes it holds, and none before the first', () => {
    const { agent } = page(
      `<p>${NOTES}</p><pre><span data-display="block">https://example.com/docs</span><div>Beta</div><span data-display="block">end</span></pre>`,
    );
    const text = stepsText(agent.read().steps);
    expect(text.slice(text.indexOf(NOTES.trim()) + NOTES.trim().length)).toBe(
      '\n\nhttps://example.com/docs\nBeta\nend',
    );
  });

  it('K-1: a skipped nav, footer or iframe laid out as a block keeps the texts on either side apart, as innerText does; one not shown or inline adds no break', () => {
    const tail = (html: string): string | undefined =>
      stepsText(page(`<p>${NOTES}</p>${html}`).agent.read().steps)
        .split('\n\n')
        .slice(1)
        .join('|');
    expect(tail('<div>https://docs.example.org/guide<nav><a href="/home">Home</a></nav>/setup</div>')).toBe(
      'https://docs.example.org/guide|/setup',
    );
    expect(tail('<div>https://docs.example.org/guide<footer>Contact</footer>/setup</div>')).toBe(
      'https://docs.example.org/guide|/setup',
    );
    expect(tail('<div>https://example.com/docs<iframe data-display="block"></iframe>Beta</div>')).toBe(
      'https://example.com/docs|Beta',
    );
    const steps = stepsOf(page(`<p>${NOTES}</p><div>a<nav><a href="/home">Home</a></nav>b</div>`).agent.read());
    expect(steps.slice(steps.indexOf('close:p'))).toEqual([
      'close:p',
      'open:div',
      'text:a',
      'open:div',
      'close:div',
      'text:b',
      'close:div',
    ]);
    expect(tail('<pre>https://example.com/docs<nav>Menu</nav>Beta</pre>')).toBe('https://example.com/docs\nBeta');
    expect(tail('<p>See https://example.com/<svg><text>icon</text></svg>docs now</p>')).toBe(
      'See https://example.com/docs now',
    );
    expect(tail('<div>https://example.com/docs<nav data-gone>Menu</nav>Beta</div>')).toBe(
      'https://example.com/docsBeta',
    );
  });

  it('W-1: a text whose white space keeps line breaks keeps them outside a pre, as innerText does; one in normal white space is one line', () => {
    const tail = (html: string): string | undefined =>
      stepsText(page(`<p>${NOTES}</p>${html}`).agent.read().steps)
        .split('\n\n')
        .slice(1)
        .join('|');
    expect(tail('<div style="white-space: pre-wrap">12:00 start\n12:01 load\n12:02 done</div>')).toBe(
      '12:00 start\n12:01 load\n12:02 done',
    );
    expect(tail('<p style="white-space: pre-line">Hello Ada,\nyour order shipped.\n\nThanks</p>')).toBe(
      'Hello Ada,\nyour order shipped.\nThanks',
    );
    expect(tail('<div style="white-space: break-spaces">a\nb</div>')).toBe('a\nb');
    expect(tail('<div style="white-space-collapse: preserve-breaks">a\nb</div>')).toBe('a\nb');
    expect(tail('<div style="white-space-collapse: preserve">a\n<span>b</span>\n<b>c</b></div>')).toBe('a\nb\nc');
    expect(tail('<p>one\ntwo\nthree</p>')).toBe('one two three');
    expect(tail('<div style="white-space: nowrap">a\nb</div>')).toBe('a b');
    expect(tail('<pre>x\n  y</pre>')).toBe('x\n  y');
    const steps = stepsOf(page(`<p>${NOTES}</p><div style="white-space: pre-wrap">a\nb</div>`).agent.read());
    expect(steps.slice(steps.indexOf('close:p'))).toEqual([
      'close:p',
      'open:div',
      'text:a',
      'open:br',
      'text:b',
      'close:div',
    ]);
  });

  it('reads the first main part, else the first article, else the body; a part with too little text gives the body', () => {
    const body = (part: string): string => `<p>Header ${NOTES}</p>${part}<p>Tail</p>`;
    const texts = (html: string): string[] =>
      page(html)
        .agent.read()
        .steps.flatMap((step) => (step.t === 'text' ? [step.s] : []));
    expect(texts(body(`<main><p>Main ${NOTES}</p></main><main><p>Second</p></main>`))).toEqual([`Main ${NOTES}`]);
    expect(texts(body(`<div role="main"><p>Role ${NOTES}</p></div>`))).toEqual([`Role ${NOTES}`]);
    expect(texts(body(`<div role="main navigation"><p>Not ${NOTES}</p></div>`))).toHaveLength(3);
    expect(texts(body(`<article><p>Art ${NOTES}</p></article>`))).toEqual([`Art ${NOTES}`]);
    expect(texts(body('<main><p>Short</p></main>'))).toEqual([`Header ${NOTES}`, 'Short', 'Tail']);
    expect(texts(body(`<nav><main><p>Nav ${NOTES}</p></main></nav><article><p>Art ${NOTES}</p></article>`))).toEqual([
      `Art ${NOTES}`,
    ]);
  });

  it('C-1: cuts at the steps, characters and visits caps, and when the time runs out; a part read whole is not cut', () => {
    const part = `<main><p>${NOTES}</p></main>${'<p>more</p>'.repeat(600)}`;
    expect(page(part, { readStepsMax: 10 }).agent.read()).toMatchObject({ cut: false });
    expect(page(part, { readStepsMax: 2 }).agent.read()).toMatchObject({ cut: true });
    const long = `<p>${NOTES}</p>${'<p>more</p>'.repeat(600)}`;
    expect(page(long).agent.read()).toMatchObject({ cut: false });
    expect(page(long, { readStepsMax: 10 }).agent.read()).toMatchObject({ cut: true });
    const chars = page('<p>Best deal: https://example.com.au/deal</p>', { readCharsMax: 30 }).agent.read();
    expect(chars).toMatchObject({ cut: true });
    expect(stepsOf(chars)).toEqual(['open:p', 'text:Best deal: https://example.com']);
    expect(page(long, { readVisitMax: 100 }).agent.read()).toMatchObject({ cut: true });
    expect(page(long, { readWalkMs: -1 }).agent.read()).toMatchObject({ cut: true });
    expect(page(`<p>a</p>${'<p>b</p>'.repeat(10)}`, { readWalkMs: -1 }).agent.read()).toMatchObject({ cut: false });
  });

  it('C-1: a link whose address does not fit is no step, and the read is cut there', () => {
    const read = page('<p>See <a href="https://example.com.au/deal">deal</a> now</p>', {
      readCharsMax: 10,
    }).agent.read();
    expect(stepsOf(read)).toEqual(['open:p', 'text:See ']);
    expect(read.cut).toBe(true);
  });
});

describe('page agent point', () => {
  it('R17 M2: two names cut alike past 200 characters keep different prints, and one name keeps its print', () => {
    const long = 'a'.repeat(300);
    const { agent } = page(`<button>${long} one</button><button>${long} two</button><button>${long} one</button>`);
    agent.walk(1);
    const [one, two, again] = [1, 2, 3].map((ref) => {
      const point = agent.point(ref, 4);
      if (!('target' in point)) throw new Error('no target');
      return point.target;
    });
    expect([one!.name, two!.name]).toEqual(['a'.repeat(200), 'a'.repeat(200)]);
    expect(one!.whole).not.toBe(two!.whole);
    expect(again!.whole).toBe(one!.whole);
  });

  it('answers the middle of the target when the point hits it, its child or its label', () => {
    const { agent, q, state } = page('<button><span>Go</span></button><label for="f">Name</label><input id="f">');
    agent.walk(1);
    state.hit = q('span');
    expect(agent.point(1, 3)).toEqual({ ok: true, x: 60, y: 20, target: shown('button', 'Go'), next: 3 });
    state.hit = q('label');
    expect(agent.point(2, 3)).toMatchObject({ ok: true, target: { role: 'textbox', name: 'Name' } });
  });

  it('R29 R-1: ref past the readers: the allocator issues refs past e999999 up to e999999999 and none after it', () => {
    expect(PAGE_CAPS.refMax).toBe(999_999_999);
    const html = '<button>A</button><button>B</button><button>C</button>';
    const near = page(html).agent.walk(999_999);
    expect(controls(near.walk).map((c) => c.ref)).toEqual([999_999, 1_000_000, 1_000_001]);
    expect(near.walk.cut).toBe(false);
    const { agent, q, state } = page(html);
    const last = agent.walk(999_999_998);
    expect(controls(last.walk).map((c) => [c.name, c.ref])).toEqual([
      ['A', 999_999_998],
      ['B', 999_999_999],
    ]);
    expect(last.walk.cut).toBe(true);
    expect(last.next).toBe(1_000_000_000);
    // A cover with no ref to name it: the click is refused, and no ref past the bound goes out.
    state.hit = q('button:nth-of-type(3)');
    expect(agent.point(999_999_998, last.next)).toEqual({
      ok: false,
      error: 'hidden',
      target: shown('button', 'A'),
      next: 1_000_000_000,
    });
  });

  it('names the cover with a new ref', () => {
    const { agent, q, state } = page(
      '<button>Buy</button><div role="dialog" aria-label="Cookies"><button>Accept</button></div>',
    );
    const walked = agent.walk(1);
    state.hit = q('div[role=dialog] button');
    const result = agent.point(1, walked.next);
    expect(result).toMatchObject({ ok: false, error: 'covered', by: { role: 'button', name: 'Accept' } });
    if (!result.ok && result.error === 'covered') {
      expect(result.by.ref).toBe(2);
      expect(result.next).toBe(3);
    }
    state.hit = q('div[role=dialog]');
    const plain = agent.point(1, 3);
    expect(plain).toMatchObject({ ok: false, error: 'covered', by: { role: 'clickable', ref: 3 }, next: 4 });
  });

  it('reports hidden, disabled and gone targets', () => {
    const { agent, q, state, doc } = page('<button>Hide</button><button disabled>Off</button><button>Gone</button>');
    agent.walk(1);
    state.hit = q('button');
    q('button').setAttribute('data-gone', '');
    expect(agent.point(1, 4)).toMatchObject({ ok: false, error: 'hidden', target: { name: 'Hide' } });
    expect(agent.point(2, 4)).toMatchObject({ ok: false, error: 'disabled', target: { name: 'Off' } });
    doc.querySelectorAll('button')[2]!.remove();
    expect(agent.point(3, 4)).toEqual({ ok: false, error: 'gone', next: 4 });
  });

  it('checks a measured point again with no scroll, and names a cover that came in front', () => {
    const { agent, q, state } = page(
      '<button data-box="10,2000,100,20">Go</button><div role="dialog" aria-label="Cookies"><button>Accept</button></div>',
    );
    const walked = agent.walk(1);
    state.hit = q('button');
    expect(agent.hits(1, 60, 20, walked.next)).toEqual({
      ok: true,
      x: 60,
      y: 20,
      target: shown('button', 'Go'),
      next: walked.next,
    });
    expect(state.revealed).toEqual([]);
    state.hit = q('div[role=dialog] button');
    expect(agent.hits(1, 60, 20, walked.next)).toMatchObject({
      ok: false,
      error: 'covered',
      by: { role: 'button', name: 'Accept' },
    });
    q('button').remove();
    expect(agent.hits(1, 60, 20, walked.next)).toMatchObject({ ok: false, error: 'gone' });
  });

  it("names another site's frame or an embed at the point as the cover, even inside the target", () => {
    for (const inner of ['<iframe title="Card"></iframe>', '<embed title="Card">', '<object title="Card"></object>']) {
      const { agent, doc, state } = page(`<div role="button" aria-label="Pay">${inner}</div>`);
      const walked = agent.walk(1);
      const opaque = doc.querySelector('iframe, embed, object')!;
      if (opaque.localName === 'iframe') Object.defineProperty(opaque, 'contentDocument', { value: null });
      state.hit = opaque;
      const blocked = { ok: false, error: 'covered', by: { role: 'clickable', name: 'Card' } };
      expect(agent.point(1, walked.next)).toMatchObject(blocked);
      expect(agent.hits(1, 60, 20, walked.next)).toMatchObject(blocked);
    }
  });

  it("O-1: refuses a click or type on the ref of another site's frame or an embed a covered reason named, as opaque", () => {
    for (const inner of ['<iframe title="Card"></iframe>', '<embed title="Card">', '<object title="Card"></object>']) {
      const { agent, doc, state } = page(`<div role="button" aria-label="Pay">${inner}</div>`);
      const walked = agent.walk(1);
      const opaque = doc.querySelector('iframe, embed, object')!;
      if (opaque.localName === 'iframe') Object.defineProperty(opaque, 'contentDocument', { value: null });
      state.hit = opaque;
      expect(agent.point(1, walked.next)).toMatchObject({ ok: false, error: 'covered', by: { ref: 2 } });
      const refused = { ok: false, error: 'opaque', target: shown('clickable', 'Card') };
      expect([inner, agent.point(2, 3)]).toMatchObject([inner, refused]);
      expect([inner, agent.hits(2, 60, 20, 3)]).toMatchObject([inner, refused]);
      expect([inner, agent.hits(2, 60, 20, 3, opaque as unknown as Node)]).toMatchObject([inner, refused]);
      expect([inner, agent.type(2, 'x', 3, { role: 'clickable', name: 'Card' })]).toMatchObject([inner, refused]);
      expect(doc.activeElement).not.toBe(opaque);
    }
  });

  it('R22 M1: an embed or object the list names as a control is refused as opaque, never hit or typed into', () => {
    for (const html of [
      '<object role="button" aria-label="Play" data="https://video.example/"></object>',
      '<embed tabindex="0" title="Play" src="https://video.example/">',
      '<object role="textbox" aria-label="Play" contenteditable="true"></object>',
    ]) {
      const { agent, doc, state } = page(html);
      const walked = agent.walk(1);
      const listed = controls(walked.walk)[0]!;
      expect([html, listed.ref, listed.name]).toEqual([html, 1, 'Play']);
      const opaque = doc.querySelector('object, embed')!;
      state.hit = opaque;
      const refused = { ok: false, error: 'opaque', target: { role: listed.role, name: 'Play' } };
      expect([html, agent.point(1, walked.next)]).toMatchObject([html, refused]);
      expect([html, agent.hits(1, 60, 20, walked.next, opaque as unknown as Node)]).toMatchObject([html, refused]);
      expect([html, agent.type(1, 'x', walked.next, seenOf(walked.walk, 1))]).toMatchObject([html, refused]);
      expect(doc.activeElement).not.toBe(opaque);
    }
  });

  it('hits a target inside a frame of the same origin it can enter', () => {
    const { agent, q, state } = page('<iframe title="f"></iframe>');
    const inner = new Window({ url: 'https://example.com/inner' });
    inner.document.body.innerHTML = '<button>In</button>';
    Object.defineProperty(q('iframe'), 'contentDocument', { value: inner.document });
    const walked = agent.walk(1);
    expect(controls(walked.walk).map((c) => `${c.ref}:${c.role}:${c.name}`)).toEqual(['1:button:In']);
    state.hit = q('iframe');
    state.at.set(inner.document, inner.document.querySelector('button') as unknown as Element);
    expect(agent.point(1, walked.next)).toMatchObject({ ok: true, target: { role: 'button', name: 'In' } });
  });

  it('F-1: hits a link inside a same-origin frame of a frameset, not the frame; a frame itself is never hit', () => {
    const win = new Window({ url: 'https://example.com/' });
    const doc = win.document as unknown as Document;
    const frameset = doc.createElement('frameset');
    frameset.innerHTML = '<frame title="f"><frame title="ads">';
    doc.documentElement.replaceChild(frameset, doc.body);
    const [own, ads] = Array.from(frameset.querySelectorAll('frame'));
    const inner = new Window({ url: 'https://example.com/inner' });
    inner.document.body.innerHTML = '<a href="/x">Classes</a>';
    const link = inner.document.querySelector('a') as unknown as Element;
    Object.defineProperty(own, 'contentDocument', { value: inner.document });
    Object.defineProperty(ads, 'contentDocument', { value: null });
    const { state, measure } = fakeMeasure();
    const agent = pageAgent(win as unknown as PageWindow, PAGE_CAPS, measure);
    const walked = agent.walk(1);
    expect(controls(walked.walk).map((c) => `${c.ref}:${c.role}:${c.name}`)).toEqual(['1:link:Classes']);
    state.hit = own!;
    state.at.set(inner.document, link);
    const hit = { ok: true, x: 60, y: 20, target: shown('link', 'Classes'), next: walked.next };
    expect(agent.point(1, walked.next)).toEqual(hit);
    expect(agent.hits(1, 60, 20, walked.next)).toEqual(hit);
    expect(agent.hits(1, 60, 20, walked.next, link as unknown as Node)).toEqual(hit);
    state.hit = ads!;
    expect(agent.point(1, walked.next)).toMatchObject({ ok: false, error: 'covered', by: { ref: 2, name: 'ads' } });
    expect(agent.point(2, 3)).toMatchObject({ ok: false, error: 'opaque', target: shown('clickable', 'ads') });
  });

  it('measures a target out of view without scrolling; reveal scrolls it to the middle, where it is measured again', () => {
    const { agent, q, state } = page('<button data-box="10,2000,100,20">Far</button>');
    agent.walk(1);
    state.hit = q('button');
    expect(agent.point(1, 2)).toEqual({
      ok: false,
      error: 'offscreen',
      target: shown('button', 'Far'),
      next: 2,
    });
    expect(state.revealed).toEqual([]);
    agent.reveal(1);
    expect(state.revealed).toEqual([q('button')]);
    expect(agent.point(1, 2, true)).toMatchObject({ ok: true, x: 60, y: 310 });
  });

  it('R13 P-1: a control inside the label at the click point is a cover, never a hit of the label', () => {
    const cases: Array<[string, string]> = [
      ['<a href="/terms">terms</a>', 'link:terms'],
      // happy-dom lists a wrapping label among a button's labels whatever its `for`.
      ['<button type="button" aria-label="terms">terms</button>', 'button:terms'],
      ['<span role="button">terms</span>', 'button:terms'],
      ['<span tabindex="0">terms</span>', 'clickable:terms'],
      ['<input type="date" aria-label="When">', 'clickable:When'],
      ['<span contenteditable="true" aria-label="Note">x</span>', 'textbox:Note'],
    ];
    const got = cases.map(([inner]) => {
      const { agent, q, state } = page(
        `<label for="c">I agree to the ${inner}<b>now</b></label><input type="checkbox" id="c" aria-label="Agree">`,
      );
      const walked = agent.walk(1).walk;
      const box = controls(walked).find((c) => c.role === 'checkbox')!.ref;
      const control = q('label > :first-child');
      state.hit = control;
      const point = agent.point(box, 9);
      const hits = agent.hits(box, 60, 20, 9, control);
      state.hit = q('b');
      const plain = agent.point(box, 9).ok;
      const cover = (r: ReturnType<PageAgent['point']>): string =>
        !r.ok && r.error === 'covered' ? `${r.by.role}:${r.by.name}` : r.ok ? 'ok' : r.error;
      return [inner, cover(point), cover(hits), plain];
    });
    expect(got).toEqual(cases.map(([inner, by]) => [inner, by, by, true]));
  });

  it("R13 M4: a control of its own inside the target is a cover; the target's own shadow tree is the target", () => {
    const { agent, q, state } = page(
      '<div role="tab" aria-label="Doc"><b>Doc</b><button aria-label="Close">x</button></div><div id="h"></div>',
    );
    const host = q('#h');
    host.setAttribute('role', 'button');
    host.setAttribute('aria-label', 'Pay');
    host.innerHTML = '<a href="/terms">terms</a>';
    const root = host.attachShadow({ mode: 'open' });
    root.innerHTML = '<button id="own">Pay now</button><slot></slot>';
    const walked = agent.walk(1).walk;
    const ref = (name: string): number => controls(walked).find((c) => c.name === name)!.ref;
    const hit = (target: string, at: Element): string => {
      state.hit = at;
      const r = agent.point(ref(target), 9);
      return !r.ok && r.error === 'covered' ? `${r.by.role}:${r.by.name}` : r.ok ? 'ok' : r.error;
    };
    expect([
      hit('Doc', q('b')),
      hit('Doc', q('button')),
      hit('Pay', root.querySelector('#own')!),
      hit('Pay', q('a')),
    ]).toEqual(['ok', 'button:Close', 'ok', 'link:terms']);
  });

  it('R12 M2: reveal scrolls nothing for a target that became inert, hidden or disabled since it was measured', () => {
    const cases: Array<[string, (q: (selector: string) => HTMLElement) => void]> = [
      ['inert', (q) => q('#box').setAttribute('inert', '')],
      ['hidden', (q) => q('#box').setAttribute('hidden', '')],
      ['no box', (q) => q('button').setAttribute('data-gone', '')],
      ['disabled', (q) => q('button').setAttribute('disabled', '')],
    ];
    const got = cases.map(([name, change]) => {
      const { agent, q, state } = page('<div id="box"><button data-box="10,2000,100,20">Far</button></div>');
      agent.walk(1);
      change(q);
      return [name, agent.reveal(1), state.revealed.length];
    });
    expect(got).toEqual(cases.map(([name]) => [name, false, 0]));
  });

  it('measures the part in view of a target taller than the view, once it was revealed', () => {
    const { agent, q, state } = page('<div role="button" aria-label="Tall" data-box="10,-100,100,1200"></div>');
    agent.walk(1);
    state.hit = q('div');
    expect(agent.point(1, 2)).toMatchObject({ ok: false, error: 'offscreen' });
    expect(agent.point(1, 2, true)).toMatchObject({ ok: true, x: 60, y: 400 });
    expect(state.revealed).toEqual([]);
  });
});

describe('C-1: a control a scroll pane clips shows only where that pane shows it', () => {
  /**
   * A sidebar 200x300 at the top left of the 1000x800 view, off its middle, clipping what it holds; the hit test finds
   * what the user sees at a point: a control of the sidebar where it shows, else the sidebar, else the main part.
   */
  function sidebar(inner: string, pane = '0,0,200,300') {
    const p = page(
      `<nav id="side" data-box="${pane}" data-clip="${pane}">${inner}</nav><main id="main" data-box="0,0,1000,800"><p>Text</p></main>`,
    );
    const clip = parseBox(pane)!;
    const inside = (b: Box, x: number, y: number): boolean =>
      x >= b.left && x < b.left + b.width && y >= b.top && y < b.top + b.height;
    p.state.hitAt = (x, y) => {
      for (const el of Array.from(p.doc.querySelectorAll('[data-box]'))) {
        if (el.closest('#side') === null) continue;
        const free = el.closest('[data-position=fixed], [data-top]') !== null;
        if (inside(parseBox(el.getAttribute('data-box')!)!, x, y) && (free || inside(clip, x, y)) && el.id !== 'side')
          return el;
      }
      return inside(clip, x, y) ? p.q('#side') : p.q('#main');
    };
    return p;
  }

  /** As MAIN aims a click: measure; when out of view, reveal and measure again. */
  function aim(agent: PageAgent, ref: number, next: number) {
    const first = agent.point(ref, next);
    if (first.ok || first.error !== 'offscreen') return { first, last: first };
    agent.reveal(ref);
    return { first, last: agent.point(ref, next, true) };
  }

  it('C-1: a button below the part of a sidebar in view is listed below; a click reveals it and clicks it there', () => {
    const p = sidebar('<button data-box="10,500,100,20">Save</button>');
    const walked = p.agent.walk(1);
    expect(controls(walked.walk).map((c) => `${c.name}:${c.pos}`)).toEqual(['Save:b']);
    // The sidebar scrolls the button to its middle.
    p.state.reveal = (el) => el.setAttribute('data-box', '10,140,100,20');
    const { first, last } = aim(p.agent, 1, walked.next);
    expect(first).toMatchObject({ ok: false, error: 'offscreen', target: shown('button', 'Save') });
    expect(p.state.revealed).toEqual([p.q('button')]);
    expect(last).toEqual({ ok: true, x: 60, y: 150, target: shown('button', 'Save'), next: walked.next });
    expect(p.agent.hits(1, 60, 150, walked.next)).toMatchObject({ ok: true });
  });

  it('C-1: a button the sidebar clips in part is clicked inside the part shown, with no scroll', () => {
    const p = sidebar('<button data-box="10,290,100,20">Save</button>');
    const walked = p.agent.walk(1);
    expect(controls(walked.walk).map((c) => `${c.name}:${c.pos}`)).toEqual(['Save:v']);
    expect(aim(p.agent, 1, walked.next).last).toEqual({
      ok: true,
      x: 60,
      y: 295,
      target: shown('button', 'Save'),
      next: walked.next,
    });
    expect(p.state.revealed).toEqual([]);
  });

  it('C-1: a button a pane that cannot scroll it into view clips stays hidden after the reveal', () => {
    const p = sidebar('<button data-box="10,500,100,20">Save</button>');
    const walked = p.agent.walk(1);
    p.state.reveal = () => undefined;
    expect(aim(p.agent, 1, walked.next)).toEqual({
      first: { ok: false, error: 'offscreen', target: shown('button', 'Save'), next: walked.next },
      last: { ok: false, error: 'hidden', target: shown('button', 'Save'), next: walked.next },
    });
  });

  it('C-1: the list places a control by the part of a pane in view; what the pane does not hold stays where it is', () => {
    const p = sidebar(
      `<button data-box="10,100,100,20">Above</button>
      <button data-box="10,300,100,20">Shown</button>
      <button data-box="10,600,100,20">Below</button>
      <button data-box="300,300,100,20">Right</button>
      <div data-position="fixed"><button data-box="10,650,100,20">Fixed menu</button></div>
      <button data-position="absolute" data-box="10,700,100,20">Escapes</button>
      <div data-top><button data-box="10,720,100,20">Popover</button></div>
      <div data-holds-fixed><div data-position="fixed"><button data-box="10,740,100,20">Held</button></div></div>
      <div data-position="relative"><button data-position="absolute" data-box="10,760,100,20">Kept</button></div>`,
      '0,200,200,300',
    );
    // The sidebar holds no positioned box, so the absolute button escapes it to the page.
    const walk = p.agent.walk(1).walk;
    expect(controls(walk).map((c) => `${c.name}:${c.pos}`)).toEqual([
      'Above:a',
      'Shown:v',
      'Below:b',
      'Right:b',
      'Fixed menu:v',
      'Escapes:v',
      'Popover:v',
      'Held:b',
      'Kept:b',
    ]);
    expect(aim(p.agent, 5, 10).first).toMatchObject({ ok: true, x: 60, y: 660, target: { name: 'Fixed menu' } });
  });

  it('C-1: the page root and body clip nothing of their own; their overflow is the view', () => {
    const { agent, doc, state } = page('<button data-box="10,500,100,20">Save</button>');
    doc.documentElement.setAttribute('data-clip', '0,-1000,1000,800');
    doc.body.setAttribute('data-clip', '0,-1000,1000,800');
    state.scrollY = 1000;
    state.hit = doc.querySelector('button');
    const walked = agent.walk(1);
    expect(controls(walked.walk).map((c) => `${c.name}:${c.pos}`)).toEqual(['Save:v']);
    expect(agent.point(1, walked.next)).toMatchObject({ ok: true, x: 60, y: 510 });
  });

  it('C-1: a pane in an open shadow root clips what it holds and what a slot puts in it', () => {
    const { agent, doc } = page('<div id="host"><button data-box="10,500,100,20">Slotted</button></div>');
    const root = doc.querySelector('#host')!.attachShadow({ mode: 'open' });
    root.innerHTML =
      '<div data-box="0,0,200,300" data-clip="0,0,200,300"><button data-box="10,400,100,20">Own</button><slot></slot></div>';
    // As Chromium has it; happy-dom has no `assignedSlot`.
    Object.defineProperty(doc.querySelector('#host button')!, 'assignedSlot', { value: root.querySelector('slot') });
    expect(controls(agent.walk(1).walk).map((c) => `${c.name}:${c.pos}`)).toEqual(['Own:b', 'Slotted:b']);
  });

  it('C-1: a same-origin frame clips its document to its own view, and a pane around the frame clips that', () => {
    const { agent, q, state } = page(
      '<iframe title="f" data-box="10,10,300,200"></iframe><div data-clip="0,0,1000,100"><iframe title="g" data-box="10,50,300,200"></iframe></div>',
    );
    const frames = [q('iframe[title=f]'), q('iframe[title=g]')];
    for (const frame of frames) {
      const inner = new Window({ url: 'https://example.com/inner' });
      inner.document.body.innerHTML = ['low:10,250', 'mid:10,100', 'top:10,10']
        .map((spot) => `<button data-box="${spot.split(':')[1]},100,20">${frame.title} ${spot.split(':')[0]}</button>`)
        .join('');
      Object.defineProperty(frame, 'contentDocument', { value: inner.document });
      Object.defineProperty(inner, 'frameElement', { value: frame });
      state.views.set(inner.document, { w: 300, h: 200 });
    }
    expect(controls(agent.walk(1).walk).map((c) => `${c.name}:${c.pos}`)).toEqual([
      'f low:b',
      'f mid:v',
      'f top:v',
      'g low:b',
      'g mid:b',
      'g top:v',
    ]);
  });

  it('C-1: with several modal dialogs open, a field the top dialog body clips in part takes text, hit where it shows', () => {
    const p = page(
      '<button id="page">Page</button><dialog id="b" open data-top aria-label="Second"><button id="ok">OK</button></dialog><dialog id="a" open data-top aria-label="First"><div id="body" data-box="0,100,400,200" data-clip="0,100,400,200"><input id="f" aria-label="Name" data-box="10,290,200,20"></div><button id="go" data-box="10,300,100,20">Go</button></dialog>',
    );
    for (const id of ['#a', '#b']) {
      Object.defineProperty(p.q(id), 'matches', { value: (selector: string) => selector === ':modal' });
    }
    p.state.hitAt = (x, y) => (y >= 300 ? p.q('#go') : y >= 290 && x >= 10 && x < 210 ? p.q('#f') : p.q('#body'));
    const walk = p.agent.walk(1).walk;
    expect(walk.modal).toBe('First');
    const name = controls(walk).find((c) => c.name === 'Name')!;
    const reply = p.agent.type(name.ref, 'Ada', 9, seenOf(walk, name.ref));
    expect([reply.ok ? 'ok' : reply.error, p.q<HTMLInputElement>('#f').value]).toEqual(['ok', 'Ada']);
  });
});

describe('L-2: a scroll pane under a CSS scale clips where the user sees it', () => {
  /**
   * The page's own pane read of a sidebar at the top left, 200x300 inside a 2 px border, under `transform: scale()`:
   * its box shows `scale` times its layout size, and the hit test finds what shows at a point.
   */
  function scaled(scale: number, inner: string) {
    const win = new Window({ url: 'https://example.com/' });
    win.document.body.innerHTML = `<nav id="side" style="overflow-x: auto; overflow-y: auto" data-box="0,0,${204 * scale},${304 * scale}">${inner}</nav><main id="main" data-box="0,0,1000,800"><p>Text</p></main>`;
    const doc = win.document as unknown as Document;
    const side = doc.querySelector('#side')!;
    const layout = {
      offsetWidth: 204,
      offsetHeight: 304,
      clientWidth: 200,
      clientHeight: 300,
      clientLeft: 2,
      clientTop: 2,
    };
    for (const [key, value] of Object.entries(layout)) Object.defineProperty(side, key, { value });
    const rect = { x: 0, y: 0, left: 0, top: 0, width: 204 * scale, height: 304 * scale };
    Object.defineProperty(side, 'getBoundingClientRect', {
      value: () => ({ ...rect, right: rect.width, bottom: rect.height }),
    });
    const { state, measure } = fakeMeasure();
    const own: Partial<Measure> = { ...measure };
    delete own.pane;
    const agent = pageAgent(win as unknown as PageWindow, PAGE_CAPS, own);
    const clip = { left: 2 * scale, top: 2 * scale, right: 202 * scale, bottom: 302 * scale };
    const inside = (b: Box, x: number, y: number): boolean =>
      x >= b.left && x < b.left + b.width && y >= b.top && y < b.top + b.height;
    state.hitAt = (x, y) => {
      const shows = x >= clip.left && x < clip.right && y >= clip.top && y < clip.bottom;
      if (!shows) return doc.querySelector('#main');
      for (const el of Array.from(side.querySelectorAll('[data-box]'))) {
        if (inside(parseBox(el.getAttribute('data-box')!)!, x, y)) return el;
      }
      return side;
    };
    return { agent, state, doc };
  }

  function aim(agent: PageAgent, ref: number, next: number) {
    const first = agent.point(ref, next);
    if (first.ok || first.error !== 'offscreen') return { first, last: first };
    agent.reveal(ref);
    return { first, last: agent.point(ref, next, true) };
  }

  it('L-2: scaled to half, a button past the part shown is listed below, revealed, then clicked where it shows', () => {
    const { agent, state } = scaled(0.5, '<button data-box="10,160,50,10">Save</button>');
    const walked = agent.walk(1);
    expect(controls(walked.walk).map((c) => `${c.name}:${c.pos}`)).toEqual(['Save:b']);
    state.reveal = (el) => el.setAttribute('data-box', '10,70,50,10');
    const { first, last } = aim(agent, 1, walked.next);
    expect(first).toMatchObject({ ok: false, error: 'offscreen' });
    expect(last).toEqual({ ok: true, x: 35, y: 75, target: shown('button', 'Save'), next: walked.next });
    expect(agent.hits(1, 35, 75, walked.next)).toMatchObject({ ok: true });
  });

  it('L-2: scaled to half, a button shown in part is clicked inside the part shown, with no scroll', () => {
    const { agent, state } = scaled(0.5, '<button data-box="10,141,50,20">Save</button>');
    const walked = agent.walk(1);
    expect(controls(walked.walk).map((c) => `${c.name}:${c.pos}`)).toEqual(['Save:v']);
    const { last } = aim(agent, 1, walked.next);
    expect(last).toEqual({ ok: true, x: 35, y: 146, target: shown('button', 'Save'), next: walked.next });
    expect(agent.hits(1, 35, 146, walked.next)).toMatchObject({ ok: true });
    expect(state.revealed).toEqual([]);
  });

  it('L-2: scaled to twice, a button near the bottom of the part shown is listed in view and clicked with no scroll', () => {
    const { agent, state } = scaled(2, '<button data-box="10,560,100,30">Save</button>');
    const walked = agent.walk(1);
    expect(controls(walked.walk).map((c) => `${c.name}:${c.pos}`)).toEqual(['Save:v']);
    state.reveal = () => undefined;
    const { last } = aim(agent, 1, walked.next);
    expect(last).toEqual({ ok: true, x: 60, y: 575, target: shown('button', 'Save'), next: walked.next });
    expect(agent.hits(1, 60, 575, walked.next)).toMatchObject({ ok: true });
    expect(state.revealed).toEqual([]);
  });
});

describe('R18 P-1: the pointer capture a press handler takes', () => {
  type Capturing = { setPointerCapture(id: number): void };

  it('is away from the target only when an element that is neither the target nor a plain part of it holds it', () => {
    const html =
      '<label for="c">Agree <a href="/terms">terms</a></label><input id="c" type="checkbox">' +
      '<button id="pay"><span id="inner">Pay</span></button><div id="other"></div><div id="host"></div>';
    const cases: Array<[string, (q: (selector: string) => HTMLElement) => Capturing | null, string, boolean]> = [
      ['no capture', () => null, 'Pay', false],
      ['the target', (q) => q('#pay') as unknown as Capturing, 'Pay', false],
      ['a part of it', (q) => q('#inner') as unknown as Capturing, 'Pay', false],
      ['its label', (q) => q('label') as unknown as Capturing, 'Agree terms', false],
      ['a link in its label', (q) => q('a') as unknown as Capturing, 'Agree terms', true],
      ['another element', (q) => q('#other') as unknown as Capturing, 'Pay', true],
      [
        'one in an open shadow root',
        (q) => {
          const root = q('#host').attachShadow({ mode: 'open' });
          root.innerHTML = '<span id="deep"></span>';
          return root.querySelector('#deep') as unknown as Capturing;
        },
        'Pay',
        true,
      ],
    ];
    const got = cases.map(([name, taker, target]) => {
      const p = page(html);
      const ref = controls(p.agent.walk(1).walk).find((c) => c.name === target)!.ref;
      taker(p.q)?.setPointerCapture(1);
      return [name, p.agent.capturedAway(ref)];
    });
    expect(got).toEqual(cases.map(([name, , , away]) => [name, away]));
  });

  it('cannot be told for a target that is gone', () => {
    const p = page('<button>Pay</button>');
    p.agent.walk(1);
    p.q('button').remove();
    expect(p.agent.capturedAway(1)).toBe(true);
  });

  it('R18 M2: at the release, a capture handed to an element but the target or a part of it sent the release there', () => {
    const got = (['#inner', '#pay', '#other', '#host'] as const).map((selector) => {
      const p = page(
        '<button id="pay"><span id="inner">Pay</span></button><div id="other"></div><div id="host"></div>',
      );
      p.q('#host').attachShadow({ mode: 'closed' }).innerHTML = '<button>Delete</button>';
      p.agent.walk(1);
      expect(p.agent.capturedAway(1)).toBe(false);
      const event = new p.win.PointerEvent('gotpointercapture', { bubbles: true, composed: true, pointerId: 1 });
      p.q(selector).dispatchEvent(event as unknown as Event);
      const away = p.agent.releasedAway();
      // The read ends the watch: a second read has none, and cannot tell.
      return [selector, away, p.agent.releasedAway()];
    });
    expect(got).toEqual([
      ['#inner', false, true],
      ['#pay', false, true],
      ['#other', true, true],
      ['#host', true, true],
    ]);
  });
});

describe('page agent type', () => {
  it('sets the value with the native setter and fires input and change', () => {
    const { agent, q, win } = page('<input aria-label="Email">');
    const listed = agent.walk(1).walk;
    const input = q<HTMLInputElement>('input');
    let tracked: string | null = null;
    // A framework's own value setter on the element; the native one goes around it, as React expects.
    Object.defineProperty(input, 'value', {
      configurable: true,
      get: () => Object.getOwnPropertyDescriptor(win.HTMLInputElement.prototype, 'value')!.get!.call(input),
      set: (v: string) => {
        tracked = v;
      },
    });
    const seen: string[] = [];
    input.addEventListener('input', (event) => seen.push(`input:${(event as InputEvent).inputType}`));
    input.addEventListener('change', () => seen.push('change'));
    expect(agent.type(1, 'me@example.com', 0, seenOf(listed, 1))).toEqual({
      ok: true,
      picked: null,
      target: shown('textbox', 'Email'),
    });
    expect(input.value).toBe('me@example.com');
    expect(tracked).toBeNull();
    expect(seen).toEqual(['input:insertReplacementText', 'change']);
  });

  it('R18 P-4: refuses a text the field would change or drop, before any focus, input or change event, and keeps its value', () => {
    const cases: Array<[string, string, boolean]> = [
      ['<input id="f" type="number" value="7" aria-label="F">', 'twelve', false],
      ['<input id="f" type="number" value="7" aria-label="F">', '12.5', true],
      ['<input id="f" value="old" aria-label="F">', 'two\nlines', false],
      ['<input id="f" type="email" value="old" aria-label="F">', ' me@example.com ', false],
      ['<input id="f" type="email" value="old" aria-label="F">', 'me@example.com', true],
      ['<textarea id="f" aria-label="F">old</textarea>', 'two\nlines', true],
    ];
    const got = cases.map(([html, text]) => {
      const p = page(html);
      const listed = p.agent.walk(1).walk;
      const field = p.q<HTMLInputElement>('#f');
      const before = field.value;
      const seen: string[] = [];
      for (const type of ['focus', 'input', 'change']) field.addEventListener(type, () => seen.push(type));
      const result = p.agent.type(1, text, 0, seenOf(listed, 1));
      return [html, text, result.ok, result.ok ? seen : [result.error, seen, field.value === before]];
    });
    expect(got).toEqual(
      cases.map(([html, text, takes]) => [
        html,
        text,
        takes,
        takes ? ['focus', 'input', 'change'] : ['not-taken', [], true],
      ]),
    );
  });

  it('R18 M3: refuses a text the field would drop once its own focus handler changed its type, with no input or change event', () => {
    const p = page('<input id="f" aria-label="Amount">');
    const listed = p.agent.walk(1).walk;
    const field = p.q<HTMLInputElement>('#f');
    const seen: string[] = [];
    field.addEventListener('focus', () => {
      seen.push('focus');
      field.type = 'number';
    });
    for (const type of ['input', 'change']) field.addEventListener(type, () => seen.push(type));
    expect(p.agent.type(1, 'twelve', 0, seenOf(listed, 1))).toEqual({
      ok: false,
      error: 'not-taken',
      target: shown('textbox', 'Amount'),
    });
    expect([field.value, seen]).toEqual(['', ['focus']]);
  });

  it('picks a select option by its label, exact first, then by start', () => {
    const { agent, q } = page(
      '<select aria-label="Country"><option>Korea, North</option><option>Korea</option><option>Japan</option></select>',
    );
    const country = seenOf(agent.walk(1).walk, 1);
    const select = q<HTMLSelectElement>('select');
    const changes: string[] = [];
    select.addEventListener('change', () => changes.push(select.value));
    expect(agent.type(1, 'korea', 0, country)).toMatchObject({ ok: true, picked: 'Korea' });
    expect(agent.type(1, 'Jap', 0, country)).toMatchObject({ ok: true, picked: 'Japan' });
    expect(changes).toEqual(['Korea', 'Japan']);
    expect(agent.type(1, 'France', 0, country)).toEqual({
      ok: false,
      error: 'no-option',
      target: shown('combobox', 'Country'),
    });
  });

  it('refuses what is not editable, a disabled field, and a gone ref', () => {
    const { agent, q } = page('<button>Go</button><input aria-label="Off" disabled><input aria-label="Read" readonly>');
    const listed = agent.walk(1).walk;
    expect(agent.type(1, 'x', 0, seenOf(listed, 1))).toEqual({
      ok: false,
      error: 'not-editable',
      target: shown('button', 'Go'),
    });
    expect(agent.type(2, 'x', 0, seenOf(listed, 2))).toMatchObject({ ok: false, error: 'disabled' });
    expect(agent.type(3, 'x', 0, seenOf(listed, 3))).toMatchObject({ ok: false, error: 'disabled' });
    q('button').remove();
    expect(agent.type(1, 'x', 0, seenOf(listed, 1))).toEqual({ ok: false, error: 'gone' });
  });

  it('types into a contenteditable', () => {
    const { agent, q } = page('<div contenteditable="true" aria-label="Body"></div>');
    const listed = agent.walk(1).walk;
    expect(agent.type(1, 'hello', 0, seenOf(listed, 1))).toMatchObject({
      ok: true,
      target: { role: 'textbox', name: 'Body' },
    });
    expect(q('div').textContent).toBe('hello');
  });

  /** A listed field whose writes and events are recorded; `#f` is the field, `#step` its form. */
  function typed(html: string) {
    const p = page(`<form id="step">${html}</form><input id="next" aria-label="Next step">`);
    const listed = p.agent.walk(1).walk;
    const ref = controls(listed)[0]!.ref;
    const field = p.q('#f');
    const seen: string[] = [];
    for (const type of ['focus', 'input', 'change']) field.addEventListener(type, () => seen.push(type));
    const before = field.localName === 'div' ? field.textContent : (field as HTMLInputElement).value;
    const value = (): string | null =>
      field.localName === 'div' ? field.textContent : (field as HTMLInputElement).value;
    return { ...p, ref, item: seenOf(listed, ref), field, seen, unchanged: () => value() === before };
  }

  it('R12 P-2: a listed field that became inert, hidden or not editable before the type gets no text and no event', () => {
    const cases: Array<[string, string, (p: ReturnType<typeof typed>) => void, string]> = [
      ['inert form', '<input id="f" aria-label="Name">', (p) => p.q('#step').setAttribute('inert', ''), 'hidden'],
      ['hidden form', '<input id="f" aria-label="Name">', (p) => p.q('#step').setAttribute('hidden', ''), 'hidden'],
      [
        'no box',
        '<textarea id="f" aria-label="Note"></textarea>',
        (p) => p.field.setAttribute('data-gone', ''),
        'hidden',
      ],
      [
        'inert select',
        '<select id="f" aria-label="Size"><option>M</option><option>S</option></select>',
        (p) => p.q('#step').setAttribute('inert', ''),
        'hidden',
      ],
      [
        'outside a modal dialog',
        '<input id="f" aria-label="Name">',
        (p) => {
          const dialog = p.doc.createElement('dialog');
          dialog.setAttribute('open', '');
          Object.defineProperty(dialog, 'matches', { value: (selector: string) => selector === ':modal' });
          p.doc.body.append(dialog);
        },
        'hidden',
      ],
      [
        'no longer editable',
        '<div id="f" role="textbox" contenteditable="true" aria-label="Body">x</div>',
        (p) => p.field.setAttribute('contenteditable', 'false'),
        'not-editable',
      ],
    ];
    const got = cases.map(([name, html, change]) => {
      const p = typed(html);
      change(p);
      const reply = p.agent.type(p.ref, 'S', 0, p.item);
      return [name, reply.ok ? 'ok' : reply.error, p.seen, p.unchanged()];
    });
    expect(got).toEqual(cases.map(([name, , , error]) => [name, error, [], true]));
  });

  it('R13 M3: a field outside a modal dialog in an open shadow root gets no text, and the list keeps to that dialog', () => {
    const p = typed('<input id="f" aria-label="Name">');
    const host = p.doc.createElement('div');
    p.doc.body.append(host);
    const root = host.attachShadow({ mode: 'open' });
    root.innerHTML = '<dialog open aria-label="Confirm"><button>OK</button></dialog>';
    const dialog = root.querySelector('dialog')!;
    Object.defineProperty(dialog, 'matches', { value: (selector: string) => selector === ':modal' });
    const reply = p.agent.type(p.ref, 'Ada', 0, p.item);
    expect([reply.ok ? 'ok' : reply.error, p.seen, p.unchanged()]).toEqual(['hidden', [], true]);
    const walk = p.agent.walk(1).walk;
    expect([walk.modal, controls(walk).map((c) => c.name)]).toEqual(['Confirm', ['OK']]);
  });

  it('S-1: a field outside an aria-modal dialog in an open shadow root gets no text and no event, and the list keeps to that dialog', () => {
    const p = typed('<input id="f" aria-label="Name">');
    const host = p.doc.createElement('x-dialog');
    host.innerHTML = '<input id="in" aria-label="Code">';
    p.doc.body.append(host);
    const root = host.attachShadow({ mode: 'open' });
    root.innerHTML = '<div role="dialog" aria-modal="true" aria-label="Confirm"><button>OK</button><slot></slot></div>';
    // As Chromium has it; happy-dom has no `assignedSlot`.
    Object.defineProperty(p.q('#in'), 'assignedSlot', { value: root.querySelector('slot') });
    const reply = p.agent.type(p.ref, 'Ada', 0, p.item);
    expect([reply.ok ? 'ok' : reply.error, p.seen, p.unchanged()]).toEqual(['behind', [], true]);
    const walk = p.agent.walk(1).walk;
    expect([walk.modal, controls(walk).map((c) => c.name)]).toEqual(['Confirm', ['OK', 'Code']]);
    const code = controls(walk).find((c) => c.name === 'Code')!;
    expect(p.agent.type(code.ref, '42', 0, { role: code.role, name: code.name })).toMatchObject({ ok: true });
    expect(p.q<HTMLInputElement>('#in').value).toBe('42');
  });

  it('R12 M2: a pick refuses an option the user cannot choose, and picks no other in its place', () => {
    const { agent, q } = page(
      '<select aria-label="Country"><option>Japan</option><option disabled>Korea</option><option>Korea, North</option><optgroup label="Far" disabled><option>Fiji</option></optgroup></select>',
    );
    const country = seenOf(agent.walk(1).walk, 1);
    const select = q<HTMLSelectElement>('select');
    const seen: string[] = [];
    select.addEventListener('input', () => seen.push('input'));
    select.addEventListener('change', () => seen.push('change'));
    expect(agent.type(1, 'Korea', 0, country)).toEqual({
      ok: false,
      error: 'disabled',
      target: shown('combobox', 'Country'),
    });
    expect(agent.type(1, 'Fiji', 0, country)).toMatchObject({ ok: false, error: 'disabled' });
    expect(select.value).toBe('Japan');
    expect(seen).toEqual([]);
    expect(agent.type(1, 'Korea, N', 0, country)).toMatchObject({ ok: true, picked: 'Korea, North' });
  });

  it('L-1: a native select listed as a listbox (multiple, or size over 1) takes a pick by label; a disabled one refuses', () => {
    const { agent, q } = page(
      '<select multiple aria-label="Fruits"><option>Apple</option><option selected>Pear</option><option>Plum</option></select><select size="4" aria-label="Size"><option>Small</option><option>Large</option></select><select multiple disabled aria-label="Off"><option>One</option></select>',
    );
    const walk = agent.walk(1).walk;
    expect(controls(walk).map((c) => `${c.role}:${c.name}`)).toEqual(['listbox:Fruits', 'listbox:Size', 'listbox:Off']);
    const fruits = q<HTMLSelectElement>('select[multiple]');
    const changes: string[] = [];
    fruits.addEventListener('change', () => changes.push('change'));
    expect(agent.type(1, 'plum', 0, seenOf(walk, 1))).toMatchObject({ ok: true, picked: 'Plum' });
    expect(Array.from(fruits.selectedOptions).map((o) => o.text)).toEqual(['Pear', 'Plum']);
    expect(changes).toEqual(['change']);
    expect(agent.type(2, 'Lar', 0, seenOf(walk, 2))).toMatchObject({ ok: true, picked: 'Large' });
    expect(q<HTMLSelectElement>('select[size]').value).toBe('Large');
    expect(agent.type(3, 'One', 0, seenOf(walk, 3))).toEqual({
      ok: false,
      error: 'disabled',
      target: shown('listbox', 'Off'),
    });
    expect(q<HTMLSelectElement>('select[disabled]').selectedIndex).toBe(-1);
  });

  describe('R17 P-2: a pick matches whole option labels, never ones cut for display', () => {
    const long = 'a'.repeat(200);
    function pick() {
      const p = page(
        `<select aria-label="Plan"><option value="none">None</option><option value="one">${long} one</option><option value="two">${long} two</option><option value="x">Other</option><option value="y">Other</option></select>`,
      );
      const plan = seenOf(p.agent.walk(1).walk, 1);
      const select = p.q<HTMLSelectElement>('select');
      const seen: string[] = [];
      select.addEventListener('input', () => seen.push('input'));
      select.addEventListener('change', () => seen.push('change'));
      return { ...p, select, seen, plan };
    }

    it('R17 P-2: cut labels: of two labels that differ only past character 200, the one asked for is selected', () => {
      const { agent, select, seen, plan } = pick();
      expect(agent.type(1, `${long} TWO`, 0, plan)).toMatchObject({ ok: true, picked: long });
      expect(select.value).toBe('two');
      expect(seen).toEqual(['input', 'change']);
    });

    it('R17 P-2: ambiguous: a text that starts more than one option is refused, with nothing selected and no event', () => {
      const { agent, select, seen, plan } = pick();
      expect(agent.type(1, long, 0, plan)).toEqual({
        ok: false,
        error: 'several',
        target: shown('combobox', 'Plan'),
      });
      expect(select.value).toBe('none');
      expect(seen).toEqual([]);
    });

    it('R17 P-2: ambiguous: a text that is the whole label of more than one option is refused, with nothing selected and no event', () => {
      const { agent, select, seen, plan } = pick();
      expect(agent.type(1, 'other', 0, plan)).toMatchObject({ ok: false, error: 'several' });
      expect(select.value).toBe('none');
      expect(seen).toEqual([]);
    });

    it('R17 P-2: an exact label wins over options it only starts, and one the user cannot choose does not count', () => {
      const { agent, select, q, plan } = pick();
      q('option[value="y"]').setAttribute('disabled', '');
      expect(agent.type(1, 'other', 0, plan)).toMatchObject({ ok: true, picked: 'Other' });
      expect(select.value).toBe('x');
    });
  });

  it('R12 P-2: a field its own focus handler makes inert, disabled or read-only gets no text and no event', () => {
    const cases: Array<[string, (p: ReturnType<typeof typed>) => void, string]> = [
      ['inert', (p) => p.q('#step').setAttribute('inert', ''), 'hidden'],
      ['disabled', (p) => p.field.setAttribute('disabled', ''), 'disabled'],
      ['read-only', (p) => p.field.setAttribute('readonly', ''), 'disabled'],
      ['gone', (p) => p.field.remove(), 'gone'],
    ];
    const got = cases.map(([name, change]) => {
      const p = typed('<input id="f" aria-label="Name">');
      p.field.addEventListener('focus', () => change(p));
      const reply = p.agent.type(p.ref, 'Ada', 0, p.item);
      return [name, reply.ok ? 'ok' : reply.error, p.seen, p.unchanged()];
    });
    expect(got).toEqual(cases.map(([name, , error]) => [name, error, ['focus'], true]));
  });

  it('M-1: a field or select outside an aria-modal dialog with no inert, opened before the type or in its focus handler, gets no text and no event; one inside it does', () => {
    const DIALOG =
      '<div role="dialog" aria-modal="true" aria-label="Confirm"><button>OK</button><input id="in" aria-label="Code"></div>';
    const open = (p: ReturnType<typeof typed>): void => p.q('body').insertAdjacentHTML('beforeend', DIALOG);
    const fields = [
      '<input id="f" aria-label="Name">',
      '<select id="f" aria-label="Size"><option>M</option><option>S</option></select>',
      '<div id="f" contenteditable="true" aria-label="Body">x</div>',
    ];
    const before = fields.map((html) => {
      const p = typed(html);
      open(p);
      const reply = p.agent.type(p.ref, 'S', 0, p.item);
      return [html, reply.ok ? 'ok' : reply.error, p.seen, p.unchanged()];
    });
    expect(before).toEqual(fields.map((html) => [html, 'behind', [], true]));

    const during = [fields[0]!, fields[2]!];
    const late = during.map((html) => {
      const p = typed(html);
      p.field.addEventListener('focus', () => open(p));
      const reply = p.agent.type(p.ref, 'Ada', 0, p.item);
      return [html, reply.ok ? 'ok' : reply.error, p.seen, p.unchanged()];
    });
    expect(late).toEqual(during.map((html) => [html, 'behind', ['focus'], true]));

    const p = page(`<input aria-label="Name">${DIALOG}`);
    const code = controls(p.agent.walk(1).walk).find((c) => c.name === 'Code')!;
    expect(p.agent.type(code.ref, '42', 0, { role: code.role, name: code.name })).toMatchObject({ ok: true });
    expect((p.q('#in') as HTMLInputElement).value).toBe('42');
  });

  it('R13 P-2: a field CSS hid with visibility, before the type or in its focus handler, gets no text and no event', () => {
    const hide = (el: HTMLElement, how = 'hidden'): void => el.style.setProperty('visibility', how);
    const before: Array<[string, string, (p: ReturnType<typeof typed>) => void]> = [
      ['field', '<input id="f" aria-label="Name">', (p) => hide(p.field)],
      ['form', '<input id="f" aria-label="Name">', (p) => hide(p.q('#step'))],
      ['collapse', '<textarea id="f" aria-label="Note"></textarea>', (p) => hide(p.field, 'collapse')],
      [
        'select',
        '<select id="f" aria-label="Size"><option>M</option><option>S</option></select>',
        (p) => hide(p.field),
      ],
      ['editing host', '<div id="f" contenteditable="true" aria-label="Body">x</div>', (p) => hide(p.field)],
    ];
    const got = before.map(([name, html, change]) => {
      const p = typed(html);
      change(p);
      const reply = p.agent.type(p.ref, 'S', 0, p.item);
      return [name, reply.ok ? 'ok' : reply.error, p.seen, p.unchanged()];
    });
    expect(got).toEqual(before.map(([name]) => [name, 'hidden', [], true]));

    const during = ['<input id="f" aria-label="Name">', '<div id="f" contenteditable="true" aria-label="Body">x</div>'];
    const late = during.map((html) => {
      const p = typed(html);
      p.field.addEventListener('focus', () => hide(p.q('#step')));
      const reply = p.agent.type(p.ref, 'Ada', 0, p.item);
      return [html, reply.ok ? 'ok' : reply.error, p.seen, p.unchanged()];
    });
    expect(late).toEqual(during.map((html) => [html, 'hidden', ['focus'], true]));
  });

  /** A `<dialog open>` that matches `:modal`, which happy-dom does not know. */
  function modal(el: Element): Element {
    Object.defineProperty(el, 'matches', { value: (selector: string) => selector === ':modal' });
    return el;
  }

  it('R14 P-1: a field of a modal dialog that another modal dialog opened over, earlier in the page, gets no text and no event', () => {
    const p = page(
      '<button>Page</button><dialog id="a" open aria-label="First"><input id="f" aria-label="Name"></dialog>',
    );
    modal(p.q('#a'));
    const listed = p.agent.walk(1).walk;
    const ref = controls(listed).find((c) => c.name === 'Name')!.ref;
    const field = p.q<HTMLInputElement>('#f');
    const seen: string[] = [];
    for (const type of ['focus', 'input', 'change']) field.addEventListener(type, () => seen.push(type));
    const second = p.doc.createElement('dialog');
    second.setAttribute('open', '');
    second.setAttribute('aria-label', 'Second');
    second.innerHTML = '<button>OK</button>';
    p.doc.body.prepend(modal(second));
    // Chromium's hit test keeps to the top layer: the field's point is in the second dialog's backdrop.
    p.state.hit = second;
    const reply = p.agent.type(ref, 'Ada', 0, seenOf(listed, ref));
    expect([reply.ok ? 'ok' : reply.error, seen, field.value]).toEqual(['covered', [], '']);
    expect(reply).toMatchObject({ by: { name: 'Second' } });
    // Where the hit lands in the field, it takes the text.
    p.state.hit = field;
    expect(p.agent.type(ref, 'Ada', 0, seenOf(listed, ref))).toMatchObject({ ok: true });
    expect(field.value).toBe('Ada');
  });

  it('R14 P-1: a field the focus does not reach (inert to the browser, or moved on by the page) gets no text and no event', () => {
    const cases: Array<[string, string, (p: ReturnType<typeof typed>) => void, string[]]> = [
      [
        'focus ignored',
        '<input id="f" aria-label="Name">',
        (p) => Object.defineProperty(p.field, 'focus', { value: () => undefined }),
        [],
      ],
      [
        'focus moved on',
        '<input id="f" aria-label="Name">',
        (p) => p.field.addEventListener('focus', () => p.q('#next').focus()),
        ['focus'],
      ],
      [
        'editing host, focus ignored',
        '<div id="f" contenteditable="true" aria-label="Body">x</div>',
        (p) => Object.defineProperty(p.field, 'focus', { value: () => undefined }),
        [],
      ],
    ];
    const got = cases.map(([name, html, change]) => {
      const p = typed(html);
      change(p);
      const reply = p.agent.type(p.ref, 'Ada', 0, p.item);
      return [name, reply.ok ? 'ok' : reply.error, p.seen, p.unchanged()];
    });
    expect(got).toEqual(cases.map(([name, , , seen]) => [name, 'hidden', seen, true]));
  });
});

describe('page agent key target', () => {
  /** A focused field in a frame document whose window has `origin`; the top window has https://example.com. */
  function framed(origin: string) {
    const p = page('<iframe title="f"></iframe>');
    Object.defineProperty(p.win, 'origin', { value: 'https://example.com' });
    const inner = new Window({ url: 'https://example.com/inner' });
    inner.document.body.innerHTML = '<input id="in">';
    Object.defineProperty(inner, 'origin', { value: origin });
    const frame = p.q<HTMLIFrameElement>('iframe');
    Object.defineProperty(frame, 'contentDocument', { value: inner.document });
    (inner.document.querySelector('#in') as unknown as HTMLElement).focus();
    frame.focus();
    return { ...p, field: inner.document.querySelector('#in') as unknown as Element };
  }

  it('names the focused field of the page, through an open shadow root', () => {
    const { agent, q } = page('<input id="a"><div id="h"></div>');
    q('#a').focus();
    expect(agent.keyTarget()).toBe(q('#a'));
    const root = q('#h').attachShadow({ mode: 'open' });
    root.innerHTML = '<input id="s">';
    (root.querySelector('#s') as HTMLElement).focus();
    expect(agent.keyTarget()).toBe(root.querySelector('#s'));
  });

  it('names none when the focus is in a frame or an embed it cannot read', () => {
    const { agent, q } = page('<iframe title="x"></iframe><embed tabindex="0" type="application/pdf">');
    q('iframe').focus();
    expect(agent.keyTarget()).toBeNull();
    q('embed').focus();
    expect(agent.keyTarget()).toBeNull();
  });

  it('follows a frame of the same origin, and names none in a frame of another origin', () => {
    const same = framed('https://example.com');
    expect(same.agent.keyTarget()).toBe(same.field);
    const other = framed('https://other.example');
    expect(other.agent.keyTarget()).toBeNull();
  });

  it('says the focus is still where it named it, and not once it moved to another field or another site', () => {
    const { agent, q } = page('<input id="a"><input id="b"><iframe title="x"></iframe>');
    expect(agent.keyStill()).toBe('moved');
    q('#a').focus();
    expect(agent.keyTarget()).toBe(q('#a'));
    expect(agent.keyStill()).toBe('focused');
    q('#b').focus();
    expect(agent.keyStill()).toBe('moved');
    q('#a').focus();
    expect(agent.keyStill()).toBe('focused');
    q('iframe').focus();
    expect(agent.keyStill()).toBe('moved');
    expect(agent.keyTarget()).toBeNull();
    expect(agent.keyStill()).toBe('moved');
  });

  it('R8 P-1: says blurred when the document lost the focus and kept its active element', () => {
    const { agent, win, q } = page('<input id="a">');
    let owns = true;
    (win.document as unknown as { hasFocus(): boolean }).hasFocus = () => owns;
    q('#a').focus();
    expect(agent.keyTarget()).toBe(q('#a'));
    owns = false;
    expect(agent.keyStill()).toBe('blurred');
    owns = true;
    expect(agent.keyStill()).toBe('focused');
  });

  it('says the focus is not still in a frame whose page moved to another site', () => {
    const { agent, win, q } = page('<iframe title="f"></iframe>');
    Object.defineProperty(win, 'origin', { value: 'https://example.com' });
    const inner = new Window({ url: 'https://example.com/inner' });
    inner.document.body.innerHTML = '<input id="in">';
    let origin = 'https://example.com';
    Object.defineProperty(inner, 'origin', { get: () => origin });
    Object.defineProperty(q('iframe'), 'contentDocument', { value: inner.document });
    (inner.document.querySelector('#in') as unknown as HTMLElement).focus();
    q('iframe').focus();
    expect(agent.keyTarget()).toBe(inner.document.querySelector('#in') as unknown as Element);
    expect(agent.keyStill()).toBe('focused');
    origin = 'https://other.example';
    expect(agent.keyStill()).toBe('moved');
  });
});

describe('page agent keys', () => {
  it('submits the form on Enter in a text field', () => {
    const { agent, q } = page('<form><input id="q"><button>Search</button></form>');
    let submitted = 0;
    q('form').addEventListener('submit', (event) => {
      event.preventDefault();
      submitted += 1;
    });
    q('#q').focus();
    expect(mainKey(agent, 'Enter')).toEqual({ done: 'submit' });
    expect(submitted).toBe(1);
  });

  /** A page whose form's submits are recorded with their submitter, and go nowhere. */
  function form(html: string) {
    const p = page(html);
    const submits: Array<Element | null> = [];
    p.q('form').addEventListener('submit', (event) => {
      event.preventDefault();
      const submitter = (event as SubmitEvent).submitter;
      submits.push(submitter === (p.q('form') as unknown as HTMLElement) ? null : submitter);
    });
    return { ...p, submits };
  }

  it("P-4: Enter in a field submits through the form's default button, so its formaction is the endpoint", () => {
    const { agent, q, submits } = form(
      '<form action="/publish" method="post"><input id="q"><button id="preview" formaction="/preview">Preview</button><button id="publish">Publish</button></form>',
    );
    const clicked: string[] = [];
    q('#preview').addEventListener('click', () => clicked.push('preview'));
    q('#q').focus();
    expect(mainKey(agent, 'Enter')).toEqual({ done: 'submit' });
    expect(submits).toEqual([q('#preview')]);
    expect(clicked).toEqual(['preview']);
    expect((submits[0] as HTMLButtonElement).formAction).toBe('https://example.com/preview');
  });

  it("P-4: Enter in a field submits nothing when the form's default button is disabled", () => {
    const { agent, q, submits } = form(
      '<form><input id="q"><button disabled>Send</button><button>Other</button></form>',
    );
    q('#q').focus();
    expect(mainKey(agent, 'Enter')).toEqual({ done: 'none' });
    expect(submits).toEqual([]);
  });

  it('P-4: Enter is refused in a form with two text fields and no submit button, and submits a form with one', () => {
    const two = form(
      '<form><input id="user"><input id="pass" type="password"><button type="button">Go</button></form>',
    );
    two.q('#user').focus();
    expect(mainKey(two.agent, 'Enter')).toEqual({ done: 'refused' });
    expect(two.submits).toEqual([]);
    const one = form(
      '<form><input id="q" type="search"><input type="checkbox"><button type="reset">Clear</button></form>',
    );
    one.q('#q').focus();
    expect(mainKey(one.agent, 'Enter')).toEqual({ done: 'submit' });
    expect(one.submits).toEqual([null]);
  });

  it('P-4: the default button is the first submit button the form owns, one outside it by its form attribute included', () => {
    const { agent, q, submits } = form(
      '<button form="f" id="outside">Outside</button><form id="f"><input id="q"><button id="inside">Inside</button></form>',
    );
    q('#q').focus();
    expect(mainKey(agent, 'Enter')).toEqual({ done: 'submit' });
    expect(submits).toEqual([q('#outside')]);
  });

  /** A form page whose field's key events and default button's clicks are recorded in order. */
  function keyed(html: string) {
    const p = form(html);
    const seen: string[] = [];
    const field = p.q('#q');
    field.addEventListener('keydown', (event) => seen.push(`down:${(event as KeyboardEvent).code}`));
    field.addEventListener('keyup', (event) => seen.push(`up:${(event as KeyboardEvent).code}`));
    p.q('form').addEventListener('click', () => seen.push('click'));
    field.focus();
    return { ...p, seen };
  }

  it('S2-2: Enter in a field submits nothing when the page cancels its key down, as a real Enter', () => {
    const { agent, q, submits, seen } = keyed('<form><input id="q"><button>Search</button></form>');
    q('#q').addEventListener('keydown', (event) => {
      if ((event as KeyboardEvent).key === 'Enter') event.preventDefault();
    });
    expect(mainKey(agent, 'Enter')).toEqual({ done: 'keys' });
    expect(submits).toEqual([]);
    expect(seen).toEqual(['down:Enter', 'up:Enter']);
  });

  it('S2-2: Enter in a field sends its key down first, then submits as before, then its key up', () => {
    const { agent, q, submits, seen } = keyed('<form><input id="q"><button id="go">Search</button></form>');
    expect(mainKey(agent, 'Enter')).toEqual({ done: 'submit' });
    expect(submits).toEqual([q('#go')]);
    expect(seen).toEqual(['down:Enter', 'click', 'up:Enter']);
    const refused = keyed('<form><input id="q"><input id="other"></form>');
    expect(mainKey(refused.agent, 'Enter')).toEqual({ done: 'refused' });
    expect(refused.seen).toEqual([]);
  });

  /** Two forms whose submits are recorded by form id with their submitter id, and go nowhere; `#q` has the focus. */
  function twoForms(onKeyDown: (q: (selector: string) => HTMLElement) => void) {
    const p = page(
      '<form id="a"><input id="q"><button id="go">Search</button></form><form id="b"><input id="other"><button id="b-go">Delete</button></form>',
    );
    const submits: string[] = [];
    for (const id of ['#a', '#b']) {
      p.q(id).addEventListener('submit', (event) => {
        event.preventDefault();
        const submitter = (event as SubmitEvent).submitter as HTMLElement | null;
        submits.push(`${id}:${submitter === null || submitter.localName === 'form' ? 'none' : `#${submitter.id}`}`);
      });
    }
    p.q('#q').addEventListener('keydown', () => onKeyDown(p.q));
    p.q('#q').focus();
    return { ...p, submits };
  }

  it("P-2: Enter does not submit another form when the page's key down moves the default button to it", () => {
    const { agent, submits } = twoForms((q) => q('#b').prepend(q('#go')));
    expect(mainKey(agent, 'Enter')).toEqual({ done: 'submit' });
    expect(submits).toEqual(['#a:none']);
  });

  it("P-2: Enter is refused when the page's key down moves the field to another form or out of the page", () => {
    const moved = twoForms((q) => q('#b').append(q('#q')));
    expect(mainKey(moved.agent, 'Enter')).toEqual({ done: 'refused' });
    expect(moved.submits).toEqual([]);
    const gone = twoForms((q) => q('#q').remove());
    expect(mainKey(gone.agent, 'Enter')).toEqual({ done: 'refused' });
    expect(gone.submits).toEqual([]);
  });

  it('P-1: a key after a type goes to the field typed into or its editing host, and is refused once the focus left it', () => {
    const { agent, q, submits } = form(
      '<form><input id="q" aria-label="Search"><button>Go</button></form><input id="other" aria-label="Other"><div contenteditable="true" id="host"><p contenteditable="true" id="inner">x</p></div>',
    );
    const ref = (name: string): number => controls(agent.walk(1).walk).find((c) => c.name === name)!.ref;
    const search = ref('Search');
    expect(agent.type(search, 'cats', 0, { role: 'textbox', name: 'Search' })).toMatchObject({ ok: true });
    expect(agent.keyTarget(search)).toBe(q('#q'));
    q('#other').focus();
    expect(agent.keyTarget(search)).toBeNull();
    expect(agent.keyTarget()).toBe(q('#other'));
    expect(mainKey(agent, 'Enter', search)).toEqual({ done: 'refused' });
    expect(submits).toEqual([]);
    q('#q').focus();
    expect(mainKey(agent, 'Enter', search)).toEqual({ done: 'submit' });
    q('#inner').setAttribute('aria-label', 'Inner');
    q('#inner').setAttribute('role', 'textbox');
    const inner = ref('Inner');
    expect(agent.type(inner, 'y', 0, { role: 'textbox', name: 'Inner' })).toMatchObject({ ok: true });
    q('#host').focus();
    expect(agent.keyTarget(inner)).toBe(q('#host'));
  });

  it('R17 M1: a key after a type goes only to the field it typed into by role and whole name, and to no other ref', () => {
    const { agent, q, submits } = form(
      '<form><input id="q" aria-label="Search"><input id="r" aria-label="Name"><button>Go</button></form>',
    );
    const ref = (name: string): number => controls(agent.walk(1).walk).find((c) => c.name === name)!.ref;
    const search = ref('Search');
    const name = ref('Name');
    expect(agent.type(search, 'cats', 0, { role: 'textbox', name: 'Search' })).toMatchObject({ ok: true });
    q('#q').setAttribute('aria-label', 'Search all');
    expect(agent.keyTarget(search)).toBeNull();
    expect(mainKey(agent, 'Enter', search)).toEqual({ done: 'refused' });
    q('#q').setAttribute('aria-label', 'Search');
    expect(agent.keyTarget(search)).toBe(q('#q'));
    expect(agent.keyStill()).toBe('focused');
    // The focus stays on it, so a key up MAIN holds there is not one Tab moved elsewhere.
    q('#q').setAttribute('role', 'combobox');
    expect(agent.keyStill()).toBe('changed');
    q('#q').removeAttribute('role');
    // A ref the last type did not write into takes no key of a type.
    q('#r').focus();
    expect(agent.keyTarget(name)).toBeNull();
    expect(submits).toEqual([]);
  });

  it('sends key events to the focused element, and Enter clicks a focused button', () => {
    const { agent, q } = page('<button>Go</button>');
    const seen: string[] = [];
    const button = q('button');
    button.addEventListener('keydown', (event) => seen.push(`down:${(event as KeyboardEvent).key}`));
    button.addEventListener('keyup', (event) => seen.push(`up:${(event as KeyboardEvent).key}`));
    button.addEventListener('click', () => seen.push('click'));
    button.focus();
    expect(mainKey(agent, 'Enter')).toEqual({ done: 'keys' });
    expect(seen).toEqual(['down:Enter', 'click', 'up:Enter']);
  });

  it('R11 P-1: Enter clicks a link at its key down and a button at its key press, before the key up (probed on Electron 45.5.0)', () => {
    const cases: Array<[string, 'Enter' | 'Space', string[]]> = [
      ['<a id="t" href="/x">a</a>', 'Enter', ['keydown', 'click', 'keyup']],
      ['<button id="t">b</button>', 'Enter', ['keydown', 'keypress', 'click', 'keyup']],
      ['<input id="t" type="button" value="b">', 'Enter', ['keydown', 'keypress', 'click', 'keyup']],
      ['<details><summary id="t">s</summary>x</details>', 'Enter', ['keydown', 'keypress', 'click', 'keyup']],
      ['<button id="t">b</button>', 'Space', ['keydown', 'keypress', 'keyup', 'click']],
    ];
    const got = cases.map(([html, key]) => {
      const p = clicks(html);
      const seen: string[] = [];
      for (const type of ['keydown', 'keypress', 'keyup', 'click']) p.el.addEventListener(type, () => seen.push(type));
      mainKey(p.agent, key);
      return [html, key, seen];
    });
    expect(got).toEqual(cases);
  });

  it("R11 P-1: a key up that changes a focused button's formaction does not change where its Enter submits (probed on Electron 45.5.0)", () => {
    const { agent, q } = page(
      '<form action="/x"><button id="pub" formaction="/preview">Publish</button></form><a id="link" href="#one">a</a>',
    );
    const sent: string[] = [];
    q('form').addEventListener('submit', (event) => {
      event.preventDefault();
      sent.push(new URL(((event as SubmitEvent).submitter as HTMLButtonElement).formAction).pathname);
    });
    q('#pub').addEventListener('keyup', () => q('#pub').setAttribute('formaction', '/publish'));
    q('#pub').focus();
    mainKey(agent, 'Enter');
    expect(sent).toEqual(['/preview']);
    q('#link').addEventListener('click', (event) => {
      event.preventDefault();
      sent.push(q('#link').getAttribute('href') ?? '');
    });
    q('#link').addEventListener('keyup', () => q('#link').setAttribute('href', '#two'));
    q('#link').focus();
    mainKey(agent, 'Enter');
    expect(sent).toEqual(['/preview', '#one']);
  });

  /** One element whose clicks are counted; it has the focus. */
  function clicks(html: string) {
    const p = page(html);
    const el = p.q('#t');
    let count = 0;
    el.addEventListener('click', (event) => {
      count += 1;
      event.preventDefault();
    });
    el.focus();
    return { ...p, el, clicks: () => count };
  }

  it('R10 P-1: Enter on a custom role=button that clicks itself on its key down runs its click once, as a real Enter', () => {
    const { agent, el, clicks: count } = clicks('<div id="t" role="button" tabindex="0">Send</div>');
    el.addEventListener('keydown', (event) => {
      if ((event as KeyboardEvent).key === 'Enter') el.click();
    });
    expect(mainKey(agent, 'Enter')).toEqual({ done: 'keys' });
    expect(count()).toBe(1);
  });

  it('R10 P-1: a key clicks only what HTML activates on it, never by role (probed on Electron 45.5.0)', () => {
    const cases: Array<[string, 'Enter' | 'Space', number]> = [
      ['<div id="t" role="button" tabindex="0">b</div>', 'Enter', 0],
      ['<div id="t" role="button" tabindex="0">b</div>', 'Space', 0],
      ['<div id="t" role="link" tabindex="0">l</div>', 'Enter', 0],
      ['<div id="t" role="checkbox" tabindex="0">c</div>', 'Space', 0],
      ['<a id="t" href="/x" role="button">a</a>', 'Space', 0],
      ['<a id="t" href="/x" contenteditable="true">a</a>', 'Enter', 0],
      ['<a id="t" href="/x" role="button">a</a>', 'Enter', 1],
      ['<a id="t" href="/x">a</a>', 'Enter', 1],
      ['<button id="t">b</button>', 'Enter', 1],
      ['<button id="t">b</button>', 'Space', 1],
      ['<input id="t" type="button" value="b">', 'Enter', 1],
      ['<input id="t" type="checkbox">', 'Space', 1],
      ['<input id="t" type="checkbox">', 'Enter', 0],
      ['<input id="t" type="radio">', 'Space', 1],
      ['<details><summary id="t">s</summary>x</details>', 'Enter', 1],
      ['<details><summary id="t">s</summary>x</details>', 'Space', 1],
    ];
    const got = cases.map(([html, key]) => {
      const p = clicks(html);
      mainKey(p.agent, key);
      return [html, key, p.clicks()];
    });
    expect(got).toEqual(cases);
  });

  /** `scrolled()`: the page scrolls the fallback made, as `by` or `to` with their top. */
  function scrolls(p: ReturnType<typeof page>) {
    const seen: string[] = [];
    const w = p.win as unknown as { scrollBy(o: ScrollToOptions): void; scrollTo(o: ScrollToOptions): void };
    w.scrollBy = (o) => seen.push(`by:${Math.sign(o.top ?? 0)}`);
    w.scrollTo = (o) => seen.push(`to:${o.top}`);
    return () => seen;
  }

  it('R10 M2: a cancelled key press keeps a button and a form from Enter, as a real Enter (probed on Electron 45.5.0)', () => {
    const button = clicks('<button id="t">Send</button>');
    button.el.addEventListener('keypress', (event) => event.preventDefault());
    mainKey(button.agent, 'Enter');
    expect(button.clicks()).toBe(0);
    const { agent, q, submits } = form('<form><input id="q"><button>Search</button></form>');
    q('#q').addEventListener('keypress', (event) => {
      if ((event as KeyboardEvent).key === 'Enter') event.preventDefault();
    });
    q('#q').focus();
    expect(mainKey(agent, 'Enter')).toEqual({ done: 'keys' });
    expect(submits).toEqual([]);
  });

  it('R10 M2: a cancelled key press does not keep a button from Space, which clicks at its key up (probed on Electron 45.5.0)', () => {
    const button = clicks('<button id="t">Send</button>');
    const scrolled = scrolls(button);
    button.el.addEventListener('keypress', (event) => event.preventDefault());
    mainKey(button.agent, 'Space');
    expect(button.clicks()).toBe(1);
    expect(scrolled()).toEqual([]);
  });

  it('R10 M2: a cancelled key up keeps a button from Space, and scrolls nothing (probed on Electron 45.5.0)', () => {
    const button = clicks('<button id="t">Send</button>');
    const scrolled = scrolls(button);
    button.el.addEventListener('keyup', (event) => event.preventDefault());
    mainKey(button.agent, 'Space');
    expect(button.clicks()).toBe(0);
    expect(scrolled()).toEqual([]);
  });

  it('R10 M2: Space scrolls the page from a custom control but not from a date, time or file field; PageDown and End not from a range (probed on Electron 45.5.0)', () => {
    const cases: Array<[string, 'Space' | 'PageDown' | 'End', string[]]> = [
      ['<div id="t" role="button" tabindex="0">b</div>', 'Space', ['by:1']],
      ['<a id="t" href="/x">a</a>', 'Space', ['by:1']],
      ['<input id="t" type="date">', 'Space', []],
      ['<input id="t" type="time">', 'Space', []],
      ['<input id="t" type="file">', 'Space', []],
      ['<input id="t" type="range">', 'PageDown', []],
      ['<input id="t" type="range">', 'End', []],
      ['<input id="t" type="date">', 'PageDown', ['by:1']],
      ['<button id="t">b</button>', 'PageDown', ['by:1']],
    ];
    const got = cases.map(([html, key]) => {
      const p = clicks(html);
      const scrolled = scrolls(p);
      mainKey(p.agent, key);
      return [html, key, scrolled()];
    });
    expect(got).toEqual(cases);
  });

  it('R13 M3: a key goes to the focused field inside a same-origin object, and none goes while the focus is in a frame this world cannot read', () => {
    const p = page('<object title="Form"></object><iframe id="ad" title="Ad"></iframe>');
    const inner = new Window({ url: 'https://example.com/form' });
    inner.document.body.innerHTML = '<input id="in">';
    Object.defineProperty(p.q('object'), 'contentDocument', { value: inner.document });
    Object.defineProperty(p.q('#ad'), 'contentDocument', { value: null });
    const field = inner.document.querySelector('#in') as unknown as HTMLElement;
    const seen: string[] = [];
    field.addEventListener('keydown', () => seen.push('field'));
    p.doc.addEventListener('keydown', () => seen.push('page'));
    field.focus();
    p.q('object').focus();
    mainKey(p.agent, 'Escape');
    p.q('#ad').focus();
    expect(mainKey(p.agent, 'Escape')).toEqual({ done: 'refused' });
    expect(seen).toEqual(['field']);
  });

  it('R18 P-3: any key as page events goes only to a focused element MAIN checked for a closed shadow root, once per check', () => {
    const p = page('<x-card id="card" tabindex="0">card</x-card><input id="field" aria-label="Field">');
    const seen: string[] = [];
    p.doc.addEventListener('keydown', (event) => seen.push((event as KeyboardEvent).key));
    p.q('#card').focus();
    expect(p.agent.pageKey(pageKeyOf('Enter'))).toEqual({ done: 'refused' });
    expect(p.agent.keyHosts().map((el) => el.id)).toEqual(['card']);
    expect(p.agent.pageKey(pageKeyOf('Escape'))).toEqual({ done: 'keys' });
    expect(p.agent.pageKey(pageKeyOf('Escape'))).toEqual({ done: 'refused' });
    // No focus: the body takes the key, and it may hold a closed shadow root too.
    p.q('#card').blur();
    expect(p.agent.keyHosts().map((el) => el.localName)).toEqual(['body']);
    // A field cannot hold a shadow root: nothing to check.
    p.q('#field').focus();
    expect(p.agent.keyHosts()).toEqual([]);
    expect(p.agent.pageKey(pageKeyOf('Escape'))).toEqual({ done: 'keys' });
    expect(seen).toEqual(['Escape', 'Escape']);
  });

  it('R10 M3: a key whose key down moved the focus does not click the button it was sent to (probed on Electron 45.5.0)', () => {
    for (const key of ['Enter', 'Space'] as const) {
      const p = clicks('<button id="t">Next</button><input id="field">');
      p.el.addEventListener('keydown', () => p.q('#field').focus());
      mainKey(p.agent, key);
      expect([key, p.clicks()]).toEqual([key, 0]);
    }
  });

  it("R10 M3: Enter does not submit a field's form once its key down moved the focus out of the field (probed on Electron 45.5.0)", () => {
    const { agent, q, submits } = form(
      '<form><input id="q"><input id="r"><button>Go</button></form><textarea></textarea>',
    );
    q('#q').addEventListener('keydown', () => q('textarea').focus());
    q('#q').focus();
    expect(mainKey(agent, 'Enter')).toEqual({ done: 'keys' });
    expect(submits).toEqual([]);
  });

  it('R12 P-1: once a handler of the key moved the focus, no later event of that key goes to the control it left', () => {
    type Moves = 'keydown' | 'keypress' | 'click';
    const cases: Array<[string, 'Enter' | 'Space' | 'Escape', Moves, string[]]> = [
      ['<button id="t">b</button>', 'Enter', 'keydown', ['keydown']],
      ['<button id="t">b</button>', 'Space', 'keydown', ['keydown']],
      ['<a id="t" href="/x">a</a>', 'Enter', 'keydown', ['keydown']],
      ['<div id="t" tabindex="0">d</div>', 'Escape', 'keydown', ['keydown']],
      ['<button id="t">b</button>', 'Enter', 'keypress', ['keydown', 'keypress']],
      ['<a id="t" href="/x">a</a>', 'Enter', 'click', ['keydown', 'click']],
      ['<button id="t">b</button>', 'Enter', 'click', ['keydown', 'keypress', 'click']],
      ['<form><input id="t"><button>Go</button></form>', 'Enter', 'keydown', ['keydown']],
      ['<form><input id="t"><button>Go</button></form>', 'Enter', 'keypress', ['keydown', 'keypress']],
    ];
    const got = cases.map(([html, key, moves]) => {
      const p = page(`${html}<input id="other">`);
      const el = p.q('#t');
      const seen: string[] = [];
      for (const type of ['keydown', 'keypress', 'keyup', 'click']) {
        el.addEventListener(type, (event) => {
          seen.push(type);
          if (type === 'click') event.preventDefault();
          if (type === moves) p.q('#other').focus();
        });
      }
      const form = p.doc.querySelector('form');
      form?.addEventListener('submit', (event) => {
        event.preventDefault();
        seen.push('submit');
      });
      el.focus();
      mainKey(p.agent, key);
      return [html, key, moves, seen];
    });
    expect(got).toEqual(cases);
  });

  it('R12 M2: a key sends no page event to a focused control that became inert or disabled, before or during the key', () => {
    const typedInto = form('<form id="step"><input id="q" aria-label="Name"><button>Go</button></form>');
    const ref = controls(typedInto.agent.walk(1).walk)[0]!.ref;
    const keys: string[] = [];
    typedInto.q('#q').addEventListener('keydown', () => keys.push('down'));
    typedInto.q('#q').focus();
    typedInto.q('#step').setAttribute('inert', '');
    expect(mainKey(typedInto.agent, 'Enter', ref)).toEqual({ done: 'refused' });
    expect(mainKey(typedInto.agent, 'Enter')).toEqual({ done: 'refused' });
    expect([keys, typedInto.submits]).toEqual([[], []]);

    const during: Array<[string, (el: HTMLElement) => void]> = [
      ['inert', (el) => el.parentElement!.setAttribute('inert', '')],
      ['disabled', (el) => el.setAttribute('disabled', '')],
    ];
    const got = during.map(([name, change]) => {
      const p = page('<div><button id="t">b</button></div>');
      const el = p.q('#t');
      const seen: string[] = [];
      for (const type of ['keydown', 'keypress', 'keyup', 'click']) el.addEventListener(type, () => seen.push(type));
      el.addEventListener('keydown', () => change(el));
      el.focus();
      mainKey(p.agent, 'Enter');
      return [name, seen];
    });
    expect(got).toEqual(during.map(([name]) => [name, ['keydown']]));
  });

  it('R13 M2: a key sends no page event to a focused control CSS visibility hid, before or during the key', () => {
    const before = page('<div id="box"><button id="t">b</button></div>');
    const seen: string[] = [];
    for (const type of ['keydown', 'keypress', 'keyup', 'click'])
      before.q('#t').addEventListener(type, () => seen.push(type));
    before.q('#t').focus();
    before.q('#box').style.setProperty('visibility', 'hidden');
    expect(mainKey(before.agent, 'Enter')).toEqual({ done: 'refused' });
    expect(seen).toEqual([]);

    const during = page('<div id="box"><button id="t">b</button></div>');
    const got: string[] = [];
    for (const type of ['keydown', 'keypress', 'keyup', 'click'])
      during.q('#t').addEventListener(type, () => got.push(type));
    during.q('#t').addEventListener('keydown', () => during.q('#box').style.setProperty('visibility', 'hidden'));
    during.q('#t').focus();
    mainKey(during.agent, 'Enter');
    expect(got).toEqual(['keydown']);
  });

  it("R12 P-1: Enter in a field sends no key up to it once its form's submit moved the focus", () => {
    const { agent, q, submits } = form('<form><input id="q"><input id="r"><button id="go">Go</button></form>');
    const seen: string[] = [];
    q('#q').addEventListener('keyup', () => seen.push('up'));
    q('form').addEventListener('submit', () => q('#r').focus());
    q('#q').focus();
    expect(mainKey(agent, 'Enter')).toEqual({ done: 'submit' });
    expect(submits).toEqual([q('#go')]);
    expect(seen).toEqual([]);
  });
});

describe('R14 M2: with several modal dialogs open, the one on top is the one a hit test finds, or none is picked', () => {
  /**
   * Two open modal dialogs: `First` (`#a`, a field and a button) last in the page, `Second` (`#b`, OK) opened over it
   * earlier in the page, which the page's order does not show. `hit` is what the hit test finds at any point.
   */
  function stackedPage(hit: 'first' | 'second' | 'none') {
    const p = page(
      '<button id="page">Page</button><dialog id="b" open aria-label="Second"><button id="ok">OK</button></dialog><dialog id="a" open aria-label="First"><input id="f" aria-label="Name"><button id="go">Go</button></dialog>',
    );
    for (const id of ['#a', '#b']) {
      Object.defineProperty(p.q(id), 'matches', { value: (selector: string) => selector === ':modal' });
    }
    p.state.hit = hit === 'none' ? null : p.q(hit === 'first' ? '#go' : '#ok');
    return p;
  }

  it('R14 M2: the list keeps to the dialog the hit test finds on top, and to the page when it finds none', () => {
    const got = (['second', 'first', 'none'] as const).map((hit) => {
      const walk = stackedPage(hit).agent.walk(1).walk;
      return [hit, walk.modal, controls(walk).map((c) => c.name)];
    });
    expect(got).toEqual([
      ['second', 'Second', ['OK']],
      ['first', 'First', ['Name', 'Go']],
      ['none', null, ['Page', 'OK', 'Name', 'Go']],
    ]);
  });

  it('R14 M2: of several aria-modal dialogs, the list keeps to the one the hit test finds on top', () => {
    const p = page(
      '<button>Page</button><div role="dialog" aria-modal="true" aria-label="Top"><button id="t">Yes</button></div><div role="dialog" aria-modal="true" aria-label="Under"><button>No</button></div>',
    );
    p.state.hit = p.q('#t');
    const walk = p.agent.walk(1).walk;
    expect([walk.modal, controls(walk).map((c) => c.name)]).toEqual(['Top', ['Yes']]);
    p.state.hit = null;
    expect(p.agent.walk(1).walk.modal).toBeNull();
  });

  it('R14 M2: a key sends no event to a focused control of the dialog under the one on top', () => {
    const p = stackedPage('second');
    p.q('#go').focus();
    const seen: string[] = [];
    for (const type of ['keydown', 'keyup', 'click']) p.q('#go').addEventListener(type, () => seen.push(type));
    expect(mainKey(p.agent, 'Space')).toEqual({ done: 'refused' });
    expect(seen).toEqual([]);
    p.state.hit = p.q('#go');
    expect(mainKey(p.agent, 'Space')).toEqual({ done: 'keys' });
    expect(seen).toEqual(['keydown', 'keyup', 'click']);
  });
});

describe('K-4: a confirmation nested in a modal dialog is the one on top', () => {
  const CONFIRM =
    '<div role="dialog" aria-modal="true" aria-label="Confirm"><button id="ok">OK</button><input id="code" aria-label="Code"></div>';

  /**
   * A checkout dialog whose shipping select and name field the model was shown, then a confirmation opened inside it.
   * Both dialogs' middles land in the confirmation, drawn over its parent.
   */
  function nested() {
    const p = page(
      '<button>Page</button><div id="checkout" role="dialog" aria-modal="true" aria-label="Checkout"><select id="s" aria-label="Shipping"><option>Standard</option><option>Express</option></select><input id="f" aria-label="Name"></div>',
    );
    const listed = p.agent.walk(1).walk;
    const events: string[] = [];
    for (const type of ['focus', 'input', 'change']) {
      p.q('#s').addEventListener(type, () => events.push(`s:${type}`));
      p.q('#f').addEventListener(type, () => events.push(`f:${type}`));
    }
    p.q('#checkout').insertAdjacentHTML('beforeend', CONFIRM);
    p.state.hit = p.q('#ok');
    const item = (name: string) => controls(listed).find((c) => c.name === name)!;
    return { ...p, events, shipping: item('Shipping'), name: item('Name') };
  }

  it('K-4: the list keeps to the confirmation nested in an aria-modal dialog, or in a modal dialog', () => {
    const walk = nested().agent.walk(1).walk;
    expect([walk.modal, controls(walk).map((c) => c.name)]).toEqual(['Confirm', ['OK', 'Code']]);

    const p = page(
      '<dialog id="a" open aria-label="Checkout"><input aria-label="Name"><dialog id="b" open aria-label="Confirm"><button id="ok">OK</button></dialog></dialog>',
    );
    for (const id of ['#a', '#b']) {
      Object.defineProperty(p.q(id), 'matches', { value: (selector: string) => selector === ':modal' });
    }
    p.state.hit = p.q('#ok');
    const native = p.agent.walk(1).walk;
    expect([native.modal, controls(native).map((c) => c.name)]).toEqual(['Confirm', ['OK']]);
  });

  it('K-4: a pick or type of a field of the dialog under a nested confirmation changes no value and sends no event', () => {
    const p = nested();
    const picked = p.agent.type(p.shipping.ref, 'Express', 0, { role: p.shipping.role, name: p.shipping.name });
    const typed = p.agent.type(p.name.ref, 'Ada', 0, { role: p.name.role, name: p.name.name });
    expect([picked, typed]).toEqual([
      { ok: false, error: 'behind' },
      { ok: false, error: 'behind' },
    ]);
    expect([p.q<HTMLSelectElement>('#s').value, p.q<HTMLInputElement>('#f').value, p.events]).toEqual([
      'Standard',
      '',
      [],
    ]);
  });

  it("K-4: the nested confirmation's own field still takes text", () => {
    const p = nested();
    const code = controls(p.agent.walk(1).walk).find((c) => c.name === 'Code')!;
    expect(p.agent.type(code.ref, '42', 0, { role: code.role, name: code.name })).toMatchObject({ ok: true });
    expect(p.q<HTMLInputElement>('#code').value).toBe('42');
  });

  it('K-4: with several aria-modal dialogs and none known on top, the list keeps the page and a pick or type refuses', () => {
    const p = page(
      '<select id="s" aria-label="Shipping"><option>Standard</option><option>Express</option></select><div role="dialog" aria-modal="true" aria-label="Top"><input id="t" aria-label="Code"></div><div role="dialog" aria-modal="true" aria-label="Under"><button>No</button></div>',
    );
    const walk = p.agent.walk(1).walk;
    expect(walk.modal).toBeNull();
    const events: string[] = [];
    for (const id of ['#s', '#t']) {
      for (const type of ['focus', 'input', 'change']) p.q(id).addEventListener(type, () => events.push(type));
    }
    const got = ['Shipping', 'Code'].map((name) => {
      const c = controls(walk).find((item) => item.name === name)!;
      const reply = p.agent.type(c.ref, name === 'Code' ? '42' : 'Express', 0, { role: c.role, name: c.name });
      return reply.ok ? 'ok' : reply.error;
    });
    expect(got).toEqual(['behind', 'behind']);
    expect([p.q<HTMLSelectElement>('#s').value, p.q<HTMLInputElement>('#t').value, events]).toEqual([
      'Standard',
      '',
      [],
    ]);
  });
});

describe('X-1: an aria-modal confirmation nested in a modal dialog is the one on top', () => {
  /**
   * A checkout opened with showModal() whose shipping select and name field the model was shown, then an aria-modal
   * confirmation opened inside it. Only the checkout is a modal dialog, so no hit test runs before a write.
   */
  function nestedInNative() {
    const p = page(
      '<button>Page</button><dialog id="checkout" open aria-label="Checkout"><select id="s" aria-label="Shipping"><option>Standard</option><option>Express</option></select><input id="f" aria-label="Name"></dialog>',
    );
    Object.defineProperty(p.q('#checkout'), 'matches', { value: (selector: string) => selector === ':modal' });
    const listed = p.agent.walk(1).walk;
    const events: string[] = [];
    for (const type of ['focus', 'input', 'change']) {
      p.q('#s').addEventListener(type, () => events.push(`s:${type}`));
      p.q('#f').addEventListener(type, () => events.push(`f:${type}`));
    }
    p.q('#checkout').insertAdjacentHTML(
      'beforeend',
      '<div role="alertdialog" aria-modal="true" aria-label="Confirm"><button id="ok">OK</button><input id="code" aria-label="Code"></div>',
    );
    p.state.hit = p.q('#ok');
    const item = (name: string) => controls(listed).find((c) => c.name === name)!;
    return { ...p, listed, events, shipping: item('Shipping'), name: item('Name') };
  }

  it('X-1: the list keeps to an aria-modal confirmation nested in a modal dialog', () => {
    const p = nestedInNative();
    expect([p.listed.modal, controls(p.listed).map((c) => c.name)]).toEqual(['Checkout', ['Shipping', 'Name']]);
    const walk = p.agent.walk(1).walk;
    expect([walk.modal, controls(walk).map((c) => c.name)]).toEqual(['Confirm', ['OK', 'Code']]);
  });

  it('X-1: a pick or type of a field of the modal dialog under a nested aria-modal confirmation changes no value and sends no event', () => {
    const p = nestedInNative();
    const picked = p.agent.type(p.shipping.ref, 'Express', 0, { role: p.shipping.role, name: p.shipping.name });
    const typed = p.agent.type(p.name.ref, 'Ada', 0, { role: p.name.role, name: p.name.name });
    expect([picked, typed]).toEqual([
      { ok: false, error: 'behind' },
      { ok: false, error: 'behind' },
    ]);
    expect([p.q<HTMLSelectElement>('#s').value, p.q<HTMLInputElement>('#f').value, p.events]).toEqual([
      'Standard',
      '',
      [],
    ]);
  });

  it("X-1: the nested aria-modal confirmation's own field still takes text", () => {
    const p = nestedInNative();
    const code = controls(p.agent.walk(1).walk).find((c) => c.name === 'Code')!;
    expect(p.agent.type(code.ref, '42', 0, { role: code.role, name: code.name })).toMatchObject({ ok: true });
    expect(p.q<HTMLInputElement>('#code').value).toBe('42');
  });

  it('X-1: an aria-modal dialog outside the modal dialog, or a closed one kept mounted in it, does not take the list', () => {
    const p = page(
      '<div role="dialog" aria-modal="true" aria-label="Outside"><button>Out</button></div><dialog id="checkout" open aria-label="Checkout"><input id="f" aria-label="Name"><div aria-hidden="true"><div role="dialog" aria-modal="true" aria-label="Drawer"><button>Close</button></div></div></dialog>',
    );
    Object.defineProperty(p.q('#checkout'), 'matches', { value: (selector: string) => selector === ':modal' });
    const walk = p.agent.walk(1).walk;
    expect([walk.modal, controls(walk).map((c) => c.name)]).toEqual(['Checkout', ['Name']]);
    const name = controls(walk)[0]!;
    expect(p.agent.type(name.ref, 'Ada', 0, { role: name.role, name: name.name })).toMatchObject({ ok: true });
    expect(p.q<HTMLInputElement>('#f').value).toBe('Ada');
  });
});

describe('R25 N-1: a slotted control is named from the nodes its slot shows, text included', () => {
  /** A custom element `host` (light content `light`) whose shadow root is `shadow`. */
  function slotted(light: string, shadow: string) {
    const p = page(`<x-btn id="h">${light}</x-btn>`);
    const root = p.q('#h').attachShadow({ mode: 'open' });
    root.innerHTML = shadow;
    return { ...p, root };
  }

  it('R25 N-1: assigned text names the button, not the fallback the slot does not show', () => {
    const { agent, root, state } = slotted('Delete account', '<button><slot>Continue</slot></button>');
    expect(roles(agent)).toEqual(['button:Delete account']);
    state.hit = root.querySelector('button');
    const ref = controls(agent.walk(1).walk)[0]!.ref;
    expect(agent.point(ref, 9)).toMatchObject({ ok: true, target: shown('button', 'Delete account') });
  });

  it('R25 N-1: assigned text names a button whose slot has no fallback', () => {
    const { agent } = slotted('Delete', '<button part="base"><slot></slot></button>');
    expect(roles(agent)).toEqual(['button:Delete']);
  });

  it('R25 N-1: text and elements assigned to one slot name the button in their order', () => {
    const { agent } = slotted('Delete <b>my</b> account', '<button><slot>Continue</slot></button>');
    expect(roles(agent)).toEqual(['button:Delete my account']);
  });

  it('R25 N-1: the fallback names the button only while nothing is assigned', () => {
    const { agent, q } = slotted('', '<button><slot>Continue</slot></button>');
    expect(roles(agent)).toEqual(['button:Continue']);
    q('#h').textContent = 'Delete account';
    expect(roles(agent)).toEqual(['button:Delete account']);
  });
});
