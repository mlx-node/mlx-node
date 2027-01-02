// J6, J8, J9 over the built site.
//
//   node scripts/check-site.mjs                      (in website/, after `vp run build`)
//   SITE_URL=https://example.test node scripts/check-site.mjs   (after a build with that SITE_URL)
//
// J8 head tags: one title (the route's title, "· Portato" after it except on /), one description, one charset, one
//    viewport, og:title, og:description, an absolute og:image, canonical and og:url on SITE_URL (none on /404, which
//    has robots noindex), lang="en", a non-empty theme script in <head>.
// J9 one h1 per page; heading levels never skip (except /404); every package page has 4 or more h2; every img has alt
//    (empty only for the app icon); every table has a caption or a heading right above it; no id twice on a page
//    (mocks included).
// Mocks (J-A2, design 3 and 5.8): Portato's own components drawn as pictures ([data-portato-mock]) are taken out of
//    the page before the J9 and J6 checks, because their headings, links and tables are the app's, inert and hidden
//    from assistive technology. Each mock must carry `inert`, hold no inline `opacity: 0` or `visibility: hidden`,
//    and link nowhere: every href inside is "#", or a Hugging Face model page (the catalog card's own links).
// Frames: the one page that may be framed is /panel-frame (the Control Panel on example data, noindex). Every iframe's
//    src is /panel-frame with a hash; it is live, so it has a title and loading="lazy" and is not inert, not
//    aria-hidden and not taken out of the tab order; it sits in a <figure> with a <figcaption>, a link that skips it
//    comes before it in that figure and points at an id of the page, and an ancestor is [data-js-only]. /panel-frame
//    itself links nowhere but the skip link and holds no mock in its HTML (its pages are drawn by script). / frames it
//    once, and its #control-panel section holds no <img>: the Control Panel is drawn with the app's components, never
//    captured.
// Crawl files: robots.txt keeps crawlers off /download and names the sitemap on SITE_URL; sitemap.xml lists every
//    route without noindex on SITE_URL, and nothing else. /portato, the old page, is a 301 in the built Worker, and
//    every id it had has a target on / (the redirect keeps the hash).
// Screenshots: dist/client has no shots/ folder, and no built HTML, CSS or JS file names "/shots/".
// J6 every internal link and #anchor resolves, the pinned ids of D0 exist, the header menu links (src/data/nav.ts,
//    not in the HTML while a menu is closed) and the footer links resolve, no heading or outline label holds "{#",
//    frontmatter titles are unique and equal routes.ts, GitHub links point at files that exist (and at headings that
//    exist in markdown files), docs/cuda.md exists, every download link is one of DOWNLOADS (the /download routes, which must be
//    in the built Worker), and no link goes to a release file, the WebGPU course, docs/dashboard.md or
//    docs/paged-cache.md.
// Assets: every image, icon, og:image, stylesheet and script URL in the built HTML, and every url() in the linked
//    stylesheets, is a file in dist/client (none on another host).
// Families: in #models on /, every maker in the orbit is a button with a name; the orbit's list by maker (script only)
//    and its <noscript> twin each have one group per maker, in the orbit's order, each with at least one family and
//    with the families src/data/models.ts gives that maker; in each, the families are the Model column of the table
//    under "Chat models" on /docs/models, every name once.
// Notices: dist/client/third-party-notices.txt holds the text of every LICENSE file under src/ (vendored code the bundle
//    scan cannot see), and the section with LobeHub's copyright line holds the MIT permission text.
//
// Hand parsers only, no regular expressions. Exit 1 on any failure.
import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

const SITE = dirname(dirname(fileURLToPath(import.meta.url)));
const REPO = dirname(SITE);
const DIST = join(SITE, 'dist', 'client');

if (!existsSync(join(DIST, 'index.html'))) {
  console.error('check-site: dist/client is missing. Run `vp run build` in website/ first.');
  process.exit(1);
}

const { routes } = await import('../src/data/routes.ts');
const { ogImagePath, routeForOgImage } = await import('../src/og/paths.ts');
const { navHrefs } = await import('../src/data/nav.ts');
const { packages } = await import('../src/data/packages.ts');
const { DOWNLOAD, LEGATO_DOWNLOAD, LEGATO_WIN_DOWNLOAD, RELEASE, RELEASES } = await import('../src/data/links.ts');
const familyData = await import('../src/data/models.ts');

const raw = process.env.SITE_URL ?? 'https://portato.si';
const SITE_URL = raw.endsWith('/') ? raw.slice(0, -1) : raw;
const COURSE_HOST = 'mlx.void.app';
const GITHUB_PREFIX = 'https://github.com/mlx-node/mlx-node/';
const MOCK_ATTRIBUTE = 'data-portato-mock';
const MOCK_LINK_PREFIX = 'https://huggingface.co/';

/** D0's pinned heading ids, and the six the docs stage pinned because the default slugs kept punctuation. */
const PINNED = {
  '/': [
    'chat-work',
    'work',
    'iphone',
    'legato',
    'control-panel',
    'remote',
    'privacy',
    'in-the-box',
    'download',
    'libraries',
    'measured',
    'models',
    'faq',
  ],
  '/legato': ['mac', 'iphone', 'actions', 'model', 'privacy', 'faq', 'get'],
  '/docs': ['libraries'],
  '/docs/portato': ['install', 'work', 'keyboard'],
  '/docs/cli': ['coding-agents', 'speech-reranking-and-redaction'],
  '/docs/lm': ['chat-sessions', 'tool-calls', 'images', 'embeddings'],
  '/docs/server': ['many-requests-at-once', 'memory-context-and-cache', 'from-your-own-code'],
  '/docs/models': ['gguf-files', 'models-bigger-than-memory', 'speculative-decoding'],
  '/docs/performance': [
    'a-500-gb-model-on-a-128-gb-mac',
    'against-llama-cpp',
    'qwen38-27b',
    'gemma-4-12b',
    'muse-glimmer-30b',
  ],
};
const GONE = ['/docs/library', '/docs/training'];

const failures = [];
const fail = (where, check, message) => failures.push(`${where} [${check}] ${message}`);

// ---------- a small HTML parser ----------

const VOID_TAGS = new Set([
  'area',
  'base',
  'br',
  'col',
  'embed',
  'hr',
  'img',
  'input',
  'link',
  'meta',
  'param',
  'source',
  'track',
  'wbr',
]);
const RAW_TAGS = new Set(['script', 'style']);
const NAMED = { amp: '&', lt: '<', gt: '>', quot: '"', apos: "'", nbsp: ' ', middot: '·' };

const isSpace = (ch) => ch === ' ' || ch === '\n' || ch === '\t' || ch === '\r' || ch === '\f';
const isNameChar = (ch) =>
  ch !== undefined && ((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') || ch === '-');

function decodeEntities(text) {
  let out = '';
  for (let i = 0; i < text.length; i++) {
    if (text[i] !== '&') {
      out += text[i];
      continue;
    }
    const end = text.indexOf(';', i);
    if (end < 0 || end - i > 10) {
      out += '&';
      continue;
    }
    const name = text.slice(i + 1, end);
    let ch = null;
    if (name.startsWith('#x') || name.startsWith('#X')) ch = String.fromCodePoint(Number.parseInt(name.slice(2), 16));
    else if (name.startsWith('#')) ch = String.fromCodePoint(Number.parseInt(name.slice(1), 10));
    else if (Object.hasOwn(NAMED, name)) ch = NAMED[name];
    if (ch === null) out += '&';
    else {
      out += ch;
      i = end;
    }
  }
  return out;
}

/** Reads the attributes of an opening tag from `at` (just after the name). Returns them and the index after `>`. */
function readAttributes(html, at) {
  const attrs = {};
  let i = at;
  while (i < html.length) {
    while (isSpace(html[i])) i++;
    if (html[i] === '>') return { attrs, end: i + 1, selfClosing: false };
    if (html[i] === '/' && html[i + 1] === '>') return { attrs, end: i + 2, selfClosing: true };
    let name = '';
    while (
      i < html.length &&
      !isSpace(html[i]) &&
      html[i] !== '=' &&
      html[i] !== '>' &&
      !(html[i] === '/' && html[i + 1] === '>')
    ) {
      name += html[i];
      i++;
    }
    while (isSpace(html[i])) i++;
    let value = '';
    if (html[i] === '=') {
      i++;
      while (isSpace(html[i])) i++;
      const quote = html[i];
      if (quote === '"' || quote === "'") {
        const close = html.indexOf(quote, i + 1);
        value = html.slice(i + 1, close);
        i = close + 1;
      } else {
        while (i < html.length && !isSpace(html[i]) && html[i] !== '>') {
          value += html[i];
          i++;
        }
      }
    }
    if (name) attrs[name.toLowerCase()] = decodeEntities(value);
    else i++;
  }
  return { attrs, end: html.length, selfClosing: false };
}

function parse(html) {
  const root = { tag: '#root', attrs: {}, children: [], parent: null };
  let current = root;
  let i = 0;
  while (i < html.length) {
    if (html.startsWith('<!--', i)) {
      const end = html.indexOf('-->', i + 4);
      i = end < 0 ? html.length : end + 3;
      continue;
    }
    if (html[i] === '<' && (html[i + 1] === '!' || html[i + 1] === '?')) {
      i = html.indexOf('>', i) + 1;
      continue;
    }
    if (html[i] === '<' && html[i + 1] === '/') {
      const end = html.indexOf('>', i);
      const name = html
        .slice(i + 2, end)
        .trim()
        .toLowerCase();
      let node = current;
      while (node !== root && node.tag !== name) node = node.parent;
      if (node !== root) current = node.parent;
      i = end + 1;
      continue;
    }
    if (html[i] === '<' && isNameChar(html[i + 1])) {
      let j = i + 1;
      while (isNameChar(html[j])) j++;
      const tag = html.slice(i + 1, j).toLowerCase();
      const { attrs, end, selfClosing } = readAttributes(html, j);
      const element = { tag, attrs, children: [], parent: current };
      current.children.push(element);
      i = end;
      if (RAW_TAGS.has(tag)) {
        const close = html.indexOf(`</${tag}`, i);
        const stop = close < 0 ? html.length : close;
        element.children.push({ tag: '#text', text: html.slice(i, stop), parent: element });
        i = close < 0 ? html.length : html.indexOf('>', close) + 1;
        continue;
      }
      if (!VOID_TAGS.has(tag) && !selfClosing) current = element;
      continue;
    }
    const next = html.indexOf('<', i + 1);
    const stop = next < 0 ? html.length : next;
    current.children.push({ tag: '#text', text: decodeEntities(html.slice(i, stop)), parent: current });
    i = stop;
  }
  return root;
}

function walk(node, visit) {
  for (const child of node.children ?? []) {
    if (child.tag.startsWith('#')) continue;
    visit(child);
    walk(child, visit);
  }
}

function all(node, test) {
  const out = [];
  walk(node, (element) => {
    if (test(element)) out.push(element);
  });
  return out;
}

const byTag = (node, tag) => all(node, (element) => element.tag === tag);

function textOf(node) {
  if (node.tag === '#text') return node.text;
  if (RAW_TAGS.has(node.tag)) return '';
  let out = '';
  for (const child of node.children ?? []) out += textOf(child);
  return out;
}

const clean = (text) => text.split('\n').join(' ').trim();

function previousElement(element) {
  const siblings = element.parent.children.filter((child) => !child.tag.startsWith('#'));
  const index = siblings.indexOf(element);
  return index > 0 ? siblings[index - 1] : null;
}

const isHeading = (element) =>
  element !== null &&
  element.tag.length === 2 &&
  element.tag[0] === 'h' &&
  element.tag[1] >= '1' &&
  element.tag[1] <= '6';

function hasAncestor(element, test) {
  for (let node = element.parent; node; node = node.parent) if (test(node)) return true;
  return false;
}

// ---------- pages ----------

const fileFor = (path) => join(DIST, path === '/' ? 'index.html' : `${path.slice(1)}.html`);
const routePaths = new Set(routes.map((route) => route.path));
const docs = new Map();
const mocksOf = new Map();

/** Takes the outermost [data-portato-mock] elements out of the tree and returns them. */
function takeMocks(node) {
  const taken = [];
  const visit = (parent) => {
    parent.children = parent.children.filter((child) => {
      if (child.tag.startsWith('#')) return true;
      if (MOCK_ATTRIBUTE in child.attrs) {
        taken.push(child);
        return false;
      }
      visit(child);
      return true;
    });
  };
  visit(node);
  return taken;
}

/** A page's tree with its mocks taken out (they are kept in mocksOf). */
function page(path) {
  if (!docs.has(path)) {
    const file = fileFor(path);
    const doc = existsSync(file) ? parse(readFileSync(file, 'utf8')) : null;
    mocksOf.set(path, doc ? takeMocks(doc) : []);
    docs.set(path, doc);
  }
  return docs.get(path);
}

/** Inline style declarations that hide an element: "opacity:0" or "visibility:hidden", spaces ignored. */
function hidingStyle(style) {
  let compact = '';
  for (const ch of style) if (!isSpace(ch)) compact += ch.toLowerCase();
  return compact.split(';').some((part) => part === 'opacity:0' || part === 'visibility:hidden');
}

function idsOf(path) {
  const doc = page(path);
  return new Set(doc ? all(doc, (element) => 'id' in element.attrs).map((element) => element.attrs.id) : []);
}

for (const path of GONE) if (existsSync(fileFor(path))) fail(path, 'J2', 'this route must not exist');

const packagePaths = new Set(packages.map((row) => row.docs));
let mockCount = 0;
let mockLinkCount = 0;
let frameCount = 0;
const FRAME_PAGE = '/panel-frame';

for (const route of routes) {
  const where = route.path;
  const doc = page(route.path);
  if (!doc) {
    fail(where, 'J2', `no built file ${fileFor(route.path).slice(DIST.length)}`);
    continue;
  }
  const html = byTag(doc, 'html')[0];
  const head = byTag(doc, 'head')[0];
  const body = byTag(doc, 'body')[0];
  if (!html || !head || !body) {
    fail(where, 'J8', 'no html, head or body element');
    continue;
  }

  // J8
  const meta = (key, value) => byTag(doc, 'meta').filter((element) => element.attrs[key] === value);
  const titles = byTag(doc, 'title');
  const expected = route.home ? route.title : `${route.title} · Portato`;
  if (titles.length !== 1) fail(where, 'J8', `${titles.length} title elements`);
  else if (clean(textOf(titles[0])) !== expected)
    fail(where, 'J8', `title "${clean(textOf(titles[0]))}", expected "${expected}"`);
  const descriptions = meta('name', 'description');
  if (route.description) {
    if (descriptions.length !== 1 || descriptions[0].attrs.content !== route.description) {
      fail(where, 'J8', `description ${JSON.stringify(descriptions.map((element) => element.attrs.content))}`);
    }
    if (meta('property', 'og:description').length !== 1) fail(where, 'J8', 'og:description is not there once');
  }
  if (byTag(doc, 'meta').filter((element) => 'charset' in element.attrs).length !== 1)
    fail(where, 'J8', 'charset is not there once');
  if (meta('name', 'viewport').length !== 1) fail(where, 'J8', 'viewport is not there once');
  if (meta('property', 'og:title').length !== 1) fail(where, 'J8', 'og:title is not there once');
  const images = meta('property', 'og:image');
  if (images.length !== 1 || images[0].attrs.content !== SITE_URL + ogImagePath(route)) {
    fail(
      where,
      'J8',
      `og:image ${JSON.stringify(images.map((element) => element.attrs.content))}, expected ${SITE_URL + ogImagePath(route)}`,
    );
  }
  if (html.attrs.lang !== 'en') fail(where, 'J8', `lang="${html.attrs.lang}"`);
  const themeScripts = byTag(head, 'script').filter((element) => {
    const code = element.children.map((child) => child.text ?? '').join('');
    return code.includes('localStorage') && code.includes('dataset.theme');
  });
  if (themeScripts.length !== 1) fail(where, 'J8', `${themeScripts.length} theme scripts in <head>`);
  const canonical = byTag(doc, 'link').filter((element) => element.attrs.rel === 'canonical');
  const ogUrl = meta('property', 'og:url');
  if (route.noindex) {
    if (canonical.length || ogUrl.length) fail(where, 'J8', 'a noindex page has a canonical link or og:url');
    if (
      meta('name', 'robots')
        .map((element) => element.attrs.content)
        .join() !== 'noindex'
    )
      fail(where, 'J8', 'robots noindex is missing');
  } else {
    if (canonical.length !== 1 || canonical[0].attrs.href !== SITE_URL + route.path) {
      fail(where, 'J8', `canonical ${JSON.stringify(canonical.map((element) => element.attrs.href))}`);
    }
    if (ogUrl.length !== 1 || ogUrl[0].attrs.content !== SITE_URL + route.path) {
      fail(where, 'J8', `og:url ${JSON.stringify(ogUrl.map((element) => element.attrs.content))}`);
    }
  }

  // J9 headings
  const headings = all(body, isHeading);
  const h1 = headings.filter((element) => element.tag === 'h1');
  if (h1.length !== 1) fail(where, 'J9', `${h1.length} h1 elements`);
  if (!route.noindex) {
    let previous = 0;
    for (const heading of headings) {
      const level = Number(heading.tag[1]);
      if (previous && level > previous + 1)
        fail(where, 'J9', `heading skips h${previous} to h${level}: "${clean(textOf(heading)).slice(0, 50)}"`);
      previous = level;
    }
  }
  if (packagePaths.has(route.path)) {
    const h2 = headings.filter((element) => element.tag === 'h2').length;
    if (h2 < 4) fail(where, 'J9', `a package page with ${h2} h2`);
  }
  for (const heading of headings) {
    if (textOf(heading).includes('{#')) fail(where, 'J6', `heading holds "{#": ${clean(textOf(heading))}`);
  }

  // J9 images
  for (const img of byTag(body, 'img')) {
    const src = img.attrs.src ?? '';
    if (!('alt' in img.attrs)) fail(where, 'J9', `img without alt: ${src}`);
    else if (img.attrs.alt === '') {
      if (src !== '/portato-icon.png') fail(where, 'J9', `empty alt on ${src}`);
    }
  }

  // J9 tables: a caption, or a heading right above (through wrappers the table opens)
  for (const table of byTag(body, 'table')) {
    if (table.children.some((child) => child.tag === 'caption')) continue;
    let node = table;
    let above = previousElement(node);
    while (
      above === null &&
      node.parent &&
      node.parent.tag !== 'body' &&
      node.parent.tag !== 'main' &&
      node.parent.tag !== 'article'
    ) {
      node = node.parent;
      above = previousElement(node);
    }
    if (!isHeading(above)) {
      const firstColumn = byTag(table, 'th').map((cell) => clean(textOf(cell)))[0] ?? '';
      fail(where, 'J9', `table (first column "${firstColumn}") has no caption and no heading right above it`);
    }
  }

  // ids, mocks included: they are in the same document
  const seen = new Map();
  const count = (element) => {
    if ('id' in element.attrs) seen.set(element.attrs.id, (seen.get(element.attrs.id) ?? 0) + 1);
  };
  walk(body, count);
  for (const mock of mocksOf.get(route.path)) {
    count(mock);
    walk(mock, count);
  }
  for (const [id, times] of seen) if (times > 1) fail(where, 'ids', `id "${id}" is used ${times} times`);

  // frames
  for (const iframe of byTag(body, 'iframe')) {
    frameCount++;
    const src = iframe.attrs.src ?? '';
    if (!src.startsWith(`${FRAME_PAGE}#`))
      fail(where, 'frames', `iframe src "${src}" is not ${FRAME_PAGE} with a hash`);
    if (iframe.attrs.loading !== 'lazy') fail(where, 'frames', `iframe ${src}: loading is not "lazy"`);
    if (!iframe.attrs.title) fail(where, 'frames', `iframe ${src} has no title`);
    for (const name of ['inert', 'aria-hidden', 'tabindex']) {
      if (name in iframe.attrs) fail(where, 'frames', `iframe ${src} has ${name}: the frame is live`);
    }
    let figure = iframe.parent;
    while (figure !== undefined && figure !== null && figure.tag !== 'figure') figure = figure.parent;
    if (figure === undefined || figure === null) fail(where, 'frames', `iframe ${src} is not in a <figure>`);
    else {
      if (byTag(figure, 'figcaption').length !== 1) fail(where, 'frames', `iframe ${src}: its figure has no caption`);
      // Document order: the skip link is found before the frame.
      let skips = false;
      let passed = false;
      walk(figure, (element) => {
        if (element === iframe) passed = true;
        const href = element.tag === 'a' ? (element.attrs.href ?? '') : '';
        if (!passed && href.startsWith('#') && all(body, (target) => target.attrs.id === href.slice(1)).length === 1)
          skips = true;
      });
      if (!skips) fail(where, 'frames', `iframe ${src}: no link before it skips to an id of the page`);
    }
    if (!hasAncestor(iframe, (node) => 'data-js-only' in node.attrs))
      fail(where, 'frames', `iframe ${src} is shown without JavaScript`);
  }
  if (route.path === '/') {
    const frames = byTag(body, 'iframe').length;
    if (frames !== 1) fail(where, 'frames', `${frames} iframes, expected the one Control Panel tour`);
    const section = all(body, (element) => element.attrs.id === 'control-panel')[0];
    if (section === undefined) fail(where, 'frames', 'no #control-panel section');
    else {
      for (const img of byTag(section, 'img'))
        fail(where, 'frames', `#control-panel holds a picture file: ${img.attrs.src ?? ''}`);
    }
  }
  if (route.path === FRAME_PAGE) {
    for (const anchor of byTag(doc, 'a')) {
      if ('href' in anchor.attrs && anchor.attrs.href !== '#content')
        fail(where, 'frames', `the framed page links to ${anchor.attrs.href}`);
    }
    if (mocksOf.get(route.path).length > 0) fail(where, 'frames', 'the framed page holds a mock in its HTML');
  }

  // mocks
  for (const mock of mocksOf.get(route.path)) {
    mockCount++;
    const name = clean(textOf(mock)).slice(0, 40);
    if (!('inert' in mock.attrs)) fail(where, 'mocks', `a mock without inert: "${name}"`);
    for (const element of [mock, ...all(mock, () => true)]) {
      if (element.attrs.style !== undefined && hidingStyle(element.attrs.style))
        fail(where, 'mocks', `inline "${element.attrs.style}" on a <${element.tag}> in the mock "${name}"`);
      if (element.tag === 'a' && 'href' in element.attrs) {
        const href = element.attrs.href;
        mockLinkCount++;
        if (href !== '#' && !href.startsWith(MOCK_LINK_PREFIX))
          fail(where, 'mocks', `link ${href} in the mock "${name}" (only "#" or ${MOCK_LINK_PREFIX})`);
      }
    }
  }
}

// ---------- families ----------

const sameList = (a, b) => a.length === b.length && a.every((value, index) => value === b[index]);
const itemsOf = (list) => list.children.filter((child) => child.tag === 'li');
const inNoscript = (element) => hasAncestor(element, (node) => node.tag === 'noscript');

function checkFamilies() {
  const where = '/';
  const home = page('/');
  const guide = page('/docs/models');
  if (!home || !guide) return;
  const section = all(home, (element) => element.attrs.id === 'models')[0];
  if (!section) {
    fail(where, 'families', 'no element with id "models"');
    return;
  }

  const inGuide = all(guide, () => true);
  const heading = inGuide.findIndex((element) => element.attrs.id === 'chat-models');
  const table = heading < 0 ? undefined : inGuide.slice(heading + 1).find((element) => element.tag === 'table');
  const docNames = [];
  for (const row of table ? byTag(table, 'tr') : []) {
    const cell = byTag(row, 'td')[0];
    if (cell) docNames.push(clean(textOf(cell)));
  }
  if (!docNames.length) fail('/docs/models', 'families', 'no table with rows after the element with id "chat-models"');

  const scriptLists = all(
    section,
    (element) =>
      element.tag === 'dl' && !inNoscript(element) && hasAncestor(element, (node) => 'data-js-only' in node.attrs),
  );
  const makerLists = all(section, (element) => element.tag === 'ul' && element.attrs['aria-label'] === 'Model makers');
  const noscripts = byTag(section, 'noscript');
  const noscriptLists = noscripts.length === 1 ? byTag(noscripts[0], 'dl') : [];
  if (scriptLists.length !== 1 || makerLists.length !== 1 || noscripts.length !== 1 || noscriptLists.length !== 1) {
    fail(
      where,
      'families',
      `${scriptLists.length} script-only lists by maker, ${makerLists.length} maker lists, ${noscripts.length} noscript elements, ${noscriptLists.length} lists in it (1 each expected)`,
    );
    return;
  }

  const makers = [];
  for (const item of itemsOf(makerLists[0])) {
    const buttons = byTag(item, 'button');
    const name = buttons.length === 1 ? (buttons[0].attrs['aria-label'] ?? '').trim() : '';
    if (!name) fail(where, 'families', `a maker item without exactly one named button: "${clean(textOf(item))}"`);
    makers.push(name);
  }
  if (!makers.length) fail(where, 'families', 'the orbit has no makers');

  const checkGroups = (list, label) => {
    const groups = byTag(list, 'dt').map((term) => ({
      name: clean(textOf(term)),
      families: term.parent.children.filter((child) => child.tag === 'dd').map((detail) => clean(textOf(detail))),
    }));
    const groupNames = groups.map((group) => group.name);
    if (!sameList(groupNames, makers))
      fail(
        where,
        'families',
        `the ${label} makers ${JSON.stringify(groupNames)} are not the orbit's ${JSON.stringify(makers)}`,
      );
    const grouped = [];
    for (const group of groups) {
      const maker = familyData.makers.find((row) => row.name === group.name);
      const expected = familyData.families.filter((row) => row.maker === maker?.id).map((row) => row.model);
      if (!sameList(group.families, expected))
        fail(
          where,
          'families',
          `the ${label} group "${group.name}" holds ${JSON.stringify(group.families)}, the data ${JSON.stringify(expected)}`,
        );
      if (!group.families.length) fail(where, 'families', `the maker "${group.name}" has no family in the ${label}`);
      for (const name of group.families) {
        if (grouped.includes(name)) fail(where, 'families', `"${name}" is in the ${label} twice`);
        grouped.push(name);
      }
    }
    const missing = docNames.filter((name) => !grouped.includes(name));
    const extra = grouped.filter((name) => !docNames.includes(name));
    if (missing.length || extra.length)
      fail(
        where,
        'families',
        `the ${label} misses ${JSON.stringify(missing)} and adds ${JSON.stringify(extra)} against the Model column of /docs/models`,
      );
    return grouped;
  };
  const jsList = checkGroups(scriptLists[0], "orbit's list by maker");
  checkGroups(noscriptLists[0], '<noscript> list');
  familyCount = jsList.length;
  makerCount = makers.length;
}

let familyCount = 0;
let makerCount = 0;
checkFamilies();

// ---------- J6 links ----------

const githubAnchors = new Map();

function githubSlug(text) {
  let out = '';
  for (const ch of text.toLowerCase()) {
    if (ch === ' ') out += '-';
    else if (ch === '-' || ch === '_' || (ch >= '0' && ch <= '9') || ch.toLowerCase() !== ch.toUpperCase()) out += ch;
  }
  return out;
}

/** Markdown inline text without link targets and tags: "[a](b) <a name='x'></a>" becomes "a ". */
function plainHeading(text) {
  let out = '';
  let i = 0;
  while (i < text.length) {
    if (text.startsWith('](', i)) {
      const close = text.indexOf(')', i + 2);
      i = close < 0 ? text.length : close + 1;
      continue;
    }
    if (text[i] === '<') {
      const close = text.indexOf('>', i);
      i = close < 0 ? text.length : close + 1;
      continue;
    }
    out += text[i];
    i++;
  }
  return out.trim();
}

/** The anchors GitHub gives a markdown file: heading slugs (with -1, -2 for repeats) and explicit name/id anchors. */
function anchorsOf(rel) {
  if (githubAnchors.has(rel)) return githubAnchors.get(rel);
  const anchors = new Set();
  const counts = new Map();
  let fence = false;
  for (const line of readFileSync(join(REPO, rel), 'utf8').split('\n')) {
    const trimmed = line.trimStart();
    if (trimmed.startsWith('```') || trimmed.startsWith('~~~')) {
      fence = !fence;
      continue;
    }
    if (fence) continue;
    for (const key of ['name="', 'id="']) {
      let at = line.indexOf(key);
      while (at >= 0) {
        const close = line.indexOf('"', at + key.length);
        if (close > at) anchors.add(line.slice(at + key.length, close));
        at = line.indexOf(key, at + 1);
      }
    }
    let text = null;
    if (line.startsWith('#')) {
      let level = 0;
      while (line[level] === '#') level++;
      if (level <= 6 && line[level] === ' ') text = line.slice(level + 1);
    } else if (trimmed.startsWith('<h') && trimmed[2] >= '1' && trimmed[2] <= '6') {
      const open = trimmed.indexOf('>');
      const close = trimmed.indexOf('</h');
      if (open > 0 && close > open) text = trimmed.slice(open + 1, close);
    }
    if (text === null) continue;
    const slug = githubSlug(plainHeading(text));
    const count = counts.get(slug) ?? 0;
    counts.set(slug, count + 1);
    anchors.add(count ? `${slug}-${count}` : slug);
  }
  githubAnchors.set(rel, anchors);
  return anchors;
}

/** Void registers each route file on the Worker's Hono app as `app.get("<pattern>", …)`. */
const WORKER = join(SITE, 'dist', 'ssr', 'index.js');
const DOWNLOADS = [DOWNLOAD, LEGATO_DOWNLOAD, LEGATO_WIN_DOWNLOAD];
const worker = existsSync(WORKER) ? readFileSync(WORKER, 'utf8') : '';

function checkHref(where, href, label) {
  if (href.startsWith('#')) {
    const id = decodeURIComponent(href.slice(1));
    if (id && !idsOf(where).has(id)) fail(where, 'J6', `anchor ${href} ("${label}") has no element`);
    return;
  }
  const baseHref = href.split('?')[0];
  if (DOWNLOADS.includes(baseHref)) {
    if (!worker.includes(`.get("${baseHref}",`))
      fail(where, 'J6', `${href} ("${label}") has no route in dist/ssr/index.js`);
    return;
  }
  if (href.startsWith('/')) {
    const hash = href.indexOf('#');
    const path = hash < 0 ? href : href.slice(0, hash);
    if (!routePaths.has(path)) {
      const file = join(DIST, path);
      if (!(existsSync(file) && statSync(file).isFile()))
        fail(where, 'J6', `internal link ${href} ("${label}") has no page or file`);
      return;
    }
    if (hash >= 0) {
      const id = decodeURIComponent(href.slice(hash + 1));
      if (!idsOf(path).has(id)) fail(where, 'J6', `anchor ${href} ("${label}") has no element on ${path}`);
    }
    return;
  }
  if (href.startsWith('mailto:')) return;
  if (!href.startsWith('https://') && !href.startsWith('http://')) {
    fail(where, 'J6', `odd link ${href} ("${label}")`);
    return;
  }
  const url = new URL(href);
  if (url.hostname === COURSE_HOST)
    fail(where, 'J6', `link to ${COURSE_HOST}, which serves the WebGPU course: ${href}`);
  if (href.includes('docs/dashboard.md') || href.includes('docs/paged-cache.md'))
    fail(where, 'J6', `link to an internal spec: ${href}`);
  for (const ext of ['.dmg', '.exe', '.deb', '.zip', '.blockmap', '.yml']) {
    if (url.pathname.endsWith(ext)) fail(where, 'J6', `link to a release file: ${href}`);
  }
  if (url.pathname.includes('/releases') && href !== RELEASE && href !== RELEASES) {
    fail(where, 'J6', `release link that is not the latest release or the list: ${href}`);
  }
  if (label.toLowerCase().includes('download'))
    fail(where, 'J6', `download link "${label}" goes to ${href}, not ${DOWNLOADS.join(' or ')}`);
  if (href.startsWith(GITHUB_PREFIX)) {
    const rest = url.pathname.slice('/mlx-node/mlx-node/'.length);
    for (const kind of ['blob/', 'tree/']) {
      if (!rest.startsWith(kind)) continue;
      if (!rest.startsWith(`${kind}main/`)) {
        fail(where, 'J6', `GitHub link not on main: ${href}`);
        continue;
      }
      const rel = decodeURIComponent(rest.slice(`${kind}main/`.length));
      if (!existsSync(join(REPO, rel))) fail(where, 'J6', `GitHub link to a missing file: ${rel}`);
      else if (url.hash && rel.endsWith('.md') && !anchorsOf(rel).has(decodeURIComponent(url.hash.slice(1)))) {
        fail(where, 'J6', `GitHub link to a missing heading: ${rel}${url.hash}`);
      }
    }
  }
}

let linkCount = 0;
for (const route of routes) {
  const doc = page(route.path);
  if (!doc) continue;
  for (const anchor of byTag(doc, 'a')) {
    if (!('href' in anchor.attrs)) continue;
    const label = clean(textOf(anchor)) || anchor.attrs['aria-label'] || '';
    if (label.includes('{#')) fail(route.path, 'J6', `link label holds "{#": ${label}`);
    checkHref(route.path, anchor.attrs.href, label);
    linkCount++;
  }
}

// The header menus: not in the HTML while closed, so their links are read from the data the header renders.
const navLinks = navHrefs();
for (const { label, href } of navLinks) checkHref('/', href, label);

for (const [path, ids] of Object.entries(PINNED)) {
  const present = idsOf(path);
  for (const id of ids) if (!present.has(id)) fail(path, 'J6', `pinned id #${id} is missing`);
}

if (!existsSync(join(REPO, 'docs/cuda.md'))) fail('repo', 'J6', 'docs/cuda.md does not exist');

// ---------- crawl files ----------

const ROBOTS_FILE = join(DIST, 'robots.txt');
const SITEMAP_FILE = join(DIST, 'sitemap.xml');
if (!existsSync(ROBOTS_FILE)) fail('/robots.txt', 'crawl', 'missing');
else {
  const lines = readFileSync(ROBOTS_FILE, 'utf8')
    .split('\n')
    .map((line) => line.trim());
  if (!lines.includes(`Disallow: ${DOWNLOAD}`)) fail('/robots.txt', 'crawl', `no "Disallow: ${DOWNLOAD}"`);
  if (!lines.includes(`Sitemap: ${SITE_URL}/sitemap.xml`))
    fail('/robots.txt', 'crawl', `no "Sitemap: ${SITE_URL}/sitemap.xml"`);
}
let sitemapCount = 0;
if (!existsSync(SITEMAP_FILE)) fail('/sitemap.xml', 'crawl', 'missing');
else {
  const listed = [];
  for (const part of readFileSync(SITEMAP_FILE, 'utf8').split('<loc>').slice(1)) {
    const end = part.indexOf('</loc>');
    if (end < 0) fail('/sitemap.xml', 'crawl', 'a <loc> without its end');
    else listed.push(part.slice(0, end));
  }
  sitemapCount = listed.length;
  const wanted = routes.filter((route) => !route.noindex).map((route) => `${SITE_URL}${route.path}`);
  for (const url of wanted) if (!listed.includes(url)) fail('/sitemap.xml', 'crawl', `${url} is not listed`);
  for (const url of listed) if (!wanted.includes(url)) fail('/sitemap.xml', 'crawl', `${url} is not an indexed route`);
}
if (!(existsSync(WORKER) && readFileSync(WORKER, 'utf8').includes('.get("/portato",')))
  fail('/portato', 'crawl', 'the redirect to / is not in dist/ssr/index.js');

// Every id the old /portato page had (its build of 2026-12-06, React's generated ids left out): the redirect keeps a
// link's hash, so each one needs a target on /.
const OLD_PORTATO_IDS = [
  'app',
  'content',
  'chat-work-title',
  'work',
  'control-panel',
  'control-panel-title',
  'control-panel-caption',
  'remote',
  'remote-title',
  'in-the-box-title',
  'menu-bar-title',
  'local',
  'local-title',
  'download',
  'download-title',
  'places-title',
];
{
  const present = idsOf('/');
  for (const id of OLD_PORTATO_IDS)
    if (!present.has(id)) fail('/portato', 'crawl', `the old page's #${id} has no target on /`);
}

// ---------- assets ----------
// Every image, icon, og:image, stylesheet and script URL in the built HTML, and every url() in the stylesheets it
// links, is a file in dist/client. An asset on another host fails too: the site serves its own files.

/** The URLs of a srcset value: "a.webp 1x, b.webp 2x" gives a.webp and b.webp. */
function srcsetUrls(value) {
  return value
    .split(',')
    .map((part) => part.trim().split(' ')[0])
    .filter((url) => url !== '');
}

/** The url() targets of a stylesheet, quotes dropped. */
function cssUrls(css) {
  const out = [];
  let at = css.indexOf('url(');
  while (at >= 0) {
    const close = css.indexOf(')', at);
    if (close < 0) break;
    let url = css.slice(at + 4, close).trim();
    if ((url.startsWith('"') && url.endsWith('"')) || (url.startsWith("'") && url.endsWith("'")))
      url = url.slice(1, -1);
    out.push(url);
    at = css.indexOf('url(', close);
  }
  return out;
}

/** The dist path an asset URL names, relative to the page or stylesheet at `base`; null when it needs no file. */
function assetPath(url, base) {
  if (url.startsWith('data:') || url.startsWith('#') || url === '') return null;
  let path;
  if (url.startsWith(`${SITE_URL}/`)) path = url.slice(SITE_URL.length);
  else if (url.startsWith('//') || url.includes('://')) return { external: url };
  else if (url.startsWith('/')) path = url;
  else path = new URL(url, `https://site.invalid${base}`).pathname;
  for (const cut of ['?', '#']) {
    const at = path.indexOf(cut);
    if (at >= 0) path = path.slice(0, at);
  }
  return { path: decodeURIComponent(path) };
}

const stylesheets = new Set();
let assetCount = 0;
function checkAsset(where, url, what) {
  const resolved = assetPath(url, where);
  if (resolved === null) return;
  assetCount++;
  if (resolved.external) {
    fail(where, 'assets', `${what} is on another host: ${resolved.external}`);
    return;
  }
  // A share card is drawn by routes/og/[...path].ts, not shipped as a file.
  if (what === 'og:image' && resolved.path.startsWith('/og/') && routeForOgImage(resolved.path.slice(4))) return;
  const file = join(DIST, resolved.path);
  if (!(existsSync(file) && statSync(file).isFile()))
    fail(where, 'assets', `${what} ${url} is not a file in dist/client`);
  else if (what === 'stylesheet') stylesheets.add(resolved.path);
}

const ASSET_META = ['og:image', 'twitter:image'];
for (const route of routes) {
  const doc = page(route.path);
  if (!doc) continue;
  const where = route.path;
  const mockElements = mocksOf.get(route.path).flatMap((mock) => [mock, ...all(mock, () => true)]);
  for (const element of [...all(doc, () => true), ...mockElements]) {
    const { tag, attrs } = element;
    if ((tag === 'img' || tag === 'source' || tag === 'script' || tag === 'video' || tag === 'audio') && attrs.src) {
      checkAsset(where, attrs.src, `<${tag}> src`);
    }
    if ((tag === 'img' || tag === 'source') && attrs.srcset) {
      for (const url of srcsetUrls(attrs.srcset)) checkAsset(where, url, `<${tag}> srcset`);
    }
    if (tag === 'video' && attrs.poster) checkAsset(where, attrs.poster, '<video> poster');
    if (tag === 'link' && attrs.href) {
      const rel = (attrs.rel ?? '').toLowerCase().split(' ');
      if (rel.includes('canonical') || rel.includes('alternate')) continue;
      checkAsset(where, attrs.href, rel.includes('stylesheet') ? 'stylesheet' : `<link rel="${attrs.rel ?? ''}">`);
    }
    if (tag === 'meta' && (ASSET_META.includes(attrs.property) || ASSET_META.includes(attrs.name)) && attrs.content) {
      checkAsset(where, attrs.content, attrs.property ?? attrs.name);
    }
  }
}
for (const sheet of stylesheets) {
  for (const url of cssUrls(readFileSync(join(DIST, sheet), 'utf8'))) checkAsset(sheet, url, 'url() in CSS');
}

// ---------- screenshots ----------

const SHOTS = '/shots/';
let shotFilesScanned = 0;
if (existsSync(join(DIST, 'shots'))) fail('dist/client', 'screenshots', 'a shots/ folder is shipped');
{
  const walkFiles = (dir) => {
    for (const name of readdirSync(dir)) {
      const path = join(dir, name);
      if (statSync(path).isDirectory()) walkFiles(path);
      else if (name.endsWith('.html') || name.endsWith('.css') || name.endsWith('.js')) {
        shotFilesScanned++;
        if (readFileSync(path, 'utf8').includes(SHOTS))
          fail(path.slice(DIST.length), 'screenshots', `names ${SHOTS}, a screenshot folder the site no longer has`);
      }
    }
  };
  walkFiles(DIST);
}

// ---------- J6 frontmatter ----------

function frontmatter(text) {
  const out = {};
  if (!text.startsWith('---\n')) return out;
  const end = text.indexOf('\n---', 4);
  for (const line of text.slice(4, end).split('\n')) {
    const colon = line.indexOf(':');
    if (colon < 0) continue;
    let value = line.slice(colon + 1).trim();
    if (value.length >= 2 && value[0] === "'" && value[value.length - 1] === "'")
      value = value.slice(1, -1).split("''").join("'");
    else if (value.length >= 2 && value[0] === '"' && value[value.length - 1] === '"') value = value.slice(1, -1);
    out[line.slice(0, colon).trim()] = value;
  }
  return out;
}

const titlesSeen = new Map();
const docsDir = join(SITE, 'pages', 'docs');
for (const name of readdirSync(docsDir).filter((file) => file.endsWith('.md'))) {
  const path = name === 'index.md' ? '/docs' : `/docs/${name.slice(0, -3)}`;
  const where = `pages/docs/${name}`;
  const fm = frontmatter(readFileSync(join(docsDir, name), 'utf8'));
  const route = routes.find((entry) => entry.path === path);
  if (!route) {
    fail(where, 'J6', `no route ${path} in routes.ts`);
    continue;
  }
  if (fm.title !== route.title) fail(where, 'J6', `frontmatter title "${fm.title}" is not "${route.title}"`);
  if (fm.description !== route.description) fail(where, 'J6', 'frontmatter description is not the one in routes.ts');
  if (titlesSeen.has(fm.title))
    fail(where, 'J6', `title "${fm.title}" is also the title of ${titlesSeen.get(fm.title)}`);
  titlesSeen.set(fm.title, where);
}

// ---------- notices ----------

const NOTICES_FILE = join(DIST, 'third-party-notices.txt');
const LOBEHUB_COPYRIGHT = 'Copyright (c) 2023 LobeHub';
const MIT_PERMISSION =
  'Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated ' +
  'documentation files (the "Software"), to deal in the Software without restriction, including without limitation ' +
  'the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to ' +
  'permit persons to whom the Software is furnished to do so, subject to the following conditions: The above copyright ' +
  'notice and this permission notice shall be included in all copies or substantial portions of the Software.';

/** Runs of white space as one space, so a text wrapped at other columns still matches. */
function squash(text) {
  let out = '';
  let gap = false;
  for (const ch of text) {
    if (isSpace(ch)) gap = out !== '';
    else {
      if (gap) out += ' ';
      gap = false;
      out += ch;
    }
  }
  return out;
}

function licenseFiles(dir) {
  const out = [];
  for (const name of readdirSync(dir)) {
    const path = join(dir, name);
    if (statSync(path).isDirectory()) out.push(...licenseFiles(path));
    else if (name === 'LICENSE') out.push(path);
  }
  return out;
}

const vendoredLicenses = licenseFiles(join(SITE, 'src'));
if (!existsSync(NOTICES_FILE)) fail('/third-party-notices.txt', 'notices', 'the file is missing');
else {
  const notices = readFileSync(NOTICES_FILE, 'utf8');
  for (const file of vendoredLicenses) {
    if (!notices.includes(readFileSync(file, 'utf8').trim()))
      fail('/third-party-notices.txt', 'notices', `the text of ${file.slice(SITE.length + 1)} is missing`);
  }
  const lobe = notices.split('-'.repeat(72)).filter((section) => section.includes(LOBEHUB_COPYRIGHT));
  if (lobe.length === 0) fail('/third-party-notices.txt', 'notices', `no "${LOBEHUB_COPYRIGHT}" line`);
  else if (!lobe.some((section) => squash(section).includes(MIT_PERMISSION)))
    fail('/third-party-notices.txt', 'notices', `the "${LOBEHUB_COPYRIGHT}" section has no MIT permission text`);
}

// ---------- report ----------

console.log(
  `check-site: ${routes.length} routes, ${linkCount} links, ${navLinks.length} header menu links, ` +
    `${Object.values(PINNED).flat().length} pinned ids, ${titlesSeen.size} docs pages, ${assetCount} asset URLs ` +
    `${sitemapCount} sitemap URLs, ` +
    `(${stylesheets.size} stylesheets), ${mockCount} mocks with ${mockLinkCount} links, ${frameCount} frames, ` +
    `${shotFilesScanned} files free of ${SHOTS}, ` +
    `${familyCount} families of ` +
    `${makerCount} makers, ${vendoredLicenses.length} vendored licenses in the notices, SITE_URL ${SITE_URL}`,
);
if (failures.length) {
  for (const line of failures) console.error(`  ${line}`);
  console.error(`check-site: ${failures.length} failure(s)`);
  process.exit(1);
}
console.log('check-site: ok');
