import { execFileSync } from 'node:child_process';
import { existsSync, readFileSync, readdirSync, statSync } from 'node:fs';
import { dirname, join, relative, sep } from 'node:path';
import { fileURLToPath } from 'node:url';

import { beforeAll, describe, expect, it } from 'vite-plus/test';

import { PDFJS_WORKER, pdfjsBase, pdfjsFiles } from '../ui/pdfjs-assets.js';
import { entryCount, LICENSES_FILE, NOTICES_FILE, readLicenseData } from '../ui/src/lib/licenses.js';
import { packageDir } from '../ui/third-party-sources.js';

// The published tarball must ship the built Vite SPA under `web/`, not just the server `dist/`. `tsc -b` (what CI
// runs before publish) never builds `web/`, and `web/` is gitignored, so this asserts both that `build:ui` produces
// the SPA and that `npm publish`'s file list would include it.

const here = dirname(fileURLToPath(import.meta.url));
const dashboardDir = join(here, '..');
const webDir = join(dashboardDir, 'web');
const assetsDir = join(webDir, 'assets');

/**
 * Ceilings in bytes that only an accident reaches: a whole library or its locales pulled in, source maps, a second
 * copy of a dependency. Features grow the bundle and stay far below them (main JS 3.27 MB with pdf.js, the code
 * highlighter's worker 1.49 MB with Shiki and its 29 grammars, CSS 429 KB on 2026-11-30; main JS reached ~4.02 MB
 * after Settings > Coding Skills GUI with no new dependencies; CSS 622 KB with the Images page; main JS went from 4.22 to
 * 4.56 MB and CSS from 633 to 729 KB with Personal on 2026-12-22, all of it the app's own code but 8 KB; with the
 * generated views beside it main JS is 4.77 MB and CSS 798 KB; main JS was 4.9997 MB on 2026-12-30, and motion 15 adds
 * 8 KB).
 */
const JS_CAP_BYTES = 5_500_000;
const WORKER_CAP_BYTES = 2_500_000;
const CSS_CAP_BYTES = 900_000;
/** The one worker chunk: the code highlighter's tokenizer (`ui/src/lib/code-highlight.worker.ts`). */
const WORKER_PREFIX = 'code-highlight.worker-';
const FONTS_CAP_BYTES = 230_000;
/** `third-party-licenses.json`: 238 KB on 2026-12-01 (113 entries, 46 distinct texts; Vite+ core's text is 108 KB). */
const LICENSES_CAP_BYTES = 400_000;

/** Strings only the dev harness carries. None may reach `web/`. */
const HARNESS_STRINGS = ['__gallery', 'dev-fixture', '.dev-home', 'mlx:dev-', 'dev-open'];

/**
 * Every URL the shipped JS may hold, by prefix. None is fetched at run time (CSP `connect-src 'self'`): XML namespace
 * names, the parse bases of a router and of pdf.js, library help text, pdf.js's licence notice, and the Hugging Face
 * model page and the web search providers' key and billing pages that links open in the system browser. A new URL
 * fails here so somebody looks at it.
 */
const JS_URL_PREFIXES = [
  'http://www.w3.org/',
  'http://ns.adobe.com/',
  'http://www.xfa.org/schema/',
  'http://www.apache.org/licenses/',
  'http://localhost',
  'http://127.0.0.1',
  'https://react.dev/errors/',
  'https://reactrouter.com/en/main/routers/picking-a-router',
  'https://foo.bar',
  'http://example.com',
  'https://github.com/ungap/url-search-params',
  'https://github.com/syntax-tree/hast-util-to-jsx-runtime',
  'https://huggingface.co/',
  'https://dashboard.exa.ai',
  'https://platform.deepseek.com',
  'https://api-dashboard.search.brave.com',
  'https://www.firecrawl.dev/app',
  'https://cli.github.com',
  // Settings › Integrations › 1Password: Get the app.
  'https://1password.com/downloads/',
  // What's new: Full changelog.
  'https://portato.si/changelog',
  // Settings › Remote › How it works: Read the guide.
  'https://portato.si/docs/portato#remote',
  // Export for debug: Open an issue.
  'https://github.com/mlx-node/mlx-node/issues/new',
  // Voice input without a speech model: How to add it.
  'https://github.com/mlx-node/mlx-node/blob/main/packages/desktop/README.md',
  // Gmail: Open in Gmail on a sent draft and Check in Gmail (Sent mail) of a draft whose delivery is unknown, in the
  // draft's account (`/mail/?authuser=<address>`): links the person opens, not requests.
  'https://mail.google.com/mail/',
  // Generated views: Open in Maps, a search for the place that the person opens.
  'https://www.google.com/maps/search/',
  // The browser tools' bad-request sentence (`browser-result-text.ts`), which the transcript parses: an example the
  // model reads, not a request.
  'https://example.com',
  // Password book: the text of a login whose only website is http, never a request.
  'http://{host}',
];

function endsWith(name: string, suffix: string): boolean {
  return name.length > suffix.length && name.slice(name.length - suffix.length) === suffix;
}

function assetNames(): string[] {
  return existsSync(assetsDir) ? readdirSync(assetsDir) : [];
}

function filesUnder(dir: string): string[] {
  const out: string[] = [];
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const path = join(dir, entry.name);
    if (entry.isDirectory()) out.push(...filesUnder(path));
    else out.push(path);
  }
  return out;
}

function isScript(path: string): boolean {
  return endsWith(path, '.js') || endsWith(path, '.mjs');
}

/** `path` under `web/`, with `/` between folders. */
function underWeb(path: string): string {
  return relative(webDir, path).split(sep).join('/');
}

/** Every script under `web/`, at any depth, as a path under it. */
function shippedScripts(): string[] {
  return filesUnder(webDir).filter(isScript).map(underWeb).sort();
}

/** The scripts pdf.js loads by URL (its worker and the decoders that worker imports), as paths under `web/`. */
function pdfjsScripts(): string[] {
  const base = pdfjsBase();
  return pdfjsFiles()
    .map(([published]) => `${base}/${published}`)
    .filter(isScript);
}

/**
 * The text with comments cut out. `cssComments` cuts every `/* … *\/`; otherwise only license banners (`/*!`) go,
 * because a minified script may hold `/*` inside a string.
 */
function withoutComments(text: string, cssComments: boolean): string {
  let out = '';
  let at = 0;
  while (at < text.length) {
    const open = text.indexOf('/*', at);
    if (open === -1) break;
    const banner = text[open + 2] === '!';
    const close = text.indexOf('*/', open + 2);
    if (!cssComments && !banner) {
      out += text.slice(at, open + 2);
      at = open + 2;
      continue;
    }
    out += text.slice(at, open);
    at = close === -1 ? text.length : close + 2;
  }
  return out + text.slice(at);
}

/** Each `http://` / `https://` URL in `text`, up to the first quote, backquote, space, paren or `$`. */
function urlsIn(text: string): string[] {
  const found: string[] = [];
  const stops = new Set(['"', "'", '`', ' ', ')', '$', '\n', '<', '>']);
  for (const scheme of ['http://', 'https://']) {
    let at = text.indexOf(scheme);
    while (at !== -1) {
      let end = at + scheme.length;
      while (end < text.length && !stops.has(text[end])) end += 1;
      found.push(text.slice(at, end));
      at = text.indexOf(scheme, end);
    }
  }
  return found;
}

/**
 * The value of the `src` attribute of the module script `web/index.html` references, without a leading `/`.
 *
 * Resolving through the HTML rather than globbing `web/assets/*.js` matters: a stale sibling asset left by an earlier
 * build would satisfy a glob while the browser loads something else.
 */
function attributeAfter(html: string, marker: string, attribute: string): string | null {
  const tag = html.indexOf(marker);
  if (tag === -1) return null;
  const tagEnd = html.indexOf('>', tag);
  const key = `${attribute}="`;
  const start = html.indexOf(key, tag);
  if (start === -1 || (tagEnd !== -1 && start > tagEnd)) return null;
  const end = html.indexOf('"', start + key.length);
  if (end === -1) return null;
  const value = html.slice(start + key.length, end);
  return value.startsWith('/') ? value.slice(1) : value;
}

function servedFile(marker: string, attribute: string): { path: string; text: string } {
  const html = readFileSync(join(webDir, 'index.html'), 'utf8');
  const relative = attributeAfter(html, marker, attribute);
  if (relative === null || !relative.startsWith('assets/')) {
    throw new Error(`web/index.html references no hashed asset for ${marker}:\n${html}`);
  }
  const path = join(webDir, relative);
  return { path, text: readFileSync(path, 'utf8') };
}

function servedBundle(): string {
  return servedFile('<script type="module"', 'src').text;
}

function servedStyles(): { path: string; text: string } {
  return servedFile('<link rel="stylesheet"', 'href');
}

/** The highlighter's worker chunk; the main bundle starts it by this file name. */
function workerFile(): { name: string; path: string; text: string } {
  const names = assetNames().filter((name) => name.startsWith(WORKER_PREFIX) && endsWith(name, '.js'));
  if (names.length !== 1)
    throw new Error(`web/assets holds ${names.length} highlighter worker chunks: ${names.join(', ')}`);
  const name = names[0]!;
  const path = join(assetsDir, name);
  return { name, path, text: readFileSync(path, 'utf8') };
}

/** Every package the dashboard uses. A package that is added or comes back must be added here on purpose. */
const DEPENDENCIES = [
  '@huggingface/hub',
  '@mlx-node/agent',
  '@mlx-node/asr',
  '@mlx-node/genui',
  '@mlx-node/image',
  '@mlx-node/lm',
  '@mlx-node/server',
  '@napi-rs/keyring',
  'drizzle-orm',
  'tldts',
];
const DEV_DEPENDENCIES = [
  '@fontsource-variable/geist',
  '@fontsource-variable/geist-mono',
  '@fontsource-variable/inter',
  '@radix-ui/react-dialog',
  '@radix-ui/react-dropdown-menu',
  '@radix-ui/react-popover',
  '@radix-ui/react-select',
  '@radix-ui/react-switch',
  '@radix-ui/react-tabs',
  '@radix-ui/react-tooltip',
  '@shikijs/engine-javascript',
  '@shikijs/langs',
  '@shikijs/primitive',
  '@tailwindcss/vite',
  '@types/node',
  '@types/react',
  '@types/react-dom',
  '@vitejs/plugin-react',
  'clsx',
  'happy-dom',
  'lucide-react',
  'markstream-react',
  'motion',
  'oxc-parser',
  'pdfjs-dist',
  'playwright-core',
  'react',
  'react-dom',
  'react-router-dom',
  'stream-markdown-parser',
  'tailwindcss',
  'tm-grammars',
  'typescript',
  'vite',
  'vite-plus',
];

describe('dashboard package dependencies', () => {
  it('lists exactly the packages the dashboard uses', () => {
    const manifest = JSON.parse(readFileSync(join(dashboardDir, 'package.json'), 'utf8')) as {
      dependencies?: Record<string, string>;
      devDependencies?: Record<string, string>;
      peerDependencies?: Record<string, string>;
      optionalDependencies?: Record<string, string>;
    };
    expect(Object.keys(manifest.dependencies ?? {}).sort()).toEqual(DEPENDENCIES);
    expect(Object.keys(manifest.devDependencies ?? {}).sort()).toEqual(DEV_DEPENDENCIES);
    expect(Object.keys(manifest.peerDependencies ?? {})).toEqual([]);
    expect(Object.keys(manifest.optionalDependencies ?? {})).toEqual([]);
  });
});

describe('dashboard npm pack ships the SPA', () => {
  beforeAll(() => {
    // Build the SPA exactly as `prepack` / the CI publish step does. The runner's NODE_ENV=test would give Vite a
    // development React build.
    execFileSync('yarn', ['build:ui'], {
      cwd: dashboardDir,
      stdio: 'pipe',
      env: { ...process.env, NODE_ENV: 'production' },
    });
  }, 180_000);

  it('build:ui emits web/index.html and a hashed asset', () => {
    expect(existsSync(join(webDir, 'index.html'))).toBe(true);
    expect(assetNames().some((name) => endsWith(name, '.js') || endsWith(name, '.css'))).toBe(true);
  });

  it('npm pack file list includes the SPA', () => {
    const stdout = execFileSync('npm', ['pack', '--dry-run', '--json', '--ignore-scripts'], {
      cwd: dashboardDir,
      encoding: 'utf8',
      stdio: ['ignore', 'pipe', 'pipe'],
    });
    // npm's --json shape has moved across releases: an array of results, a
    // bare result object, or (npm 12) a map keyed by package name.
    const parsed = JSON.parse(stdout) as unknown;
    const results: Array<{ files: Array<{ path: string }> }> = Array.isArray(parsed)
      ? parsed
      : 'files' in (parsed as object)
        ? [parsed as { files: Array<{ path: string }> }]
        : Object.values(parsed as Record<string, { files: Array<{ path: string }> }>);
    const packed = results[0]!.files.map((f) => f.path);

    expect(packed).toContain('web/index.html');
    expect(packed.some((p) => p.startsWith('web/assets/') && p.length > 'web/assets/'.length)).toBe(true);
    // The app skills bundles and the web tool server the Chat and Work agents start.
    expect(packed).toContain('skills/manifest.json');
    expect(packed).toContain('skills/own/chat-web/skills/web-tools/SKILL.md');
    expect(packed).toContain('skills/own/portato/skills/portato-help/SKILL.md');
    expect(packed).toContain('skills/own/portato-browser/skills/browser-tools/SKILL.md');
    expect(packed.some((p) => p.startsWith('skills/own/portato/skills/portato-help/references/'))).toBe(true);
    expect(packed).not.toContain('skills/own/deepseek/skills/deepseek-search/SKILL.md');
    expect(packed.some((p) => p.startsWith('skills/vendor/'))).toBe(false);
    expect(packed).toContain('dist/chat/web/server.js');
    expect(packed).toContain('dist/chat/web/adapters/firecrawl.js');
  });

  it('bundles exactly six woff2 fonts and nothing loads a font from elsewhere', () => {
    const fonts = assetNames().filter((name) => endsWith(name, '.woff2'));
    expect(fonts).toHaveLength(6);
    const bytes = fonts.reduce((sum, name) => sum + statSync(join(assetsDir, name)).size, 0);
    expect(bytes).toBeLessThanOrEqual(FONTS_CAP_BYTES);
    const css = servedStyles().text;
    for (const name of fonts) expect(css).toContain(`/assets/${name}`);
  });

  it('holds no remote URL in the built CSS outside a comment', () => {
    expect(urlsIn(withoutComments(servedStyles().text, true))).toEqual([]);
  });

  it('holds no URL in the built JS other than the listed non-request ones', () => {
    for (const path of shippedScripts()) {
      const urls = urlsIn(withoutComments(readFileSync(join(webDir, path), 'utf8'), false));
      const unlisted = urls.filter((url) => {
        if (url === 'http://' || url === 'https://') return false;
        // The base of the page of a GitHub reference, a link that the person opens. Exact, so it lists no other URL.
        if (url === 'https://github.com/') return false;
        return !JS_URL_PREFIXES.some((prefix) => url.startsWith(prefix));
      });
      expect({ path, unlisted }).toEqual({ path, unlisted: [] });
    }
  });

  it('carries nothing of the dev harness', () => {
    expect(existsSync(join(webDir, 'dev'))).toBe(false);
    for (const file of filesUnder(webDir)) {
      if (endsWith(file, '.woff2')) continue;
      const text = readFileSync(file, 'utf8');
      for (const marker of HARNESS_STRINGS)
        expect({ file, marker, found: text.includes(marker) }).toEqual({ file, marker, found: false });
    }
  });

  it('writes the license list and its text twin at the web root, from the bundle', () => {
    const jsonPath = join(webDir, LICENSES_FILE);
    const textPath = join(webDir, NOTICES_FILE);
    expect(existsSync(jsonPath)).toBe(true);
    expect(existsSync(textPath)).toBe(true);
    expect(statSync(jsonPath).size).toBeLessThanOrEqual(LICENSES_CAP_BYTES);
    const data = readLicenseData(JSON.parse(readFileSync(jsonPath, 'utf8')));
    expect(data).not.toBeNull();
    const names = new Set(data!.groups.flatMap((group) => group.entries.map((entry) => entry.name)));
    // `oniguruma-to-es` ships only in the highlighter's worker; tailwindcss only as generated styles.
    for (const name of [
      'Portato',
      'react',
      '@shikijs/langs',
      'oniguruma-to-es',
      'pdfjs-dist',
      '@fontsource-variable/geist',
      '@fontsource-variable/geist-mono',
      '@fontsource-variable/inter',
      'tailwindcss',
      'Arc',
      'Arc Pro activity terrain',
      'Arc Pro feature launch',
      'Arc Pro trial banner',
      'TOML grammar',
      'YAML grammar',
    ]) {
      expect([name, names.has(name)]).toEqual([name, true]);
    }
    // Parsed by the build but shaken out of the bundle.
    for (const name of ['react-router-dom', 'cookie']) expect([name, names.has(name)]).toEqual([name, false]);
    for (const group of data!.groups) {
      for (const entry of group.entries) {
        const hasTerms = entry.texts.length > 0 || entry.file !== undefined || entry.terms !== undefined;
        expect([entry.name, hasTerms]).toEqual([entry.name, true]);
        const empty = entry.texts.filter((index) => (data!.texts[index] ?? '').trim().length === 0);
        expect([entry.name, empty]).toEqual([entry.name, []]);
      }
    }
    // Vite's module preload polyfill is compiled into the main chunk: its package's license must ship.
    const vite = JSON.parse(readFileSync(join(packageDir('vite'), 'package.json'), 'utf8')) as { name: string };
    const viteEntry = data!.groups.flatMap((group) => group.entries).find((entry) => entry.name === vite.name);
    expect(viteEntry?.note).toContain('vite/modulepreload-polyfill.js');
    const viteText = (viteEntry?.texts ?? []).map((index) => data!.texts[index]).join('\n');
    expect(viteText).toContain('Copyright (c) 2019-present, VoidZero Inc. and Vite contributors');
    const text = readFileSync(textPath, 'utf8');
    expect(text.startsWith('Third-party software in Portato')).toBe(true);
    expect(text).toContain('Copyright (c) 2015 FichteFoll');
    expect(entryCount(data!.groups)).toBeGreaterThan(100);
    // The texts reach the page only by fetch: none is compiled into the main chunk.
    expect(servedBundle()).not.toContain('Copyright (c) 2015 FichteFoll');
  });

  // markstream's optional peers load by `import()` and must stay inlined, so the page is one main chunk; the
  // highlighter's grammars live only in its worker, which is one chunk too. pdf.js's own scripts ship as copies.
  it('stays inside the size caps: one main JS chunk, one worker chunk, the pdf.js scripts and one stylesheet', () => {
    const main = servedFile('<script type="module"', 'src');
    const worker = workerFile();
    const pdfjs = pdfjsScripts();
    expect(pdfjs).toContain(`${pdfjsBase()}/${PDFJS_WORKER}`);
    expect(shippedScripts()).toEqual([underWeb(main.path), underWeb(worker.path), ...pdfjs].sort());
    const sheets = assetNames().filter((name) => endsWith(name, '.css'));
    expect(sheets).toHaveLength(1);
    expect(main.text).toContain(`/assets/${worker.name}`);
    expect(statSync(main.path).size).toBeLessThanOrEqual(JS_CAP_BYTES);
    expect(statSync(worker.path).size).toBeLessThanOrEqual(WORKER_CAP_BYTES);
    expect(statSync(servedStyles().path).size).toBeLessThanOrEqual(CSS_CAP_BYTES);
  });
});

/**
 * The Cache-page fixes must survive the BUILD, not merely exist in `ui/src`.
 *
 * This suite exists because of how the defects were found: the served bundle
 * was searched for `sidecarCount`, `sidecarBytes`, `coldHits`, `coldMisses` and
 * `coldBytesRestored` and contained ZERO occurrences of any of them, while the
 * API had been serving all five for months. Over half the bytes on the Usage
 * tile were unlabelled because the SPA never asked. Page tests mount the
 * components straight from `ui/src`, so they pass on source alone and cannot
 * notice a `web/` that was never rebuilt.
 *
 * Assertions are POSITIVE first. An absence-only suite passes against an empty
 * file, a 404 page, or a build that silently produced nothing.
 *
 * Every string below is a plain literal in `cache.tsx`, chosen so minification
 * cannot dissolve it: mangling renames bindings, never string contents, and
 * none of these sit inside a template hole. Model family names are deliberately
 * NOT asserted: the empty-state hint builds them from the API's
 * `restoreFamilies`, so they do not appear in the bundle at all.
 */
describe('the served bundle carries the permission mode names', () => {
  it('holds the new route and texts, and no old one', () => {
    const bundle = servedBundle();
    expect(bundle).toContain('/permission-mode');
    expect(bundle).toContain('Switch to Bypass in this conversation?');
    expect(bundle).toContain('Allowed by bypass');
    for (const old of ['/bypass`', "/bypass'", '/bypass"', 'Bypass permissions', 'Bypass on', 'Bypass off']) {
      expect([old, bundle.includes(old)]).toEqual([old, false]);
    }
  });
});

describe('the served bundle carries the Cache-page fixes', () => {
  it('names both cold-tier object kinds in the shipped JS', () => {
    const bundle = servedBundle();
    // The tile and the chart count the same thing, and the chart says so in its title.
    expect(bundle).toContain('Objects by age');
    // `sidecarCount` and `sidecarBytes` reach the browser as rendered text.
    expect(bundle).toContain('blocks and state sidecars');
    expect(bundle).toContain('state sidecar');
    expect(bundle).toContain(' sidecars');
    // The cache health counters the API serves.
    expect(bundle).toContain('Cache health');
    expect(bundle).toContain('acceptance bar: 0');
  });

  it('ships the scoped hit rate and the saturating percent rules', () => {
    const bundle = servedBundle();
    // The hit rate is labelled with the scope it was computed over.
    expect(bundle).toContain('this cache only');
    expect(bundle).toContain('no lookups recorded for this cache');
    // The saturation literals only exist if the rounding fix is compiled in.
    expect(bundle).toContain('>99%');
    expect(bundle).toContain('<1%');
  });

  it('no longer hardcodes a single restore family in the empty state', () => {
    const bundle = servedBundle();
    // The family list is served over the wire so it cannot drift from the native gate.
    expect(bundle).not.toContain('qwen3 dense');
    expect(bundle).toContain('restore-eligible family');
  });
});
