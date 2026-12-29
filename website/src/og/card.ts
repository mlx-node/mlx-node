import { WORDMARK, X_GRADIENT } from '@/brand/wordmark';
import benchmarks from '@/data/benchmarks.json';
import { countWord, families, platforms, statusLabel } from '@/data/models';
import { packages } from '@/data/packages';
import type { RouteMeta } from '@/data/routes';
import { releasedEntries } from '@/portato/changelog';
import geistMonoFont from '@fontsource-variable/geist-mono/files/geist-mono-latin-wght-normal.woff2?inline';
import geistFont from '@fontsource-variable/geist/files/geist-latin-wght-normal.woff2?inline';
import interFont from '@fontsource-variable/inter/files/inter-latin-wght-normal.woff2?inline';
import { html, raw, type HtmlEscapedString } from 'void/html';
import type { ImageFont } from 'void/image';

type OgFont = 'Geist' | 'Geist Mono' | 'Inter';

function fontBytes(dataUrl: string): Uint8Array {
  const text = atob(dataUrl.slice(dataUrl.indexOf(',') + 1));
  const out = new Uint8Array(text.length);
  for (let i = 0; i < text.length; i++) out[i] = text.charCodeAt(i);
  return out;
}

/** The site's own variable faces, so the card sets type like the page. */
export const OG_FONTS: ImageFont<OgFont, Uint8Array>[] = [
  { name: 'Geist', data: fontBytes(geistFont) },
  { name: 'Geist Mono', data: fontBytes(geistMonoFont) },
  { name: 'Inter', data: fontBytes(interFont) },
];

const DEVICES = ['Apple Silicon Mac', 'NVIDIA DGX Spark', 'NVIDIA RTX Spark'];

// The site's dark theme (pages/style.css). Cards draw dark only: a share preview has no theme to follow.
const STYLE = `
* { box-sizing: border-box; margin: 0; padding: 0; }
html, body { width: 1200px; height: 630px; overflow: hidden; }
body {
  background: oklch(19% 0 0);
  color: oklch(96% 0 0);
  font-family: Inter, sans-serif;
  -webkit-font-smoothing: antialiased;
}
.card { width: 1200px; height: 630px; padding: 60px 72px 52px; display: flex; flex-direction: column; }
.brand { display: flex; align-items: center; gap: 18px; height: 56px; font-family: Geist; font-weight: 500; font-size: 34px; letter-spacing: -0.01em; }
.brand img { width: 56px; height: 56px; border-radius: 13px; }
.body { flex: 1; min-height: 0; display: flex; flex-direction: column; justify-content: center; gap: 24px; }
h1 { font-family: Geist; font-weight: 500; font-size: 76px; line-height: 1.06; letter-spacing: -0.03em; text-wrap: balance; }
h1.code { font-family: 'Geist Mono'; font-size: 66px; letter-spacing: -0.04em; }
.lead { max-width: 1000px; font-size: 30px; line-height: 1.4; color: oklch(77% 0 0); text-wrap: balance; }
.nb { white-space: nowrap; }
.foot { font-family: 'Geist Mono'; font-size: 22px; color: oklch(62% 0 0); }
.chips { display: flex; flex-wrap: wrap; gap: 12px; list-style: none; margin-top: 8px; }
.chips li { padding: 10px 22px; border: 1.5px solid oklch(36% 0 0); border-radius: 999px; font-size: 26px; line-height: 1.2; }
.chips.small { gap: 10px; }
.chips.small li { padding: 7px 16px; font-size: 21px; }
.install { align-self: flex-start; display: flex; gap: 16px; margin-top: 8px; padding: 16px 26px; font-family: 'Geist Mono'; font-size: 26px; background: oklch(21.5% 0 0); border: 1.5px solid oklch(29% 0 0); border-radius: 14px; }
.install span { color: #e8844f; }
.rows { list-style: none; margin-top: 4px; border-top: 1.5px solid oklch(29% 0 0); }
.rows li { display: flex; align-items: center; gap: 24px; padding: 13px 0; border-bottom: 1.5px solid oklch(29% 0 0); font-size: 26px; }
.rows .name { flex: 1; }
.rows .backend { font-family: 'Geist Mono'; font-size: 21px; color: oklch(77% 0 0); }
.badge { padding: 4px 14px; border-radius: 999px; font-size: 20px; font-weight: 500; }
.badge.supported { color: oklch(79% 0.14 162); background: color-mix(in oklab, oklch(79% 0.14 162) 14%, transparent); }
.badge.preview { color: oklch(83% 0.12 78); background: color-mix(in oklab, oklch(83% 0.12 78) 14%, transparent); }
.list { list-style: none; display: flex; flex-direction: column; gap: 14px; }
.list li { display: flex; align-items: baseline; gap: 18px; font-size: 28px; line-height: 1.3; }
.list li::before { content: ''; flex: none; width: 9px; height: 9px; border-radius: 50%; background: #e8844f; transform: translateY(-5px); }
.split { flex-direction: row; align-items: center; justify-content: space-between; gap: 56px; }
.split .text { width: 430px; display: flex; flex-direction: column; gap: 20px; }
.split h1 { font-size: 62px; }
.split .lead { font-size: 26px; }
.note { font-size: 21px; line-height: 1.5; color: oklch(62% 0 0); }
.chart { width: 570px; display: flex; flex-direction: column; gap: 16px; }
.legend { display: flex; gap: 28px; font-size: 21px; color: oklch(77% 0 0); }
.legend span { display: flex; align-items: center; gap: 10px; }
.legend span::before { content: ''; width: 14px; height: 14px; border-radius: 4px; background: oklch(45% 0 0); }
.legend .mlx::before, .bar.mlx { background: #e8844f; }
.group { display: flex; flex-direction: column; gap: 6px; }
.group .tokens { font-size: 20px; color: oklch(62% 0 0); }
.barrow { display: flex; align-items: center; gap: 12px; }
.bar { height: 24px; border-radius: 0 6px 6px 0; background: oklch(45% 0 0); }
.barrow span { font-family: 'Geist Mono'; font-size: 20px; color: oklch(77% 0 0); }
.unit { font-size: 20px; color: oklch(62% 0 0); }
`;

/** The mark of Legato on its tile (src/legato/Mark.tsx). */
const LEGATO =
  '<svg width="56" height="56" viewBox="-7.2 -7.2 38.4 38.4"><rect x="-7.2" y="-7.2" width="38.4" height="38.4" rx="8.8" fill="#fff"/>' +
  '<g fill="#1a1a1a"><circle cx="7" cy="7.1" r="2.5"/><circle cx="17" cy="7.1" r="2.5"/>' +
  '<path d="M2.6 12.6Q12 25.4 21.4 12.6Q12 20.2 2.6 12.6Z" stroke="#1a1a1a" stroke-width="1.1" stroke-linejoin="round"/></g></svg>';

const SITE_HOST = new URL(__SITE_URL__).host;

function wordmark(): HtmlEscapedString {
  const height = 44;
  const width = Math.round((height * WORDMARK.width) / WORDMARK.height);
  const stops = X_GRADIENT.stops.map(([offset, color]) => `<stop offset="${offset}" stop-color="${color}"/>`).join('');
  return raw(
    `<svg role="img" aria-label="mlx-node" viewBox="0 0 ${WORDMARK.width} ${WORDMARK.height}" width="${width}" height="${height}">` +
      `<defs><linearGradient id="x" gradientUnits="userSpaceOnUse" x1="${X_GRADIENT.x1}" y1="0" x2="${X_GRADIENT.x2}" y2="0">${stops}</linearGradient></defs>` +
      `<polygon fill="currentColor" points="${WORDMARK.m}"/><polygon fill="currentColor" points="${WORDMARK.l}"/>` +
      `<polygon fill="url(#x)" points="${WORDMARK.x}"/><polygon fill="${WORDMARK.hexFill}" points="${WORDMARK.hex}"/></svg>`,
  );
}

/** Chromium breaks a line at a hyphen, which splits names such as PaddleOCR-VL; each hyphenated word stays whole. */
function prose(text: string) {
  return text
    .split(' ')
    .map((word, i) => html`${i ? ' ' : ''}${word.includes('-') ? html`<span class="nb">${word}</span>` : word}`);
}

const capitalize = (text: string) => text.charAt(0).toUpperCase() + text.slice(1);

/** `YYYY-MM-DD` as the changelog page writes it: `Dec 7, 2026`. */
function shortDate(iso: string): string {
  const [year, month, day] = iso.split('-').map(Number);
  const name = new Date(Date.UTC(year, month - 1, day)).toLocaleString('en-US', { month: 'short', timeZone: 'UTC' });
  return `${name} ${day}, ${year}`;
}

function chips(items: readonly string[], small = false): HtmlEscapedString | Promise<HtmlEscapedString> {
  return html`<ul class="${small ? 'chips small' : 'chips'}">
    ${items.map((item) => html`<li>${item}</li>`)}
  </ul>`;
}

function performance(route: RouteMeta) {
  const run = benchmarks.llamacppQwen;
  const max = Math.max(...run.rows.flatMap((row) => row.prefill));
  const width = (value: number) => `${Math.round((value / max) * 440)}px`;
  const model = run.model.slice(0, run.model.indexOf(' ('));
  return html`<main class="body split">
    <div class="text">
      <h1>${route.title}</h1>
      <p class="lead">Prefill against llama.cpp on the same GGUF file.</p>
      <p class="note">${model}<br />${benchmarks.machine}<br />${run.date}, ${run.runs}</p>
    </div>
    <div class="chart">
      <div class="legend"><span class="mlx">mlx-node</span><span>llama.cpp</span></div>
      ${run.rows.map(
        (row) =>
          html`<div class="group">
            <div class="tokens">${row.promptTokens.toLocaleString('en-US')} prompt tokens</div>
            <div class="barrow">
              <div class="bar mlx" style="width: ${width(row.prefill[0])}"></div>
              <span>${row.prefill[0].toFixed(1)}</span>
            </div>
            <div class="barrow">
              <div class="bar" style="width: ${width(row.prefill[1])}"></div>
              <span>${row.prefill[1].toFixed(1)}</span>
            </div>
          </div>`,
      )}
      <div class="unit">Prefill, tokens per second. Bars start at zero.</div>
    </div>
  </main>`;
}

function body(route: RouteMeta) {
  const lead = route.description ? html`<p class="lead">${prose(route.description)}</p>` : '';
  if (route.home) {
    return html`<main class="body">
      <h1>Run local models on your own device</h1>
      <p class="lead">A desktop app for chat and coding work, with an iPhone app.</p>
      ${chips(DEVICES)}
    </main>`;
  }
  if (route.path === '/legato') {
    return html`<main class="body">
      <h1>From what you wrote to what you meant</h1>
      <p class="lead">Fix, rewrite and translate in the app where you type, with your own model or your own key.</p>
      ${chips(['Mac', 'iPhone', 'iPad'])}
    </main>`;
  }
  const pkg = packages.find((row) => row.docs === route.path);
  if (pkg || route.path === '/docs') {
    // The docs' install line also names the packages its sample imports; the card names only its own.
    const row = pkg ?? packages.find((item) => item.name === '@mlx-node/cli');
    const install = (row?.install ?? '')
      .split(' ')
      .filter((word) => !word.startsWith('@mlx-node/') || word === row?.name)
      .join(' ');
    return html`<main class="body">
      <h1 class="${pkg ? 'code' : ''}">${route.title}</h1>
      ${lead}
      <div class="install"><span>$</span>${install}</div>
    </main>`;
  }
  if (route.path === '/docs/models') {
    return html`<main class="body">
      <h1>${route.title}</h1>
      <p class="lead">${capitalize(countWord(families.length))} chat model families run today.</p>
      ${chips(
        families.map((family) => family.model),
        true,
      )}
    </main>`;
  }
  if (route.path === '/docs/platforms') {
    return html`<main class="body">
      <h1>${route.title}</h1>
      <ul class="rows">
        ${platforms.map(
          (row) =>
            html`<li>
              <span class="name">${row.platform}</span><span class="backend">${row.backend}</span
              ><span class="badge ${row.status}">${statusLabel[row.status]}</span>
            </li>`,
        )}
      </ul>
    </main>`;
  }
  if (route.path === '/docs/performance') return performance(route);
  if (route.path === '/changelog') {
    const latest = releasedEntries()[0];
    return html`<main class="body">
      <h1>${route.title}</h1>
      <p class="lead">Portato ${latest.version}, ${shortDate(latest.date ?? '')}</p>
      <ul class="list">
        ${latest.highlights.slice(0, 3).map((highlight) => html`<li>${highlight.title}</li>`)}
      </ul>
    </main>`;
  }
  return html`<main class="body">
    <h1>${route.title}</h1>
    ${lead}
  </main>`;
}

/** The share card of one page. `origin` serves the app icon, so a local render loads it from the local server. */
export function ogCard(route: RouteMeta, origin: string) {
  const brand =
    route.section === 'libraries'
      ? wordmark()
      : route.path === '/legato'
        ? html`${raw(LEGATO)}<span>Legato</span>`
        : html`<img src="${origin}/portato-icon.png" alt="" /><span>Portato</span>`;
  return html`<style>
      ${raw(STYLE)}
    </style>
    <div class="card">
      <header class="brand">${brand}</header>
      ${body(route)}
      <footer class="foot">${route.path === '/' ? SITE_HOST : `${SITE_HOST}${route.path}`}</footer>
    </div>`;
}
