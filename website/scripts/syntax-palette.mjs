// Writes src/styles/syntax.gen.css from the Portato code palette, so the site paints code with the app's colors.
// No color is typed here: if the palette module cannot be read, the build stops.
import { existsSync, mkdirSync, writeFileSync } from 'node:fs';
import { dirname, relative } from 'node:path';
import { fileURLToPath } from 'node:url';

const PALETTE = '../../packages/dashboard/ui/src/lib/code-theme.ts';
const OUT = '../src/styles/syntax.gen.css';

const site = fileURLToPath(new URL('..', import.meta.url));
const paletteUrl = new URL(PALETTE, import.meta.url);
const palettePath = fileURLToPath(paletteUrl);
const outPath = fileURLToPath(new URL(OUT, import.meta.url));

function fail(message) {
  console.error(`syntax-palette: ${message}`);
  process.exit(1);
}

if (!existsSync(palettePath)) fail(`the palette module is missing. Looked for ${relative(site, palettePath)}`);

let palette;
try {
  palette = await import(paletteUrl.href);
} catch (error) {
  fail(`cannot load ${relative(site, palettePath)}: ${error instanceof Error ? error.message : String(error)}`);
}

const { CODE_ROLES, CODE_PALETTE, CODE_SURFACE } = palette;
if (!Array.isArray(CODE_ROLES) || CODE_ROLES.length === 0) fail('CODE_ROLES is not a list of roles');
for (const mode of ['light', 'dark']) {
  if (typeof CODE_SURFACE?.[mode]?.oklch !== 'string') fail(`CODE_SURFACE.${mode}.oklch is missing`);
  for (const role of CODE_ROLES) {
    if (typeof CODE_PALETTE?.[mode]?.[role]?.oklch !== 'string') fail(`CODE_PALETTE.${mode}.${role}.oklch is missing`);
  }
}

function block(selector, mode, indent) {
  const pad = ' '.repeat(indent);
  const lines = CODE_ROLES.map((role) => `${pad}  --syn-${role}: ${CODE_PALETTE[mode][role].oklch};`);
  lines.push(`${pad}  --syn-bg: ${CODE_SURFACE[mode].oklch};`);
  return `${pad}${selector} {\n${lines.join('\n')}\n${pad}}`;
}

const css = [
  `/* Written by scripts/syntax-palette.mjs from ${PALETTE.slice('../../'.length)}. Do not edit. */`,
  block(':root', 'light', 0),
  '',
  '@media (prefers-color-scheme: dark) {',
  block(":root:not([data-theme='light'])", 'dark', 2),
  '}',
  '',
  block(":root[data-theme='dark']", 'dark', 0),
  '',
].join('\n');

mkdirSync(dirname(outPath), { recursive: true });
writeFileSync(outPath, css);
console.log(`syntax-palette: wrote ${relative(site, outPath)} (${CODE_ROLES.length} roles)`);
