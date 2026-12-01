// Writes dist/client/third-party-notices.txt: the license text of every npm package whose code or font the client
// build ships (the minifier drops license comments, and the woff2 subsets carry no license text), plus `extra` for
// material that is not a bundled package. A shipped package with no license file fails the build, unless `texts` names
// a file that holds its license text.
import { readdirSync, readFileSync } from 'node:fs';
import { join, resolve } from 'node:path';

import type { Plugin } from 'vite-plus';

const NM = 'node_modules/';
const LICENSE_FILES = new Set(['license', 'license.md', 'license.txt', 'licence', 'licence.md', 'copying']);

/** The package folder a bundled file comes from, or null for a file outside node_modules. */
function packageRoot(file: string): string | null {
  const at = file.lastIndexOf(NM);
  if (at < 0) return null;
  const parts = file.slice(at + NM.length).split('/');
  const name = parts[0]!.startsWith('@') ? `${parts[0]}/${parts[1]}` : parts[0]!;
  return file.slice(0, at + NM.length) + name;
}

function licenseText(dir: string, name: string, texts: Readonly<Record<string, string>>): string {
  const file = readdirSync(dir).find((item) => LICENSE_FILES.has(item.toLowerCase()));
  if (file !== undefined) return readFileSync(join(dir, file), 'utf8').trim();
  const text = texts[name];
  if (text === undefined) throw new Error(`third-party-notices: ${dir} ships in the site and has no license file`);
  return readFileSync(text, 'utf8').trim();
}

export function thirdPartyNotices(
  extra: Array<{ title: string; file: string }>,
  preface: string,
  texts: Readonly<Record<string, string>> = {},
): Plugin {
  let root = '';
  return {
    name: 'mlx-site-third-party-notices',
    applyToEnvironment: (environment) => environment.name === 'client',
    configResolved(config) {
      root = config.root;
    },
    generateBundle(_options, bundle) {
      const dirs = new Set<string>();
      for (const item of Object.values(bundle)) {
        const files =
          item.type === 'chunk'
            ? Object.keys(item.modules).map((id) => id.split('?')[0]!.replace('\0', ''))
            : (item.originalFileNames ?? []).map((name) => resolve(root, name));
        for (const file of files) {
          const dir = packageRoot(file);
          if (dir !== null) dirs.add(dir);
        }
      }
      // One section per distinct license text, naming every package that carries it.
      const byText = new Map<string, string[]>();
      for (const dir of dirs) {
        const { name, version } = JSON.parse(readFileSync(join(dir, 'package.json'), 'utf8')) as {
          name: string;
          version: string;
        };
        const text = licenseText(dir, name, texts);
        byText.set(text, [...(byText.get(text) ?? []), `${name} ${version}`]);
      }
      for (const { title, file } of extra) {
        const text = readFileSync(file, 'utf8').trim();
        byText.set(text, [...(byText.get(text) ?? []), title]);
      }
      const sections = [...byText].map(([text, names]) => `${names.sort().join('\n')}\n\n${text}`);
      sections.sort();
      const rule = `\n\n${'-'.repeat(72)}\n\n`;
      this.emitFile({
        type: 'asset',
        fileName: 'third-party-notices.txt',
        source: `${preface}${rule}${sections.join(rule)}\n`,
      });
    },
  };
}
