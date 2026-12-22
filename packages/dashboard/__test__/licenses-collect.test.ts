/** The build's license collector (`ui/third-party-licenses.ts`) on a fake `node_modules`, and the real manual entries. */

import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, relative, win32 } from 'node:path';
import { fileURLToPath } from 'node:url';

import { afterEach, describe, expect, it } from 'vite-plus/test';

import { pdfjsRoot } from '../ui/pdfjs-assets.js';
import { readLicenseData } from '../ui/src/lib/licenses.js';
import {
  addBundle,
  cleanLink,
  collectLicenses,
  declaredLicense,
  emptyScan,
  grammarOf,
  isAllowed,
  type LicenseSources,
  licenseFiles,
  noticesText,
  packageRoot,
  parseGrammarNotice,
  parseLicenseExpression,
} from '../ui/third-party-licenses.js';
import { ALLOWED_LICENSES, licenseSources } from '../ui/third-party-sources.js';

const MIT = 'MIT License\n\nCopyright (c) Someone\n\nPermission is hereby granted.';
const NOTICE = [
  'THIRD-PARTY SOFTWARE NOTICES',
  '',
  '=========================================================================================================',
  'Files:   alpha.json, beta.json',
  'License: https://example.invalid/LICENSE',
  'SPDX:    MIT',
  '---------------------------------------------------------------------------------------------------------',
  'MIT License',
  '',
  'Copyright (c) Grammar Authors',
  '',
  '=========================================================================================================',
  'Files:   gamma.json',
  'License: https://example.invalid/GPL',
  'SPDX:    GPL-3.0',
  '---------------------------------------------------------------------------------------------------------',
  'GNU GENERAL PUBLIC LICENSE',
  '',
].join('\n');

const made: string[] = [];
afterEach(() => {
  for (const dir of made.splice(0)) rmSync(dir, { recursive: true, force: true });
});

function temp(): string {
  const dir = mkdtempSync(join(tmpdir(), 'licenses-collect-'));
  made.push(dir);
  return dir;
}

function write(path: string, text: string): void {
  mkdirSync(dirname(path), { recursive: true });
  writeFileSync(path, text);
}

function fakePackage(
  root: string,
  name: string,
  manifest: Record<string, unknown>,
  files: Record<string, string>,
): string {
  const dir = join(root, 'node_modules', name);
  write(join(dir, 'package.json'), JSON.stringify({ name, version: '1.0.0', ...manifest }));
  for (const [file, text] of Object.entries(files)) write(join(dir, file), text);
  return dir;
}

function sources(root: string, extra: Partial<LicenseSources> = {}): LicenseSources {
  const grammarsDir = join(root, 'node_modules/tm-grammars');
  write(join(grammarsDir, 'NOTICE'), NOTICE);
  write(join(grammarsDir, 'grammars/alpha.json'), JSON.stringify({ displayName: 'Alpha' }));
  return {
    app: { name: 'Portato', version: '0.0.0' },
    manual: [],
    overrides: [],
    grammarOverrides: [],
    extraPackages: [],
    grammarsDir,
    bundlerPackage: fakePackage(root, 'vite', { license: 'MIT' }, { LICENSE: 'Vite MIT License' }),
    allowed: ALLOWED_LICENSES,
    preface: 'Preface.',
    ...extra,
  };
}

function scanOf(...files: string[]): ReturnType<typeof emptyScan> {
  const scan = emptyScan();
  addBundle(
    scan,
    [{ type: 'chunk', fileName: 'assets/index.js', modules: Object.fromEntries(files.map((f) => [f, {}])) }],
    '/',
    true,
  );
  return scan;
}

describe('package folders and grammars of bundled files', () => {
  it('cuts at the last node_modules and keeps scoped names', () => {
    expect(packageRoot('/r/node_modules/react/index.js')).toBe('/r/node_modules/react');
    expect(packageRoot('/r/node_modules/@radix-ui/react-tabs/dist/index.mjs')).toBe(
      '/r/node_modules/@radix-ui/react-tabs',
    );
    expect(packageRoot('/r/node_modules/a/node_modules/b/x.js')).toBe('/r/node_modules/a/node_modules/b');
    expect(packageRoot('/r/ui/src/main.tsx')).toBeNull();
  });

  it('names a grammar only for a @shikijs/langs dist module', () => {
    expect(grammarOf('/r/node_modules/@shikijs/langs/dist/toml.mjs')).toBe('toml');
    expect(grammarOf('/r/node_modules/@shikijs/langs/dist/index.mjs')).toBeNull();
    expect(grammarOf('/r/node_modules/@shikijs/types/dist/index.mjs')).toBeNull();
  });

  it('reads module ids without their query and the null-byte prefix', () => {
    const scan = scanOf('\0/r/node_modules/react/index.js?commonjs-proxy', '/r/ui/src/main.tsx');
    expect([...scan.packages.keys()]).toEqual(['/r/node_modules/react']);
    expect([...scan.bundlerRuntime]).toEqual([]);
  });

  it('keeps the bundler runtime modules apart', () => {
    const scan = scanOf('\0vite/modulepreload-polyfill.js', '\0rolldown/runtime.js', '\0vite/preload-helper.js');
    expect([...scan.packages.keys()]).toEqual([]);
    expect([...scan.bundlerRuntime].sort()).toEqual([
      'rolldown/runtime.js',
      'vite/modulepreload-polyfill.js',
      'vite/preload-helper.js',
    ]);
  });
});

describe('license files, ids and links', () => {
  it('finds LICENSE-MIT, LICENSE-APACHE, COPYING and appends NOTICE, in name order', () => {
    const root = temp();
    const dir = fakePackage(
      root,
      'dual',
      {},
      {
        'LICENSE-MIT': MIT,
        'LICENSE-APACHE': 'Apache',
        NOTICE: 'Notice',
        'README.md': 'readme',
      },
    );
    expect(licenseFiles(dir)).toEqual(['LICENSE-APACHE', 'LICENSE-MIT', 'NOTICE']);
    const other = fakePackage(root, 'gnu', {}, { COPYING: 'text', 'licence.md': 'text' });
    expect(licenseFiles(other)).toEqual(['COPYING', 'licence.md']);
    const notice = fakePackage(root, 'notice-only', {}, { NOTICE: 'Notice' });
    expect(licenseFiles(notice)).toEqual([]);
  });

  it('reads the string, the legacy object and the legacy array', () => {
    expect(declaredLicense({ license: ' (MIT OR Apache-2.0) ' })).toBe('MIT OR Apache-2.0');
    expect(declaredLicense({ license: { type: 'ISC' } })).toBe('ISC');
    expect(declaredLicense({ licenses: [{ type: 'MIT' }, { type: 'Apache-2.0' }] })).toBe('MIT OR Apache-2.0');
    expect(declaredLicense({})).toBeNull();
  });

  it('keeps https links only, after cleaning git forms', () => {
    expect(cleanLink('git+https://github.com/a/b.git')).toBe('https://github.com/a/b');
    expect(cleanLink({ type: 'git', url: 'https://github.com/a/b/' })).toBe('https://github.com/a/b');
    expect(cleanLink('github:a/b')).toBe('https://github.com/a/b');
    expect(cleanLink('a/b')).toBe('https://github.com/a/b');
    expect(cleanLink('git@github.com:a/b.git')).toBe('https://github.com/a/b');
    expect(cleanLink('http://example.com')).toBeUndefined();
    expect(cleanLink('javascript:alert(1)')).toBeUndefined();
    expect(cleanLink(42)).toBeUndefined();
  });

  it('allows an expression when some OR choice leaves only allowed licenses', () => {
    expect(isAllowed('MIT', ALLOWED_LICENSES)).toBe(true);
    expect(isAllowed('(MIT OR Apache-2.0)', ALLOWED_LICENSES)).toBe(true);
    expect(isAllowed('(GPL-3.0 OR MIT)', ALLOWED_LICENSES)).toBe(true);
    expect(isAllowed('MIT AND BSD-3-Clause', ALLOWED_LICENSES)).toBe(true);
    expect(isAllowed('(MIT OR GPL-3.0-only) AND (ISC OR GPL-2.0-only)', ALLOWED_LICENSES)).toBe(true);
    expect(isAllowed('MIT AND GPL-3.0', ALLOWED_LICENSES)).toBe(false);
    expect(isAllowed('GPL-3.0', ALLOWED_LICENSES)).toBe(false);
    expect(isAllowed('GPL-3.0-only AND (ISC OR MIT OR Apache-2.0)', ALLOWED_LICENSES)).toBe(false);
    expect(isAllowed('MIT OR ISC AND GPL-3.0-only', ALLOWED_LICENSES)).toBe(true);
    expect(isAllowed('(MIT OR ISC) AND GPL-3.0-only', ALLOWED_LICENSES)).toBe(false);
    expect(isAllowed('GPL-2.0-only WITH Classpath-exception-2.0', ALLOWED_LICENSES)).toBe(false);
    expect(isAllowed('GPL-2.0-only WITH Font-exception-2.0', ALLOWED_LICENSES)).toBe(false);
    expect(isAllowed('MIT WITH Font-exception-2.0', ALLOWED_LICENSES)).toBe(false);
  });

  it('rejects what is not an SPDX expression', () => {
    for (const text of [
      '',
      'MIT OR',
      'OR MIT',
      '(MIT',
      'MIT)',
      '()',
      'MIT AND AND ISC',
      'MIT ISC',
      'MIT or ISC',
      'MIT WITH',
      'MIT WITH (Font-exception-2.0)',
      '(MIT OR ISC) WITH Font-exception-2.0',
      'SEE LICENSE IN LICENSE.txt',
      'Arc Pro license',
      'MIT/ISC',
    ]) {
      expect([text, parseLicenseExpression(text)]).toEqual([text, null]);
      expect([text, isAllowed(text, [...ALLOWED_LICENSES, 'Arc Pro license', 'MIT/ISC'])]).toEqual([text, false]);
    }
    expect(parseLicenseExpression('GPL-2.0+ WITH Font-exception-2.0 AND (MIT OR ISC)')).toEqual({
      kind: 'and',
      left: { kind: 'license', id: 'GPL-2.0+', exception: 'Font-exception-2.0' },
      right: { kind: 'or', left: { kind: 'license', id: 'MIT' }, right: { kind: 'license', id: 'ISC' } },
    });
  });
});

describe('tm-grammars NOTICE blocks', () => {
  it('gives each file of a multi-file Files line the block, up to the next rule of =', () => {
    const blocks = parseGrammarNotice(NOTICE);
    expect([...blocks.keys()]).toEqual(['alpha', 'beta', 'gamma']);
    expect(blocks.get('alpha')).toEqual({ spdx: 'MIT', text: 'MIT License\n\nCopyright (c) Grammar Authors' });
    expect(blocks.get('beta')).toEqual(blocks.get('alpha'));
    expect(blocks.get('gamma')?.spdx).toBe('GPL-3.0');
  });
});

describe('collectLicenses', () => {
  it('groups, de-duplicates texts, sorts, and is byte-stable', () => {
    const root = temp();
    const b = fakePackage(
      root,
      'b-pkg',
      { license: 'MIT', repository: 'git+https://github.com/o/b.git' },
      { LICENSE: MIT },
    );
    const a = fakePackage(root, '@scope/a', { license: 'MIT' }, { 'LICENSE.md': `${MIT}\r\n\r\n` });
    const font = fakePackage(root, 'font', { license: 'OFL-1.1' }, { LICENSE: 'OFL' });
    const scan = scanOf(join(b, 'index.js'), join(a, 'dist/x.mjs'));
    addBundle(
      scan,
      [{ type: 'asset', fileName: 'assets/f.woff2', originalFileNames: [join(font, 'files/f.woff2')] }],
      '/',
      true,
    );
    scan.grammars.add('alpha');
    const input = sources(root, { grammarOverrides: [] });
    const first = collectLicenses(scan, input, new Map([['alpha', 'https://example.com/alpha']]));
    const second = collectLicenses(scan, input, new Map([['alpha', 'https://example.com/alpha']]));
    expect(first.problems).toEqual([]);
    expect(JSON.stringify(first.data)).toBe(JSON.stringify(second.data));
    expect(first.data.groups.map((group) => [group.id, group.entries.map((entry) => entry.name)])).toEqual([
      ['interface', ['@scope/a', 'b-pkg']],
      ['fonts', ['font']],
      ['grammars', ['Alpha grammar']],
    ]);
    const [interfaceGroup] = first.data.groups;
    expect(interfaceGroup?.entries[0]?.texts).toEqual(interfaceGroup?.entries[1]?.texts);
    expect(first.data.texts).toHaveLength(3);
    expect(interfaceGroup?.entries[1]?.source).toBe('https://github.com/o/b');
    expect(first.data.groups[2]?.entries[0]?.source).toBe('https://example.com/alpha');
    expect(readLicenseData(JSON.parse(JSON.stringify(first.data)))).not.toBeNull();
    const text = noticesText(first.data, 'Preface.');
    expect(text.startsWith('Preface.\n\n' + '-'.repeat(72))).toBe(true);
    expect(text).toContain('@scope/a 1.0.0 (MIT)\nb-pkg 1.0.0 (MIT)\n\nMIT License');
  });

  it('reports every problem at once', () => {
    const root = temp();
    const bare = fakePackage(root, 'bare', { license: 'MIT' }, {});
    const nameless = fakePackage(root, 'nameless', {}, { LICENSE: MIT });
    const gpl = fakePackage(root, 'gpl', { license: 'GPL-3.0-only' }, { LICENSE: 'GPL' });
    const shipsOwn = fakePackage(root, 'ships-own', { license: 'MIT' }, { LICENSE: MIT });
    const mismatch = fakePackage(root, 'mismatch', { license: 'ISC' }, {});
    write(join(root, 'override.txt'), MIT);
    const scan = scanOf(...[bare, nameless, gpl, shipsOwn, mismatch].map((dir) => join(dir, 'index.js')));
    scan.grammars.add('alpha');
    scan.grammars.add('gamma');
    scan.grammars.add('delta');
    scan.workerAssets.push('assets/worker.js');
    const override = (name: string): LicenseSources['overrides'][number] => ({
      name,
      license: 'MIT',
      text: join(root, 'override.txt'),
      note: 'note',
    });
    const { problems } = collectLicenses(
      scan,
      sources(root, {
        overrides: [override('ships-own'), override('mismatch'), override('gone')],
        grammarOverrides: [{ name: 'alpha', license: 'MIT', text: join(root, 'override.txt') }],
        manual: [{ group: 'adapted', name: 'Vendored', license: 'MIT', files: [join(root, 'missing/LICENSE')] }],
      }),
    );
    const has = (part: string): boolean => problems.some((problem) => problem.includes(part));
    // 1: no license text and no override, with the folder.
    expect(has(`bare 1.0.0 ships in the app and has no license file and no override (${bare})`)).toBe(true);
    // 2: a stale override, both kinds, and a stale grammar override.
    expect(has('override for ships-own is stale: the package now ships LICENSE')).toBe(true);
    expect(has('override for gone is stale: it is not in the bundle')).toBe(true);
    expect(has('grammar override for alpha is stale')).toBe(true);
    // 3: the override disagrees with package.json.
    expect(has('override for mismatch says MIT, its package.json says ISC')).toBe(true);
    // 4: no license field.
    expect(has('nameless 1.0.0 has no readable license field and no override')).toBe(true);
    // 5: not on the allow list, a package and a grammar.
    expect(has('gpl 1.0.0 uses GPL-3.0-only, which is not on the allow list')).toBe(true);
    expect(has('grammar gamma uses GPL-3.0, which is not on the allow list')).toBe(true);
    // 6: a grammar with no block.
    expect(has('grammar delta has no block in tm-grammars/NOTICE and no override')).toBe(true);
    // 7: a manual entry's file.
    expect(has(`Vendored: license file is missing or empty: ${join(root, 'missing/LICENSE')}`)).toBe(true);
    // 8: worker assets with no worker scan.
    expect(has('worker modules were not collected')).toBe(true);
  });

  it('finds the fonts and modules of a Windows build, whose paths use backslashes', () => {
    const root = temp();
    const ui = join(root, 'packages/dashboard/ui');
    const fonts = ['geist', 'geist-mono', 'inter'].map((name) =>
      fakePackage(root, `@fontsource-variable/${name}`, { license: 'OFL-1.1' }, { LICENSE: `OFL ${name}` }),
    );
    const react = fakePackage(root, 'react', { license: 'MIT' }, { LICENSE: MIT });
    const scan = emptyScan();
    addBundle(
      scan,
      [
        {
          type: 'chunk',
          fileName: 'assets/index.js',
          modules: { [join(react, 'index.js').split('/').join('\\')]: {} },
        },
        ...fonts.map((dir) => ({
          type: 'asset' as const,
          fileName: 'assets/f.woff2',
          originalFileNames: [relative(ui, join(dir, 'files/f-latin-wght-normal.woff2'))],
        })),
      ],
      ui,
      true,
      win32.resolve,
    );
    const { data, problems } = collectLicenses(scan, sources(root));
    expect(problems).toEqual([]);
    expect(data.groups.map((group) => [group.id, group.entries.map((entry) => entry.name)])).toEqual([
      ['interface', ['react']],
      ['fonts', ['@fontsource-variable/geist', '@fontsource-variable/geist-mono', '@fontsource-variable/inter']],
    ]);
  });

  it("lists the bundler's license only when its runtime modules ship", () => {
    const root = temp();
    const react = fakePackage(root, 'react', { license: 'MIT' }, { LICENSE: MIT });
    const without = collectLicenses(scanOf(join(react, 'index.js')), sources(root));
    expect(without.problems).toEqual([]);
    expect(without.data.groups[0]?.entries.map((entry) => entry.name)).toEqual(['react']);

    const shipped = collectLicenses(
      scanOf(join(react, 'index.js'), '\0vite/modulepreload-polyfill.js', '\0rolldown/runtime.js'),
      sources(root),
    );
    expect(shipped.problems).toEqual([]);
    const vite = shipped.data.groups[0]?.entries.find((entry) => entry.name === 'vite');
    expect(vite?.note).toBe('Bundler code compiled into the app: rolldown/runtime.js, vite/modulepreload-polyfill.js.');
    expect(vite?.texts.map((index) => shipped.data.texts[index])).toEqual(['Vite MIT License']);
  });

  it('allows the font exception only on a manual entry reviewed for it', () => {
    const root = temp();
    const font = 'GPL-2.0-only WITH Font-exception-2.0';
    const pkg = fakePackage(root, 'gpl-font-code', { license: font }, { LICENSE: 'GPL' });
    write(join(root, 'liberation.txt'), 'GPL with the font exception');
    const scan = scanOf(join(pkg, 'index.js'));
    scan.grammars.add('gamma');
    const input = sources(root, {
      manual: [
        {
          group: 'fonts',
          name: 'Reviewed font',
          license: font,
          licenseReviewed: true,
          files: [join(root, 'liberation.txt')],
        },
        { group: 'fonts', name: 'Unreviewed font', license: font, files: [join(root, 'liberation.txt')] },
      ],
    });
    write(join(input.grammarsDir, 'NOTICE'), NOTICE.split('SPDX:    GPL-3.0').join(`SPDX:    ${font}`));
    const { problems } = collectLicenses(scan, input);
    expect(problems.sort()).toEqual(
      [
        `Unreviewed font uses ${font}, which is not on the allow list`,
        `gpl-font-code 1.0.0 uses ${font}, which is not on the allow list`,
        `grammar gamma uses ${font}, which is not on the allow list`,
      ].sort(),
    );
  });

  it('wants a license text that is not empty, whatever the notices say', () => {
    const root = temp();
    const blank = fakePackage(root, 'blank', { license: 'MIT' }, { LICENSE: ' \n\n', NOTICE: 'Copyright (c) Someone' });
    const scan = scanOf(join(blank, 'index.js'));
    scan.grammars.add('omega');
    const input = sources(root, {
      manual: [{ group: 'adapted', name: 'Linkless', license: 'MIT', files: [] }],
    });
    const rule = (mark: string): string => mark.repeat(40);
    write(
      join(input.grammarsDir, 'NOTICE'),
      ['NOTICES', rule('='), 'Files: omega.json', 'SPDX: MIT', rule('-'), '', '   ', rule('='), ''].join('\n'),
    );
    const { problems } = collectLicenses(scan, input);
    expect(problems.sort()).toEqual(
      [
        `blank 1.0.0 ships in the app and its license file is empty: LICENSE (${blank})`,
        'grammar omega: its tm-grammars/NOTICE block has no text',
        'Linkless: no license text, terms link or notices file',
      ].sort(),
    );
  });

  it('takes an override text for a package without a license file, with its note', () => {
    const root = temp();
    const bare = fakePackage(root, 'bare', { license: 'MIT' }, {});
    write(join(root, 'bare.txt'), MIT);
    const { data, problems } = collectLicenses(
      scanOf(join(bare, 'index.js')),
      sources(root, {
        overrides: [{ name: 'bare', license: 'MIT', text: join(root, 'bare.txt'), note: 'From upstream.' }],
      }),
    );
    expect(problems).toEqual([]);
    expect(data.groups[0]?.entries[0]).toMatchObject({
      name: 'bare',
      license: 'MIT',
      note: 'From upstream.',
      texts: [0],
    });
    expect(data.texts[0]).toBe(MIT);
  });
});

describe('the real sources', () => {
  const PACKAGE = fileURLToPath(new URL('..', import.meta.url));

  it('name every LICENSE file the dashboard keeps under ui/src', () => {
    const tracked = execFileSync('git', ['ls-files', 'ui/src'], { cwd: PACKAGE, encoding: 'utf8' })
      .split('\n')
      .filter((path) => {
        const name = path.slice(path.lastIndexOf('/') + 1).toLowerCase();
        const dot = name.indexOf('.');
        const stem = dot < 0 ? name : name.slice(0, dot);
        return stem === 'license' || stem === 'licence' || stem === 'copying';
      })
      .map((path) => join(PACKAGE, path))
      .sort();
    expect(tracked.length).toBeGreaterThan(0);
    const named = new Set(licenseSources().manual.flatMap((entry) => entry.files));
    expect(tracked.filter((path) => !named.has(path))).toEqual([]);
  });

  // The Liberation Sans entry pins version 1.07.4 and its source commit: a pdf.js that ships other font files must
  // be reviewed again (Liberation 2.0 and later are OFL-1.1).
  it('ship the Liberation Sans 1.07.4 files the entry was reviewed for', () => {
    const fonts = join(pdfjsRoot(), 'standard_fonts');
    const hashes = ['Regular', 'Bold', 'Italic', 'BoldItalic'].map((style) => {
      const bytes = readFileSync(join(fonts, `LiberationSans-${style}.ttf`));
      return [style, createHash('sha256').update(bytes).digest('hex')];
    });
    expect(hashes).toEqual([
      ['Regular', 'f8ace1f892b2bd9dc1792ba7f097fa7588f84fed48321480e04de5390828221f'],
      ['Bold', '361c61b82d575c5c35fd9157fda8b0194bcfcd0d88ea8521a4fb5dd53d33dddc'],
      ['Italic', '832b4406dbef23628800d3aaad21048534ac84d7e3ad955be83b8172ed8ef512'],
      ['BoldItalic', 'a224075ac17495ad0a3af3bc0a419ac0704a8b3fd1095456201fb9b095fc281d'],
    ]);
    const liberation = licenseSources().manual.find((entry) => entry.name === 'Liberation Sans');
    expect(liberation?.version).toBe('1.07.4');
  });

  it('approve a license off the allow list only on the entries reviewed for it', () => {
    const input = licenseSources();
    const reviewed = [
      ...input.manual.filter((entry) => entry.licenseReviewed === true).map((entry) => [entry.name, entry.license]),
      ...input.grammarOverrides
        .filter((entry) => entry.licenseReviewed === true)
        .map((entry) => [`${entry.name} grammar`, entry.license]),
    ];
    expect(reviewed).toEqual([
      ['Arc Pro activity terrain', 'Arc Pro license'],
      ['Arc Pro feature launch', 'Arc Pro license'],
      ['Arc Pro trial banner', 'Arc Pro license'],
      ['Arc Pro multi-step form', 'Arc Pro license'],
      ['Arc Pro PII redaction', 'Arc Pro license'],
      ['Arc Pro connector setup', 'Arc Pro license'],
      ['Arc Pro agent timeline', 'Arc Pro license'],
      ['Arc Pro tool call', 'Arc Pro license'],
      ['Arc Pro reasoning block', 'Arc Pro license'],
      ['Arc Pro agent run', 'Arc Pro license'],
      ['Arc Pro agent routines', 'Arc Pro license'],
      ['Arc Pro agent memory', 'Arc Pro license'],
      ['Arc Pro undo toast', 'Arc Pro license'],
      ['Arc Pro catch up', 'Arc Pro license'],
      ['Arc Pro activity feed', 'Arc Pro license'],
      ['Arc Pro agent status', 'Arc Pro license'],
      ['Arc Pro starter prompts', 'Arc Pro license'],
      ['Arc Pro onboarding survey', 'Arc Pro license'],
      ['Arc Pro source cards', 'Arc Pro license'],
      ['Arc Pro agent plan', 'Arc Pro license'],
      ['Arc Pro notification preferences', 'Arc Pro license'],
      ['Arc Pro response feedback', 'Arc Pro license'],
      ['Liberation Sans', 'GPL-2.0-only WITH Font-exception-2.0'],
      ['toml grammar', 'TextMate bundle license'],
    ]);
  });

  it('point at files that exist', () => {
    const input = licenseSources();
    const paths = [
      ...input.manual.flatMap((entry) => entry.files),
      ...input.overrides.map((override) => override.text),
      ...input.grammarOverrides.map((override) => override.text),
      join(input.grammarsDir, 'NOTICE'),
    ];
    expect(paths.filter((path) => !existsSync(path))).toEqual([]);
  });
});
