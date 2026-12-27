/** What the bundle scan cannot see: Portato itself, vendored code, pdf.js's run-time files, and texts for packages that publish none. */

import { existsSync, readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';

import { pdfjsRoot } from './pdfjs-assets';
import type { LicenseSources } from './third-party-licenses';

const UI = import.meta.dirname;
const DASHBOARD = join(UI, '..');
const REPO = join(DASHBOARD, '../..');
const OVERRIDES = join(UI, 'license-overrides');

/** The installed folder of `name`, found the way Node walks `node_modules` up from the UI folder. */
export function packageDir(name: string, from: string = UI): string {
  let dir = from;
  for (;;) {
    const candidate = join(dir, 'node_modules', name);
    if (existsSync(join(candidate, 'package.json'))) return candidate;
    const parent = dirname(dir);
    if (parent === dir) throw new Error(`third-party licenses: ${name} is not installed`);
    dir = parent;
  }
}

function versionOf(dir: string): string {
  return (JSON.parse(readFileSync(join(dir, 'package.json'), 'utf8')) as { version: string }).version;
}

/**
 * SPDX ids any shipped package, grammar or manual entry may use. A license outside it (Liberation Sans's GPL with the
 * font exception, the Arc Pro and TextMate terms) is approved on its one entry by `licenseReviewed`.
 */
export const ALLOWED_LICENSES: readonly string[] = [
  'MIT',
  'ISC',
  '0BSD',
  'BSD-2-Clause',
  'BSD-3-Clause',
  'Apache-2.0',
  'OFL-1.1',
  'BlueOak-1.0.0',
  'PSF-2.0',
  'Unicode-3.0',
  'Zlib',
  'CC0-1.0',
];

const PORTATO_SOURCE = 'https://github.com/mlx-node/mlx-node';

/** The sources for the build of this checkout. */
export function licenseSources(): LicenseSources {
  const pdfjs = pdfjsRoot();
  const pdfjsVersion = versionOf(pdfjs);
  const opencc = packageDir('opencc-js', join(REPO, 'packages/asr'));
  return {
    app: { name: 'Portato', version: versionOf(DASHBOARD) },
    preface:
      `Third-party software in Portato ${versionOf(DASHBOARD)}. Portato is under the MIT license (the first section ` +
      'below). The same list is in the app, in Settings, Licenses.',
    allowed: ALLOWED_LICENSES,
    grammarsDir: packageDir('tm-grammars'),
    // Its base styles are generated into the stylesheet, not bundled as a module.
    extraPackages: [packageDir('tailwindcss')],
    bundlerPackage: packageDir('vite'),
    manual: [
      {
        group: 'portato',
        name: 'Portato',
        version: versionOf(DASHBOARD),
        license: 'MIT',
        source: PORTATO_SOURCE,
        files: [join(REPO, 'LICENSE')],
      },
      {
        group: 'adapted',
        name: 'Voxt',
        license: 'Apache-2.0',
        source: 'https://github.com/sgl-project/sglang-omni/tree/65c629ec2a9f6b066f6b2af86d4562b8fbb6007b/Voxt',
        note: 'The voice input prompts and workflow are adapted from Voxt.',
        files: [join(REPO, 'packages/asr/NOTICE'), join(REPO, 'packages/asr/LICENSE-Voxt')],
      },
      {
        group: 'adapted',
        name: 'Arc',
        license: 'MIT',
        homepage: 'https://uiarc.dev',
        source: 'https://github.com/kuratlielia/arc-library',
        note: "The Control Panel's interface components are copied from Arc's free component registry, with local changes.",
        files: [join(UI, 'src/components/arc/LICENSE')],
      },
      {
        group: 'adapted',
        name: 'Arc Pro activity terrain',
        license: 'Arc Pro license',
        licenseReviewed: true,
        homepage: 'https://uiarc.dev',
        terms: 'https://uiarc.dev/license',
        note:
          'The activity chart on Overview is adapted from the Arc Pro block activity-terrain. It is Arc Pro source, ' +
          "not covered by Portato's MIT license, and may not be redistributed apart from this project.",
        files: [],
      },
      {
        group: 'adapted',
        name: 'Arc Pro feature launch',
        license: 'Arc Pro license',
        licenseReviewed: true,
        homepage: 'https://uiarc.dev',
        terms: 'https://uiarc.dev/license',
        note:
          "The tour in the What's new window is adapted from the Arc Pro block ai-feature-launch. It is Arc Pro source, " +
          "not covered by Portato's MIT license, and may not be redistributed apart from this project.",
        files: [],
      },
      {
        group: 'adapted',
        name: 'Arc Pro trial banner',
        license: 'Arc Pro license',
        licenseReviewed: true,
        homepage: 'https://uiarc.dev',
        terms: 'https://uiarc.dev/license',
        note:
          'The update card in the sidebar is adapted from the Arc Pro component trial-banner. It is Arc Pro source, ' +
          "not covered by Portato's MIT license, and may not be redistributed apart from this project.",
        files: [],
      },
      {
        group: 'adapted',
        name: 'Arc Pro multi-step form',
        license: 'Arc Pro license',
        licenseReviewed: true,
        homepage: 'https://uiarc.dev',
        terms: 'https://uiarc.dev/license',
        note:
          'The steps of the Export for debug sheet are adapted from the Arc Pro component multi-step-form. It is Arc Pro source, ' +
          "not covered by Portato's MIT license, and may not be redistributed apart from this project.",
        files: [],
      },
      {
        group: 'adapted',
        name: 'Arc Pro PII redaction',
        license: 'Arc Pro license',
        licenseReviewed: true,
        homepage: 'https://uiarc.dev',
        terms: 'https://uiarc.dev/license',
        note:
          'The review list of the Export for debug sheet is adapted from the Arc Pro component pii-redaction. It is Arc Pro source, ' +
          "not covered by Portato's MIT license, and may not be redistributed apart from this project.",
        files: [],
      },
      {
        group: 'adapted',
        name: 'Arc Pro connector setup',
        license: 'Arc Pro license',
        licenseReviewed: true,
        homepage: 'https://uiarc.dev',
        terms: 'https://uiarc.dev/license',
        note:
          'The app rows of Settings, Integrations are adapted from the Arc Pro component connector-setup. It is Arc Pro source, ' +
          "not covered by Portato's MIT license, and may not be redistributed apart from this project.",
        files: [],
      },
      {
        group: 'adapted',
        name: 'Arc Pro agent timeline',
        license: 'Arc Pro license',
        licenseReviewed: true,
        homepage: 'https://uiarc.dev',
        terms: 'https://uiarc.dev/license',
        note:
          'The turn timeline on the session page is adapted from the Arc Pro component agent-timeline. It is Arc Pro source, ' +
          "not covered by Portato's MIT license, and may not be redistributed apart from this project.",
        files: [],
      },
      {
        group: 'adapted',
        name: 'Arc Pro tool call',
        license: 'Arc Pro license',
        licenseReviewed: true,
        homepage: 'https://uiarc.dev',
        terms: 'https://uiarc.dev/license',
        note:
          'The tool rows and tool groups in Chat are adapted from the Arc Pro component tool-call. It is Arc Pro source, ' +
          "not covered by Portato's MIT license, and may not be redistributed apart from this project.",
        files: [],
      },
      {
        group: 'adapted',
        name: 'Arc Pro reasoning block',
        license: 'Arc Pro license',
        licenseReviewed: true,
        homepage: 'https://uiarc.dev',
        terms: 'https://uiarc.dev/license',
        note:
          'The thought rows in Chat are adapted from the Arc Pro component reasoning-block. It is Arc Pro source, ' +
          "not covered by Portato's MIT license, and may not be redistributed apart from this project.",
        files: [],
      },
      {
        group: 'adapted',
        name: 'Arc Pro agent run',
        license: 'Arc Pro license',
        licenseReviewed: true,
        homepage: 'https://uiarc.dev',
        terms: 'https://uiarc.dev/license',
        note:
          'The step rows in Chat follow the Arc Pro block agent-run. It is Arc Pro source, ' +
          "not covered by Portato's MIT license, and may not be redistributed apart from this project.",
        files: [],
      },
      {
        group: 'adapted',
        name: 'Arc Pro agent routines',
        license: 'Arc Pro license',
        licenseReviewed: true,
        homepage: 'https://uiarc.dev',
        terms: 'https://uiarc.dev/license',
        note:
          'The routine list and form in Personal are adapted from the Arc Pro block agent-routines. It is Arc Pro source, ' +
          "not covered by Portato's MIT license, and may not be redistributed apart from this project.",
        files: [],
      },
      {
        group: 'adapted',
        name: 'Arc Pro agent memory',
        license: 'Arc Pro license',
        licenseReviewed: true,
        homepage: 'https://uiarc.dev',
        terms: 'https://uiarc.dev/license',
        note:
          'The memory notes in Personal are adapted from the Arc Pro block agent-memory. It is Arc Pro source, ' +
          "not covered by Portato's MIT license, and may not be redistributed apart from this project.",
        files: [],
      },
      {
        group: 'adapted',
        name: 'Arc Pro undo toast',
        license: 'Arc Pro license',
        licenseReviewed: true,
        homepage: 'https://uiarc.dev',
        terms: 'https://uiarc.dev/license',
        note:
          'The Undo message in Personal is adapted from the Arc Pro component undo-toast. It is Arc Pro source, ' +
          "not covered by Portato's MIT license, and may not be redistributed apart from this project.",
        files: [],
      },
      {
        group: 'adapted',
        name: 'Arc Pro catch up',
        license: 'Arc Pro license',
        licenseReviewed: true,
        homepage: 'https://uiarc.dev',
        terms: 'https://uiarc.dev/license',
        note:
          'The brief card in Personal is adapted from the Arc Pro block catch-up. It is Arc Pro source, ' +
          "not covered by Portato's MIT license, and may not be redistributed apart from this project.",
        files: [],
      },
      {
        group: 'adapted',
        name: 'Arc Pro activity feed',
        license: 'Arc Pro license',
        licenseReviewed: true,
        homepage: 'https://uiarc.dev',
        terms: 'https://uiarc.dev/license',
        note:
          'The activity list in Personal is adapted from the Arc Pro block activity-feed. It is Arc Pro source, ' +
          "not covered by Portato's MIT license, and may not be redistributed apart from this project.",
        files: [],
      },
      {
        group: 'adapted',
        name: 'Arc Pro agent status',
        license: 'Arc Pro license',
        licenseReviewed: true,
        homepage: 'https://uiarc.dev',
        terms: 'https://uiarc.dev/license',
        note:
          'The status line in Personal is adapted from the Arc Pro component agent-status. It is Arc Pro source, ' +
          "not covered by Portato's MIT license, and may not be redistributed apart from this project.",
        files: [],
      },
      {
        group: 'adapted',
        name: 'Arc Pro starter prompts',
        license: 'Arc Pro license',
        licenseReviewed: true,
        homepage: 'https://uiarc.dev',
        terms: 'https://uiarc.dev/license',
        note:
          'The first ideas in Personal are adapted from the Arc Pro component starter-prompts. It is Arc Pro source, ' +
          "not covered by Portato's MIT license, and may not be redistributed apart from this project.",
        files: [],
      },
      {
        group: 'adapted',
        name: 'Arc Pro onboarding survey',
        license: 'Arc Pro license',
        licenseReviewed: true,
        homepage: 'https://uiarc.dev',
        terms: 'https://uiarc.dev/license',
        note:
          'The first questions in Personal are adapted from the Arc Pro block onboarding-survey. It is Arc Pro source, ' +
          "not covered by Portato's MIT license, and may not be redistributed apart from this project.",
        files: [],
      },
      {
        group: 'adapted',
        name: 'Arc Pro source cards',
        license: 'Arc Pro license',
        licenseReviewed: true,
        homepage: 'https://uiarc.dev',
        terms: 'https://uiarc.dev/license',
        note:
          'The source cards in Personal are adapted from the Arc Pro component source-cards. It is Arc Pro source, ' +
          "not covered by Portato's MIT license, and may not be redistributed apart from this project.",
        files: [],
      },
      {
        group: 'adapted',
        name: 'Arc Pro agent plan',
        license: 'Arc Pro license',
        licenseReviewed: true,
        homepage: 'https://uiarc.dev',
        terms: 'https://uiarc.dev/license',
        note:
          'The plan card in Personal is adapted from the Arc Pro component agent-plan. It is Arc Pro source, ' +
          "not covered by Portato's MIT license, and may not be redistributed apart from this project.",
        files: [],
      },
      {
        group: 'adapted',
        name: 'Arc Pro notification preferences',
        license: 'Arc Pro license',
        licenseReviewed: true,
        homepage: 'https://uiarc.dev',
        terms: 'https://uiarc.dev/license',
        note:
          'The notification settings of Personal are adapted from the Arc Pro block notification-preferences. It is Arc Pro source, ' +
          "not covered by Portato's MIT license, and may not be redistributed apart from this project.",
        files: [],
      },
      {
        group: 'adapted',
        name: 'Arc Pro dictation button',
        license: 'Arc Pro license',
        licenseReviewed: true,
        homepage: 'https://uiarc.dev',
        terms: 'https://uiarc.dev/license',
        note:
          'The recording bar of Voice input is adapted from the Arc Pro component dictation-button. It is Arc Pro source, ' +
          "not covered by Portato's MIT license, and may not be redistributed apart from this project.",
        files: [],
      },
      {
        group: 'adapted',
        name: 'thinking-orbs',
        version: '0.3.2',
        license: 'MIT',
        source: 'https://github.com/Jakubantalik/Libraries.dev',
        note: 'The geometry of the waiting orb is derived from this package.',
        files: [join(UI, 'src/components/arc-x/wait-orb/LICENSE')],
      },
      {
        group: 'adapted',
        name: 'opencc-js',
        version: versionOf(opencc),
        license: 'MIT AND Apache-2.0',
        source: 'https://github.com/nk2028/opencc-js',
        note: 'Voice input writes Traditional Chinese with it. The texts are its own license, then that of its OpenCC dictionaries.',
        files: [join(opencc, 'LICENSE'), join(opencc, 'THIRD_PARTY_LICENSES.md')],
      },
      {
        group: 'adapted',
        name: 'JBIG2 decoder',
        license: 'Apache-2.0 AND BSD-3-Clause',
        homepage: 'https://mozilla.github.io/pdf.js/',
        source: 'https://pdfium.googlesource.com/pdfium/',
        note: `Ships with pdf.js ${pdfjsVersion}. The PDF viewer decodes JBIG2 images with pdf.js's port of PDFium's decoder. The texts are PDFium's license, then the port's.`,
        files: [join(pdfjs, 'wasm/LICENSE_JBIG2'), join(pdfjs, 'wasm/LICENSE_PDFJS_JBIG2')],
      },
      {
        group: 'adapted',
        name: 'OpenJPEG decoder',
        license: 'BSD-2-Clause',
        homepage: 'https://www.openjpeg.org',
        source: 'https://github.com/uclouvain/openjpeg',
        note: `Ships with pdf.js ${pdfjsVersion}. The PDF viewer decodes JPEG 2000 images with pdf.js's build of OpenJPEG. The texts are OpenJPEG's license, then the build's.`,
        files: [join(pdfjs, 'wasm/LICENSE_OPENJPEG'), join(pdfjs, 'wasm/LICENSE_PDFJS_OPENJPEG')],
      },
      {
        group: 'adapted',
        name: 'Adobe CMap resources',
        license: 'BSD-3-Clause',
        source: 'https://github.com/adobe-type-tools/cmap-resources',
        note: `Ships with pdf.js ${pdfjsVersion}. Character maps the PDF viewer reads to show the text of Chinese, Japanese and Korean PDFs.`,
        files: [join(pdfjs, 'cmaps/LICENSE')],
      },
      {
        group: 'fonts',
        name: 'Foxit standard fonts',
        license: 'BSD-3-Clause',
        source: 'https://pdfium.googlesource.com/pdfium/',
        note: `From PDFium, shipped with pdf.js ${pdfjsVersion}. The PDF viewer draws with them when a PDF names a standard font it does not embed.`,
        files: [join(pdfjs, 'standard_fonts/LICENSE_FOXIT')],
      },
      {
        group: 'fonts',
        name: 'Liberation Sans',
        version: '1.07.4',
        license: 'GPL-2.0-only WITH Font-exception-2.0',
        licenseReviewed: true,
        homepage: `https://github.com/mozilla/pdf.js/blob/v${pdfjsVersion}/external/standard_fonts/README.md`,
        // The SFD sources of this commit are byte-identical to Fedora's liberation-fonts-1.07.4.tar.gz (md5
        // 29e1482c6e568503138f7420597e635d); upstream never tagged 1.07.4.
        source: 'https://github.com/liberationfonts/liberation-1.7-fonts/tree/1b25642191bb57c05d128f6a20d9567e3079c2b8',
        note:
          `The unmodified Liberation Sans 1.07.4 release, shipped with pdf.js ${pdfjsVersion} (see its standard_fonts README), ` +
          'for PDFs that name a standard sans font they do not embed. Red Hat licenses this version under the GPL 2.0 with ' +
          'a font embedding exception, plus the trademark and warranty terms in the text. The source link is the ' +
          'liberation-1.7-fonts commit whose font sources match the 1.07.4 release. Liberation 2.0 and later are under ' +
          'the SIL Open Font License instead.',
        files: [join(pdfjs, 'standard_fonts/LICENSE_LIBERATION')],
      },
    ],
    overrides: [
      {
        name: 'markstream-react',
        license: 'MIT',
        text: join(OVERRIDES, 'markstream-react.txt'),
        note: 'The package ships no license file. The text is the license of its repository at markstream-react@2.0.33.',
      },
      {
        name: 'markstream-core',
        license: 'MIT',
        text: join(OVERRIDES, 'markstream-core.txt'),
        note: 'The package ships no license file. The text is the license of its repository at markstream-core@2.0.33.',
      },
      {
        name: 'stream-markdown-parser',
        license: 'MIT',
        text: join(OVERRIDES, 'stream-markdown-parser.txt'),
        note: 'The package ships no license file. The text is the license of its repository at stream-markdown-parser@1.2.32.',
      },
      {
        name: 'react-remove-scroll-bar',
        license: 'MIT',
        text: join(OVERRIDES, 'react-remove-scroll-bar.txt'),
        note: 'The package ships no license file. The text is the LICENSE its repository added after 2.3.8 for the same MIT grant.',
      },
    ],
    grammarOverrides: [
      {
        name: 'toml',
        license: 'TextMate bundle license',
        licenseReviewed: true,
        text: join(OVERRIDES, 'grammar-toml.txt'),
        note: 'From textmate/toml.tmbundle, which grants its terms in its README. The text is that section at the commit tm-grammars uses.',
      },
      {
        name: 'yaml',
        license: 'MIT',
        text: join(OVERRIDES, 'grammar-yaml.txt'),
        note: 'From textmate/yaml.tmbundle. The text is Syntaxes/YAML-license.txt at the commit tm-grammars uses.',
      },
    ],
  };
}
