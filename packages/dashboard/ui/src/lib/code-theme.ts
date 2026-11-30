/**
 * The syntax palette of code blocks: the roles, their colors in both themes, and the TextMate scopes each role
 * paints. It imports nothing, so the project website can take this file as it is and hand `codeTextMateTheme` to its
 * own Shiki. `styles/tokens.css` holds the same colors as the `--code-*` variables the app paints with: change both.
 */

export const CODE_ROLES = [
  'variable',
  'comment',
  'keyword',
  'string',
  'number',
  'constant',
  'function',
  'type',
  'tag',
  'attribute',
  'property',
  'regexp',
  'operator',
  'punctuation',
  'inserted',
  'deleted',
] as const;

export type CodeRole = (typeof CODE_ROLES)[number];
export type CodeThemeMode = 'light' | 'dark';

export interface CodeColor {
  /** What the app paints. */
  oklch: string;
  /** The same color in sRGB, for a place that cannot take oklch. */
  hex: string;
}

/** The well a code block sits on (`--surface-muted`). Every contrast below is against it. */
export const CODE_SURFACE: Record<CodeThemeMode, CodeColor> = {
  light: { oklch: 'oklch(97.8% 0 0)', hex: '#f8f8f8' },
  dark: { oklch: 'oklch(26% 0 0)', hex: '#242424' },
};

const LIGHT = {
  ink: { oklch: 'oklch(15% 0 0)', hex: '#0b0b0b' },
  quiet: { oklch: 'oklch(46% 0 0)', hex: '#585858' },
  comment: { oklch: 'oklch(53% 0 0)', hex: '#6c6c6c' },
  violet: { oklch: 'oklch(51% 0.16 290)', hex: '#6850b9' },
  green: { oklch: 'oklch(50% 0.12 162)', hex: '#027650' },
  amber: { oklch: 'oklch(52% 0.12 62)', hex: '#985602' },
  sky: { oklch: 'oklch(51% 0.11 240)', hex: '#136d9e' },
  cyan: { oklch: 'oklch(50% 0.09 200)', hex: '#007176' },
  orchid: { oklch: 'oklch(52% 0.17 322)', hex: '#943fa2' },
  rose: { oklch: 'oklch(53% 0.18 10)', hex: '#bb2c54' },
} satisfies Record<string, CodeColor>;

const DARK = {
  ink: { oklch: 'oklch(96% 0 0)', hex: '#f2f2f2' },
  quiet: { oklch: 'oklch(77% 0 0)', hex: '#b4b4b4' },
  comment: { oklch: 'oklch(66% 0 0)', hex: '#929292' },
  violet: { oklch: 'oklch(74% 0.125 290)', hex: '#aa9df4' },
  green: { oklch: 'oklch(79% 0.14 162)', hex: '#55d69f' },
  amber: { oklch: 'oklch(83% 0.12 78)', hex: '#f2bd68' },
  sky: { oklch: 'oklch(79% 0.095 236)', hex: '#7cc4f0' },
  cyan: { oklch: 'oklch(79% 0.11 198)', hex: '#52d0d4' },
  orchid: { oklch: 'oklch(76% 0.15 322)', hex: '#dd8fe9' },
  rose: { oklch: 'oklch(71% 0.155 8)', hex: '#f0738f' },
} satisfies Record<string, CodeColor>;

function palette(hue: typeof LIGHT): Record<CodeRole, CodeColor> {
  return {
    variable: hue.ink,
    comment: hue.comment,
    keyword: hue.violet,
    string: hue.green,
    number: hue.amber,
    constant: hue.amber,
    function: hue.sky,
    type: hue.cyan,
    tag: hue.sky,
    attribute: hue.amber,
    property: hue.sky,
    regexp: hue.orchid,
    operator: hue.quiet,
    punctuation: hue.quiet,
    inserted: hue.green,
    deleted: hue.rose,
  };
}

export const CODE_PALETTE: Record<CodeThemeMode, Record<CodeRole, CodeColor>> = {
  light: palette(LIGHT),
  dark: palette(DARK),
};

/**
 * The scopes of each role. A selector with a space names a scope inside a parent scope. Tuned on Python, TypeScript,
 * TSX, JavaScript, shell, JSON, YAML, TOML, Rust, Go, diff, SQL, CSS, HTML, C, C++, Objective-C, Swift, Java, Kotlin,
 * C#, Markdown, XML, Dockerfile, Makefile, CMake, PowerShell, INI and Zig samples.
 */
export const CODE_SCOPES: Record<CodeRole, readonly string[]> = {
  variable: [
    'variable',
    'meta.embedded',
    'meta.template.expression',
    'meta.interpolation',
    'string.unquoted.argument',
    'constant.other.database-name',
    'constant.other.table-name',
    'markup.fenced_code.block',
    'storage.modifier.package',
    'storage.modifier.import',
  ],
  comment: [
    'comment',
    'punctuation.definition.comment',
    'string.quoted.docstring',
    'string.quoted.docstring punctuation.definition.string',
    'meta.diff.header',
    'meta.diff.index',
    'punctuation.definition.from-file',
    'punctuation.definition.to-file',
  ],
  keyword: [
    'keyword',
    'storage',
    'keyword.operator.new',
    'keyword.operator.expression',
    'keyword.operator.logical.python',
    'keyword.operator.wordlike',
    'keyword.operator.word',
    'keyword.operator.sizeof',
    'keyword.operator.delete',
    'keyword.operator.cast',
    'variable.language.this',
    'variable.language.super',
    'markup.heading',
    'markup.heading entity.name.section',
    'punctuation.definition.heading',
    'meta.diff.range',
    'punctuation.definition.range',
  ],
  string: ['string', 'punctuation.definition.string', 'storage.type.string', 'markup.inline.raw'],
  number: ['constant.numeric', 'keyword.other.unit'],
  constant: [
    'constant',
    'support.constant',
    'variable.other.enummember',
    'punctuation.definition.template-expression',
    'punctuation.definition.constant',
    'constant.character.entity punctuation.definition.entity',
    'markup.changed',
    'punctuation.definition.changed',
  ],
  function: [
    'entity.name.function',
    'support.function',
    'meta.function-call.generic',
    'variable.function',
    'entity.name.command',
    'markup.underline.link',
    'storage.type.annotation',
    'punctuation.definition.annotation',
    'punctuation.definition.decorator',
  ],
  type: [
    'entity.name.type',
    'entity.name.class',
    'entity.name.namespace',
    'entity.other.inherited-class',
    'support.type',
    'support.class',
    'storage.type.primitive',
    'storage.type.built-in',
    'storage.type.numeric',
    'storage.type.boolean',
    'storage.type.generic',
    'storage.type.object.array',
    'storage.type.java',
  ],
  tag: ['entity.name.tag', 'support.class.component'],
  attribute: ['entity.other.attribute-name', 'entity.other.attribute-name punctuation.definition.entity'],
  property: [
    'support.type.property-name',
    'punctuation.support.type.property-name',
    'meta.object-literal.key',
    'entity.name.tag.yaml',
    'variable.other.key',
    'entity.name.section',
    'keyword.key.toml',
    'keyword.other.definition.ini',
  ],
  regexp: [
    'string.regexp',
    'string.regexp punctuation.definition.string',
    'string.regexp keyword',
    'string.regexp constant',
    'string.regexp punctuation',
  ],
  operator: ['keyword.operator', 'keyword.control.ternary', 'punctuation.accessor', 'storage.type.function.arrow'],
  punctuation: ['punctuation', 'meta.brace', 'punctuation.definition.tag', 'punctuation.definition.variable'],
  inserted: ['markup.inserted', 'punctuation.definition.inserted'],
  deleted: ['markup.deleted', 'punctuation.definition.deleted'],
};

/** A TextMate theme as Shiki and VS Code read it. */
export interface CodeTextMateTheme {
  name: string;
  type: CodeThemeMode;
  fg: string;
  bg: string;
  settings: Array<{ scope?: string[]; settings: { foreground: string } }>;
}

/**
 * The theme that paints each role with `colors[role]`. The website passes hex or oklch values of one mode; the app
 * passes `var(--code-<role>)` so one tokenizing serves both themes. No font style is ever set.
 */
export function codeTextMateTheme(
  name: string,
  type: CodeThemeMode,
  colors: Record<CodeRole, string>,
  background: string,
): CodeTextMateTheme {
  const settings: CodeTextMateTheme['settings'] = [{ settings: { foreground: colors.variable } }];
  for (const role of CODE_ROLES)
    settings.push({ scope: [...CODE_SCOPES[role]], settings: { foreground: colors[role] } });
  return { name, type, fg: colors.variable, bg: background, settings };
}

/** The CSS variable of a role: what the app's theme paints with. */
export function codeVariable(role: CodeRole): string {
  return `var(--code-${role})`;
}
