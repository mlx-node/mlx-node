export type SynRole =
  | 'variable'
  | 'comment'
  | 'keyword'
  | 'string'
  | 'number'
  | 'function'
  | 'tag'
  | 'deleted'
  | 'punctuation'
  | 'operator';

/** Every color pair of github-light / github-dark, and the app role that replaces it. */
export const PAIRS: ReadonlyArray<{ light: string; dark: string; role: SynRole }> = [
  { light: '#24292e', dark: '#e1e4e8', role: 'variable' },
  { light: '#6a737d', dark: '#6a737d', role: 'comment' },
  { light: '#848d97', dark: '#848d97', role: 'comment' },
  { light: '#d73a49', dark: '#f97583', role: 'keyword' },
  { light: '#032f62', dark: '#9ecbff', role: 'string' },
  { light: '#032f62', dark: '#dbedff', role: 'string' },
  { light: '#005cc5', dark: '#79b8ff', role: 'number' },
  { light: '#e36209', dark: '#ffab70', role: 'number' },
  { light: '#6f42c1', dark: '#b392f0', role: 'function' },
  { light: '#22863a', dark: '#85e89d', role: 'tag' },
  { light: '#b31d28', dark: '#fdaeb7', role: 'deleted' },
];

/** The background pair the themes write on every <pre>. */
export const SURFACE = { lightBg: '#ffffff', darkBg: '#24292e' };

/**
 * The two themes paint brackets in the number color and operators and delimiters in the keyword color. A token of only
 * these characters takes the app's punctuation or operator role instead.
 */
export const RETONED: ReadonlyArray<SynRole> = ['number', 'keyword'];
export const PUNCTUATION_CHARS = '{}()[];,.:';
export const OPERATOR_CHARS = '=+-*/<>!&|?%^~';
