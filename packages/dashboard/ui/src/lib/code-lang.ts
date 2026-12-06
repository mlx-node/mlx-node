/**
 * Which language a code block is in. The info text of a fence is model text: only its first word is read, by hand,
 * and only a word of the fixed table below names a language. Anything else is no language, and the block stays plain.
 */

export type CodeLang =
  | 'python'
  | 'typescript'
  | 'tsx'
  | 'javascript'
  | 'jsx'
  | 'shell'
  | 'console'
  | 'json'
  | 'jsonc'
  | 'yaml'
  | 'toml'
  | 'rust'
  | 'go'
  | 'diff'
  | 'sql'
  | 'css'
  | 'html'
  | 'c'
  | 'cpp'
  | 'objc'
  | 'swift'
  | 'java'
  | 'kotlin'
  | 'csharp'
  | 'markdown'
  | 'xml'
  | 'docker'
  | 'make'
  | 'cmake'
  | 'powershell'
  | 'ini'
  | 'zig';

/** A grammar the highlighter can load. Several languages share one. */
export type CodeGrammar =
  | 'python'
  | 'typescript'
  | 'tsx'
  | 'javascript'
  | 'shellscript'
  | 'shellsession'
  | 'json'
  | 'jsonc'
  | 'yaml'
  | 'toml'
  | 'rust'
  | 'go'
  | 'diff'
  | 'sql'
  | 'css'
  | 'html'
  | 'objective-cpp'
  | 'swift'
  | 'java'
  | 'kotlin'
  | 'csharp'
  | 'markdown'
  | 'xml'
  | 'docker'
  | 'make'
  | 'cmake'
  | 'powershell'
  | 'ini'
  | 'zig';

/** The name a person reads and the grammar that colors it. */
export const CODE_LANGUAGES: Record<CodeLang, { name: string; grammar: CodeGrammar }> = {
  python: { name: 'Python', grammar: 'python' },
  typescript: { name: 'TypeScript', grammar: 'typescript' },
  tsx: { name: 'TSX', grammar: 'tsx' },
  javascript: { name: 'JavaScript', grammar: 'javascript' },
  jsx: { name: 'JSX', grammar: 'javascript' },
  shell: { name: 'Shell', grammar: 'shellscript' },
  console: { name: 'Shell session', grammar: 'shellsession' },
  json: { name: 'JSON', grammar: 'json' },
  jsonc: { name: 'JSON', grammar: 'jsonc' },
  yaml: { name: 'YAML', grammar: 'yaml' },
  toml: { name: 'TOML', grammar: 'toml' },
  rust: { name: 'Rust', grammar: 'rust' },
  go: { name: 'Go', grammar: 'go' },
  diff: { name: 'Diff', grammar: 'diff' },
  sql: { name: 'SQL', grammar: 'sql' },
  css: { name: 'CSS', grammar: 'css' },
  html: { name: 'HTML', grammar: 'html' },
  c: { name: 'C', grammar: 'objective-cpp' },
  cpp: { name: 'C++', grammar: 'objective-cpp' },
  objc: { name: 'Objective-C', grammar: 'objective-cpp' },
  swift: { name: 'Swift', grammar: 'swift' },
  java: { name: 'Java', grammar: 'java' },
  kotlin: { name: 'Kotlin', grammar: 'kotlin' },
  csharp: { name: 'C#', grammar: 'csharp' },
  markdown: { name: 'Markdown', grammar: 'markdown' },
  xml: { name: 'XML', grammar: 'xml' },
  docker: { name: 'Dockerfile', grammar: 'docker' },
  make: { name: 'Makefile', grammar: 'make' },
  cmake: { name: 'CMake', grammar: 'cmake' },
  powershell: { name: 'PowerShell', grammar: 'powershell' },
  ini: { name: 'INI', grammar: 'ini' },
  zig: { name: 'Zig', grammar: 'zig' },
};

const ALIASES: ReadonlyMap<string, CodeLang> = new Map<string, CodeLang>([
  ['python', 'python'],
  ['py', 'python'],
  ['python3', 'python'],
  ['py3', 'python'],
  ['typescript', 'typescript'],
  ['ts', 'typescript'],
  ['mts', 'typescript'],
  ['cts', 'typescript'],
  ['tsx', 'tsx'],
  ['javascript', 'javascript'],
  ['js', 'javascript'],
  ['mjs', 'javascript'],
  ['cjs', 'javascript'],
  ['jsx', 'jsx'],
  ['shell', 'shell'],
  ['sh', 'shell'],
  ['bash', 'shell'],
  ['zsh', 'shell'],
  ['shellscript', 'shell'],
  ['console', 'console'],
  ['shellsession', 'console'],
  ['shell-session', 'console'],
  ['sh-session', 'console'],
  ['json', 'json'],
  ['jsonl', 'json'],
  ['ndjson', 'json'],
  ['jsonc', 'jsonc'],
  ['json5', 'jsonc'],
  ['yaml', 'yaml'],
  ['yml', 'yaml'],
  ['toml', 'toml'],
  ['rust', 'rust'],
  ['rs', 'rust'],
  ['go', 'go'],
  ['golang', 'go'],
  ['diff', 'diff'],
  ['patch', 'diff'],
  ['sql', 'sql'],
  ['sqlite', 'sql'],
  ['mysql', 'sql'],
  ['postgres', 'sql'],
  ['postgresql', 'sql'],
  ['css', 'css'],
  ['html', 'html'],
  ['htm', 'html'],
  ['c', 'c'],
  ['h', 'c'],
  ['cpp', 'cpp'],
  ['c++', 'cpp'],
  ['cc', 'cpp'],
  ['cxx', 'cpp'],
  ['hpp', 'cpp'],
  ['hxx', 'cpp'],
  ['objc', 'objc'],
  ['objective-c', 'objc'],
  ['objectivec', 'objc'],
  ['objective-c++', 'objc'],
  ['objc++', 'objc'],
  ['objcpp', 'objc'],
  ['mm', 'objc'],
  ['swift', 'swift'],
  ['java', 'java'],
  ['kotlin', 'kotlin'],
  ['kt', 'kotlin'],
  ['kts', 'kotlin'],
  ['csharp', 'csharp'],
  ['cs', 'csharp'],
  ['c#', 'csharp'],
  ['markdown', 'markdown'],
  ['md', 'markdown'],
  ['xml', 'xml'],
  ['svg', 'xml'],
  ['plist', 'xml'],
  ['dockerfile', 'docker'],
  ['docker', 'docker'],
  ['makefile', 'make'],
  ['make', 'make'],
  ['mk', 'make'],
  ['cmake', 'cmake'],
  ['powershell', 'powershell'],
  ['pwsh', 'powershell'],
  ['ps1', 'powershell'],
  ['ini', 'ini'],
  ['cfg', 'ini'],
  ['zig', 'zig'],
]);

/** The longest alias is `objective-c++` (13); a longer first word names no language. */
const MAX_WORD = 16;

/** Space, tab, line feed, vertical tab, form feed, carriage return. */
function isSpaceCode(code: number): boolean {
  return code === 0x20 || (code >= 0x09 && code <= 0x0d);
}

/** `0-9 A-Z a-z`, and `+ # - _` for names such as `c++`, `c#` and `shell-session`. */
function isWordCode(code: number): boolean {
  return (
    (code >= 0x30 && code <= 0x39) ||
    (code >= 0x41 && code <= 0x5a) ||
    (code >= 0x61 && code <= 0x7a) ||
    code === 0x2b ||
    code === 0x23 ||
    code === 0x2d ||
    code === 0x5f
  );
}

/**
 * What may follow the language word besides a space: `{ } , : = ;` as in `ts{1,3}`, `rust,ignore`, `js:line-numbers`.
 */
function isBreakCode(code: number): boolean {
  return code === 0x7b || code === 0x7d || code === 0x2c || code === 0x3a || code === 0x3d || code === 0x3b;
}

/**
 * The language a fence's info text names, or undefined. Reads the first word only: `py title="a.py"`, `ts {1,3}`,
 * `js:line-numbers`, `rust,ignore`, `  Python  `, and Pandoc's `{.python .numberLines}` all name their language.
 * A word that runs into any other character (`main.py`, `py/x`, `"python"`) names none.
 */
export function codeLanguage(info: unknown): CodeLang | undefined {
  const word = fenceWord(info);
  return word === undefined ? undefined : ALIASES.get(word);
}

/** The lower-case first word of a fence's info text, read as {@link codeLanguage} reads it, or undefined. */
export function fenceWord(info: unknown): string | undefined {
  if (typeof info !== 'string') return undefined;
  const end = info.length;
  let at = 0;
  while (at < end && isSpaceCode(info.charCodeAt(at))) at += 1;
  if (at < end && info.charCodeAt(at) === 0x7b) {
    at += 1;
    while (at < end && isSpaceCode(info.charCodeAt(at))) at += 1;
  }
  if (at < end && info.charCodeAt(at) === 0x2e) at += 1;
  const start = at;
  while (at < end && isWordCode(info.charCodeAt(at))) {
    at += 1;
    if (at - start > MAX_WORD) return undefined;
  }
  if (at === start) return undefined;
  if (at < end && !isSpaceCode(info.charCodeAt(at)) && !isBreakCode(info.charCodeAt(at))) return undefined;
  return info.slice(start, at).toLowerCase();
}

/** What names a code block for assistive tech and its copy button: "Python code", or "code". */
export function codeLabel(lang: CodeLang | undefined): string {
  return lang === undefined ? 'code' : `${CODE_LANGUAGES[lang].name} code`;
}
