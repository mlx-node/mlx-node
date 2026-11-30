/** The fence info scanner (`ui/src/lib/code-lang.ts`): model text names a language only through the fixed table. */

import { describe, expect, it } from 'vite-plus/test';

import { CODE_LANGUAGES, codeLabel, codeLanguage } from '../ui/src/lib/code-lang.js';

describe('codeLanguage', () => {
  it.each([
    ['python', 'python'],
    ['py', 'python'],
    ['python3', 'python'],
    ['py title=x', 'python'],
    ['py title="a b.py"', 'python'],
    ['  Python  ', 'python'],
    ['\tPY', 'python'],
    ['TypeScript', 'typescript'],
    ['ts {1,3}', 'typescript'],
    ['ts{1,3}', 'typescript'],
    ['tsx', 'tsx'],
    ['js:line-numbers', 'javascript'],
    ['javascript=', 'javascript'],
    ['jsx', 'jsx'],
    ['sh', 'shell'],
    ['bash', 'shell'],
    ['zsh', 'shell'],
    ['console', 'console'],
    ['shell-session', 'console'],
    ['json', 'json'],
    ['json5', 'jsonc'],
    ['yml', 'yaml'],
    ['rust,ignore', 'rust'],
    ['rs', 'rust'],
    ['golang', 'go'],
    ['patch', 'diff'],
    ['diff', 'diff'],
    ['postgresql', 'sql'],
    ['html <script>', 'html'],
    ['c', 'c'],
    ['c++', 'cpp'],
    ['C++', 'cpp'],
    ['cpp', 'cpp'],
    ['objective-c', 'objc'],
    ['objective-c++', 'objc'],
    ['c#', 'csharp'],
    ['cs', 'csharp'],
    ['kt', 'kotlin'],
    ['md', 'markdown'],
    ['svg', 'xml'],
    ['Dockerfile', 'docker'],
    ['makefile', 'make'],
    ['ps1', 'powershell'],
    ['{.python}', 'python'],
    ['{.python .numberLines}', 'python'],
    ['{ python }', 'python'],
    ['.ts', 'typescript'],
  ])('reads %j as %s', (info, lang) => {
    expect(codeLanguage(info)).toBe(lang);
  });

  it.each([
    [''],
    ['   '],
    ['text'],
    ['txt'],
    ['plain'],
    ['plaintext'],
    ['log'],
    ['mermaid'],
    ['d2'],
    ['link'],
    ['ruby'],
    ['title=x'],
    ['='],
    ['{'],
    ['{}'],
    ['{.}'],
    ['..py'],
    ['py.thon'],
    ['pythonx'],
    ['x python'],
    ['"python"'],
    ['<python>'],
    ['../../python'],
    ['__proto__'],
    ['constructor'],
    ['toString'],
    ['hasOwnProperty'],
    ['python'.repeat(40)],
    ['a'.repeat(5000)],
    ['\uff50ython'],
  ])('reads %j as no language', (info) => {
    expect(codeLanguage(info)).toBeUndefined();
  });

  it('takes only text', () => {
    for (const value of [undefined, null, 0, 1, true, {}, [], ['python'], { toString: () => 'python' }])
      expect(codeLanguage(value)).toBeUndefined();
  });

  it('stops at the first word', () => {
    expect(codeLanguage('python\nrust')).toBe('python');
    expect(codeLanguage('python;x')).toBe('python');
    expect(codeLanguage('text python')).toBeUndefined();
    expect(codeLanguage('python\u0000')).toBeUndefined();
    expect(codeLanguage('main.py')).toBeUndefined();
    expect(codeLanguage('py/thon')).toBeUndefined();
  });
});

describe('codeLabel', () => {
  it('names the block', () => {
    expect(codeLabel(undefined)).toBe('code');
    expect(codeLabel('python')).toBe('Python code');
    expect(codeLabel('cpp')).toBe('C++ code');
  });

  it('has a name for every language', () => {
    for (const entry of Object.values(CODE_LANGUAGES)) expect(entry.name.length).toBeGreaterThan(0);
  });
});
