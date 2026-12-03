/** The colors of a Work command row (`ui/src/lib/run-code.ts`): only an output that is all unified diff is a diff. */

import { describe, expect, it } from 'vite-plus/test';

import { commandLanguage, isUnifiedDiff, outputLanguage } from '../ui/src/lib/run-code.js';

const GIT_DIFF = [
  'diff --git a/src/log.ts b/src/log.ts',
  'index 3b18e51..a9c2f04 100644',
  '--- a/src/log.ts',
  '+++ b/src/log.ts',
  '@@ -1,4 +1,5 @@',
  " import { format } from './format';",
  '-export const level = 1;',
  '+export const level = 2;',
  '+export const quiet = false;',
  ' ',
  '',
  '@@ -20 +21 @@ export function log(line: string) {',
  '-  console.log(line);',
  '+  console.info(line);',
  'diff --git a/old.txt b/new.txt',
  'similarity index 100%',
  'rename from old.txt',
  'rename to new.txt',
  'diff --git a/src/new.ts b/src/new.ts',
  'new file mode 100644',
  'index 0000000..e69de29',
  '--- /dev/null',
  '+++ b/src/new.ts',
  '@@ -0,0 +1,2 @@',
  '+export {};',
  '+// end',
  '\\ No newline at end of file',
  '',
].join('\n');

const PLAIN_DIFF = [
  '--- a.txt\t2026-12-01',
  '+++ b.txt\t2026-12-02',
  '@@ -1,2 +1,2 @@',
  ' one',
  '-two',
  '+three',
  '',
].join('\n');

const CUT = '\n\n... (output truncated) ...\n\n';

describe('isUnifiedDiff', () => {
  it('reads git and diff -u output, CRLF lines too', () => {
    expect(isUnifiedDiff(GIT_DIFF)).toBe(true);
    expect(isUnifiedDiff(PLAIN_DIFF)).toBe(true);
    expect(isUnifiedDiff(PLAIN_DIFF.split('\n').join('\r\n'))).toBe(true);
    expect(outputLanguage(GIT_DIFF)).toBe('diff');
  });

  it('keeps any other output plain', () => {
    for (const text of [
      '',
      'running 42 tests\n42 passed\n',
      'diff: missing operand\n',
      '--- summary ---\nall good\n',
      'commit 1a2b3c\nAuthor: dev\n\ndiff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n+b\n',
      'diff --git a/x b/x\nindex 1..2 100644\n',
      'diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1 +1 @@\n-a\n+b\nwarning: LF will be replaced\n',
      'diff --git a/x b/x\n--- a/x\n+++ b/x\n@@ -1,2 +1,1 @@\n-a\n b\n c\n',
      '--- a/x\n+++ b/x\nhello\n',
      '--- a/x\n+++ b/x\n@@ -a +1 @@\n',
    ]) {
      expect(isUnifiedDiff(text), JSON.stringify(text)).toBe(false);
      expect(outputLanguage(text)).toBeUndefined();
    }
  });

  it('reads a diff the host cut mid-hunk', () => {
    expect(isUnifiedDiff(GIT_DIFF.slice(0, GIT_DIFF.indexOf('+export const quiet')))).toBe(true);
  });

  it('reads a diff the agent cut in two, its tail starting mid-line', () => {
    const head = GIT_DIFF.slice(0, GIT_DIFF.indexOf('+export const quiet')).trimEnd();
    const tail = GIT_DIFF.slice(GIT_DIFF.indexOf('  console.log') + 4);
    expect(isUnifiedDiff(head + CUT + tail)).toBe(true);
    expect(isUnifiedDiff(head + CUT + 'ole.log(x)\nnpm ERR! failed\n')).toBe(false);
    expect(isUnifiedDiff('build log' + CUT + tail)).toBe(false);
  });
});

describe('commandLanguage', () => {
  it('names PowerShell for a Windows folder', () => {
    expect(commandLanguage('C:\\Users\\dev\\proj')).toBe('powershell');
    expect(commandLanguage('/Users/dev/proj')).toBe('shell');
    expect(commandLanguage(null)).toBe('shell');
  });
});
