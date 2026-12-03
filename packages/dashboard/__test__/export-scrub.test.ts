/** The redaction helpers Export for debug keeps from the old debug report: needles, home, user, host, word rules. */

import { describe, expect, it } from 'vite-plus/test';

import { cutPaths, cutSecrets, replaceWord, scrubOf, scrubText } from '../src/export/scrub.js';

describe('export scrub', () => {
  const scrub = scrubOf({ home: '/Users/bob/', user: 'bob', host: 'Bobs-Mac.local' }, [
    'sk-secret-1',
    'sk-secret-1-longer',
  ]);

  it('replaces needles, then the home, the host and the user as whole words', () => {
    expect(scrubText('/Users/bob/models and bob@Bobs-Mac.local, bobby, BOB, Bobs-Mac', scrub)).toBe(
      '~/models and <user>@<host>, bobby, <user>, <host>',
    );
    expect(scrubText('key sk-secret-1-longer and sk-secret-1', scrub)).toBe('key [redacted] and [redacted]');
  });

  it('skips a user or host name too short to be safe', () => {
    const tiny = scrubOf({ home: '/', user: 'a', host: 'h' }, []);
    expect(tiny.user).toBeNull();
    expect(tiny.host).toEqual([]);
    expect(tiny.homes).toEqual([]);
  });

  it('a Windows home is matched with either separator', () => {
    const win = scrubOf({ home: 'C:\\Users\\bob', user: 'bob', host: null }, []);
    expect(scrubText('C:\\Users\\bob\\models and C:/Users/bob/x', win)).toBe('~\\models and ~/x');
  });

  it('replaceWord keeps letters, digits and _ as part of a word', () => {
    expect(replaceWord('user user_1 user-1 (user) user1', 'user', 'X')).toBe('X user_1 X-1 (X) user1');
  });

  it('cutPaths takes a path with spaces as one path', () => {
    expect(cutPaths('read /a/My Secret Dir/x.txt now')).toBe('read <path> now');
    expect(cutPaths('copy /a/b to /c/d ok')).toBe('copy <path> to <path> ok');
    expect(cutPaths('read C:\\Users\\x\\My Dir\\y.txt now')).toBe('read <path> now');
  });

  it('cutSecrets keeps event names, model names and plain words', () => {
    for (const plain of [
      'shell.turn.inference_failed',
      'auth recovery: tool 401, refresh failed',
      'auth: preferred_method=api_key but no API key credentials available',
      'Qwen3-Coder-30B-A3B-Instruct-4bit failed at 262144 tokens',
      'MCP server blocked by managed settings policy',
    ]) {
      expect(cutSecrets(plain)).toBe(plain);
    }
    expect(cutSecrets('Authorization: Bearer abc and token=xyz, "api_key": "k1"')).toBe(
      'Authorization: Bearer [redacted] and token=[redacted], "api_key": [redacted]',
    );
    expect(cutSecrets('sha 0123456789abcdef0123456789abcdef01234567 ok')).toBe('sha [redacted] ok');
  });

  it('cutSecrets checks every field of a word, not only the first', () => {
    expect(cutSecrets('MCP response {"error":"unauthorized","token":"hunter2"}')).toBe(
      'MCP response {"error":"unauthorized","token":[redacted]}',
    );
    expect(cutSecrets('{"auth":{"password":"pw1"},"ok":true}')).toBe('{"auth":{"password":[redacted]},"ok":true}');
    expect(cutSecrets('url query a=1&secret=s3&b=2')).toBe('url query a=1&secret=[redacted]&b=2');
    expect(cutSecrets('{"error": "denied", "token": "hunter2"}')).toBe('{"error": "denied", "token": [redacted]');
    expect(cutSecrets('{"step":"auth","token":')).toBe('{"step":"auth","token":');
    expect(cutSecrets('{"step":"auth","token": hunter2')).toBe('{"step":"auth","token": [redacted]');
  });

  it('cutPaths cuts every word with a slash or a backslash', () => {
    expect(cutPaths('read  ~/a/b failed at C:\\x and https://h/p?token=1 ok')).toBe(
      'read <path> failed at <path> and <path> ok',
    );
  });
});
