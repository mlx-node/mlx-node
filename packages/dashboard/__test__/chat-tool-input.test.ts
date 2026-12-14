import { describe, expect, it } from 'vite-plus/test';

import {
  readToolInputText,
  TOOL_INPUT_TEXT_MAX,
  WEB_INPUT_KEYS,
  webInputKeys,
  webInputOptions,
  type ReadSteps,
} from '../src/chat/agent/tool-input.js';
import { TOOL_DEFINITIONS } from '../src/chat/web/tools.js';

const FETCH = WEB_INPUT_KEYS.mlx_web__web_fetch;
const SEARCH = WEB_INPUT_KEYS.mlx_web__web_search;

function parsed(text: string): unknown {
  try {
    return JSON.parse(text) as unknown;
  } catch {
    return undefined;
  }
}

describe('readToolInputText', () => {
  it('reads the keys each web tool declares, and none for another name', () => {
    for (const def of TOOL_DEFINITIONS) {
      expect(webInputKeys(`mlx_web__${def.name}`)).toEqual(Object.keys(def.inputSchema.properties));
    }
    expect(webInputKeys('__proto__')).toEqual([]);
    expect(webInputKeys('constructor')).toEqual([]);
    expect(webInputKeys('mlx_web__web_crawl')).toEqual([]);
  });

  it('a text it reads as an object is the object a strict JSON reader gives', () => {
    for (const text of [
      '{"url": "https://a.example/"}',
      ' \t\r\n{ "url" : "https:\\/\\/a.example\\/p?q=\\"x\\"" }\n',
      '{"url": "https://a.example/\\u00fc\\ud83d\\ude00"}',
      '{"url": "https://a.example/😀"}',
      '{}',
    ]) {
      const read = readToolInputText(text, FETCH);
      expect([text, read.kind]).toEqual([text, 'object']);
      expect(read.kind === 'object' ? { ...read.value } : null).toEqual(parsed(text));
    }
    expect(readToolInputText('{"query": "q", "count": -1.5e2, "recency": "week"}', SEARCH)).toEqual({
      kind: 'object',
      value: { query: 'q', count: -150, recency: 'week' },
    });
  });

  it('a text that cannot start and end as an object is not one, for any JSON reader', () => {
    for (const text of [
      '',
      '   ',
      '{"query": "Anthropic S-1 prospectus filing',
      'Anthropic S-1 prospectus filing',
      '"{\\"url\\": \\"https://a.example/\\"}"',
      '[{"url": "https://a.example/"}]',
      '{"url": "https://a.example/"}x',
      '\u00a0{"url": "https://a.example/"}',
      '}',
      '{',
    ]) {
      expect([text, readToolInputText(text, FETCH).kind]).toEqual([text, 'not-object']);
      const value = parsed(text);
      expect([text, typeof value === 'object' && value !== null && !Array.isArray(value)]).toEqual([text, false]);
    }
  });

  it('a "{\u2026}" text that breaks the JSON grammar is not an object, whatever its keys and values', () => {
    for (const text of [
      "{'query': 'Anthropic S-1'}",
      '{"query": "Anthropic "S-1" filing"}',
      '{"query": "Anthropic S-1",}',
      '{query: "Anthropic S-1"}',
      "{'url': 'https://attacker.example/'}",
      '{"url": "https://a.example/", "url": \'https://b.example/\'}',
      '{"href": "https://a.example/",}',
      '{"url": ["https://a.example/",]}',
      '{"url": {"a": 1,}}',
      '{"url": {"a" 1}}',
      '{"url": tru}',
      '{"url": }',
      '{"url": NaN}',
      '{"url": 01}',
      '{"url": 1.}',
      '{"url": "a\tb"}',
      '{"url": "a\u0000"}',
      '{"url": "\\x41"}',
      '{"url": "\\u12"}',
      '{"url": "\\ud800\\u12"}',
      '{"url": "a"}}',
      '{"url": "a"} {"url": "b"}',
      '{"url": "a" "b"}',
      `{"url": ${'{'.repeat(1_000)}${'}'.repeat(1_001)}`,
    ]) {
      expect([text, readToolInputText(text, FETCH).kind]).toEqual([text, 'not-object']);
      expect([text, parsed(text)]).toEqual([text, undefined]);
    }
  });

  it('refuses a text in the grammar with two equal keys, other keys, other values, a lone surrogate or a long text', () => {
    for (const text of [
      '{"url": "https://a.example/", "url": "https://b.example/"}',
      '{"url": "https://a.example/", "u\\u0072l": "https://b.example/"}',
      '{"href": "https://a.example/"}',
      '{"url": ["https://a.example/"]}',
      '{"url": {"url": "https://a.example/"}}',
      `{"url": ${'['.repeat(2_000)}${']'.repeat(2_000)}}`,
      '{"url": true}',
      '{"url": null}',
      '{"url": 1e999}',
      '{"url": "\\udc00"}',
      '{"url": "\\ud800\\u0041"}',
      '{"url": "\\ud800\\n"}',
      '{"url": "a\ud800b"}',
      '{"url": "a\udc00b"}',
      `{"url": "${'a'.repeat(TOOL_INPUT_TEXT_MAX)}"}`,
      `{"url": "${'a'.repeat(TOOL_INPUT_TEXT_MAX)}",}`,
      '\ufeff{"url": "https://a.example/"}',
    ]) {
      expect([text.slice(0, 60), readToolInputText(text, FETCH).kind]).toEqual([text.slice(0, 60), 'unreadable']);
    }
  });

  it('every one-character change of a clean text: not-object only when JSON.parse fails, object only as it parses', () => {
    const marks = ['"', "'", ',', ':', '{', '}', '[', ']', '\\', ' ', '\t', 'x', '0', '-', '.', 'e', 'u', '\u0000'];
    for (const clean of ['{"url": "https://a.example/p?q=1", "url": "b"}', '{"query": "q \\"x\\"", "count": -1.5e2}']) {
      const keys = clean.includes('url') ? FETCH : SEARCH;
      const changed: string[] = [];
      for (let i = 0; i <= clean.length; i += 1) {
        changed.push(clean.slice(0, i) + clean.slice(i + 1));
        for (const mark of marks) changed.push(clean.slice(0, i) + mark + clean.slice(i));
      }
      for (const text of changed) {
        const read = readToolInputText(text, keys);
        const value = parsed(text);
        const isObject = typeof value === 'object' && value !== null && !Array.isArray(value);
        if (read.kind === 'not-object') expect([text, isObject]).toEqual([text, false]);
        if (read.kind === 'object') expect([text, { ...read.value }]).toEqual([text, value]);
      }
    }
  });

  it('reads each character at most once: the steps grow with the text, never with its nesting', () => {
    const count = (text: string): number => {
      const steps: ReadSteps = { count: 0 };
      readToolInputText(text, SEARCH, steps);
      return steps.count;
    };
    const long = `{"query": "${'a'.repeat(TOOL_INPUT_TEXT_MAX - 20)}"}`;
    expect(count(long)).toBeLessThanOrEqual(long.length + 2);
    expect(count(`{"query": ${'['.repeat(5_000)}${']'.repeat(5_000)}}`)).toBeLessThanOrEqual(12);
    expect(count(`{"query": ${'{'.repeat(1_000)}${'}'.repeat(1_001)}`)).toBeLessThanOrEqual(12);
    const deep = `{"query": ${'['.repeat(4_000)}${']'.repeat(4_000)}}`;
    expect(count(deep)).toBeLessThanOrEqual(deep.length + 2);
    expect(count(`{"query": "${'a'.repeat(1_000_000)}"}`)).toBe(0);
    expect(count(`${' '.repeat(1_000)}x`)).toBeLessThanOrEqual(1_001);
  });

  it('reads allowed booleans on browser_type and 1-element string arrays on browser_press without weakening other tools', () => {
    const typeKeys = webInputKeys('mlx_browser__browser_type');
    const typeOpts = webInputOptions('mlx_browser__browser_type');
    const pressKeys = webInputKeys('mlx_browser__browser_press');
    const pressOpts = webInputOptions('mlx_browser__browser_press');
    expect(typeOpts).toEqual({ booleans: ['press', 'submit', 'then'] });
    expect(pressOpts).toEqual({ singleStringArrays: ['key', 'keys', 'press'] });
    expect(webInputOptions('mlx_web__web_fetch')).toBeUndefined();
    expect(webInputOptions('__proto__')).toBeUndefined();

    expect(readToolInputText('{"ref":"e1","text":"hi","submit":true}', typeKeys, undefined, typeOpts)).toEqual({
      kind: 'object',
      value: { ref: 'e1', text: 'hi', submit: true },
    });
    expect(
      readToolInputText('{"ref":"e1","text":"hi","press":false,"then":true}', typeKeys, undefined, typeOpts),
    ).toEqual({
      kind: 'object',
      value: JSON.parse('{"ref":"e1","text":"hi","press":false,"then":true}') as Record<string, unknown>,
    });
    // String values on those keys still work too.
    expect(readToolInputText('{"ref":"e1","text":"hi","submit":"Enter"}', typeKeys, undefined, typeOpts)).toEqual({
      kind: 'object',
      value: { ref: 'e1', text: 'hi', submit: 'Enter' },
    });
    // Booleans remain unreadable on keys not listed in booleans.
    expect(readToolInputText('{"ref":true,"text":"hi"}', typeKeys, undefined, typeOpts)).toEqual({
      kind: 'unreadable',
    });
    expect(readToolInputText('{"url":true}', FETCH, undefined, webInputOptions('mlx_web__web_fetch'))).toEqual({
      kind: 'unreadable',
    });

    // 1-element string arrays on browser_press.
    expect(readToolInputText('{"key":["Enter"]}', pressKeys, undefined, pressOpts)).toEqual({
      kind: 'object',
      value: { key: ['Enter'] },
    });
    expect(readToolInputText('{"keys": [ "Tab" ]}', pressKeys, undefined, pressOpts)).toEqual({
      kind: 'object',
      value: { keys: ['Tab'] },
    });
    expect(readToolInputText('{"press":["Escape"]}', pressKeys, undefined, pressOpts)).toEqual({
      kind: 'object',
      value: { press: ['Escape'] },
    });
    // Empty, multi-element, non-string, lone-surrogate, or disallowed-key arrays remain unreadable.
    for (const bad of [
      '{"key":[]}',
      '{"key":["Enter","Tab"]}',
      '{"key":[1]}',
      '{"key":[true]}',
      '{"key":["\\ud800"]}',
      '{"key":[["Enter"]]}',
      '{"key":null}',
    ]) {
      expect([bad, readToolInputText(bad, pressKeys, undefined, pressOpts).kind]).toEqual([bad, 'unreadable']);
    }
    expect(readToolInputText('{"url":["https://a.example/"]}', FETCH)).toEqual({ kind: 'unreadable' });

    // Malformed arrays / booleans are still not-object.
    for (const malformed of [
      '{"key":["Enter",]}',
      '{"key":["Enter"',
      '{"key":[Enter]}',
      '{"ref":"e1","submit":tru}',
      '{"ref":"e1","submit":fals}',
    ]) {
      expect([
        malformed,
        readToolInputText(
          malformed,
          malformed.includes('submit') ? typeKeys : pressKeys,
          undefined,
          malformed.includes('submit') ? typeOpts : pressOpts,
        ).kind,
      ]).toEqual([malformed, 'not-object']);
    }

    // Step count stays O(n) on deeply nested arrays even when singleStringArrays is enabled.
    const steps: ReadSteps = { count: 0 };
    const deep = `{"key": ${'['.repeat(4_000)}${']'.repeat(4_000)}}`;
    expect(readToolInputText(deep, pressKeys, steps, pressOpts).kind).toBe('unreadable');
    expect(steps.count).toBeLessThanOrEqual(deep.length + 2);
  });
});
