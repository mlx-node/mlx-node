/**
 * The host's side of a view event and of the view prompts, with no engine: the exact `uiEvent`, input and pass body
 * parsers, the ui note's place among a prompt's blocks and its fallback lines, the refusal of a file that starts like
 * the note, the transcript readers that never show the note, and the prompt texts.
 */

import { describe, expect, it } from 'vite-plus/test';

import { parseUpdates, promptModels, TranscriptReducer } from '../src/agent-sessions/transcript.js';
import { MODEL_NOTE_NAME, promptParams } from '../src/chat/agent/profiles.js';
import { isUiNoteText, UI_NOTE_MARKER } from '../src/chat/attachment-rule.js';
import { promptInput, uiEventInput, uiFenceInput, uiInputInput } from '../src/chat/route-input.js';
import { UI_NOTE_NAME, uiNoteFallback, withUiFallback } from '../src/chat/ui/note.js';
import { UI_CATALOG, UI_CHAT_PROMPT, UI_FIX_TEXT, UI_PASS_PROMPT } from '../src/chat/ui/prompt.js';

const KEY = '1:0:0123456789abcdef';
const EVENT = { entry: 1, ordinal: 0, key: KEY, node: '0/1', kind: 'send' } as const;
const SEND_NOTE = `${UI_NOTE_MARKER}\nThe person pressed "Train" in block 2 of your answer.\nIts values: none.`;
const FIX_NOTE = [
  UI_NOTE_MARKER,
  'Block 1 of your answer did not draw. Its errors:',
  '- line 2, column 3, syntax: unexpected character in a tag',
  '- line 3, column 1, syntax: </Card> closes nothing that is open',
  'Write that block again, fixed, as one new ```ui fence. Say nothing about the error.',
].join('\n');

function refusal(run: () => unknown): string | undefined {
  try {
    run();
  } catch (error) {
    return (error as { code?: string }).code;
  }
  return undefined;
}

describe('the uiEvent parser', () => {
  it('takes exactly {entry, ordinal, key, node, kind}', () => {
    expect(uiEventInput(EVENT)).toEqual(EVENT);
    expect(uiEventInput({ ...EVENT, kind: 'fix' })).toEqual({ ...EVENT, kind: 'fix' });
  });

  it('takes the longest node id of the engine', () => {
    const node = Array.from({ length: 25 }, () => 'k'.repeat(129)).join('/');
    expect(node.length).toBe(3_249);
    expect(uiEventInput({ ...EVENT, node })).toEqual({ ...EVENT, node });
  });

  // Mutation: let any one of these through → red.
  it.each([
    ['an extra key', { ...EVENT, more: 1 }],
    ['a missing key', { entry: 1, ordinal: 0, key: KEY, node: '0' }],
    ['a negative entry', { ...EVENT, entry: -1 }],
    ['a fraction', { ...EVENT, ordinal: 0.5 }],
    ['a string number', { ...EVENT, entry: '1' }],
    ['a long key', { ...EVENT, key: 'k'.repeat(65) }],
    ['a long node', { ...EVENT, node: 'n'.repeat(3_250) }],
    ['another kind', { ...EVENT, kind: 'press' }],
    ['an array', [EVENT]],
    ['null', null],
  ])('refuses %s', (_name, value) => {
    expect(refusal(() => uiEventInput(value))).toBe('E_BAD_REQUEST');
  });

  it('rides on the prompt body, and the rest of the body keeps its own checks', () => {
    expect(promptInput({ text: 'Show me train times.', uiEvent: EVENT })).toEqual({
      text: 'Show me train times.',
      uiEvent: EVENT,
    });
    expect(promptInput({ text: 'hi' })).toEqual({ text: 'hi' });
    expect(refusal(() => promptInput({ text: 'hi', uiEvent: { ...EVENT, kind: 'x' } }))).toBe('E_BAD_REQUEST');
    expect(refusal(() => promptInput({ uiEvent: EVENT }))).toBe('E_BAD_REQUEST');
    expect(refusal(() => promptInput({ text: 'hi', uiEvent: EVENT, extra: 1 }))).toBe('E_BAD_REQUEST');
  });

  it('the input and pass bodies are exact too', () => {
    const input = { entry: 1, ordinal: 0, key: KEY, name: 'nights', value: 3, client: 'page-1', n: 4 };
    expect(uiInputInput(input)).toEqual(input);
    expect(uiInputInput({ ...input, value: { a: [1, 'x', null] } }).value).toEqual({ a: [1, 'x', null] });
    expect(refusal(() => uiInputInput({ ...input, n: '4' }))).toBe('E_BAD_REQUEST');
    expect(refusal(() => uiInputInput({ ...input, extra: 1 }))).toBe('E_BAD_REQUEST');
    expect(refusal(() => uiInputInput({ ...input, value: 'x'.repeat(70_000) }))).toBe('E_BAD_REQUEST');
    expect(uiFenceInput({ entry: 2, ordinal: 1, key: KEY })).toEqual({ entry: 2, ordinal: 1, key: KEY });
    expect(refusal(() => uiFenceInput({ entry: 2, ordinal: 1 }))).toBe('E_BAD_REQUEST');
  });
});

describe('the ui note in a prompt', () => {
  // Mutation: push the ui note after the model note → red.
  it('goes after the files and before the model note', () => {
    const file = { kind: 'file' as const, name: 'a.md', text: '# a\n' };
    const blocks = promptParams('s1', 'Show me train times.', [file], undefined, 'MODEL', { uiNote: SEND_NOTE })
      .prompt as Array<{
      type: string;
      resource?: { uri: string; text: string };
    }>;
    expect(blocks.map((b) => b.type)).toEqual(['text', 'resource', 'resource', 'resource']);
    expect(blocks[2]!.resource).toEqual({
      uri: `file:///attached/${UI_NOTE_NAME}`,
      mimeType: 'text/plain',
      text: SEND_NOTE,
    });
    expect(blocks[3]!.resource!.uri).toBe(`file:///attached/${MODEL_NOTE_NAME}`);
    expect(promptParams('s1', 'hi', [], undefined, undefined, { uiNote: SEND_NOTE }).prompt).toHaveLength(2);
  });

  it('an agent with no embedded resources reads its last lines, or a Fix note its errors, after the text', () => {
    expect(uiNoteFallback(SEND_NOTE)).toBe('The person pressed "Train" in block 2 of your answer.\nIts values: none.');
    expect(withUiFallback(UI_FIX_TEXT, FIX_NOTE)).toBe(
      `${UI_FIX_TEXT}\n\n- line 2, column 3, syntax: unexpected character in a tag\n` +
        '- line 3, column 1, syntax: </Card> closes nothing that is open',
    );
    expect(withUiFallback('hi', `${UI_NOTE_MARKER}\n`)).toBe('hi');
  });

  // Mutation: drop the ui marker from the file check → red (a pasted note would read as the app's).
  it('a text file that starts with the note line is refused', () => {
    expect(isUiNoteText(SEND_NOTE)).toBe(true);
    expect(isUiNoteText(`x\n${UI_NOTE_MARKER}`)).toBe(false);
    const body = { text: 'look', attachments: [{ kind: 'file', name: 'n.txt', text: SEND_NOTE }] };
    expect(refusal(() => promptInput(body))).toBe('E_BAD_REQUEST');
  });
});

describe('the transcript readers and the ui note', () => {
  const SID = '01a20000-0000-7000-8000-0000000000aa';
  const acp = (update: object, n: number) =>
    JSON.stringify({
      timestamp: 1791643279,
      method: 'session/update',
      params: { sessionId: SID, update, _meta: { eventId: `${SID}-${n}`, agentTimestampMs: 1791643279000 + n } },
    });
  const stored = (text: string, note: string, promptIndex: number, modelId: string, from: number) =>
    (promptParams('sid', text, [], undefined, undefined, { uiNote: note }).prompt as object[]).map((content, i) =>
      acp({ sessionUpdate: 'user_message_chunk', content, _meta: { promptIndex, modelId } }, from + i),
    );
  const lines = [
    ...stored('Show me train times.', SEND_NOTE, 0, 'm1', 1),
    acp({ sessionUpdate: 'agent_message_chunk', content: { type: 'text', text: 'Trains run hourly.' } }, 5),
  ];

  // Mutation: the disk reader takes the note as a file of the message → red.
  it('the disk reader shows the message with no file', () => {
    const users = parseUpdates(`${lines.join('\n')}\n`).transcript.filter((e) => e.kind === 'user');
    expect(users).toEqual([{ kind: 'user', ts: expect.any(Number), text: 'Show me train times.', promptIndex: 0 }]);
  });

  it('the live reducer pushes nothing for the note', () => {
    const reducer = new TranscriptReducer();
    reducer.seed([], [], null);
    const note = JSON.parse(lines[1]!) as { params: { update: Record<string, unknown> } };
    expect(reducer.apply({ xai: false, update: note.params.update, meta: undefined })).toEqual([]);
  });

  // Mutation: treat a ui note like a model note (start = null) → red.
  it('the note is no model note: the first prompt still names its model', () => {
    expect(promptModels(`${lines.join('\n')}\n`)).toEqual({ start: 'm1', heard: 'm1' });
  });
});

describe('the view prompts', () => {
  it('the Chat prompt and the pass prompt share the catalog', () => {
    expect(UI_CHAT_PROMPT.startsWith(`${UI_CATALOG}\n\n`)).toBe(true);
    expect(UI_PASS_PROMPT.startsWith(`${UI_CATALOG}\n\n`)).toBe(true);
    expect(UI_CHAT_PROMPT).toContain('```ui-request');
    expect(UI_PASS_PROMPT).toContain('Write only one ```ui fenced block.');
  });
});
