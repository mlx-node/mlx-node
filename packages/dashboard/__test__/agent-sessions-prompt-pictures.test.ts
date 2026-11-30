/**
 * Sent pictures read back from disk: the reducer gives each picture view its `block` (its place among the prompt's
 * image blocks, PDF pages counted) and a typed prompt's entry `picturesRef: p<promptIndex>`; the reader's
 * `promptPictures` returns, for those numbers, the picture the view shows. One fixture pins both.
 */

import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { afterEach, beforeEach, describe, expect, it } from 'vite-plus/test';

import { AgentSessionsReader } from '../src/agent-sessions/reader.js';
import { parseUpdates, TranscriptReducer } from '../src/agent-sessions/transcript.js';
import type { TranscriptEntry } from '../src/agent-sessions/types.js';
import { promptParams } from '../src/chat/agent/profiles.js';
import { type AttachmentInput, pdfNote, pictureKey, sentViews } from '../src/chat/attachment-rule.js';
import { eventsText, type EventLine, turnLine, writeSession } from './helpers/agent-session-files.js';

const SID = '01a20000-0000-7000-8000-0000000000e1';
const T0 = 1_800_000_000_000;

type User = Extract<TranscriptEntry, { kind: 'user' }>;

const b64 = (text: string) => Buffer.from(text).toString('base64');
const A = b64('picture A, a png');
const B = b64('picture B, a jpeg of other length');
const Z = b64('picture Z of the first prompt');
const C = b64('picture C of a rewound prompt');
const D = b64('picture D of an interjection');
const PAGE_1 = b64('pdf page one');
const PAGE_2 = b64('pdf page two!');

const chunk = (at: number, content: object, meta: object): EventLine => ({
  at,
  update: { sessionUpdate: 'user_message_chunk', content, _meta: meta },
});
const text = (at: number, said: string, promptIndex: number) =>
  chunk(at, { type: 'text', text: said }, { promptIndex });
const image = (at: number, data: string, mimeType: string, meta: object) =>
  chunk(at, { type: 'image', data, mimeType }, meta);

/**
 * Prompt 0 with one picture; a prompt 1 a rewind removed; then prompt 1 again: text, a PDF note, picture A, more text,
 * picture B, the PDF's two pages; then an interjection with a picture of its own.
 */
const LINES: EventLine[] = [
  text(T0, 'first', 0),
  image(T0 + 1, Z, 'image/png', { promptIndex: 0 }),
  turnLine(T0 + 2, 10),
  text(T0 + 3, 'old', 1),
  image(T0 + 4, C, 'image/png', { promptIndex: 1 }),
  turnLine(T0 + 5, 10),
  { at: T0 + 6, xai: true, update: { sessionUpdate: 'rewind_marker', target_prompt_index: 1 } },
  text(T0 + 7, 'compare these', 1),
  chunk(
    T0 + 8,
    {
      type: 'resource',
      resource: {
        uri: 'file:///attached/trip.pdf',
        text: pdfNote({ name: 'trip.pdf', pages: 2, way: 'message', from: 3 }),
      },
    },
    { promptIndex: 1 },
  ),
  image(T0 + 9, A, 'image/png', { promptIndex: 1 }),
  text(T0 + 10, 'and this one', 1),
  image(T0 + 11, B, 'image/jpeg', { promptIndex: 1 }),
  image(T0 + 12, PAGE_1, 'image/jpeg', { promptIndex: 1 }),
  image(T0 + 13, PAGE_2, 'image/jpeg', { promptIndex: 1 }),
  image(T0 + 14, D, 'image/png', { promptIndex: 1, interjection: true }),
];

const bytes = (data: string) => Buffer.from(data, 'base64').length;

describe('the reducer numbers a prompt’s pictures', () => {
  // Mutation: count text chunks as blocks, or number an interjection's picture under its prompt → red.
  it('a picture keeps its place among the image blocks; a PDF note folds its pages; text between counts for none', () => {
    const users = parseUpdates(eventsText(SID, LINES)).transcript.filter((e): e is User => e.kind === 'user');
    expect(users).toEqual([
      {
        kind: 'user',
        ts: T0,
        text: 'first',
        promptIndex: 0,
        picturesRef: 'p0',
        attachments: [{ kind: 'image', mediaType: 'image/png', bytes: bytes(Z), block: 0 }],
      },
      {
        kind: 'user',
        ts: T0 + 7,
        text: 'compare these\nand this one',
        promptIndex: 1,
        picturesRef: 'p1',
        attachments: [
          {
            kind: 'pdf',
            name: 'trip.pdf',
            pages: 2,
            way: 'message',
            bytes: bytes(PAGE_1) + bytes(PAGE_2),
            chars: PAGE_1.length + PAGE_2.length,
          },
          { kind: 'image', mediaType: 'image/png', bytes: bytes(A), block: 0 },
          { kind: 'image', mediaType: 'image/jpeg', bytes: bytes(B), block: 1 },
        ],
      },
      {
        kind: 'user',
        ts: T0 + 14,
        text: '',
        promptIndex: 1,
        interjection: true,
        attachments: [{ kind: 'image', mediaType: 'image/png', bytes: bytes(D), block: 0 }],
      },
    ]);
  });

  it('a stored prompt with no prompt index has numbered pictures and no ref', () => {
    const lines = [chunk(T0, { type: 'image', data: Z, mimeType: 'image/png' }, {})];
    const [entry] = parseUpdates(eventsText(SID, lines)).transcript;
    expect(entry).toMatchObject({ kind: 'user', promptIndex: null, attachments: [{ block: 0 }] });
    expect(entry).not.toHaveProperty('picturesRef');
  });

  // Mutation: number a live message's pictures in attachment order → the picture after a PDF gets the PDF's place.
  it('live, a sent message numbers its pictures as the agent stores them, and carries the ref the host gives', () => {
    const attachments: AttachmentInput[] = [
      { kind: 'pdf', name: 'trip.pdf', images: [PAGE_1, PAGE_2] },
      { kind: 'image', mediaType: 'image/png', data: A },
      { kind: 'file', name: 'notes.md', text: 'a\n' },
      { kind: 'image', mediaType: 'image/jpeg', data: B },
    ];
    const stored = (promptParams(SID, 'look', attachments).prompt as object[]).map((content, i): EventLine =>
      chunk(T0 + i, content, { promptIndex: 4 }),
    );
    const [read] = parseUpdates(eventsText(SID, stored)).transcript;
    const reducer = new TranscriptReducer();
    reducer.userPrompt('look', sentViews(attachments), T0, 'live:4e7b39c2-5d0a-4c3e-9a1b-2f6d8e0c7a51');
    const [entry] = reducer.snapshot().entries;
    expect(read).toMatchObject({ picturesRef: 'p4' });
    expect(entry).toMatchObject({ picturesRef: 'live:4e7b39c2-5d0a-4c3e-9a1b-2f6d8e0c7a51' });
    const views = (e: TranscriptEntry | undefined) => (e?.kind === 'user' ? [...(e.attachments ?? [])] : []);
    const byKind = (e: TranscriptEntry | undefined) =>
      views(e).sort((x, y) => (x.kind < y.kind ? -1 : x.kind > y.kind ? 1 : 0));
    expect(byKind(entry)).toEqual(byKind(read));
  });
});

describe('AgentSessionsReader.promptPictures', () => {
  let home: string;
  let reader: AgentSessionsReader;

  beforeEach(() => {
    home = mkdtempSync(join(tmpdir(), 'prompt-pictures-'));
    reader = new AgentSessionsReader({ agentHome: home });
  });

  afterEach(() => {
    rmSync(home, { recursive: true, force: true });
  });

  // Mutation: the reader skips no rewind → p1.0 is the rewound C, not A → red.
  it('returns, for each picture the view numbers, that same picture', () => {
    writeSession(home, { id: SID, lines: LINES });
    const shown = reader.detail(SID)!.transcript.filter((e): e is User => e.kind === 'user');
    const sent: Record<string, string> = { 'p0.0': Z, 'p1.0': A, 'p1.1': B };
    const keys: string[] = [];
    const wanted: Array<{ prompt: number; block: number }> = [];
    for (const entry of shown) {
      if (entry.picturesRef === undefined) continue;
      for (const view of entry.attachments ?? []) {
        if (view.kind !== 'image') continue;
        keys.push(pictureKey(entry.picturesRef, view.block!));
        wanted.push({ prompt: entry.promptIndex!, block: view.block! });
      }
    }
    expect(keys).toEqual(['p0.0', 'p1.0', 'p1.1']);
    const read = reader.promptPictures(SID, wanted);
    expect(read).toEqual({
      ok: true,
      pictures: keys.map((key) => ({
        ok: true,
        mediaType: key === 'p1.1' ? 'image/jpeg' : 'image/png',
        data: sent[key],
      })),
    });
  });

  // Mutation: the reader counts the interjection's picture → block 4 of prompt 1 is D → red.
  it('a PDF page by its block, a block or prompt past the end, an unknown session', () => {
    writeSession(home, { id: SID, lines: LINES });
    expect(
      reader.promptPictures(SID, [
        { prompt: 1, block: 2 },
        { prompt: 1, block: 4 },
        { prompt: 7, block: 0 },
      ]),
    ).toEqual({
      ok: true,
      pictures: [
        { ok: true, mediaType: 'image/jpeg', data: PAGE_1 },
        { ok: false, error: 'not-found' },
        { ok: false, error: 'not-found' },
      ],
    });
    expect(reader.promptPictures('01a20000-0000-7000-8000-0000000000ff', [{ prompt: 0, block: 0 }])).toEqual({
      ok: false,
      error: 'no-session',
    });
  });

  // Mutation: serve any media type → an SVG prompt picture (script) reaches the page.
  it('the caps of tool pictures: no SVG, nothing past 4 MiB; a session with no updates file finds none', () => {
    writeSession(home, {
      id: SID,
      lines: [
        text(T0, 'look', 0),
        image(T0 + 1, b64('<svg onload="x()"/>'), 'image/svg+xml', { promptIndex: 0 }),
        image(T0 + 2, 'A'.repeat((4 * 1024 * 1024 * 4) / 3 + 8), 'image/png', { promptIndex: 0 }),
        image(T0 + 3, b64('GIF89a'), 'image/GIF', { promptIndex: 0 }),
      ],
    });
    expect(
      reader.promptPictures(SID, [
        { prompt: 0, block: 0 },
        { prompt: 0, block: 1 },
        { prompt: 0, block: 2 },
      ]),
    ).toEqual({
      ok: true,
      pictures: [
        { ok: false, error: 'unsupported' },
        { ok: false, error: 'too-large' },
        { ok: true, mediaType: 'image/gif', data: b64('GIF89a') },
      ],
    });
    const empty = '01a20000-0000-7000-8000-0000000000e2';
    writeSession(home, { id: empty, lines: null });
    expect(reader.promptPictures(empty, [{ prompt: 0, block: 0 }])).toEqual({
      ok: true,
      pictures: [{ ok: false, error: 'not-found' }],
    });
  });
});
