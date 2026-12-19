/**
 * Pictures in tool results in the shared reducer: a `read_file` of a picture or a PDF (mlx-agent v0.3.4
 * `acp_conversion.rs` `ReadFile`) gives `pictures` (sizes, never bytes) on the tool entry, the same from live lines and
 * from disk; the reducer keeps no base64; `toolPictureBlocks` finds a call's bytes in a whole file, rewinds applied.
 */

import {
  chmodSync,
  existsSync,
  lstatSync,
  mkdirSync,
  mkdtempSync,
  rmSync,
  symlinkSync,
  utimesSync,
  writeFileSync,
} from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { describe, expect, it } from 'vite-plus/test';

import { AgentSessionsReader } from '../src/agent-sessions/reader.js';
import {
  hasBrowserShotCall,
  parseUpdates,
  slimRawOutput,
  toolPictureBlocks,
  TranscriptReducer,
  type UpdateLine,
} from '../src/agent-sessions/transcript.js';
import type { TranscriptEntry } from '../src/agent-sessions/types.js';
import { deleteSession, sweepTombstones, TOMBSTONE_PREFIX } from '../src/agent-sessions/writes.js';
import {
  browserShotHash,
  copyBrowserShots,
  copyBrowserShotsAsync,
  finishBrowserShotsDelete,
  markBrowserShotsDeleting,
  MAX_BROWSER_SHOT_BYTES,
  pruneBrowserShots,
  readBrowserShot,
  readBrowserShotChecked,
  removeBrowserShots,
  statBrowserShot,
  sweepDeletingBrowserShots,
  unmarkBrowserShotsDeleting,
  writeBrowserShot,
} from '../src/chat/browser-shots.js';
import { formatShotText, parseBrowserResultText } from '../src/chat/browser/result-text.js';
import { writeSession } from './helpers/agent-session-files.js';

const SID = '01a20000-0000-7000-8000-0000000000f1';
const T0 = 1_791_643_279_000;

type Update = Record<string, unknown>;
type Tool = Extract<TranscriptEntry, { kind: 'tool' }>;

/** Base64 of `bytes` bytes, each `fill`. */
function b64(bytes: number, fill = 0x41): string {
  return Buffer.alloc(bytes, fill).toString('base64');
}

const SHOT = b64(4_000, 0x42);
const PAGES = [b64(3_001, 0x43), b64(2_000, 0x44), b64(1_000, 0x45)];

function diskText(updates: readonly Update[], xai: readonly boolean[] = []): string {
  return updates
    .map(
      (update, n) =>
        `${JSON.stringify({
          timestamp: Math.floor(T0 / 1000),
          method: xai[n] === true ? '_x.ai/session/update' : 'session/update',
          params: { sessionId: SID, update, _meta: { eventId: `${SID}-${n}`, agentTimestampMs: T0 + n } },
        })}\n`,
    )
    .join('');
}

function liveLines(updates: readonly Update[]): UpdateLine[] {
  return updates.map((update, n) => ({ xai: false, update, meta: { agentTimestampMs: T0 + n } }));
}

function both(updates: readonly Update[]): { stored: Tool[]; live: Tool[]; reducer: TranscriptReducer } {
  const stored = parseUpdates(diskText(updates)).transcript.filter((e): e is Tool => e.kind === 'tool');
  const reducer = new TranscriptReducer();
  for (const line of liveLines(updates)) reducer.apply(line);
  const live = reducer.snapshot().entries.filter((e): e is Tool => e.kind === 'tool');
  return { stored, live, reducer };
}

const READ_TOOL = {
  version: 1,
  name: 'read_file',
  kind: 'read',
  namespace: 'grok_build',
  label: 'Read',
  read_only: true,
};

/** The three lines of a `read_file` call on the real agent: the call, its title update, its result. */
function readCall(id: string, path: string, result: Update): Update[] {
  return [
    {
      sessionUpdate: 'tool_call',
      toolCallId: id,
      title: 'read_file',
      rawInput: { target_file: path },
      _meta: { 'x.ai/tool': READ_TOOL },
    },
    {
      sessionUpdate: 'tool_call_update',
      toolCallId: id,
      kind: 'read',
      title: `Read \`${path}\``,
      locations: [{ path }],
      rawInput: { variant: 'ReadFile', target_file: path },
      _meta: { 'x.ai/tool': { ...READ_TOOL, input: { path } } },
    },
    { sessionUpdate: 'tool_call_update', toolCallId: id, ...result },
  ];
}

const image = (data: string, mimeType: string): Update => ({
  type: 'content',
  content: { type: 'image', data, mimeType },
});

const pictureResult: Update = {
  status: 'completed',
  content: [image(SHOT, 'image/png')],
  rawOutput: { type: 'ReadFile', ImageContent: { data: SHOT, mime_type: 'image/png' } },
};

const pdfResult: Update = {
  status: 'completed',
  content: PAGES.map((data) => image(data, 'image/jpeg')),
  rawOutput: {
    type: 'ReadFile',
    PdfPageImages: {
      pages: PAGES.map((data, i) => ({ data, mime_type: 'image/jpeg', page_number: 4 + i })),
      total_pages: 12,
      file_size: 1_468_006,
    },
  },
};

describe('readPictures', () => {
  it('a picture whose first bytes say its pixels gets them; only the start of a large one is read', () => {
    const png = Buffer.alloc(300_000);
    png.set([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0, 0, 0, 13]);
    png.write('IHDR', 12, 'ascii');
    png.writeUInt32BE(201, 16);
    png.writeUInt32BE(200, 20);
    png[24] = 8;
    png[25] = 2;
    const data = png.toString('base64');
    const { stored, live } = both(
      readCall('call_png', 'qr.png', { status: 'completed', content: [image(data, 'image/png')] }),
    );
    expect(stored).toEqual(live);
    expect(live[0]!.pictures).toEqual([{ n: 0, mediaType: 'image/png', bytes: 300_000, width: 201, height: 200 }]);
  });

  it('one image block: pictures[0] with its decoded size, no output and no "[image]", live = stored', () => {
    const { stored, live } = both(readCall('call_png', 'docs/shot.png', pictureResult));
    expect(live).toEqual(stored);
    expect(live).toHaveLength(1);
    expect(live[0]!.pictures).toEqual([{ n: 0, mediaType: 'image/png', bytes: 4_000 }]);
    expect(live[0]!.pdfPages).toBeUndefined();
    expect(live[0]!.output).toBeUndefined();
    expect(JSON.stringify(live)).not.toContain('[image]');
    expect(JSON.stringify(live)).not.toContain('ImageContent');
  });

  it('a PDF: one picture a page, its page number from rawOutput, the file page count as pdfPages', () => {
    const { stored, live } = both(readCall('call_pdf', 'docs/spec.pdf', pdfResult));
    expect(live).toEqual(stored);
    expect(live[0]!.pictures).toEqual([
      { n: 0, mediaType: 'image/jpeg', bytes: 3_001, page: 4 },
      { n: 1, mediaType: 'image/jpeg', bytes: 2_000, page: 5 },
      { n: 2, mediaType: 'image/jpeg', bytes: 1_000, page: 6 },
    ]);
    expect(live[0]!.pdfPages).toBe(12);
    expect(live[0]!.output).toBeUndefined();
  });

  it('the entries, the reducer kept state and the parsed file hold no base64', () => {
    const updates = [...readCall('call_png', 'a.png', pictureResult), ...readCall('call_pdf', 'b.pdf', pdfResult)];
    const { reducer } = both(updates);
    const kept = JSON.stringify([...(Reflect.get(reducer, 'tools') as Map<string, unknown>).values()]);
    const entries = JSON.stringify(reducer.snapshot());
    const parsed = JSON.stringify(parseUpdates(diskText(updates)));
    for (const data of [SHOT, ...PAGES]) {
      const probe = data.slice(0, 40);
      expect(kept).not.toContain(probe);
      expect(entries).not.toContain(probe);
      expect(parsed).not.toContain(probe);
    }
    // What the result keeps of a PDF read: page numbers, page count and file size.
    expect(kept).toContain('"page_number":5');
    expect(kept).toContain('"total_pages":12');
    expect(kept).toContain('"file_size":1468006');
  });

  it('a text read and a picture that could not be sent stay text rows', () => {
    const text = both(
      readCall('call_txt', 'a.ts', {
        status: 'completed',
        content: [{ type: 'content', content: { type: 'text', text: '1→const a = 1;' } }],
        rawOutput: { type: 'ReadFile', FileContent: { content: '1→const a = 1;' } },
      }),
    ).live[0]!;
    expect(text.pictures).toBeUndefined();
    expect(text.output).toBe('1→const a = 1;');
    const failed = both(
      readCall('call_big', 'huge.png', {
        status: 'failed',
        content: [{ type: 'content', content: { type: 'text', text: 'Could not embed image in conversation: x' } }],
        rawOutput: { type: 'ReadFile', ImageSizeError: 'Could not embed image in conversation: x' },
      }),
    ).live[0]!;
    expect(failed.pictures).toBeUndefined();
    expect(failed.status).toBe('failed');
    expect(failed.output).toBe('Could not embed image in conversation: x');
  });

  it('a picture beside text keeps the text as output; a media type is cut at 100 characters', () => {
    const { live } = both(
      readCall('call_mix', 'a.png', {
        status: 'completed',
        content: [
          { type: 'content', content: { type: 'text', text: 'note' } },
          image('QUJD', `image/${'x'.repeat(200)}`),
        ],
      }),
    );
    expect(live[0]!.output).toBe('note');
    expect(live[0]!.pictures).toEqual([{ n: 0, mediaType: `image/${'x'.repeat(94)}`, bytes: 3 }]);
  });
});

describe('slimRawOutput', () => {
  it('drops every data of a ReadFile picture result and keeps the rest', () => {
    expect(slimRawOutput(pictureResult.rawOutput)).toEqual({
      type: 'ReadFile',
      ImageContent: { mime_type: 'image/png' },
    });
    expect(slimRawOutput(pdfResult.rawOutput)).toEqual({
      type: 'ReadFile',
      PdfPageImages: {
        pages: [4, 5, 6].map((page_number) => ({ mime_type: 'image/jpeg', page_number })),
        total_pages: 12,
        file_size: 1_468_006,
      },
    });
    const text = { type: 'ReadFile', FileContent: { content: 'x' } };
    expect(slimRawOutput(text)).toBe(text);
  });
});

describe('toolPictureBlocks', () => {
  const updates = [
    { sessionUpdate: 'user_message_chunk', content: { type: 'text', text: 'look' }, _meta: { promptIndex: 0 } },
    ...readCall('call_png', 'docs/shot.png', pictureResult),
    ...readCall('call_pdf', 'docs/spec.pdf', pdfResult),
  ];

  it("gives a call's image blocks in order, compared by call id; none for another id", () => {
    const text = diskText(updates);
    expect(toolPictureBlocks(text, 'call_png')).toEqual([{ mediaType: 'image/png', data: SHOT }]);
    expect(toolPictureBlocks(text, 'call_pdf')?.map((b) => b.data)).toEqual(PAGES);
    expect(toolPictureBlocks(text, 'call_')).toBeNull();
    expect(toolPictureBlocks(text, 'call_txt')).toBeNull();
  });

  it("takes the call's newest line with image blocks, as the reducer does", () => {
    const again: Update = {
      sessionUpdate: 'tool_call_update',
      toolCallId: 'call_png',
      content: [image('TkVX', 'image/webp')],
    };
    const text = diskText([...updates, again]);
    expect(toolPictureBlocks(text, 'call_png')).toEqual([{ mediaType: 'image/webp', data: 'TkVX' }]);
    const reducer = new TranscriptReducer();
    reducer.applyText(text);
    const entry = reducer.snapshot().entries.find((e): e is Tool => e.kind === 'tool' && e.id === 'call_png');
    expect(entry?.pictures).toEqual([{ n: 0, mediaType: 'image/webp', bytes: 3 }]);
  });

  it('a call a rewind removed has no blocks', () => {
    const rewind = { sessionUpdate: 'rewind_marker', target_prompt_index: 0 };
    const text = diskText([...updates, rewind], [...updates.map(() => false), true]);
    expect(parseUpdates(text).transcript).toEqual([]);
    expect(toolPictureBlocks(text, 'call_png')).toBeNull();
  });
});

describe('browser screenshots as the agent keeps them', () => {
  const HEADER = formatShotText({ url: 'https://shop.example/cart', title: 'Cart', width: 1280, height: 800 });
  const JPEG = b64(5_000, 0x46);

  /** A `browser_screenshot` call: `use_tool` or a direct call, its MCP result text `text`, no ACP image block. */
  function shotCall(id: string, shape: 'use_tool' | 'direct', text: string): Update[] {
    const name = shape === 'use_tool' ? 'use_tool' : 'mlx_browser__browser_screenshot';
    return [
      {
        sessionUpdate: 'tool_call',
        toolCallId: id,
        title: name,
        status: 'pending',
        rawInput:
          shape === 'use_tool'
            ? { tool_name: 'mlx_browser__browser_screenshot', tool_input: {} }
            : { variant: 'MCPTool', tool_name: name, tool_input: {} },
        _meta: { 'x.ai/tool': { name } },
      },
      {
        sessionUpdate: 'tool_call_update',
        toolCallId: id,
        status: 'completed',
        rawOutput: {
          type: 'MCP',
          tool_name: 'browser_screenshot',
          server_name: 'mlx_browser',
          output: { OkayOutput: text },
        },
      },
    ];
  }

  it('R10 H-2: the header is the output whatever follows it; a direct call keeps its picture, use_tool only a stand-in', () => {
    // `call_result.rs` joins the text and the image data URI with a newline; `use_tool` swaps the URI for a stand-in.
    const updates = [
      ...shotCall('call_use', 'use_tool', `${HEADER}\n[image content will be provided separately]`),
      ...shotCall('call_direct', 'direct', `${HEADER}\ndata:image/jpeg;base64,${JPEG}`),
    ];
    const { stored, live, reducer } = both(updates);
    expect(live).toEqual(stored);
    const [used, direct] = live;
    expect(used).toMatchObject({ name: 'use_tool', output: HEADER });
    expect(used!.pictures).toBeUndefined();
    expect(direct).toMatchObject({ name: 'mlx_browser__browser_screenshot', output: HEADER });
    expect(direct!.truncated).toBeUndefined();
    expect(direct!.pictures).toEqual([{ n: 0, mediaType: 'image/jpeg', bytes: 5_000, width: 1280, height: 800 }]);
    expect(parseBrowserResultText(used!.output!)?.kind).toBe('shot');
    const text = diskText(updates);
    expect(toolPictureBlocks(text, 'call_direct')).toEqual([{ mediaType: 'image/jpeg', data: JPEG }]);
    expect(toolPictureBlocks(text, 'call_use')).toBeNull();
    const probe = JPEG.slice(0, 40);
    expect(JSON.stringify([...(Reflect.get(reducer, 'tools') as Map<string, unknown>).values()])).not.toContain(probe);
    expect(JSON.stringify(parseUpdates(text))).not.toContain(probe);
  });

  it('TranscriptReducer({ shotBytes }) attaches sidecar size on use_tool BROWSER_SHOT while pure parseUpdates leaves it undefined', () => {
    const updates = shotCall('call_use_live', 'use_tool', `${HEADER}\n[image content will be provided separately]`);
    const pure = parseUpdates(diskText(updates)).transcript.filter((e): e is Tool => e.kind === 'tool');
    expect(pure[0]!.pictures).toBeUndefined();

    const reducer = new TranscriptReducer({
      shotBytes: (callId) => (callId === 'call_use_live' ? 4321 : null),
    });
    for (const line of liveLines(updates)) reducer.apply(line);
    const live = reducer.snapshot().entries.filter((e): e is Tool => e.kind === 'tool');
    expect(live[0]!.pictures).toEqual([{ n: 0, mediaType: 'image/jpeg', bytes: 4321, width: 1280, height: 800 }]);
  });

  it('hasBrowserShotCall matches non-rewound BROWSER_SHOT calls and rejects rewound or non-shot calls', () => {
    const updates = [
      { sessionUpdate: 'user_message_chunk', content: { type: 'text', text: 'first' }, _meta: { promptIndex: 0 } },
      ...shotCall('call_kept', 'use_tool', `${HEADER}\n[image content will be provided separately]`),
      ...readCall('call_read', 'docs/shot.png', pictureResult),
      { sessionUpdate: 'user_message_chunk', content: { type: 'text', text: 'second' }, _meta: { promptIndex: 1 } },
      ...shotCall('call_rewound', 'use_tool', `${HEADER}\n[image content will be provided separately]`),
      { sessionUpdate: 'rewind_marker', target_prompt_index: 1 },
    ];
    const xaiFlags = updates.map((_, idx) => idx === updates.length - 1);
    const text = diskText(updates, xaiFlags);
    expect(hasBrowserShotCall(text, 'call_kept')).toBe(true);
    expect(hasBrowserShotCall(text, 'call_rewound')).toBe(false);
    expect(hasBrowserShotCall(text, 'call_read')).toBe(false);
    expect(hasBrowserShotCall(text, '')).toBe(false);
  });

  it('AgentSessionsReader enriches use_tool BROWSER_SHOT without mutating cache, serves sidecar /pictures/0, and prefers inline bytes', () => {
    const root = mkdtempSync(join(tmpdir(), 'shot-reader-'));
    try {
      const agentHome = join(root, 'agent-home');
      const shotsDir = join(root, 'browser-shots');
      const jpeg = Buffer.from([0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, 0x4a, 0x46, 0x49, 0x46, 0x01, 0x02]);
      const directJpeg = Buffer.from([0xff, 0xd8, 0xff, 0xe1, 0x99, 0x88, 0x77, 0x66]);
      const altSidecar = Buffer.from([0xff, 0xd8, 0xff, 0xe2, 0xaa, 0xbb, 0xcc, 0xdd]);
      const oddCall = 'toolu_"odd/../call';
      writeSession(agentHome, {
        id: SID,
        cwd: '/Users/dev/proj',
        lines: [
          {
            at: T0,
            update: {
              sessionUpdate: 'user_message_chunk',
              content: { type: 'text', text: 'shot' },
              _meta: { promptIndex: 0 },
            },
          },
          ...shotCall(oddCall, 'use_tool', `${HEADER}\n[image content will be provided separately]`).map(
            (update, i) => ({ at: T0 + 1 + i, update }),
          ),
          ...shotCall(
            'call_direct',
            'direct',
            `${HEADER}\ndata:image/jpeg;base64,${directJpeg.toString('base64')}`,
          ).map((update, i) => ({ at: T0 + 10 + i, update })),
          ...shotCall('call_big', 'use_tool', `${HEADER}\n[image content will be provided separately]`).map(
            (update, i) => ({ at: T0 + 20 + i, update }),
          ),
          {
            at: T0 + 30,
            update: {
              sessionUpdate: 'user_message_chunk',
              content: { type: 'text', text: 'cut' },
              _meta: { promptIndex: 1 },
            },
          },
          ...shotCall('call_rewound', 'use_tool', `${HEADER}\n[image content will be provided separately]`).map(
            (update, i) => ({ at: T0 + 31 + i, update }),
          ),
          { at: T0 + 40, xai: true, update: { sessionUpdate: 'rewind_marker', target_prompt_index: 1 } },
        ],
      });
      expect(writeBrowserShot(shotsDir, SID, oddCall, { mimeType: 'image/jpeg', data: jpeg.toString('base64') })).toBe(
        jpeg.length,
      );
      expect(
        writeBrowserShot(shotsDir, SID, 'call_direct', { mimeType: 'image/jpeg', data: altSidecar.toString('base64') }),
      ).toBe(altSidecar.length);
      expect(
        writeBrowserShot(shotsDir, SID, 'call_rewound', { mimeType: 'image/jpeg', data: jpeg.toString('base64') }),
      ).toBe(jpeg.length);
      writeFileSync(
        join(shotsDir, SID, `${browserShotHash('call_big')}.jpg`),
        Buffer.alloc(MAX_BROWSER_SHOT_BYTES + 1, 0xff),
      );

      const reader = new AgentSessionsReader({ agentHome, browserShotsDir: shotsDir });
      const first = reader.detail(SID)!;
      const oddEntry = first.transcript.find((e): e is Tool => e.kind === 'tool' && e.id === oddCall)!;
      expect(oddEntry.pictures).toEqual([
        { n: 0, mediaType: 'image/jpeg', bytes: jpeg.length, width: 1280, height: 800 },
      ]);
      expect(reader.picture(SID, oddCall, 0)).toEqual({
        ok: true,
        mediaType: 'image/jpeg',
        data: jpeg.toString('base64'),
      });
      expect(reader.picture(SID, oddCall, 1)).toEqual({ ok: false, error: 'not-found' });
      expect(reader.picture(SID, 'call_rewound', 0)).toEqual({ ok: false, error: 'not-found' });
      expect(reader.picture(SID, 'call_big', 0)).toEqual({ ok: false, error: 'too-large' });
      // Direct call inline bytes always win over sidecar bytes.
      expect(reader.picture(SID, 'call_direct', 0)).toEqual({
        ok: true,
        mediaType: 'image/jpeg',
        data: directJpeg.toString('base64'),
      });

      // Removing sidecar without touching updates.jsonl must reflect immediately (cache wasn't mutated).
      removeBrowserShots(shotsDir, SID);
      const second = reader.detail(SID)!;
      const oddAfter = second.transcript.find((e): e is Tool => e.kind === 'tool' && e.id === oddCall)!;
      expect(oddAfter.pictures).toBeUndefined();
      expect(reader.picture(SID, oddCall, 0)).toEqual({ ok: false, error: 'not-found' });
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });
});

describe('browser-shots sidecar store', () => {
  const JPEG = Buffer.from([0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, 0x4a, 0x46, 0x49, 0x46, 0x01, 0x02, 0x03]);
  const PNG = Buffer.from([0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d]);

  it('writes, stats, reads, prunes, copies and removes sidecar shots safely with arbitrary toolCallId', () => {
    const dir = mkdtempSync(join(tmpdir(), 'shots-store-'));
    try {
      const convA = 'conv-a';
      const convB = 'conv-b';
      const convC = 'conv-c';
      const oddCall = 'toolu_"odd/../call';
      const call2 = 'call_2';

      const n1 = writeBrowserShot(dir, convA, oddCall, { mimeType: 'image/jpeg', data: JPEG.toString('base64') });
      const n2 = writeBrowserShot(dir, convA, call2, { mimeType: 'image/png', data: PNG.toString('base64') });
      expect(n1).toBe(JPEG.length);
      expect(n2).toBe(PNG.length);
      expect(existsSync(join(dir, convA, `${browserShotHash(oddCall)}.jpg`))).toBe(true);
      expect(statBrowserShot(dir, convA, oddCall)).toBe(JPEG.length);
      expect(readBrowserShot(dir, convA, oddCall)?.equals(JPEG)).toBe(true);
      expect(readBrowserShot(dir, convA, call2)?.equals(PNG)).toBe(true);

      if (process.platform !== 'win32') {
        expect(lstatSync(join(dir, convA)).mode & 0o777).toBe(0o700);
        expect(lstatSync(join(dir, convA, `${browserShotHash(oddCall)}.jpg`)).mode & 0o777).toBe(0o600);
      }

      // Copy filtered subset into convB, and empty subset into convC (must not create convC dir).
      copyBrowserShots(dir, convA, convB, new Set([oddCall]));
      expect(readBrowserShot(dir, convB, oddCall)?.equals(JPEG)).toBe(true);
      expect(statBrowserShot(dir, convB, call2)).toBeNull();
      copyBrowserShots(dir, convA, convC, new Set(['missing']));
      expect(existsSync(join(dir, convC))).toBe(false);

      // Prune convA down to call2, then empty (removes folder).
      pruneBrowserShots(dir, convA, new Set([call2]));
      expect(statBrowserShot(dir, convA, oddCall)).toBeNull();
      expect(statBrowserShot(dir, convA, call2)).toBe(PNG.length);
      pruneBrowserShots(dir, convA, new Set());
      expect(existsSync(join(dir, convA))).toBe(false);

      // Remove convB cleanly.
      removeBrowserShots(dir, convB);
      expect(existsSync(join(dir, convB))).toBe(false);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it('rejects bad conv ids, bad MIME/magic, >4 MiB payloads, and symlinked files or folders', () => {
    const root = mkdtempSync(join(tmpdir(), 'shots-guard-'));
    try {
      const dir = join(root, 'shots');
      const outside = join(root, 'outside');
      mkdirSync(outside, { recursive: true });
      const outsideFile = join(outside, 'secret.jpg');
      writeFileSync(outsideFile, JPEG);

      for (const badConv of ['', '.', '..', '.hidden', 'a/b', 'a\\b', 'a\u0000b']) {
        expect(
          writeBrowserShot(dir, badConv, 'c1', { mimeType: 'image/jpeg', data: JPEG.toString('base64') }),
        ).toBeNull();
        expect(statBrowserShot(dir, badConv, 'c1')).toBeNull();
        expect(readBrowserShot(dir, badConv, 'c1')).toBeNull();
      }
      expect(writeBrowserShot(dir, 'ok', '', { mimeType: 'image/jpeg', data: JPEG.toString('base64') })).toBeNull();
      expect(
        writeBrowserShot(dir, 'ok', 'svg', {
          mimeType: 'image/svg+xml',
          data: Buffer.from('<svg/>').toString('base64'),
        }),
      ).toBeNull();
      expect(
        writeBrowserShot(dir, 'ok', 'mismatch', {
          mimeType: 'image/jpeg',
          data: PNG.toString('base64'),
        }),
      ).toBeNull();
      expect(
        writeBrowserShot(dir, 'ok', 'over', {
          mimeType: 'image/jpeg',
          data: Buffer.concat([JPEG, Buffer.alloc(MAX_BROWSER_SHOT_BYTES)]).toString('base64'),
        }),
      ).toBeNull();

      // Oversized file on disk -> stat returns null, checked read reports too-large.
      mkdirSync(join(dir, 'ok'), { recursive: true });
      writeFileSync(join(dir, 'ok', `${browserShotHash('big')}.jpg`), Buffer.alloc(MAX_BROWSER_SHOT_BYTES + 1, 0xff));
      expect(statBrowserShot(dir, 'ok', 'big')).toBeNull();
      expect(readBrowserShotChecked(dir, 'ok', 'big')).toEqual({ ok: false, error: 'too-large' });

      // Symlinked file inside conv dir -> refused on stat/read/copy.
      symlinkSync(outsideFile, join(dir, 'ok', `${browserShotHash('sym')}.jpg`));
      expect(statBrowserShot(dir, 'ok', 'sym')).toBeNull();
      expect(readBrowserShot(dir, 'ok', 'sym')).toBeNull();
      copyBrowserShots(dir, 'ok', 'copy', new Set(['sym']));
      expect(existsSync(join(dir, 'copy'))).toBe(false);

      // Symlinked conv directory -> refused on write/stat/read, unlinked (not followed) on remove.
      symlinkSync(outside, join(dir, 'linked-conv'));
      expect(
        writeBrowserShot(dir, 'linked-conv', 'c1', { mimeType: 'image/jpeg', data: JPEG.toString('base64') }),
      ).toBeNull();
      expect(statBrowserShot(dir, 'linked-conv', 'c1')).toBeNull();
      removeBrowserShots(dir, 'linked-conv');
      expect(existsSync(join(dir, 'linked-conv'))).toBe(false);
      expect(existsSync(outsideFile)).toBe(true);
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });

  it('deleteSession removes already-renamed child screenshots on partial failure and sweepTombstones cleans leftover tombstone shots', () => {
    const root = mkdtempSync(join(tmpdir(), 'mlx-shot-delete-retry-'));
    const home = join(root, 'home');
    const shotsDir = join(root, 'shots');
    const parentId = '01a20000-0000-7000-8000-0000000000c1';
    const childId = '01a20000-0000-7000-8000-0000000000c2';
    const orphanId = '01a20000-0000-7000-8000-0000000000c3';
    const parentCwd = join(home, 'sessions', '%2Fproj-parent');
    const childCwd = join(home, 'sessions', '%2Fproj-child');
    try {
      const parentDir = writeSession(home, {
        id: parentId,
        cwd: '/proj-parent',
        title: 'Parent',
        lines: [],
      });
      const childDir = writeSession(home, {
        id: childId,
        cwd: '/proj-child',
        title: 'Child',
        lines: [],
        parent: { id: parentId, cwd: '/proj-parent', status: 'completed', description: 'Child' },
      });
      const old = new Date('2020-01-01T00:00:00Z');
      for (const dirPath of [parentDir, childDir]) {
        utimesSync(join(dirPath, 'summary.json'), old, old);
        utimesSync(join(dirPath, 'updates.jsonl'), old, old);
      }
      expect(
        writeBrowserShot(shotsDir, parentId, 'p1', { mimeType: 'image/jpeg', data: JPEG.toString('base64') }),
      ).toBe(JPEG.length);
      expect(writeBrowserShot(shotsDir, childId, 'c1', { mimeType: 'image/jpeg', data: JPEG.toString('base64') })).toBe(
        JPEG.length,
      );
      // Pre-existing crash tombstone from an earlier aborted delete.
      const orphanTomb = join(childCwd, `${TOMBSTONE_PREFIX}${orphanId}.11111111-2222-3333-4444-555555555555`);
      mkdirSync(orphanTomb, { recursive: true });
      expect(
        writeBrowserShot(shotsDir, orphanId, 'o1', { mimeType: 'image/jpeg', data: JPEG.toString('base64') }),
      ).toBe(JPEG.length);

      const reader = new AgentSessionsReader({ agentHome: home, defaultAgentHome: home, browserShotsDir: shotsDir });
      // Make parent's cwd read-only so child rename succeeds but parent rename fails!
      chmodSync(parentCwd, 0o555);
      let threw = false;
      try {
        deleteSession(reader, parentId);
      } catch {
        threw = true;
      } finally {
        chmodSync(parentCwd, 0o755);
      }
      if (process.getuid?.() !== 0) {
        expect(threw).toBe(true);
        // Orphan tombstone & its screenshots were swept, and already-renamed child's screenshots were cleaned in finally!
        expect(existsSync(orphanTomb)).toBe(false);
        expect(existsSync(join(shotsDir, orphanId))).toBe(false);
        expect(existsSync(join(shotsDir, childId))).toBe(false);
        expect(existsSync(join(shotsDir, parentId))).toBe(true);
        // Retry finishes deleting parent and its screenshots.
        expect(deleteSession(reader, parentId)).toEqual({ deleted: [parentId] });
        expect(existsSync(join(shotsDir, parentId))).toBe(false);
      } else {
        // Root ignores chmod 0o555: still verify sweepTombstones cleans a tombstone's sidecar shots directly.
        const rootTomb = join(childCwd, `${TOMBSTONE_PREFIX}${orphanId}.aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee`);
        mkdirSync(rootTomb, { recursive: true });
        writeBrowserShot(shotsDir, orphanId, 'o2', { mimeType: 'image/jpeg', data: JPEG.toString('base64') });
        expect(sweepTombstones(join(home, 'sessions'), shotsDir)).toEqual([]);
        expect(existsSync(rootTomb)).toBe(false);
        expect(existsSync(join(shotsDir, orphanId))).toBe(false);
      }
    } finally {
      try {
        chmodSync(parentCwd, 0o755);
      } catch {
        // Ignore if never created.
      }
      rmSync(root, { recursive: true, force: true });
    }
  });

  it('copyBrowserShotsAsync copies regular files one at a time, filters keepCallIds, and rejects symlinks/oversized files', async () => {
    const root = mkdtempSync(join(tmpdir(), 'mlx-shot-copy-async-'));
    const dir = join(root, 'shots');
    try {
      const jpeg2 = Buffer.from([0xff, 0xd8, 0xff, 0xe1, 0x11, 0x22, 0x33, 0x44]);
      expect(writeBrowserShot(dir, 'src', 'call_a', { mimeType: 'image/jpeg', data: JPEG.toString('base64') })).toBe(
        JPEG.length,
      );
      expect(writeBrowserShot(dir, 'src', 'call_b', { mimeType: 'image/jpeg', data: jpeg2.toString('base64') })).toBe(
        jpeg2.length,
      );
      const outside = join(root, 'outside.jpg');
      writeFileSync(outside, JPEG);
      symlinkSync(outside, join(dir, 'src', `${browserShotHash('call_sym')}.jpg`));
      writeFileSync(join(dir, 'src', `${browserShotHash('call_big')}.jpg`), Buffer.alloc(MAX_BROWSER_SHOT_BYTES + 1));

      await copyBrowserShotsAsync(dir, 'src', 'dst', new Set(['call_a', 'call_sym', 'call_big']));
      expect(readBrowserShot(dir, 'dst', 'call_a')).toEqual(JPEG);
      expect(readBrowserShot(dir, 'dst', 'call_b')).toBeNull();
      expect(readBrowserShot(dir, 'dst', 'call_sym')).toBeNull();
      expect(readBrowserShot(dir, 'dst', 'call_big')).toBeNull();

      // Empty filter or only invalid files must not create an empty destination directory.
      await copyBrowserShotsAsync(dir, 'src', 'dst-empty', new Set(['call_sym', 'call_big']));
      expect(existsSync(join(dir, 'dst-empty'))).toBe(false);
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });

  it('deleting markers survive failed removal, retry on sweepDeletingBrowserShots, and preserve live sessions', () => {
    const root = mkdtempSync(join(tmpdir(), 'mlx-shot-markers-'));
    const dir = join(root, 'shots');
    const stuckConv = 'conv-stuck';
    const liveConv = 'conv-live';
    try {
      writeBrowserShot(dir, stuckConv, 'c1', { mimeType: 'image/jpeg', data: JPEG.toString('base64') });
      writeBrowserShot(dir, liveConv, 'c2', { mimeType: 'image/jpeg', data: JPEG.toString('base64') });
      expect(markBrowserShotsDeleting(dir, 'missing-conv')).toBe(false);
      expect(markBrowserShotsDeleting(dir, stuckConv)).toBe(true);
      expect(markBrowserShotsDeleting(dir, liveConv)).toBe(true);
      expect(existsSync(join(dir, `.deleting-${stuckConv}`))).toBe(true);
      expect(existsSync(join(dir, `.deleting-${liveConv}`))).toBe(true);

      // Symlink marker must never be unlinked or treated as a valid delete marker.
      const outside = join(root, 'outside-marker');
      writeFileSync(outside, 'keep');
      symlinkSync(outside, join(dir, '.deleting-sym-conv'));

      if (process.getuid?.() !== 0) {
        // Prevent removal of stuckConv's contents -> finishBrowserShotsDelete returns false and retains marker.
        chmodSync(join(dir, stuckConv), 0o555);
        try {
          expect(finishBrowserShotsDelete(dir, stuckConv)).toBe(false);
          expect(existsSync(join(dir, `.deleting-${stuckConv}`))).toBe(true);
        } finally {
          chmodSync(join(dir, stuckConv), 0o700);
        }
      }

      // Sweep clears stuckConv, preserves liveConv (and clears its stale marker), preserves unknownConv + marker,
      // and leaves symlink target untouched.
      const unknownConv = 'conv-unknown';
      writeBrowserShot(dir, unknownConv, 'c3', { mimeType: 'image/jpeg', data: JPEG.toString('base64') });
      expect(markBrowserShotsDeleting(dir, unknownConv)).toBe(true);

      sweepDeletingBrowserShots(dir, (conv) => {
        if (conv === liveConv) return 'live';
        if (conv === unknownConv) return 'unknown';
        return 'deleted';
      });
      expect(existsSync(join(dir, stuckConv))).toBe(false);
      expect(existsSync(join(dir, `.deleting-${stuckConv}`))).toBe(false);
      expect(readBrowserShot(dir, liveConv, 'c2')).toEqual(JPEG);
      expect(existsSync(join(dir, `.deleting-${liveConv}`))).toBe(false);
      expect(readBrowserShot(dir, unknownConv, 'c3')).toEqual(JPEG);
      expect(existsSync(join(dir, `.deleting-${unknownConv}`))).toBe(true);
      expect(existsSync(outside)).toBe(true);

      // Once scan can confirm unknownConv is absent, the retry sweep cleans both folder and marker.
      sweepDeletingBrowserShots(dir, (conv) => (conv === liveConv ? 'live' : 'deleted'));
      expect(existsSync(join(dir, unknownConv))).toBe(false);
      expect(existsSync(join(dir, `.deleting-${unknownConv}`))).toBe(false);

      // Explicit unmark removes marker without touching screenshots.
      expect(markBrowserShotsDeleting(dir, liveConv)).toBe(true);
      unmarkBrowserShotsDeleting(dir, liveConv);
      expect(existsSync(join(dir, `.deleting-${liveConv}`))).toBe(false);
      expect(readBrowserShot(dir, liveConv, 'c2')).toEqual(JPEG);
    } finally {
      try {
        chmodSync(join(dir, stuckConv), 0o700);
      } catch {
        // Ignore if already removed.
      }
      rmSync(root, { recursive: true, force: true });
    }
  });

  it('copyBrowserShotsAsync aborts cleanly on pre-write and post-write shouldContinue failure', async () => {
    const root = mkdtempSync(join(tmpdir(), 'mlx-shot-copy-abort-'));
    const dir = join(root, 'shots');
    try {
      writeBrowserShot(dir, 'src', 'call_a', { mimeType: 'image/jpeg', data: JPEG.toString('base64') });

      // Pre-write cancellation: never creates destination folder.
      const preResult = await copyBrowserShotsAsync(dir, 'src', 'dst-pre', new Set(['call_a']), () => false);
      expect(preResult).toBe(false);
      expect(existsSync(join(dir, 'dst-pre'))).toBe(false);

      // Post-write TOCTOU cancellation: first check allows write, final check sees concurrent deletion -> wipes dst.
      let checks = 0;
      const postResult = await copyBrowserShotsAsync(dir, 'src', 'dst-post', new Set(['call_a']), () => {
        checks += 1;
        return checks === 1;
      });
      expect(postResult).toBe(false);
      expect(checks).toBe(2);
      expect(existsSync(join(dir, 'dst-post'))).toBe(false);
      expect(existsSync(join(dir, '.deleting-dst-post'))).toBe(false);
    } finally {
      rmSync(root, { recursive: true, force: true });
    }
  });

  it('removeBrowserShots returns false on EACCES instead of treating non-ENOENT errors as absent', () => {
    if (process.getuid?.() === 0) return;
    const root = mkdtempSync(join(tmpdir(), 'mlx-shot-eacces-'));
    const dir = join(root, 'shots');
    try {
      writeBrowserShot(dir, 'conv-1', 'c1', { mimeType: 'image/jpeg', data: JPEG.toString('base64') });
      chmodSync(dir, 0o000);
      try {
        expect(removeBrowserShots(dir, 'conv-1')).toBe(false);
      } finally {
        chmodSync(dir, 0o700);
      }
      expect(readBrowserShot(dir, 'conv-1', 'c1')).toEqual(JPEG);
      expect(removeBrowserShots(dir, 'conv-1')).toBe(true);
      expect(existsSync(join(dir, 'conv-1'))).toBe(false);
    } finally {
      try {
        chmodSync(dir, 0o700);
      } catch {
        // Ignore cleanup failure.
      }
      rmSync(root, { recursive: true, force: true });
    }
  });
});
