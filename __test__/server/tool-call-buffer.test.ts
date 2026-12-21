import { ToolCallTagBuffer } from '@mlx-node/lm/tool-call-buffer';
import { describe, expect, it } from 'vite-plus/test';

import { recoverSuppressedToolCallText } from '../../packages/server/src/mappers/anthropic-response.js';

describe('ToolCallTagBuffer', () => {
  it('suppresses Gemma4 structural tool-call tags split across chunks', () => {
    const buffer = new ToolCallTagBuffer();

    expect(buffer.push('title <|too')).toEqual({
      safeText: 'title ',
      tagFound: false,
      cleanPrefix: '',
    });
    expect(buffer.push('l_call>call:list_files{path:<|"|>.<|"|>}')).toEqual({
      safeText: '',
      tagFound: true,
      cleanPrefix: '',
    });
    expect(buffer.push('<|tool_response>')).toEqual({
      safeText: '',
      tagFound: false,
      cleanPrefix: '',
    });
    expect(buffer.flush()).toBe('');
  });

  it('strips parsed tool-call and tool-response blocks when tool use is disallowed', () => {
    const raw =
      '<|channel>thought\nneed a file list<channel|><|tool_call>call:list_files{path:<|"|>.<|"|>}<tool_call|><|tool_response>';

    expect(recoverSuppressedToolCallText(raw)).toBe('');
    expect(recoverSuppressedToolCallText(`visible ${raw}`)).toBe('visible ');
  });

  it('suppresses LFM2 sentinel blocks and everything after them', () => {
    const buffer = new ToolCallTagBuffer();

    expect(buffer.push('The weather in Paris is ')).toEqual({
      safeText: 'The weather in Paris is ',
      tagFound: false,
      cleanPrefix: '',
    });
    // Start sentinel split across chunks holds the prefix boundary.
    expect(buffer.push('<|tool_call_')).toEqual({
      safeText: '',
      tagFound: false,
      cleanPrefix: '',
    });
    expect(buffer.push('start|>[get_weather(location=')).toEqual({
      safeText: '',
      tagFound: true,
      cleanPrefix: '',
    });
    // Interior, the end sentinel, AND post-call prose are all suppressed:
    // the streamed text stays a verbatim prefix of the raw output so the
    // done-path recovery emits the right tail whether the call parses
    // (cleaned text) or not (verbatim raw block).
    expect(buffer.push('"Paris")]<|tool_call_end|>sunny today.')).toEqual({
      safeText: '',
      tagFound: false,
      cleanPrefix: '',
    });
    expect(buffer.flush()).toBe('');
  });

  it('suppresses the LFM2 post-call echo and prose to stream end', () => {
    const buffer = new ToolCallTagBuffer();

    buffer.push('<|tool_call_start|>[get_weather(location="Paris")]');
    expect(buffer.push('<|tool_call_end|>[get_weather(location="Paris")]').safeText).toBe('');
    // Echo bytes and trailing prose are held alike — nothing leaks.
    expect(buffer.push('<|tool_call_end|>done.')).toEqual({
      safeText: '',
      tagFound: false,
      cleanPrefix: '',
    });
    expect(buffer.flush()).toBe('');
  });

  it('holds a whole LFM2 block landing in one delta to the end', () => {
    const buffer = new ToolCallTagBuffer();

    const pushed = buffer.push('intro <|tool_call_start|>[f()]<|tool_call_end|>outro');
    expect(pushed.tagFound).toBe(true);
    expect(pushed.cleanPrefix).toBe('intro ');
    // The trailing prose is recovered from `finalText` by the done-path,
    // not released by the buffer itself.
    expect(buffer.flush()).toBe('');
  });

  it('keeps later LFM2 sentinel blocks suppressed too', () => {
    const buffer = new ToolCallTagBuffer();

    buffer.push('<|tool_call_start|>[f()]<|tool_call_end|>');
    // A second block's prose and interior stay suppressed — a malformed
    // later block must not leave released text ahead of the raw tail.
    const second = buffer.push('between <|tool_call_start|>[g()');
    expect(second).toEqual({ safeText: '', tagFound: false, cleanPrefix: '' });
    expect(buffer.flush()).toBe('');
  });

  it('recovers text around an LFM2 sentinel block when tool use is disallowed', () => {
    const raw = 'before <|tool_call_start|>[get_weather(location="Paris")]<|tool_call_end|> after';

    expect(recoverSuppressedToolCallText(raw)).toBe('before  after');
    expect(recoverSuppressedToolCallText('<|tool_call_start|>[f()]')).toBe('');
  });

  it('suppresses a DeepSeek-V4.1 DSML block at every split point', () => {
    // encoding.py's V41_TOOL_CALL_OUTPUT content (after </think>).
    const content =
      'summary\n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="lookup">\n' +
      '<｜DSML｜ parameter name="query" string="true">value</｜DSML｜ parameter>\n' +
      '</｜DSML｜ invoke>\n</｜DSML｜ calls>';
    for (let cut = 0; cut <= content.length; cut++) {
      const buffer = new ToolCallTagBuffer();
      const first = buffer.push(content.slice(0, cut));
      const second = buffer.push(content.slice(cut));
      const released = first.safeText + second.safeText + buffer.flush();
      // The newline run before the tag is released; the final parsed text
      // (`summary`) is a substring of it, so the done-path adds nothing.
      expect(released + first.cleanPrefix + second.cleanPrefix).toBe('summary\n\n');
      expect(buffer.suppressed).toBe(true);
    }
    // One chunk per character, as a byte-level stream may deliver it.
    const buffer = new ToolCallTagBuffer();
    let released = '';
    for (const ch of content) {
      const pushed = buffer.push(ch);
      released += pushed.safeText + pushed.cleanPrefix;
    }
    expect(released + buffer.flush()).toBe('summary\n\n');
  });

  it('drops the LFM2 echoed call body during tools-disallowed recovery', () => {
    // The echo is capped by a second end sentinel: recovery must drop
    // through the LAST end, not leak the `[f()]` echo as visible text.
    const raw = 'A<|tool_call_start|>[f()]<|tool_call_end|>[f()]<|tool_call_end|>tail';

    expect(recoverSuppressedToolCallText(raw)).toBe('Atail');
  });
});

// The run of closing tags is held, not sent and not suppressed: the native chat
// finalizer drops some runs and other families keep them, so the final text
// decides. Everything released must stay a prefix of the raw output, or the
// done-path sends the answer twice.
describe('ToolCallTagBuffer closing tags', () => {
  const call = '<tool_call>\n<function=grep>\n<parameter=pattern>\na\n</parameter>\n</function>\n</tool_call>';

  function feed(chunks: string[]): { live: string; flushed: string; suppressed: boolean } {
    const buffer = new ToolCallTagBuffer();
    let live = '';
    for (const chunk of chunks) {
      const pushed = buffer.push(chunk);
      live += pushed.safeText + pushed.cleanPrefix;
    }
    return { live, flushed: buffer.flush(), suppressed: buffer.suppressed };
  }

  // Mutations: release the run at a tag → red (first three); suppress at a
  // closing tag as at a tag, or drop the run before other text → red (prose,
  // fence, XML); release the run in `flush` → red (the two ends); hold no
  // whitespace after a closing tag, or no partial tag → red (first three).
  it.each([
    { name: 'before two calls', text: `</parameter>\n</tool_call>\n${call}\n${call}`, live: '', suppressed: true },
    {
      name: 'glued to prose before a call',
      text: `where \`passes\` is set.</function>\n</tool_call>\n${call}`,
      live: 'where `passes` is set.',
      suppressed: true,
    },
    {
      name: 'an earlier run stays, the one before the call is held',
      text: `a </tool_call> b\n</function> \n\t</tool_call>${call}`,
      live: 'a </tool_call> b\n',
      suppressed: true,
    },
    { name: 'before prose', text: 'The stray </parameter>\n</tool_call> tags are text.' },
    { name: 'before a fence', text: 'It wrote:\n```\n</parameter>\n</tool_call>\n```\nDone.' },
    {
      name: 'plain XML that goes on',
      text: '<config><parameter name="a">1</parameter>\n<parameter name="b">2</parameter></config> is the file.',
    },
    { name: 'before text that starts like a tag', text: 'a</tool_call>\n<tool_box> b </par> c' },
    { name: 'at the end', text: 'Done.\n</parameter>\n</tool_call>\n', live: 'Done.\n' },
    { name: 'at the end, before a partial tag', text: 'Done. </tool_call> <tool_c', live: 'Done. ' },
  ])('$name', ({ text, live = text, suppressed = false }) => {
    const want = { live, flushed: '', suppressed };
    for (let cut = 0; cut <= text.length; cut++) {
      expect(feed([text.slice(0, cut), text.slice(cut)])).toEqual(want);
    }
    expect(feed(Array.from(text))).toEqual(want);
  });

  it('releases a partial closing tag at the end', () => {
    expect(feed(Array.from('Done </param'))).toEqual({ live: 'Done ', flushed: '</param', suppressed: false });
  });

  // `flush` also runs where reasoning starts inside an answer. Mutation: clear
  // the run there → red (the text after it no longer follows the raw output).
  it('keeps the held run over a flush in the middle of the answer', () => {
    const buffer = new ToolCallTagBuffer();
    expect(buffer.push('a</parameter>').safeText).toBe('a');
    expect(buffer.flush()).toBe('');
    expect(buffer.push(' b').safeText).toBe('</parameter> b');
  });
});
