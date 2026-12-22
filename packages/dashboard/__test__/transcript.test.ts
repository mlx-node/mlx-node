/**
 * @vitest-environment happy-dom
 */

import { act, createElement, type ReactElement } from 'react';
import { createRoot, type Root } from 'react-dom/client';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import { parseUpdates } from '../src/agent-sessions/transcript.js';
import { formatFillText, formatListText } from '../src/chat/logins/result-text.js';
import { AgentView } from '../ui/src/components/agent-view.js';
import { BRAND_PATHS } from '../ui/src/components/arc-x/brand-mark/brand-paths.js';
import { BrowserRow } from '../ui/src/components/tool-rows.js';
import { Transcript, TranscriptStream, type TranscriptProps } from '../ui/src/components/transcript.js';
import type { AgentRow } from '../ui/src/lib/agents.js';
import {
  BROWSER_ERROR_CODES,
  formatErrorText as formatBrowserErrorText,
  formatPageText as formatBrowserPageText,
  formatReadText as formatBrowserReadText,
} from '../ui/src/lib/browser-result-text.js';
import { BROWSER } from '../ui/src/lib/browser-strings.js';
import { browserCallOf, browserDetail, browserErrorDetail, quietText } from '../ui/src/lib/browser-tools.js';
import { CHAT, fill } from '../ui/src/lib/chat-strings.js';
import {
  formatDraftText,
  formatMessageBlock,
  formatSearchText as formatGmailSearchText,
  threadHead,
} from '../ui/src/lib/gmail-result-text.js';
import { GMAIL } from '../ui/src/lib/gmail-strings.js';
import { draftOf } from '../ui/src/lib/gmail-tools.js';
import { FILL_LOGIN_TOOL, LIST_LOGINS_TOOL } from '../ui/src/lib/login-tools.js';
import { LIVE_FRESH_MS, useFreshness, WAKE_ENDED } from '../ui/src/lib/sessions.js';
import type { TranscriptEntry, TurnMetric } from '../ui/src/lib/types.js';
import { formatPageText, formatSearchText } from '../ui/src/lib/web-result-text.js';
import { applyAgentTabMessage, dropAgentTabs, reportTab, webPaneSnapshot } from '../ui/src/lib/web-view.js';
import { flush } from './helpers/mount.js';
import { byRole, waitFor } from './render.js';

let mounted: { root: Root; container: HTMLElement } | undefined;

function mount(element: ReactElement): HTMLElement {
  globalThis.IS_REACT_ACT_ENVIRONMENT = true;
  const container = document.createElement('div');
  document.body.appendChild(container);
  const root = createRoot(container);
  act(() => root.render(element));
  mounted = { root, container };
  return container;
}

function rerender(element: ReactElement): void {
  act(() => mounted!.root.render(element));
}

afterEach(() => {
  if (mounted === undefined) return;
  act(() => mounted!.root.unmount());
  mounted.container.remove();
  mounted = undefined;
});

const T0 = 1_700_000_000_000;

function metric(ts: number): TurnMetric {
  return {
    promptId: `p${ts}`,
    ts,
    inputTokens: 100,
    outputTokens: 20,
    cachedTokens: 0,
    reasoningTokens: 0,
    elapsedMs: 4000,
    ttftMs: 100,
    prefillMs: null,
    prefillTokens: null,
    prefillCalls: null,
    modelCalls: null,
    decodeTps: 50,
    model: 'qwen3.8-27b',
  };
}

/** `count` closed turns: a prompt, an answer, one tool call and a turn end each. */
function closedTurns(count: number): { entries: TranscriptEntry[]; turns: TurnMetric[] } {
  const entries: TranscriptEntry[] = [];
  const turns: TurnMetric[] = [];
  for (let n = 1; n <= count; n += 1) {
    const ts = T0 + n * 60_000;
    entries.push(
      { kind: 'user', ts, text: `Prompt number ${n}`, promptIndex: n },
      {
        kind: 'tool',
        ts: ts + 500,
        id: `tool-${n}`,
        name: `tool_${n}`,
        title: `Tool ${n}`,
        status: 'completed',
        endTs: ts + 900,
      },
      { kind: 'assistant', ts: ts + 1000, text: `Answer body ${n}`, endTs: ts + 3000 },
      { kind: 'turn-end', ts: ts + 4000, stopReason: 'end_turn', elapsedMs: 4000 },
    );
    turns.push(metric(ts));
  }
  return { entries, turns };
}

function transcript(props: Partial<TranscriptProps> & Pick<TranscriptProps, 'entries' | 'turns'>): ReactElement {
  return createElement(
    MemoryRouter,
    null,
    createElement(Transcript, { model: 'qwen3.8-27b', sessionLive: false, onInspectTurn: () => undefined, ...props }),
  );
}

function typeInto(input: HTMLInputElement, value: string): void {
  act(() => {
    Reflect.set(HTMLInputElement.prototype, 'value', value, input);
    input.dispatchEvent(new Event('input', { bubbles: true }));
  });
}

/**
 * A live body: one closed turn, then an open turn. Text entries carry endTs (the last chunk seen), as the reader serves
 * them. 'answer': thinking, a finished tool, a running tool, then the arriving answer. 'thinking': the thinking is last.
 */
function liveBody(ending: 'answer' | 'thinking' = 'answer'): { entries: TranscriptEntry[]; turns: TurnMetric[] } {
  const { entries, turns } = closedTurns(1);
  const ts = T0 + 10 * 60_000;
  entries.push(
    { kind: 'tool', ts: ts - 100, id: 'stale', name: 'stale_tool', title: 'never finished', status: 'in_progress' },
    { kind: 'turn-end', ts: ts - 50, stopReason: 'cancelled' },
    { kind: 'user', ts, text: 'Keep going', promptIndex: 9 },
    { kind: 'thinking', ts: ts + 100, text: 'Weighing the options', endTs: ts + 180 },
  );
  if (ending === 'answer') {
    entries.push(
      {
        kind: 'tool',
        ts: ts + 200,
        id: 'a',
        name: 'read_file',
        title: 'planner.rs',
        status: 'completed',
        endTs: ts + 300,
      },
      { kind: 'tool', ts: ts + 400, id: 'b', name: 'run_terminal_command', title: 'cargo test', status: 'in_progress' },
      { kind: 'assistant', ts: ts + 500, text: 'Working on it', endTs: ts + 600 },
    );
  }
  return { entries, turns: [...turns, metric(ts - 50)] };
}

describe('Transcript', () => {
  it("a closed group's text is not in the DOM; the last one is open", () => {
    const container = mount(transcript(closedTurns(5)));
    const text = container.textContent ?? '';
    expect(text).toContain('Turn 1');
    expect(text).toContain('Prompt number 1');
    expect(text).not.toContain('Answer body 1');
    expect(text).not.toContain('tool_1');
    expect(text).toContain('Answer body 5');
    expect(text).toContain('Turn ended · end_turn · 4.00 s');
  });

  // Mutation: read a subagent's finish line as its total use → "tokens used" for a context size.
  it('a stored subagent reads its context at its end, not a total; one with no end reads not finished', () => {
    const { entries, turns } = closedTurns(1);
    const sub = (childId: string, tokens: number, ended: boolean): TranscriptEntry => ({
      kind: 'subagent',
      ts: T0 + 60_500,
      childId,
      type: 'explore',
      description: `Run ${childId}`,
      ...(ended ? { status: 'completed', tokens, durationMs: 4_000, endTs: T0 + 64_500 } : {}),
    });
    entries.splice(2, 0, sub('one', 1_200, true), sub('two', 2, false));
    const container = mount(transcript({ entries, turns }));
    const text = container.textContent ?? '';
    expect(text).toContain(`${CHAT.agent.state.done}4.00 s · ${fill(CHAT.agent.facts.contextAtEnd, { n: '1,200' })}`);
    expect(text).not.toContain('tokens used');
    expect(text).toContain(`Run two${CHAT.agent.state.unfinished}`);
  });

  it('opens every group when there are three or fewer', () => {
    const container = mount(transcript(closedTurns(3)));
    expect(container.textContent).toContain('Answer body 1');
    expect(container.textContent).toContain('Answer body 3');
  });

  it('find keeps only the matching turns, opens them and says how many match', async () => {
    const container = mount(transcript(closedTurns(6)));
    const input = container.querySelector<HTMLInputElement>('input[type="search"]')!;
    typeInto(input, 'ANSWER BODY 2');
    await waitFor(() => (container.textContent ?? '').includes('1 of 6 turns match'));
    const text = container.textContent ?? '';
    expect(text).toContain('Answer body 2');
    expect(text).not.toContain('Prompt number 6');
    expect(container.querySelector('[aria-live="polite"]')?.textContent).toBe('1 of 6 turns match');
  });

  it('Messages hides tools', () => {
    const container = mount(transcript(closedTurns(2)));
    expect(container.textContent).toContain('tool_1');
    const messages = [...container.querySelectorAll('button')].find((button) => button.textContent === 'Messages')!;
    act(() => messages.click());
    expect(container.textContent).not.toContain('tool_1');
    expect(container.textContent).toContain('Answer body 1');
  });

  it('Inspect hands the turn number to the page', () => {
    const inspected: number[] = [];
    const container = mount(transcript({ ...closedTurns(2), onInspectTurn: (turn) => inspected.push(turn) }));
    const links = [...container.querySelectorAll('a')].filter((link) => link.textContent === 'Inspect');
    act(() => links[1]!.click());
    expect(inspected).toEqual([2]);
  });

  it('with live, the answer ending the open turn is written and the running tool is live; without it nothing is', () => {
    const body = liveBody('answer');
    const container = mount(transcript({ ...body, sessionLive: true, live: true, asOfMs: T0 + 10 * 60_000 + 7100 }));
    const thinking = [...container.querySelectorAll('[data-live]')].find((node) =>
      (node.textContent ?? '').includes('Thinking'),
    );
    expect(thinking).toBeUndefined();
    // Read from disk: the agent stores a thought as one record with its last stamp, so it has no time.
    expect(container.textContent).toContain('Thinking');
    expect(container.textContent).not.toContain('Thinking for');
    expect(container.querySelector('[data-status="running"][data-live]')).not.toBeNull();
    expect(container.querySelector('article[data-role="assistant"][data-live]')?.textContent).toContain('Writing');
    expect(container.textContent).toContain('Using 2 tools');
    expect(container.textContent).toContain('in progress');

    rerender(transcript({ ...body, sessionLive: true, live: false }));
    expect(container.querySelectorAll('[data-live]')).toHaveLength(0);
    expect(container.textContent).toContain('Thinking');
    expect(container.textContent).not.toContain('Writing');
    expect(container.textContent).toContain('running');
  });

  it('with live, thinking that ends the open turn is live as of the body and shows no done time', () => {
    const body = liveBody('thinking');
    const container = mount(transcript({ ...body, sessionLive: true, live: true, asOfMs: T0 + 10 * 60_000 + 7100 }));
    const thinking = [...container.querySelectorAll('[data-live]')].find((node) =>
      (node.textContent ?? '').includes('Thinking'),
    );
    expect(thinking).toBeDefined();
    expect(thinking!.textContent).toContain('for 0:07');

    rerender(transcript({ ...body, sessionLive: true, live: false }));
    expect(container.querySelectorAll('[data-live]')).toHaveLength(0);
    expect(container.textContent).toContain('Thinking');
    expect(container.textContent).not.toContain('80 ms');
  });

  it('reads live text from real reader output: the last text of an open turn is live until turn_completed', () => {
    const SID = 'session-1';
    const envelope = (method: string, update: object, n: number): string =>
      JSON.stringify({
        timestamp: 1791643279,
        method,
        params: { sessionId: SID, update, _meta: { eventId: `${SID}-${n}`, agentTimestampMs: T0 + n } },
      });
    const acp = (update: object, n: number): string => envelope('session/update', update, n);
    const chunk = (sessionUpdate: string, text: string, n: number): string =>
      acp({ sessionUpdate, content: { type: 'text', text } }, n);
    const prompt = chunk('user_message_chunk', 'Plan the release', 1);
    const thinking = [chunk('agent_thought_chunk', 'Weighing ', 2), chunk('agent_thought_chunk', 'options', 3)];
    const answer = [chunk('agent_message_chunk', 'Here is ', 4), chunk('agent_message_chunk', 'the plan', 5)];
    const completed = envelope(
      '_x.ai/session/update',
      { sessionUpdate: 'turn_completed', prompt_id: 'p1', stop_reason: 'end_turn' },
      6,
    );
    const render = (lines: string[]): HTMLElement => {
      const parsed = parseUpdates(`${lines.join('\n')}\n`);
      const props = {
        entries: parsed.transcript,
        turns: parsed.turns,
        sessionLive: true,
        live: true,
        asOfMs: T0 + 4002,
      };
      if (mounted === undefined) return mount(transcript(props));
      rerender(transcript(props));
      return mounted.container;
    };
    const liveThinking = (container: HTMLElement): Element | undefined =>
      [...container.querySelectorAll('[data-live]')].find((node) => (node.textContent ?? '').includes('Thinking'));
    const writing = (container: HTMLElement): Element | null =>
      container.querySelector('article[data-role="assistant"][data-live]');

    let container = render([prompt, ...thinking]);
    expect(liveThinking(container)?.textContent).toContain('for 0:04');
    expect(writing(container)).toBeNull();

    container = render([prompt, ...thinking, ...answer]);
    expect(liveThinking(container)).toBeUndefined();
    expect(writing(container)?.textContent).toContain('Writing');

    container = render([prompt, ...thinking, ...answer, completed]);
    expect(container.querySelectorAll('[data-live]')).toHaveLength(0);
    expect(container.textContent).not.toContain('Writing');
  });

  it('a running tool in a closed turn reads not finished', async () => {
    const container = mount(transcript({ ...liveBody(), sessionLive: true, live: true }));
    const header = [...container.querySelectorAll('button[aria-expanded]')].find((button) =>
      (button.textContent ?? '').includes('Turn 2'),
    ) as HTMLButtonElement;
    act(() => header.click());
    await waitFor(() => (container.textContent ?? '').includes('stale_tool'));
    const stale = [...container.querySelectorAll('[data-status]')].find((node) =>
      (node.textContent ?? '').includes('stale_tool'),
    )!;
    expect(stale.getAttribute('data-status')).toBe('other');
    expect(stale.textContent).toContain('not finished');
    expect(stale.hasAttribute('data-live')).toBe(false);
  });

  it('the unclosed last turn of a session that no longer runs reads as cut off, not in progress', () => {
    const container = mount(transcript(liveBody()));
    const text = container.textContent ?? '';
    expect(text).not.toContain('in progress');
    expect(text).toContain('Used 2 tools');
    expect(text).not.toContain('Using 2 tools');
    const cut = [...container.querySelectorAll('[data-status]')].find((node) =>
      (node.textContent ?? '').includes('cargo test'),
    )!;
    expect(cut.getAttribute('data-status')).toBe('other');
    expect(cut.textContent).toContain('not finished');
    expect(container.querySelector('[data-status="running"]')).toBeNull();
  });

  it('a new turn arriving opens when the turn before it was open', () => {
    const before = closedTurns(5);
    const container = mount(transcript({ ...before, sessionLive: true, live: true }));
    expect(container.textContent).toContain('Answer body 5');
    const ts = T0 + 10 * 60_000;
    const entries: TranscriptEntry[] = [
      ...before.entries,
      { kind: 'user', ts, text: 'Next prompt', promptIndex: 6 },
      { kind: 'assistant', ts: ts + 100, text: 'Fresh answer' },
    ];
    rerender(transcript({ entries, turns: before.turns, sessionLive: true, live: true }));
    expect(container.textContent).toContain('Fresh answer');
    expect(container.textContent).toContain('in progress');
  });

  it('shows the reader error and the empty state', () => {
    const container = mount(transcript({ entries: [], turns: [], transcriptError: 'bad line 3' }));
    expect(container.textContent).toContain('Transcript could not be read: bad line 3');
    rerender(transcript({ entries: [], turns: [] }));
    expect(container.textContent).toContain('No messages in this session.');
  });
});

function Probe({ data }: { data: object | undefined }): ReactElement {
  const { fresh, arrivedAt } = useFreshness(data, LIVE_FRESH_MS);
  return createElement('output', null, `${String(fresh)} ${String(arrivedAt)}`);
}

describe('Transcript: wake rows (H-b)', () => {
  // Mutation: return the old 'Woken by a background task' for a task wake → the command's name is missing.
  it('each wake turn is titled by what ended, from its stored entry', () => {
    const cmd = (id: string, label: string) => ({ id, kind: 'command' as const, label });
    const wakes: TranscriptEntry[] = [
      { kind: 'wake', ts: T0, cause: 'task', task: cmd('t1', 'npm test'), text: '' },
      {
        kind: 'wake',
        ts: T0 + 60_000,
        cause: 'task',
        task: { id: 't2', kind: 'monitor', label: 'Watch the build log' },
        text: '',
      },
      {
        kind: 'wake',
        ts: T0 + 120_000,
        cause: 'notifications',
        tasks: [cmd('t3', 'npm test'), cmd('t4', 'cargo build')],
        text: '',
      },
      {
        kind: 'wake',
        ts: T0 + 180_000,
        cause: 'subagent',
        subagent: { childId: 'c1', description: 'Find the flaky test' },
        text: '',
      },
      { kind: 'wake', ts: T0 + 240_000, cause: 'task', text: '' },
    ];
    const entries = wakes.flatMap((wake) => [
      wake,
      { kind: 'assistant' as const, ts: wake.ts + 1000, text: 'Looked.', endTs: wake.ts + 2000 },
      { kind: 'turn-end' as const, ts: wake.ts + 3000, stopReason: 'end_turn' },
    ]);
    const container = mount(transcript({ entries, turns: wakes.map((w) => metric(w.ts)) }));
    const text = container.textContent ?? '';
    const named = (what: string, labels: string) => fill(WAKE_ENDED.named, { what, labels });
    expect(text).toContain(named(WAKE_ENDED.command, 'npm test'));
    expect(text).toContain(named(WAKE_ENDED.monitor, 'Watch the build log'));
    expect(text).toContain(named(fill(WAKE_ENDED.commands, { n: 2 }), 'npm test, cargo build'));
    expect(text).toContain('Woken by subagent: Find the flaky test');
    expect(text).toContain('Woken by a background task');
  });
});

describe('Transcript: files on a message', () => {
  it('a message without files draws no chips', () => {
    const container = mount(transcript(closedTurns(1)));
    expect(byRole(container, 'list', CHAT.attach.list)).toBeNull();
  });

  it('find matches the name of an attached file', async () => {
    const { entries, turns } = closedTurns(6);
    entries[4] = {
      kind: 'user',
      ts: T0 + 120_000,
      text: 'Prompt number 2',
      promptIndex: 2,
      attachments: [{ kind: 'file', name: 'budget-notes.md', bytes: 10 }],
    };
    const container = mount(transcript({ entries, turns }));
    const input = container.querySelector<HTMLInputElement>('input[type="search"]')!;
    typeInto(input, 'BUDGET-NOTES');
    await waitFor(() => (container.textContent ?? '').includes('1 of 6 turns match'));
    expect(container.textContent).toContain('Answer body 2');
  });
});

describe('Transcript: hook results (#11)', () => {
  const RM = '`run_terminal_command` blocked by global/no-rm: deleting build output is not allowed here';
  const withHooks = (): { entries: TranscriptEntry[]; turns: TurnMetric[] } => {
    const { entries, turns } = closedTurns(3);
    const ts = T0 + 60_000;
    entries.splice(
      1,
      1,
      {
        kind: 'tool',
        ts: ts + 500,
        id: 'c1',
        name: 'run_terminal_command',
        title: 'rm -rf build',
        status: 'failed',
        output: 'Hook denied: no',
        blocked: RM,
      },
      {
        kind: 'notice',
        ts: ts + 600,
        code: 'hook',
        event: 'stop',
        hook: 'global/lint',
        detail: 'eslint: command not found',
        times: 12,
        lastTs: ts + 900,
      },
    );
    entries.splice(7, 0, { kind: 'notice', ts: T0 + 120_600, code: 'hook-note', text: 'Remember the tests.' });
    return { entries, turns };
  };

  it('the same rows as the thread: a failed hook with its count, a note, and a blocked call with the words', () => {
    const container = mount(transcript(withHooks()));
    const hook = container.querySelector('[data-notice-row="hook"]');
    expect(hook?.textContent).toContain(`global/lint · ${CHAT.hook.when.stop}`);
    expect(hook?.textContent).toContain('12 times');
    const labels = [...container.querySelectorAll('button[aria-expanded]')].map((b) => b.getAttribute('aria-label'));
    expect(labels.find((l) => l?.startsWith('run_terminal_command'))).toContain(CHAT.hook.blockedRow);
    expect(container.textContent).toContain(RM);
    expect(container.textContent).not.toContain('Hook denied');
  });

  it('find matches a hook by its name or error, a note by its words, a call by the blocked words', async () => {
    const container = mount(transcript(withHooks()));
    const input = container.querySelector<HTMLInputElement>('input[type="search"]')!;
    for (const [needle, turn] of [
      ['NO-RM', 1],
      ['eslint', 1],
      ['remember the', 2],
    ] as const) {
      typeInto(input, '');
      await waitFor(() => !(container.textContent ?? '').includes('turns match'));
      typeInto(input, needle);
      await waitFor(() => (container.textContent ?? '').includes('1 of 3 turns match'));
      for (const n of [1, 2, 3]) expect((container.textContent ?? '').includes(`Prompt number ${n}`)).toBe(n === turn);
    }
  });
});

describe('useFreshness', () => {
  it('is fresh for LIVE_FRESH_MS after each new body, then stale until the next one', () => {
    vi.useFakeTimers({ toFake: ['setTimeout', 'clearTimeout', 'Date'] });
    try {
      vi.setSystemTime(T0);
      const first = { n: 1 };
      const container = mount(createElement(Probe, { data: first }));
      const read = (): string[] => (container.textContent ?? '').split(' ');
      expect(read()).toEqual(['true', String(T0)]);

      act(() => {
        vi.advanceTimersByTime(LIVE_FRESH_MS);
      });
      expect(read()).toEqual(['false', String(T0)]);

      rerender(createElement(Probe, { data: first }));
      expect(read()[0]).toBe('false');

      act(() => {
        vi.advanceTimersByTime(500);
      });
      rerender(createElement(Probe, { data: { n: 2 } }));
      expect(read()).toEqual(['true', String(T0 + LIVE_FRESH_MS + 500)]);

      rerender(createElement(Probe, { data: undefined }));
      expect(read()).toEqual(['false', 'null']);
    } finally {
      vi.useRealTimers();
    }
  });
});

describe('TranscriptStream & AgentView: formatted tool rows and icons', () => {
  const searchOutput = formatSearchText('exa', [
    { title: 'MLX Docs', url: 'https://docs.mlx.example/guide', date: '2026-11-01', snippet: 'Guide.' },
  ]);
  const fetchOutput = formatPageText('direct', {
    url: 'https://docs.mlx.example/guide',
    title: 'MLX Guide',
    part: null,
    text: 'Page contents.',
  });
  const gmailOutput = formatGmailSearchText('release', [
    {
      id: 'm1',
      threadId: 'th1',
      from: 'Alice <alice@example.com>',
      to: 'me@example.com',
      subject: 'Release notes',
      snippet: 'Ready to ship.',
      date: '2026-11-01 10:00',
      unread: false,
      account: null,
    },
  ]);

  const sampleEntries = (): TranscriptEntry[] => [
    {
      kind: 'tool',
      ts: T0 + 100,
      id: 't-web-search',
      name: 'use_tool',
      title: 'mlx_web__web_search',
      status: 'completed',
      input: JSON.stringify({
        variant: 'UseTool',
        tool_name: 'mlx_web__web_search',
        tool_input: { query: 'mlx node guide' },
      }),
      output: searchOutput,
      endTs: T0 + 500,
    },
    {
      kind: 'tool',
      ts: T0 + 600,
      id: 't-web-fetch',
      name: 'use_tool',
      title: 'mlx_web__web_fetch',
      status: 'completed',
      input: JSON.stringify({
        variant: 'UseTool',
        tool_name: 'mlx_web__web_fetch',
        tool_input: { url: 'https://docs.mlx.example/guide' },
      }),
      output: fetchOutput,
      endTs: T0 + 900,
    },
    {
      kind: 'tool',
      ts: T0 + 1000,
      id: 't-run',
      name: 'run_terminal_command',
      title: 'git status',
      status: 'completed',
      input: JSON.stringify({ command: 'git status' }),
      output: 'On branch main',
      endTs: T0 + 1200,
    },
    {
      kind: 'tool',
      ts: T0 + 1300,
      id: 't-read',
      name: 'read_file',
      title: '/work/mlx-node/src/app.ts',
      status: 'completed',
      input: JSON.stringify({ path: '/work/mlx-node/src/app.ts' }),
      output: 'export const x = 1;',
      endTs: T0 + 1400,
    },
    {
      kind: 'tool',
      ts: T0 + 1500,
      id: 't-gmail',
      name: 'use_tool',
      title: 'mlx_gmail__gmail_search',
      status: 'completed',
      input: JSON.stringify({
        variant: 'UseTool',
        tool_name: 'mlx_gmail__gmail_search',
        tool_input: { query: 'release' },
      }),
      output: gmailOutput,
      endTs: T0 + 1700,
    },
    {
      kind: 'tool',
      ts: T0 + 1800,
      id: 't-generic',
      name: 'search_tool',
      title: 'web search',
      status: 'completed',
      input: JSON.stringify({ query: 'web' }),
      output: 'mlx_web__web_search',
      endTs: T0 + 1900,
    },
  ];

  it('formats use_tool mlx_web, Work, Gmail and generic rows with icons and group marks', () => {
    const container = mount(
      createElement(
        MemoryRouter,
        null,
        createElement(TranscriptStream, {
          sessionId: 'child-1',
          entries: sampleEntries(),
          live: false,
          model: 'qwen3.8-27b',
          folder: '/work/mlx-node',
        }),
      ),
    );
    const text = container.textContent ?? '';
    expect(text).toContain(CHAT.searched);
    expect(text).toContain('"mlx node guide"');
    expect(text).toContain('1 result');
    expect(text).toContain(CHAT.read);
    expect(text).toContain('docs.mlx.example');
    expect(text).toContain(CHAT.workRun[1]);
    expect(text).toContain('git status');
    expect(text).toContain(CHAT.workRead[1]);
    expect(text).toContain('src/app.ts');
    expect(text).not.toContain('/work/mlx-node/src/app.ts');
    expect(text).toContain(GMAIL.searched);
    expect(text).toContain('search_tool');
    // Must not show raw use_tool wrapper for formatted mlx_web / mlx_gmail rows.
    expect(text).not.toContain('use_tool');
    expect(text).not.toContain('mlx_web__web_search');
    expect(text).not.toContain('mlx_web__web_fetch');
    expect(text).not.toContain('mlx_gmail__gmail_search');

    // Every rendered tool call row carries an icon SVG.
    const rows = [...container.querySelectorAll('[data-tool-group] [data-icon]')];
    expect(rows).toHaveLength(6);
    for (const row of rows) expect(row.querySelector('svg')).not.toBeNull();
    const genericRow = rows.find((row) => (row.textContent ?? '').includes('search_tool'))!;
    expect(genericRow.querySelector('.lucide-wrench')).not.toBeNull();
    const readRow = rows.find((row) => (row.textContent ?? '').includes('src/app.ts'))!;
    expect(readRow.querySelector('.lucide-file-text')).not.toBeNull();
    const runRow = rows.find((row) => (row.textContent ?? '').includes('git status'))!;
    expect([...runRow.querySelectorAll('svg path')].map((p) => p.getAttribute('d'))).toContain(BRAND_PATHS.git.d);
    const searchRow = rows.find((row) => (row.textContent ?? '').includes('"mlx node guide"'))!;
    expect([...searchRow.querySelectorAll('svg path')].map((p) => p.getAttribute('d'))).toContain(BRAND_PATHS.exa.d);

    // The ToolCallGroup header carries the deduplicated icon mark stack (+ overflow count) and total duration.
    const toggle = container.querySelector('[data-tool-group] > div > button[aria-expanded]')!;
    const togglePaths = [...toggle.querySelectorAll('svg path')].map((p) => p.getAttribute('d') ?? '');
    expect(togglePaths).toContain(BRAND_PATHS.exa.d);
    expect(togglePaths).toContain(BRAND_PATHS.git.d);
    expect(toggle.querySelector('.lucide-file-text')).not.toBeNull();
    expect(toggle.textContent).toContain('+2');
    expect(toggle.textContent).toContain('1.30 s');
  });

  it('shows a prompt that the app wrote as the lines it is, not as Markdown', () => {
    const text = '# Now\n<now>\n- 08:14\n</now>\n\n**Do** what it says.';
    const draw = (promptLabel?: string): HTMLElement =>
      mount(
        createElement(
          MemoryRouter,
          null,
          createElement(TranscriptStream, {
            sessionId: 'run-1',
            entries: [{ kind: 'user', ts: T0, text, promptIndex: null }],
            live: false,
            model: 'qwen3.8-27b',
            folder: null,
            promptLabel,
          }),
        ),
      );
    const prompt = draw('Prompt').querySelector('[data-role="user"]')!;
    expect(prompt.querySelector('h1, ul, strong')).toBeNull();
    expect([...prompt.querySelectorAll('p')].map((node) => node.textContent)).toContain(text);
  });

  it('formats a monitor tool row with the radar icon, not the generic wrench', () => {
    const container = mount(
      createElement(
        MemoryRouter,
        null,
        createElement(TranscriptStream, {
          sessionId: 'child-1',
          entries: [
            {
              kind: 'tool',
              ts: T0 + 100,
              id: 't-monitor',
              name: 'monitor',
              title: '[monitor] WeChat new messages (freq: 5s)',
              status: 'completed',
              input: JSON.stringify({ command: 'wsl -l -v', description: 'WeChat new messages' }),
              endTs: T0 + 200,
              task: { id: 'task-mon', kind: 'monitor', label: 'WeChat new messages' },
            },
            {
              kind: 'tool',
              ts: T0 + 250,
              id: 't-generic',
              name: 'search_tool',
              title: 'web search',
              status: 'completed',
              input: JSON.stringify({ query: 'web' }),
              endTs: T0 + 350,
            },
          ],
          live: false,
          model: 'qwen3.8-27b',
          folder: '/work/mlx-node',
        }),
      ),
    );
    const rows = [...container.querySelectorAll('[data-tool-group] [data-icon]')];
    expect(rows).toHaveLength(2);
    const monitorRow = rows.find((row) => (row.textContent ?? '').includes('[monitor] WeChat new messages'))!;
    expect(monitorRow.querySelector('.lucide-radar')).not.toBeNull();
    expect(monitorRow.querySelector('.lucide-wrench')).toBeNull();
    const genericRow = rows.find((row) => (row.textContent ?? '').includes('search_tool'))!;
    expect(genericRow.querySelector('.lucide-wrench')).not.toBeNull();
    const toggle = container.querySelector('[data-tool-group] > div > button[aria-expanded]')!;
    expect(toggle.querySelector('.lucide-radar')).not.toBeNull();
    expect(toggle.querySelector('.lucide-wrench')).not.toBeNull();
  });

  it('renders denied web calls as not sent and hides the denial note in TranscriptStream', () => {
    const entries: TranscriptEntry[] = [
      {
        kind: 'tool',
        ts: T0 + 100,
        id: 'd1',
        name: 'use_tool',
        title: 'mlx_web__web_search',
        status: 'failed',
        input: JSON.stringify({
          variant: 'UseTool',
          tool_name: 'mlx_web__web_search',
          tool_input: { query: 'secret query' },
        }),
        endTs: T0 + 200,
      },
      { kind: 'user', ts: T0 + 210, text: GMAIL.webDeniedNotes[0], promptIndex: null, note: true },
    ];
    const container = mount(
      createElement(
        MemoryRouter,
        null,
        createElement(TranscriptStream, { sessionId: 'child-2', entries, live: false, model: null }),
      ),
    );
    const text = container.textContent ?? '';
    expect(text).toContain(CHAT.searchNotSent);
    expect(text).toContain(CHAT.notAllowed);
    expect(text).not.toContain(CHAT.searchFailed);
    expect(text).not.toContain(GMAIL.webDeniedNotes[0]);
    expect(container.querySelector('.lucide-ban')).not.toBeNull();
  });

  it('AgentView renders ChatThread with collapsed finished tool group, relative paths, and formatted web rows', () => {
    const row: AgentRow = {
      childId: 'researcher-2',
      label: 'researcher-2',
      run: null,
      phase: null,
      attempts: ['researcher-2'],
      at: [0],
      roster: null,
      rosterTs: null,
      continues: null,
      tokens: null,
      durationMs: 0,
      earlier: { turns: 0, toolCalls: 0, durationMs: 0 },
    };
    const container = mount(
      createElement(
        MemoryRouter,
        null,
        createElement(AgentView, {
          row,
          attempt: 'researcher-2',
          feed: {
            childId: 'researcher-2',
            request: 1,
            status: 'ready',
            live: false,
            attempts: ['researcher-2'],
            entries: [
              { kind: 'user', ts: T0, text: 'Research MLX', promptIndex: 0 },
              { kind: 'thinking', ts: T0 + 20, endTs: T0 + 80, text: 'Checking docs first.', timed: true },
              ...sampleEntries().slice(0, 4),
              { kind: 'assistant', ts: T0 + 1600, endTs: T0 + 1800, text: 'Found the guide.' },
              { kind: 'turn-end', ts: T0 + 1800, stopReason: 'end_turn', elapsedMs: 1800 },
            ],
          },
          onRetry: () => undefined,
          onAttempt: () => undefined,
          place: 'drawer',
          runName: null,
          folder: '/work/mlx-node',
          agentLive: false,
          live: undefined,
          asks: [],
          needs: 0,
          marks: { allowed: 0, denied: 0 },
          opens: false,
          handlers: { onStop: () => undefined, onReview: () => undefined },
          messaging: {
            drafts: new Map(),
            pending: new Map(),
            onSend: async () => ({ kind: 'close' as const, clear: true }),
          },
          fieldTick: 0,
          titleTick: 0,
          onBack: () => undefined,
          onClose: () => undefined,
          onShowInThread: null,
          onShowMarks: null,
          onStep: () => undefined,
        }),
      ),
    );
    const stream = container.querySelector('[data-agent-stream]')!;
    // Initial prompt stays in PromptRow; ChatThread renders flush step rows, chat-variant assistant message, and TurnFooter.
    expect(stream.querySelector('[data-agent-prompt]')?.textContent).toContain('Research MLX');
    expect(stream.querySelector('[data-look="flush"]')).not.toBeNull();
    expect(stream.textContent).toContain(CHAT.thought);
    const answerMsg = stream.querySelector('article[data-role="assistant"][data-variant="chat"]');
    expect(answerMsg?.textContent).toContain('Found the guide.');
    expect(byRole(stream, 'button', CHAT.copyAnswer)).not.toBeNull();

    // Finished ToolCallGroup starts collapsed, matching ChatThread's UX, then expands to show formatted rows.
    const groupToggle = stream.querySelector('[data-tool-group] > div > button[aria-expanded]') as HTMLButtonElement;
    expect(groupToggle).not.toBeNull();
    expect(groupToggle.getAttribute('aria-expanded')).toBe('false');
    act(() => groupToggle.click());
    expect(groupToggle.getAttribute('aria-expanded')).toBe('true');

    const text = stream.textContent ?? '';
    expect(text).toContain(CHAT.searched);
    expect(text).toContain('"mlx node guide"');
    expect(text).toContain('src/app.ts');
    expect(text).not.toContain('/work/mlx-node/src/app.ts');
    expect(text).not.toContain('use_tool');
  });

  it('AgentView renders live WaitLine and Thinking timer from asOfMs, and hides spurious unfinished chrome', () => {
    const childRow: AgentRow = {
      childId: 'worker-2',
      label: 'worker-2',
      run: null,
      phase: null,
      attempts: ['worker-1', 'worker-2'],
      at: [0, 1],
      roster: null,
      rosterTs: null,
      continues: null,
      tokens: null,
      durationMs: 0,
      earlier: { turns: 0, toolCalls: 0, durationMs: 0 },
    };
    const renderView = (entries: TranscriptEntry[], live: boolean, asOfMs?: number): ReactElement =>
      createElement(
        MemoryRouter,
        null,
        createElement(AgentView, {
          row: childRow,
          attempt: 'worker-2',
          feed: {
            childId: 'worker-2',
            request: 1,
            status: 'ready',
            live,
            attempts: ['worker-1', 'worker-2'],
            entries,
            ...(asOfMs === undefined ? {} : { asOfMs }),
          },
          onRetry: () => undefined,
          onAttempt: () => undefined,
          place: 'column',
          runName: null,
          folder: '/work/mlx-node',
          agentLive: live,
          live: undefined,
          asks: [],
          needs: 0,
          marks: { allowed: 0, denied: 0 },
          opens: false,
          handlers: { onStop: () => undefined, onReview: () => undefined },
          messaging: {
            drafts: new Map(),
            pending: new Map(),
            onSend: async () => ({ kind: 'close' as const, clear: true }),
          },
          fieldTick: 0,
          titleTick: 0,
          onBack: () => undefined,
          onClose: () => undefined,
          onShowInThread: null,
          onShowMarks: null,
          onStep: () => undefined,
        }),
      );

    // 1. Live right after prompt (no rest entries yet) -> WaitLine shows Thinking…
    const container = mount(
      renderView([{ kind: 'user', ts: T0, text: 'Run checks', promptIndex: 0 }], true, T0 + 2_000),
    );
    const stream = container.querySelector('[data-agent-stream]')!;
    expect(stream.querySelector('[data-wait-line="think"]')?.textContent).toContain(CHAT.pendingThinking);

    // 2. Live thinking block with asOfMs -> shows live Thinking label and elapsed clock (0:05).
    rerender(
      renderView(
        [
          { kind: 'user', ts: T0, text: 'Run checks', promptIndex: 0 },
          { kind: 'thinking', ts: T0 + 1_000, text: 'Inspecting files' },
        ],
        true,
        T0 + 6_000,
      ),
    );
    expect(stream.textContent).toContain(CHAT.thinking);
    expect(stream.textContent).toContain('0:05');

    // 3. Completed subagent with copied entries (including a valid Gmail draft) and a follow-up user message
    //    without turn-end -> renders chat-variant messages and Copy answer, with NO spurious unfinished chrome
    //    and copied Gmail drafts rendered read-only (no infinite loop, no Send/Discard buttons).
    const copiedDraft: Extract<TranscriptEntry, { kind: 'tool' }> = {
      kind: 'tool',
      ts: T0 - 4_500,
      id: 'copied-draft-1',
      name: 'use_tool',
      title: 'mlx_gmail__gmail_draft',
      status: 'completed',
      input: JSON.stringify({
        variant: 'UseTool',
        tool_name: 'mlx_gmail__gmail_draft',
        tool_input: { to: 'alice@example.com', subject: 'Copied status', body: 'Already sent earlier.' },
      }),
      output: JSON.stringify({
        kind: 'draft',
        from: 'me@example.com',
        to: 'alice@example.com',
        subject: 'Copied status',
        body: 'Already sent earlier.',
      }),
      endTs: T0 - 4_400,
      copied: true,
    };
    expect(draftOf(copiedDraft)).not.toBeNull();
    rerender(
      renderView(
        [
          { kind: 'user', ts: T0 - 5_000, text: 'First try prompt', promptIndex: 0, copied: true },
          copiedDraft,
          { kind: 'assistant', ts: T0 - 4_000, text: 'First try answer', copied: true },
          { kind: 'user', ts: T0, text: 'Run checks', promptIndex: 0 },
          { kind: 'assistant', ts: T0 + 1_000, text: 'Part 1 done.' },
          { kind: 'user', ts: T0 + 2_000, text: 'Now check lint too', promptIndex: 1 },
          { kind: 'assistant', ts: T0 + 3_000, text: 'All checks passed.' },
        ],
        false,
        T0 + 3_000,
      ),
    );
    expect(stream.querySelector('[data-wait-line]')).toBeNull();
    expect(stream.querySelector('article[data-role="user"][data-variant="chat"]')?.textContent).toContain(
      'Now check lint too',
    );
    expect(stream.textContent).toContain('All checks passed.');
    expect(stream.textContent).not.toContain(CHAT.outcomes.unfinished);
    expect(byRole(stream, 'button', CHAT.sendAgain)).toBeNull();
    expect(byRole(stream, 'button', CHAT.copyAnswer)).not.toBeNull();

    // Opening "Copied from attempt 1" renders copied messages in ChatThread without spurious unfinished chrome.
    const copiedToggle = byRole(stream, 'button', fill(CHAT.agent.view.copied, { n: 1 })) as HTMLButtonElement;
    expect(copiedToggle).not.toBeNull();
    act(() => copiedToggle.click());
    expect(stream.textContent).toContain('First try prompt');
    expect(stream.textContent).toContain('First try answer');
    expect(stream.textContent).not.toContain(CHAT.outcomes.unfinished);
    // Copied Gmail drafts stay read-only and never render an interactive Send/Discard card under the retry attempt.
    expect(byRole(stream, 'button', GMAIL.send)).toBeNull();
    expect(byRole(stream, 'button', GMAIL.discard)).toBeNull();
  });

  it('Transcript (Sessions Detail) renders tool icons and group marks while keeping raw inspector names and inputs', () => {
    const entries: TranscriptEntry[] = [
      { kind: 'user', ts: T0, text: 'Inspect tools', promptIndex: 0 },
      {
        kind: 'tool',
        ts: T0 + 100,
        id: 's1',
        name: 'read_file',
        title: 'planner.rs',
        status: 'completed',
        input: '{"path":"planner.rs"}',
        endTs: T0 + 200,
      },
      {
        kind: 'tool',
        ts: T0 + 250,
        id: 's2',
        name: 'run_terminal_command',
        title: 'git diff',
        status: 'completed',
        input: '{"command":"git diff"}',
        endTs: T0 + 450,
      },
      {
        kind: 'tool',
        ts: T0 + 500,
        id: 's3',
        name: 'use_tool',
        title: 'mlx_web__web_search',
        status: 'completed',
        input: JSON.stringify({
          variant: 'UseTool',
          tool_name: 'mlx_web__web_search',
          tool_input: { query: 'rust' },
        }),
        output: searchOutput,
        endTs: T0 + 800,
      },
      {
        kind: 'tool',
        ts: T0 + 850,
        id: 's4',
        name: 'custom_tool',
        title: 'Custom action',
        status: 'completed',
        input: '{"a":1}',
        endTs: T0 + 950,
      },
      { kind: 'assistant', ts: T0 + 1000, text: 'Done.', endTs: T0 + 1100 },
      { kind: 'turn-end', ts: T0 + 1100, stopReason: 'end_turn', elapsedMs: 1100 },
    ];
    const container = mount(transcript({ entries, turns: [metric(T0)] }));

    // Raw inspector names stay intact in Sessions Detail.
    const text = container.textContent ?? '';
    expect(text).toContain('read_file');
    expect(text).toContain('run_terminal_command');
    expect(text).toContain('use_tool');
    expect(text).toContain('custom_tool');

    // Every ToolCall row renders its resolved icon.
    const rows = [...container.querySelectorAll('[data-tool-group] [data-icon]')];
    expect(rows).toHaveLength(4);
    expect(rows[0]!.querySelector('.lucide-file-text')).not.toBeNull();
    expect([...rows[1]!.querySelectorAll('svg path')].map((p) => p.getAttribute('d'))).toContain(BRAND_PATHS.git.d);
    expect([...rows[2]!.querySelectorAll('svg path')].map((p) => p.getAttribute('d'))).toContain(BRAND_PATHS.exa.d);
    expect(rows[3]!.querySelector('.lucide-wrench')).not.toBeNull();

    // ToolCallGroup header carries marks stack and total duration.
    const toggle = container.querySelector('[data-tool-group] > div > button[aria-expanded]')!;
    const togglePaths = [...toggle.querySelectorAll('svg path')].map((p) => p.getAttribute('d') ?? '');
    expect(toggle.querySelector('.lucide-file-text')).not.toBeNull();
    expect(togglePaths).toContain(BRAND_PATHS.git.d);
    expect(togglePaths).toContain(BRAND_PATHS.exa.d);
    expect(toggle.querySelector('.lucide-wrench')).not.toBeNull();
    expect(toggle.textContent).toContain('700 ms');

    // Expanding read_file still reveals raw JSON input.
    const readButton = [...container.querySelectorAll('button')].find((b) =>
      (b.getAttribute('aria-label') ?? '').startsWith('read_file'),
    ) as HTMLButtonElement;
    act(() => readButton.click());
    expect(container.textContent).toContain('{"path":"planner.rs"}');
  });

  it('Transcript (Sessions Detail) maps a monitor row to radar in the row and the group mark', () => {
    const entries: TranscriptEntry[] = [
      { kind: 'user', ts: T0, text: 'Watch WeChat', promptIndex: 0 },
      {
        kind: 'tool',
        ts: T0 + 100,
        id: 'm1',
        name: 'monitor',
        title: '[monitor] WeChat new messages (freq: 5s)',
        status: 'completed',
        input: JSON.stringify({ command: 'wsl -l -v', description: 'WeChat new messages' }),
        endTs: T0 + 200,
        task: { id: 'task-m1', kind: 'monitor', label: 'WeChat new messages' },
      },
      {
        kind: 'tool',
        ts: T0 + 250,
        id: 'g1',
        name: 'custom_tool',
        title: 'Custom action',
        status: 'completed',
        input: '{"a":1}',
        endTs: T0 + 350,
      },
      { kind: 'assistant', ts: T0 + 400, text: 'Watching.', endTs: T0 + 500 },
      { kind: 'turn-end', ts: T0 + 500, stopReason: 'end_turn', elapsedMs: 500 },
    ];
    const container = mount(transcript({ entries, turns: [metric(T0)] }));
    const rows = [...container.querySelectorAll('[data-tool-group] [data-icon]')];
    expect(rows).toHaveLength(2);
    expect(rows[0]!.querySelector('.lucide-radar')).not.toBeNull();
    expect(rows[0]!.querySelector('.lucide-wrench')).toBeNull();
    expect(rows[1]!.querySelector('.lucide-wrench')).not.toBeNull();
    const toggle = container.querySelector('[data-tool-group] > div > button[aria-expanded]')!;
    expect(toggle.querySelector('.lucide-radar')).not.toBeNull();
    expect(toggle.querySelector('.lucide-wrench')).not.toBeNull();
  });

  it('ended TranscriptStream marks interrupted web and Gmail calls as not finished, not active', () => {
    const entries: TranscriptEntry[] = [
      {
        kind: 'tool',
        ts: T0 + 100,
        id: 'w-cut',
        name: 'use_tool',
        title: 'mlx_web__web_search',
        status: 'in_progress',
        input: JSON.stringify({
          variant: 'UseTool',
          tool_name: 'mlx_web__web_search',
          tool_input: { query: 'interrupted search' },
        }),
      },
      {
        kind: 'tool',
        ts: T0 + 200,
        id: 'g-cut',
        name: 'use_tool',
        title: 'mlx_gmail__gmail_search',
        status: 'in_progress',
        input: JSON.stringify({
          variant: 'UseTool',
          tool_name: 'mlx_gmail__gmail_search',
          tool_input: { query: 'from:boss' },
        }),
      },
    ];
    const render = (live: boolean): ReactElement =>
      createElement(
        MemoryRouter,
        null,
        createElement(TranscriptStream, { sessionId: 'child-cut', entries, live, model: null }),
      );

    // Ended stream: neither row looks active; both render data-status="other" and "not finished".
    const container = mount(render(false));
    const rows = [...container.querySelectorAll('[data-tool-group] [data-icon]')];
    expect(rows).toHaveLength(2);
    for (const row of rows) {
      expect(row.getAttribute('data-status')).toBe('other');
      expect(row.textContent).toContain('not finished');
    }
    const text = container.textContent ?? '';
    expect(text).not.toContain(CHAT.searching);
    expect(text).not.toContain(GMAIL.searching);
    expect(container.querySelector('[data-status="running"]')).toBeNull();

    // Live stream: both rows render active running state with -ing labels.
    rerender(render(true));
    expect(container.querySelectorAll('[data-tool-group] [data-icon][data-status="running"]')).toHaveLength(2);
    const liveText = container.textContent ?? '';
    expect(liveText).toContain(CHAT.searching);
    expect(liveText).toContain(GMAIL.searching);
  });

  it('failed mlx_web__web_fetch with a plain MCP error string is expandable and shows the error output', () => {
    const rawError = 'MCP server mlx_web exited with code 1: ECONNRESET';
    const entries: TranscriptEntry[] = [
      {
        kind: 'tool',
        ts: T0 + 100,
        id: 'w-err',
        name: 'use_tool',
        title: 'mlx_web__web_fetch',
        status: 'failed',
        input: JSON.stringify({
          variant: 'UseTool',
          tool_name: 'mlx_web__web_fetch',
          tool_input: { url: 'https://down.example/spec' },
        }),
        output: rawError,
        endTs: T0 + 350,
      },
    ];
    const container = mount(
      createElement(
        MemoryRouter,
        null,
        createElement(TranscriptStream, { sessionId: 'child-err', entries, live: false, model: null }),
      ),
    );
    expect(container.textContent).toContain(CHAT.readFailed);
    expect(container.textContent).toContain('down.example');
    expect(container.textContent).toContain(CHAT.webErrors['provider-error']);
    expect(container.textContent).not.toContain(rawError);

    const toggle = container.querySelector('button[aria-expanded]') as HTMLButtonElement | null;
    expect(toggle).not.toBeNull();
    expect(toggle!.getAttribute('aria-expanded')).toBe('false');
    act(() => toggle!.click());
    expect(container.textContent).toContain(rawError);
  });

  it('completed gmail_draft in TranscriptStream renders draft title and expands to recipients and body', () => {
    const entries: TranscriptEntry[] = [
      {
        kind: 'tool',
        ts: T0 + 100,
        id: 'g-draft',
        name: 'use_tool',
        title: 'mlx_gmail__gmail_draft',
        status: 'completed',
        input: JSON.stringify({
          variant: 'UseTool',
          tool_name: 'mlx_gmail__gmail_draft',
          tool_input: {
            to: 'sam@example.com',
            cc: 'pat@example.com',
            subject: 'Re: Design review',
            body: 'Thursday afternoon works for me.',
            threadId: 'th-42',
          },
        }),
        output: formatDraftText('dana@example.com'),
        endTs: T0 + 320,
      },
    ];
    const container = mount(
      createElement(
        MemoryRouter,
        null,
        createElement(TranscriptStream, { sessionId: 'child-draft', entries, live: false, model: null }),
      ),
    );
    const collapsed = container.textContent ?? '';
    expect(collapsed).toContain(GMAIL.draftReply);
    expect(collapsed).not.toContain(GMAIL.drafting);
    expect(collapsed).toContain('Re: Design review');
    expect(collapsed).toContain('sam@example.com');
    expect(collapsed).not.toContain('Thursday afternoon works for me.');

    const toggle = container.querySelector('button[aria-expanded]') as HTMLButtonElement | null;
    expect(toggle).not.toBeNull();
    act(() => toggle!.click());
    const expanded = container.textContent ?? '';
    expect(expanded).toContain('dana@example.com');
    expect(expanded).toContain('sam@example.com');
    expect(expanded).toContain('pat@example.com');
    expect(expanded).toContain('Thursday afternoon works for me.');
  });

  it('clipped Gmail search keeps done status, shows raw output, and renders truncation notice', () => {
    // Incomplete GMAIL_SEARCH output clipped at transcript's 16 KB cap: parser rejects it (result === null).
    const clippedSearch = 'GMAIL_SEARCH results=20\nquery: invoice\n\n[1] thread=th1 id=m1\nfrom: Billing';
    const entries: TranscriptEntry[] = [
      {
        kind: 'tool',
        ts: T0 + 100,
        id: 'g-clip-search',
        name: 'use_tool',
        title: 'mlx_gmail__gmail_search',
        status: 'completed',
        input: JSON.stringify({
          variant: 'UseTool',
          tool_name: 'mlx_gmail__gmail_search',
          tool_input: { query: 'invoice' },
        }),
        output: clippedSearch,
        truncated: true,
        endTs: T0 + 250,
      },
    ];
    const container = mount(
      createElement(
        MemoryRouter,
        null,
        createElement(TranscriptStream, { sessionId: 'child-clip-s', entries, live: false, model: null }),
      ),
    );
    const row = container.querySelector('[data-icon]')!;
    expect(row.getAttribute('data-status')).toBe('done');
    expect(container.textContent).toContain(GMAIL.searched);
    expect(container.textContent).not.toContain(GMAIL.searchFailed);

    const toggle = container.querySelector('button[aria-expanded]') as HTMLButtonElement | null;
    expect(toggle).not.toBeNull();
    act(() => toggle!.click());
    expect(container.textContent).toContain('from: Billing');
    expect(container.textContent).toContain('Long fields are truncated for display.');
  });

  it('clipped Gmail thread that still parses shows the truncation notice when expanded', () => {
    const parsedThread = `${threadHead('th9', 'Q4 Budget', 1, 1, false)}\n\n${formatMessageBlock(
      {
        id: 'm1',
        from: 'Dana <dana@example.com>',
        to: 'me@example.com',
        cc: '',
        date: '2026-11-01 09:00',
        attachments: [],
        text: 'Summary of Q4 numbers.',
      },
      1,
      1,
    )}`;
    const entries: TranscriptEntry[] = [
      {
        kind: 'tool',
        ts: T0 + 100,
        id: 'g-clip-thread',
        name: 'use_tool',
        title: 'mlx_gmail__gmail_read',
        status: 'completed',
        input: JSON.stringify({
          variant: 'UseTool',
          tool_name: 'mlx_gmail__gmail_read',
          tool_input: { threadId: 'th9' },
        }),
        output: parsedThread,
        truncated: true,
        endTs: T0 + 280,
      },
    ];
    const container = mount(
      createElement(
        MemoryRouter,
        null,
        createElement(TranscriptStream, { sessionId: 'child-clip-t', entries, live: false, model: null }),
      ),
    );
    const row = container.querySelector('[data-icon]')!;
    expect(row.getAttribute('data-status')).toBe('done');
    expect(container.textContent).toContain(GMAIL.read);
    expect(container.textContent).toContain('Q4 Budget');

    const toggle = container.querySelector('button[aria-expanded]') as HTMLButtonElement | null;
    expect(toggle).not.toBeNull();
    act(() => toggle!.click());
    expect(container.textContent).toContain('Summary of Q4 numbers.');
    expect(container.textContent).toContain('Long fields are truncated for display.');
  });

  it('AgentView labels a child web call awaiting consent as Waiting for you, then Searching, then Searched', () => {
    const childRow: AgentRow = {
      childId: 'researcher-3',
      label: 'researcher-3',
      run: null,
      phase: null,
      attempts: ['researcher-3'],
      at: [0],
      roster: null,
      rosterTs: null,
      continues: null,
      tokens: null,
      durationMs: 0,
      earlier: { turns: 0, toolCalls: 0, durationMs: 0 },
    };
    const webEntry = (status: string, output?: string): TranscriptEntry => ({
      kind: 'tool',
      ts: T0 + 100,
      id: 'w-ask',
      name: 'use_tool',
      title: 'mlx_web__web_search',
      status,
      input: JSON.stringify({
        variant: 'UseTool',
        tool_name: 'mlx_web__web_search',
        tool_input: { query: 'consent check' },
      }),
      ...(output === undefined ? {} : { output, endTs: T0 + 500 }),
    });
    const viewOf = (entry: TranscriptEntry, asking: boolean, live: boolean): ReactElement =>
      createElement(
        MemoryRouter,
        null,
        createElement(AgentView, {
          row: childRow,
          attempt: 'researcher-3',
          feed: {
            childId: 'researcher-3',
            request: 1,
            status: 'ready',
            live,
            attempts: ['researcher-3'],
            entries: [{ kind: 'user', ts: T0, text: 'Look up docs', promptIndex: 0 }, entry],
          },
          onRetry: () => undefined,
          onAttempt: () => undefined,
          place: 'drawer',
          runName: null,
          folder: '/work/mlx-node',
          agentLive: live,
          live: undefined,
          asks: asking
            ? [
                {
                  id: 'ask-1',
                  child: 'researcher-3',
                  run: null,
                  label: 'researcher-3',
                  title: 'mlx_web__web_search',
                  access: 'mcp',
                  openedAt: T0 + 100,
                  toolCallId: 'w-ask',
                },
              ]
            : [],
          needs: 0,
          marks: { allowed: 0, denied: 0 },
          opens: false,
          handlers: { onStop: () => undefined, onReview: () => undefined },
          messaging: {
            drafts: new Map(),
            pending: new Map(),
            onSend: async () => ({ kind: 'close' as const, clear: true }),
          },
          fieldTick: 0,
          titleTick: 0,
          onBack: () => undefined,
          onClose: () => undefined,
          onShowInThread: null,
          onShowMarks: null,
          onStep: () => undefined,
        }),
      );

    // 1. Open permission ask -> "Waiting for you" with pending status.
    const container = mount(viewOf(webEntry('in_progress'), true, true));
    const stream = container.querySelector('[data-agent-stream]')!;
    expect(stream.querySelector('[data-icon]')?.getAttribute('data-status')).toBe('pending');
    expect(stream.textContent).toContain(CHAT.webWaiting);
    expect(stream.textContent).not.toContain(CHAT.searching);

    // 2. Ask settled while call still runs -> "Searching" with running status.
    rerender(viewOf(webEntry('in_progress'), false, true));
    expect(stream.querySelector('[data-icon]')?.getAttribute('data-status')).toBe('running');
    expect(stream.textContent).toContain(CHAT.searching);
    expect(stream.textContent).not.toContain(CHAT.webWaiting);

    // 3. Call completes -> "Searched" with done status.
    rerender(viewOf(webEntry('completed', searchOutput), false, false));
    expect(stream.querySelector('[data-icon]')?.getAttribute('data-status')).toBe('done');
    expect(stream.textContent).toContain(CHAT.searched);
  });

  it('reopens a collapsed ToolCallGroup in TranscriptStream when a new asking call arrives', () => {
    const entries: TranscriptEntry[] = [
      {
        kind: 'tool',
        ts: T0 + 100,
        id: 't1',
        name: 'read_file',
        title: '/work/mlx-node/src/app.ts',
        status: 'completed',
        input: JSON.stringify({ path: '/work/mlx-node/src/app.ts' }),
        output: 'export const x = 1;',
        endTs: T0 + 200,
      },
      {
        kind: 'tool',
        ts: T0 + 250,
        id: 't2',
        name: 'use_tool',
        title: 'mlx_web__web_search',
        status: 'in_progress',
        input: JSON.stringify({
          variant: 'UseTool',
          tool_name: 'mlx_web__web_search',
          tool_input: { query: 'later consent' },
        }),
      },
    ];
    const render = (askingCalls?: ReadonlySet<string>): ReactElement =>
      createElement(
        MemoryRouter,
        null,
        createElement(TranscriptStream, {
          sessionId: 'child-reopen',
          entries,
          live: true,
          model: null,
          folder: '/work/mlx-node',
          askingCalls,
        }),
      );

    const container = mount(render());
    const toggle = container.querySelector('[data-tool-group] > div > button[aria-expanded]') as HTMLButtonElement;
    expect(toggle.getAttribute('aria-expanded')).toBe('true');

    // Collapse the group manually.
    act(() => toggle.click());
    expect(toggle.getAttribute('aria-expanded')).toBe('false');
    expect(container.textContent).not.toContain('later consent');

    // A permission request opens for t2 -> the group reopens and shows "Waiting for you".
    rerender(render(new Set(['t2'])));
    expect(toggle.getAttribute('aria-expanded')).toBe('true');
    expect(container.textContent).toContain(CHAT.webWaiting);
    expect(container.textContent).toContain('"later consent"');
  });

  it('generic MCP tool calls in TranscriptStream render entry.pictures with detail, strip, input, and output', async () => {
    const entries: TranscriptEntry[] = [
      {
        kind: 'tool',
        ts: T0 + 100,
        id: 'mcp-img-1',
        name: 'use_tool',
        title: 'browser__screenshot',
        status: 'completed',
        input: JSON.stringify({
          variant: 'UseTool',
          tool_name: 'browser__screenshot',
          tool_input: { selector: '#chart' },
        }),
        output: 'Captured #chart.',
        pictures: [{ n: 0, mediaType: 'image/png', bytes: 2048 }],
        endTs: T0 + 350,
      },
    ];
    const container = mount(
      createElement(
        MemoryRouter,
        null,
        createElement(TranscriptStream, { sessionId: 'child-mcp-pic', entries, live: false, model: null }),
      ),
    );
    expect(container.textContent).toContain(CHAT.pictures.one);
    const toggle = container.querySelector('button[aria-expanded]') as HTMLButtonElement | null;
    expect(toggle).not.toBeNull();
    act(() => toggle!.click());
    expect(container.querySelector(`ul[aria-label="${CHAT.pictures.label}"]`)).not.toBeNull();
    expect(container.textContent).toContain('browser__screenshot');
    expect(container.textContent).toContain('Captured #chart.');
    // The picture read ends (no API: gone) inside an `act`, not after the test.
    await flush();
  });

  it('hook-blocked Gmail tool calls in TranscriptStream show Blocked by hook and expand to the block reason', () => {
    const entries: TranscriptEntry[] = [
      {
        kind: 'tool',
        ts: T0 + 100,
        id: 'gmail-blocked-1',
        name: 'use_tool',
        title: 'mlx_gmail__gmail_search',
        status: 'failed',
        input: JSON.stringify({
          variant: 'UseTool',
          tool_name: 'mlx_gmail__gmail_search',
          tool_input: { query: 'from:finance' },
        }),
        blocked: 'mail-guard hook blocked access to finance mail',
        endTs: T0 + 150,
      },
    ];
    const container = mount(
      createElement(
        MemoryRouter,
        null,
        createElement(TranscriptStream, { sessionId: 'child-gmail-blocked', entries, live: false, model: null }),
      ),
    );
    expect(container.textContent).toContain(CHAT.hook.blockedWord);
    expect(container.textContent).toContain(CHAT.hook.blockedBy);
    const toggle = container.querySelector('button[aria-expanded]') as HTMLButtonElement | null;
    expect(toggle).not.toBeNull();
    act(() => toggle!.click());
    const reason = container.querySelector('[data-blocked]');
    expect(reason?.textContent).toBe('mail-guard hook blocked access to finance mail');
  });

  it('truncated web tool calls in TranscriptStream show the truncation notice when expanded', () => {
    const entries: TranscriptEntry[] = [
      {
        kind: 'tool',
        ts: T0 + 100,
        id: 'web-trunc-1',
        name: 'use_tool',
        title: 'mlx_web__web_fetch',
        status: 'completed',
        input: JSON.stringify({
          variant: 'UseTool',
          tool_name: 'mlx_web__web_fetch',
          tool_input: { url: 'https://example.com/long-doc' },
        }),
        output: 'Raw clipped web output...',
        truncated: true,
        endTs: T0 + 300,
      },
    ];
    const container = mount(
      createElement(
        MemoryRouter,
        null,
        createElement(TranscriptStream, { sessionId: 'child-web-trunc', entries, live: false, model: null }),
      ),
    );
    const toggle = container.querySelector('button[aria-expanded]') as HTMLButtonElement | null;
    expect(toggle).not.toBeNull();
    act(() => toggle!.click());
    expect(container.textContent).toContain('Long fields are truncated for display.');
  });

  it('TranscriptStream formats mlx_logins rows with Book/KeyRound marks and Transcript keeps raw names with login icons', () => {
    const loginId = 'pb_0000c10d';
    const entries: TranscriptEntry[] = [
      { kind: 'user', ts: T0, text: 'Sign in', promptIndex: 0 },
      {
        kind: 'tool',
        ts: T0 + 100,
        id: 'log-list',
        name: LIST_LOGINS_TOOL,
        title: LIST_LOGINS_TOOL,
        status: 'completed',
        input: JSON.stringify({ site: 'console.example.com' }),
        output: formatListText([{ id: loginId, title: 'Example Cloud', username: 'alex@example.com' }]),
        endTs: T0 + 200,
      },
      {
        kind: 'tool',
        ts: T0 + 300,
        id: 'log-fill',
        name: 'use_tool',
        title: FILL_LOGIN_TOOL,
        status: 'completed',
        input: JSON.stringify({
          variant: 'UseTool',
          tool_name: FILL_LOGIN_TOOL,
          tool_input: { id: loginId, reason: 'invoice' },
        }),
        output: formatFillText({
          ok: true,
          filled: ['username', 'password'],
          site: 'console.example.com',
          title: 'Example Cloud',
        }),
        endTs: T0 + 1_300,
      },
      {
        kind: 'tool',
        ts: T0 + 4_000,
        id: 'log-otp',
        name: 'use_tool',
        title: FILL_LOGIN_TOOL,
        status: 'completed',
        input: JSON.stringify({
          variant: 'UseTool',
          tool_name: FILL_LOGIN_TOOL,
          tool_input: { id: loginId, reason: 'otp' },
        }),
        output: formatFillText({
          ok: true,
          filled: ['one-time code'],
          site: 'console.example.com',
          title: 'Example Cloud',
        }),
        endTs: T0 + 5_300,
      },
      { kind: 'assistant', ts: T0 + 6_000, text: 'Signed in.', endTs: T0 + 6_200 },
      { kind: 'turn-end', ts: T0 + 6_300, stopReason: 'end_turn', elapsedMs: 6_300 },
    ];

    // TranscriptStream (AgentView) formats LoginRow, merges OTP into fill, and shows Book/KeyRound marks.
    const streamContainer = mount(
      createElement(
        MemoryRouter,
        null,
        createElement(TranscriptStream, { sessionId: 'child-logins', entries, live: false, model: null }),
      ),
    );
    const streamToggle = streamContainer.querySelector('[data-tool-group] > div > button[aria-expanded]')!;
    expect(streamToggle.querySelector('.lucide-book')).not.toBeNull();
    expect(streamToggle.querySelector('.lucide-key-round')).not.toBeNull();
    expect(streamToggle.querySelector('.lucide-wrench')).toBeNull();
    expect(streamContainer.querySelectorAll('[data-tool-group] [data-icon]')).toHaveLength(2);
    expect(streamContainer.textContent).toContain(fill(CHAT.login.foundOne, { site: 'console.example.com' }));
    expect(streamContainer.textContent).toContain(
      `${fill(CHAT.login.signedIn, { site: 'console.example.com', title: 'Example Cloud' })}${fill(CHAT.login.codeLater, { s: 4 })}`,
    );
    expect(streamContainer.textContent).not.toContain('use_tool');

    // Transcript (Sessions Detail) keeps raw tool names and all 3 entries, with Book/KeyRound icons.
    rerender(transcript({ entries, turns: [metric(T0)] }));
    const rawRows = [...streamContainer.querySelectorAll('[data-tool-group] [data-icon]')];
    expect(rawRows).toHaveLength(3);
    expect(rawRows[0]!.querySelector('.lucide-book')).not.toBeNull();
    expect(rawRows[1]!.querySelector('.lucide-key-round')).not.toBeNull();
    expect(rawRows[2]!.querySelector('.lucide-key-round')).not.toBeNull();
    expect(streamContainer.textContent).toContain(LIST_LOGINS_TOOL);
    expect(streamContainer.textContent).toContain('use_tool');
  });

  it('keeps web and browser denial notes visible in Sessions Transcript (formattedTools=false) while hiding them in TranscriptStream', () => {
    const browserDenied = fill(BROWSER.deniedNote.act, { host: 'shop.example' });
    const entries: TranscriptEntry[] = [
      { kind: 'user', ts: T0, text: 'Open the site', promptIndex: 1 },
      {
        kind: 'tool',
        ts: T0 + 100,
        id: 'b-deny',
        name: 'use_tool',
        title: 'mlx_browser__browser_click',
        status: 'failed',
        input: JSON.stringify({
          variant: 'UseTool',
          tool_name: 'mlx_browser__browser_click',
          tool_input: { ref: 'e2' },
        }),
        endTs: T0 + 200,
      },
      { kind: 'user', ts: T0 + 210, text: browserDenied, promptIndex: null, note: true },
      { kind: 'user', ts: T0 + 220, text: GMAIL.webDeniedNotes[0], promptIndex: null, note: true },
      { kind: 'assistant', ts: T0 + 300, text: 'Stopped.', endTs: T0 + 400 },
      { kind: 'turn-end', ts: T0 + 450, stopReason: 'end_turn', elapsedMs: 450 },
    ];
    // Transcript (Sessions Detail, formattedTools=false) must NOT swallow denial notes.
    const container = mount(transcript({ entries, turns: [metric(T0)] }));
    expect(container.textContent).toContain(browserDenied);
    expect(container.textContent).toContain(GMAIL.webDeniedNotes[0]);

    // TranscriptStream (formattedTools=true) hides denial notes because formatted rows show notAllowed.
    rerender(
      createElement(
        MemoryRouter,
        null,
        createElement(TranscriptStream, { sessionId: 'child-deny', entries, live: false, model: null }),
      ),
    );
    expect(container.textContent).toContain(CHAT.notAllowed);
    expect(container.textContent).not.toContain(browserDenied);
    expect(container.textContent).not.toContain(GMAIL.webDeniedNotes[0]);
  });

  it('threads parent conversationId through AgentView so AgentTabChip opens the parent agent tab in Peek', () => {
    const TICKET = 'dddddddddddddddddddddddddddddddd';
    try {
      applyAgentTabMessage({ type: 'open', ticket: TICKET, conv: 'parent-conv', mode: 'work' });
      const agentTab = webPaneSnapshot().tabs.find((t) => t.kind === 'agent')!;
      reportTab(agentTab.id, { url: 'https://docs.example.com/guide', title: 'Guide', status: 'loaded' });
      const row: AgentRow = {
        childId: 'helper-1',
        label: 'helper-1',
        run: null,
        phase: null,
        attempts: ['helper-1'],
        at: [0],
        roster: null,
        rosterTs: null,
        continues: null,
        tokens: null,
        durationMs: 0,
        earlier: { turns: 0, toolCalls: 0, durationMs: 0 },
      };
      const openOutput = formatBrowserPageText({
        did: { kind: 'opened', url: 'https://docs.example.com/guide' },
        changed: [{ kind: 'new-page' }],
        url: 'https://docs.example.com/guide',
        title: 'Guide',
        loading: false,
        part: { kind: 'none' },
        lines: [],
      });
      const container = mount(
        createElement(
          MemoryRouter,
          null,
          createElement(AgentView, {
            conversationId: 'parent-conv',
            row,
            attempt: 'helper-1',
            feed: {
              childId: 'helper-1',
              request: 1,
              status: 'ready',
              live: false,
              attempts: ['helper-1'],
              entries: [
                { kind: 'user', ts: T0, text: 'Check the page', promptIndex: 0 },
                {
                  kind: 'tool',
                  ts: T0 + 100,
                  endTs: T0 + 300,
                  id: 'b-open',
                  name: 'use_tool',
                  title: 'mlx_browser__browser_open',
                  status: 'completed',
                  input: JSON.stringify({
                    variant: 'UseTool',
                    tool_name: 'mlx_browser__browser_open',
                    tool_input: { url: 'https://docs.example.com/guide' },
                  }),
                  output: openOutput,
                },
                { kind: 'assistant', ts: T0 + 400, endTs: T0 + 500, text: 'Checked.' },
                { kind: 'turn-end', ts: T0 + 500, stopReason: 'end_turn', elapsedMs: 500 },
              ],
            },
            onRetry: () => undefined,
            onAttempt: () => undefined,
            place: 'drawer',
            runName: null,
            folder: '/work/mlx-node',
            agentLive: false,
            live: undefined,
            asks: [],
            needs: 0,
            marks: { allowed: 0, denied: 0 },
            opens: false,
            handlers: { onStop: () => undefined, onReview: () => undefined },
            messaging: {
              drafts: new Map(),
              pending: new Map(),
              onSend: async () => ({ kind: 'close' as const, clear: true }),
            },
            fieldTick: 0,
            titleTick: 0,
            onBack: () => undefined,
            onClose: () => undefined,
            onShowInThread: null,
            onShowMarks: null,
            onStep: () => undefined,
          }),
        ),
      );
      const chip = byRole(container, 'button', fill(BROWSER.showInPeek, { host: 'docs.example.com' }));
      expect(chip).not.toBeNull();
      expect(webPaneSnapshot().shown).toBe(false);
      act(() => chip!.click());
      expect(webPaneSnapshot().shown).toBe(true);
      expect(webPaneSnapshot().active).toBe(agentTab.id);
    } finally {
      act(() => dropAgentTabs());
    }
  });

  it('BrowserRow shows quietRemote, snapshot/read find & offset, scroll direction, and non-quiet error fallbacks', () => {
    const remoteErr = formatBrowserErrorText('no-window', 'the window shows another computer');
    const closedErr = formatBrowserErrorText('no-window');
    const makeTool = (toolName: string, toolInput: unknown, output: string, status = 'completed') => {
      const entry: Extract<TranscriptEntry, { kind: 'tool' }> = {
        kind: 'tool',
        ts: T0,
        endTs: T0 + 100,
        id: toolName,
        name: 'use_tool',
        title: `mlx_browser__${toolName}`,
        status,
        input: JSON.stringify({ variant: 'UseTool', tool_name: `mlx_browser__${toolName}`, tool_input: toolInput }),
        output,
      };
      return { entry, browser: browserCallOf(entry)! };
    };

    expect(
      quietText(makeTool('browser_open', { url: 'https://example.com' }, remoteErr, 'failed').browser.result),
    ).toBe(BROWSER.quietRemote);
    expect(
      quietText(makeTool('browser_open', { url: 'https://example.com' }, closedErr, 'failed').browser.result),
    ).toBe(BROWSER.quiet['no-window']);

    const snap = makeTool(
      'browser_snapshot',
      { find: 'pricing', offset: 20 },
      formatBrowserPageText({
        did: { kind: 'listed' },
        changed: [],
        url: 'https://example.com/',
        title: 'Pricing',
        loading: false,
        part: { kind: 'find', words: 'pricing', matches: 1, shown: 1 },
        lines: [],
      }),
    );
    expect(browserDetail(snap.browser)).toBe('find "pricing" · offset 20');

    const read = makeTool(
      'browser_read',
      { find: 'install', offset: 12000 },
      formatBrowserReadText({
        url: 'https://example.com/',
        title: 'Docs',
        part: { kind: 'chars', start: 12000, end: 12500, total: 12500, cut: false },
        body: 'Run install.',
      }),
    );
    expect(browserDetail(read.browser)).toBe('find "install" · offset 12,000');

    const scroll = makeTool(
      'browser_scroll',
      { direction: 'up' },
      formatBrowserPageText({
        did: { kind: 'scrolled', direction: 'up' },
        changed: [],
        url: 'https://example.com/',
        title: 'Docs',
        loading: false,
        part: { kind: 'none' },
        lines: [],
      }),
    );
    expect(browserDetail(scroll.browser)).toBe('up');

    // Every non-quiet error code produces non-empty fallback text when reason is null.
    for (const code of BROWSER_ERROR_CODES) {
      const err = makeTool('browser_click', { ref: 'e1' }, formatBrowserErrorText(code), 'failed');
      if (quietText(err.browser.result) !== null) continue;
      const result = err.browser.result!;
      expect(result.kind).toBe('error');
      if (result.kind === 'error') expect(browserErrorDetail(result).length).toBeGreaterThan(0);
    }

    // Rendered BrowserRow displays non-quiet error fallback when reason is null.
    const timeoutCall = makeTool('browser_click', { ref: 'e1' }, formatBrowserErrorText('timeout'), 'failed');
    const container = mount(
      createElement(
        MemoryRouter,
        null,
        createElement(BrowserRow, {
          entry: timeoutCall.entry,
          browser: timeoutCall.browser,
          live: false,
          refusal: null,
          notAllowed: false,
          asking: false,
          temp: null,
          last: false,
        }),
      ),
    );
    expect(container.textContent).toContain(BROWSER.errors.timeout);
  });
});
