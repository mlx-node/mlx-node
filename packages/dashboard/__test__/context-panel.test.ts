/**
 * @vitest-environment happy-dom
 */

import { act, createElement, useState, type ReactElement } from 'react';
import { afterEach, describe, expect, it } from 'vite-plus/test';

import { Composer, type ComposerProps } from '../ui/src/components/arc-x/composer/composer.js';
import { limitRows } from '../ui/src/components/arc-x/context-panel/auto-compact-field.js';
import { ContextWindow, type ContextWindowProps } from '../ui/src/components/arc-x/context-panel/context-window.js';
import { CHAT, fill } from '../ui/src/lib/chat-strings.js';
import type { ContextParts } from '../ui/src/lib/chat-types.js';
import { formatClock } from '../ui/src/lib/format.js';
import type { SessionUsage } from '../ui/src/lib/session-usage.js';
import type { TranscriptEntry } from '../ui/src/lib/types.js';
import { contextFacts } from '../ui/src/pages/chat/use-context-panel.js';
import { mount, unmountAll } from './helpers/mount.js';
import { byRole, waitFor } from './render.js';

afterEach(unmountAll);

const PARTS: ContextParts = {
  systemTokens: 4_000,
  toolCount: 42,
  toolTokens: 10_000,
  autoCompactPercent: 85,
  files: null,
  summaryTokens: null,
  kinds: null,
  counts: null,
  exact: false,
};

const USAGE: SessionUsage = {
  turns: 14,
  modelCalls: 87,
  readTokens: 2_100_000,
  cachedTokens: 1_800_000,
  writtenTokens: 46_000,
  elapsedMs: 760_000,
};

function props(): ContextWindowProps {
  return {
    used: 160_000,
    window: 262_144,
    parts: PARTS,
    model: 'qwen3.6-27b',
    usedApprox: false,
    usage: USAGE,
    compact: { off: null, onCompact: () => undefined },
  };
}

describe('the Context panel from the composer', () => {
  function Host(extra: {
    context?: ComposerProps['context'];
    blocked?: string;
    value?: string;
    open?: boolean;
  }): ReactElement {
    const [open, setOpen] = useState(extra.open === true);
    return createElement(Composer, {
      value: extra.value ?? '',
      onValueChange: () => undefined,
      placeholder: 'Ask anything',
      phase: 'idle',
      onSend: () => undefined,
      onStop: () => undefined,
      tools: createElement('span', null, 'TOOLS'),
      blocked: extra.blocked,
      context: extra.context,
      contextPanel: {
        open,
        onOpenChange: setOpen,
        content: createElement(ContextWindow, props()),
      },
    });
  }
  const dialog = (): HTMLElement | null => byRole(document.body, 'dialog', CHAT.history.context);

  it('the ring is the button: it opens the panel upward, says so, and a second press closes it', async () => {
    const container = mount(createElement(Host, { context: { used: 160_000, window: 262_144 } }));
    const ring = byRole(container, 'button', 'Context: 156K of 256K tokens (61%)')!;
    expect(ring.getAttribute('aria-haspopup')).toBe('dialog');
    expect(ring.getAttribute('aria-expanded')).toBe('false');
    act(() => ring.click());
    await waitFor(() => dialog() !== null);
    expect(ring.getAttribute('aria-expanded')).toBe('true');
    expect(dialog()!.getAttribute('data-side')).toBe('top');
    expect(dialog()!.textContent).toContain(CHAT.history.usage);
    // A press is two events with a render between: the pointer down must not close it before the click toggles.
    act(() => {
      ring.dispatchEvent(new PointerEvent('pointerdown', { bubbles: true }));
    });
    await new Promise((resolve) => setTimeout(resolve, 0));
    act(() => ring.click());
    await waitFor(() => ring.getAttribute('aria-expanded') === 'false');
    await waitFor(() => dialog() === null);
    await new Promise((resolve) => setTimeout(resolve, 20));
    expect(dialog()).toBeNull();
  });

  it('Esc closes it and focus goes back to the ring', async () => {
    const container = mount(createElement(Host, { context: { used: 160_000, window: 262_144 } }));
    const ring = byRole(container, 'button', 'Context: 156K of 256K tokens (61%)')!;
    act(() => ring.click());
    await waitFor(() => dialog() !== null);
    act(() => {
      dialog()!.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true }));
    });
    await waitFor(() => dialog() === null);
    expect(ring.getAttribute('aria-expanded')).toBe('false');
    await waitFor(() => document.activeElement === ring);
  });

  it('opened another way while a reason hides the ring: it hangs from the tools row and Esc gives focus to the box', async () => {
    const container = mount(
      createElement(Host, {
        context: { used: 160_000, window: 262_144 },
        value: 'x',
        blocked: 'Engine stopped',
        open: true,
      }),
    );
    expect(byRole(container, 'button', 'Context: 156K of 256K tokens (61%)')).toBeNull();
    await waitFor(() => dialog() !== null);
    act(() => {
      dialog()!.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true, cancelable: true }));
    });
    await waitFor(() => dialog() === null);
    await waitFor(() => document.activeElement === container.querySelector('textarea'));
  });
});

describe('ContextWindow: model-switch compaction status and tip', () => {
  it('shows the model-switch label and explanation while compacting for a model switch', () => {
    const container = mount(
      createElement(ContextWindow, {
        ...props(),
        used: 2_600,
        compaction: { phase: 'running', detail: null, reason: 'model-switch' },
      }),
    );
    expect(container.textContent).toContain(CHAT.compactingModelSwitch);
    expect(container.textContent).toContain(CHAT.compactingModelSwitchHelp);
    expect(container.textContent).not.toContain(CHAT.compacting);
  });

  it('keeps the plain label without the model-switch explanation during regular compaction', () => {
    const container = mount(
      createElement(ContextWindow, {
        ...props(),
        compaction: { phase: 'running', detail: null },
      }),
    );
    expect(container.textContent).toContain(CHAT.compacting);
    expect(container.textContent).not.toContain(CHAT.compactingModelSwitchHelp);
  });

  it('shows model switch before summary on lastCompaction and wraps with a focusable tooltip trigger', () => {
    const ts = Date.now();
    const container = mount(
      createElement(ContextWindow, {
        ...props(),
        used: 2_600,
        lastCompaction: { ts, before: 2_600, after: 1_200, summary: 600, reason: 'model-switch' },
      }),
    );
    const time = formatClock(ts);
    const base = fill(CHAT.history.contextLastAt, { time, before: '~2.5K', after: '~1.2K' });
    const withReason = fill(CHAT.history.contextLastModelSwitch, { line: base });
    const expected = fill(CHAT.history.contextLastSummary, { line: withReason, n: '~600' });
    const trigger = container.querySelector<HTMLElement>('span[tabindex="0"]');
    expect(trigger).not.toBeNull();
    expect(trigger!.getAttribute('aria-hidden')).toBeNull();
    expect(trigger!.querySelector('[aria-hidden="true"]')?.textContent).toBe(expected);
  });

  it('omits model switch and tooltip trigger on a regular lastCompaction', () => {
    const ts = Date.now();
    const container = mount(
      createElement(ContextWindow, {
        ...props(),
        used: 2_600,
        lastCompaction: { ts, before: 222_822, after: 31_204 },
      }),
    );
    expect(container.textContent).not.toContain('model switch');
    expect(container.querySelector('span[tabindex="0"]')).toBeNull();
  });

  it('contextFacts carries reason from the newest completed compaction', () => {
    const switched: TranscriptEntry[] = [
      {
        kind: 'compaction',
        ts: 1000,
        outcome: 'done',
        tokensBefore: 2_600,
        tokensAfter: 1_200,
        reason: 'model-switch',
      },
    ];
    expect(contextFacts(switched, []).last).toEqual({
      ts: 1000,
      before: 2_600,
      after: 1_200,
      summary: undefined,
      reason: 'model-switch',
    });
    const regular: TranscriptEntry[] = [
      { kind: 'compaction', ts: 2000, outcome: 'done', tokensBefore: 222_822, tokensAfter: 31_204 },
    ];
    expect(contextFacts(regular, []).last).toEqual({
      ts: 2000,
      before: 222_822,
      after: 31_204,
      summary: undefined,
    });
    expect('reason' in contextFacts(regular, []).last!).toBe(false);
  });
});

describe('the rows of the auto-compact limit', () => {
  const K = 1024;
  const labels = (saved: number | null, window: number, used: number | null = 0): string[] =>
    limitRows(saved, window, used).map((row) => `${row.label}${row.disabled === true ? ' off' : ''}`);

  it('are Auto and the limits under the line where Auto compacts', () => {
    expect(labels(null, 1024 * K)).toEqual(['Auto', '500K', '400K', '300K', '200K', '150K', '100K', '50K']);
    expect(labels(null, 256 * K)).toEqual(['Auto', '200K', '150K', '100K', '50K']);
    expect(labels(null, 128 * K)).toEqual(['Auto', '100K', '50K']);
    expect(labels(null, 16 * K)).toEqual(['Auto']);
    expect(limitRows(null, 256 * K, 0)[0]!.end).toBe('218K');
  });

  it('are off when the context is past them, but never Auto or the saved one', () => {
    expect(labels(null, 256 * K, 120 * K)).toEqual(['Auto', '200K', '150K', '100K off', '50K off']);
    expect(labels(100 * K, 256 * K, 240 * K)).toEqual(['Auto', '200K off', '150K off', '100K', '50K off']);
    expect(limitRows(null, 256 * K, 120 * K)[3]!.end).toBe(CHAT.history.contextLimitNow);
  });

  it('keep a saved limit that does nothing for this model, and say so', () => {
    const rows = limitRows(500 * K, 256 * K, 0);
    expect(rows.map((row) => row.label)).toEqual(['Auto', '500K', '200K', '150K', '100K', '50K']);
    expect(rows[1]!.end).toBe(CHAT.history.contextLimitOver);
  });
});
