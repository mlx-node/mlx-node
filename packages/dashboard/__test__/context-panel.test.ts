/**
 * @vitest-environment happy-dom
 */

import { act, createElement, useState, type ReactElement } from 'react';
import { afterEach, describe, expect, it } from 'vite-plus/test';

import { Composer, type ComposerProps } from '../ui/src/components/arc-x/composer/composer.js';
import { ContextWindow, type ContextWindowProps } from '../ui/src/components/arc-x/context-panel/context-window.js';
import { CHAT } from '../ui/src/lib/chat-strings.js';
import type { ContextParts } from '../ui/src/lib/chat-types.js';
import type { SessionUsage } from '../ui/src/lib/session-usage.js';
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
