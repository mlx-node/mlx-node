/**
 * @vitest-environment happy-dom
 */

import { act, createElement } from 'react';
import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import { SETTINGS } from '../ui/src/lib/settings-strings.js';
import {
  resetStatusIconForTest,
  setStatusIcon,
  STATUS_ICON_GET_MESSAGE,
  STATUS_ICON_MESSAGE,
  STATUS_ICON_SET_MESSAGE,
} from '../ui/src/lib/status-icon.js';
import { AppearanceTab } from '../ui/src/pages/settings/appearance.js';
import { flush, mount, unmountAll } from './helpers/mount.js';

interface PostedMessage {
  type?: unknown;
  requestId?: unknown;
  show?: unknown;
}

function mockDesktopWebView(available: boolean): void {
  vi.spyOn(customElements, 'get').mockImplementation((name: string) =>
    available && name === 'webview' ? (HTMLElement as unknown as CustomElementConstructor) : undefined,
  );
}

function capturePostedMessages(): PostedMessage[] {
  const posted: PostedMessage[] = [];
  vi.spyOn(window, 'postMessage').mockImplementation((message: unknown) => {
    if (typeof message === 'object' && message !== null) posted.push(message as PostedMessage);
  });
  return posted;
}

function deliverReply(data: unknown, source: MessageEventSource | null = window): void {
  act(() => {
    window.dispatchEvent(new MessageEvent('message', { data, source }));
  });
}

function statusIconSection(container: HTMLElement): HTMLElement | null {
  for (const heading of container.querySelectorAll('h2, h3')) {
    if (heading.textContent === SETTINGS.statusIcon.title) {
      return heading.closest('section');
    }
  }
  return null;
}

afterEach(() => {
  unmountAll();
  resetStatusIconForTest();
  vi.restoreAllMocks();
});

describe('StatusIconSection in AppearanceTab', () => {
  it('is hidden outside the desktop app and sends no status icon messages', async () => {
    mockDesktopWebView(false);
    const posted = capturePostedMessages();

    const container = mount(createElement(AppearanceTab));
    await flush();
    expect(statusIconSection(container)).toBeNull();
    setStatusIcon(false);
    expect(posted.filter((m) => m.type === STATUS_ICON_GET_MESSAGE)).toHaveLength(0);
    expect(posted.filter((m) => m.type === STATUS_ICON_SET_MESSAGE)).toHaveLength(0);
  });

  it('requests status icon state, updates switch on reply, ignores stale replies, and toggles cleanly', async () => {
    mockDesktopWebView(true);
    const posted = capturePostedMessages();

    const container = mount(createElement(AppearanceTab));
    await flush();
    const section = statusIconSection(container);
    expect(section).not.toBeNull();

    const toggle = section!.querySelector<HTMLButtonElement>('button[role="switch"]')!;
    expect(toggle).not.toBeNull();
    // Loading state before MAIN responds: disabled, unchecked, placeholder shown.
    expect(toggle.disabled).toBe(true);
    expect(toggle.getAttribute('aria-checked')).toBe('false');
    expect(section!.querySelector('[data-placeholder]')).not.toBeNull();

    const getMessages = posted.filter((m) => m.type === STATUS_ICON_GET_MESSAGE);
    expect(getMessages).toHaveLength(1);
    const getId = getMessages[0]!.requestId;
    expect(typeof getId).toBe('string');

    // Stale requestId, wrong source, or non-boolean show are ignored.
    deliverReply({ type: STATUS_ICON_MESSAGE, requestId: 'stale-id', show: true });
    deliverReply({ type: STATUS_ICON_MESSAGE, requestId: getId, show: true }, null);
    deliverReply({ type: STATUS_ICON_MESSAGE, requestId: getId, show: 'yes' });
    expect(toggle.disabled).toBe(true);

    // Matching reply enables the switch and shows the "on" description.
    deliverReply({ type: STATUS_ICON_MESSAGE, requestId: getId, show: true });
    expect(toggle.disabled).toBe(false);
    expect(toggle.getAttribute('aria-checked')).toBe('true');
    expect(section!.querySelector('[data-placeholder]')).toBeNull();
    expect(section!.textContent).toContain(SETTINGS.statusIcon.on.other);

    // Clicking the switch toggles optimistically and sends STATUS_ICON_SET_MESSAGE.
    act(() => {
      toggle.click();
    });
    expect(toggle.getAttribute('aria-checked')).toBe('false');
    expect(section!.textContent).toContain(SETTINGS.statusIcon.off.other);

    const setMessages = posted.filter((m) => m.type === STATUS_ICON_SET_MESSAGE);
    expect(setMessages).toHaveLength(1);
    expect(setMessages[0]).toMatchObject({ type: STATUS_ICON_SET_MESSAGE, show: false });
    const setId = setMessages[0]!.requestId;
    expect(typeof setId).toBe('string');

    // A window focus event while SET is in flight must NOT fire a GET or clobber the pending SET.
    act(() => {
      window.dispatchEvent(new Event('focus'));
    });
    expect(posted.filter((m) => m.type === STATUS_ICON_GET_MESSAGE)).toHaveLength(1);

    // Stale reply for the earlier GET must be ignored while SET is pending.
    deliverReply({ type: STATUS_ICON_MESSAGE, requestId: getId, show: true });
    expect(toggle.getAttribute('aria-checked')).toBe('false');

    // Matching SET reply completes the SET (and respects MAIN's authoritative boolean if it differs).
    deliverReply({ type: STATUS_ICON_MESSAGE, requestId: setId, show: false });
    expect(toggle.getAttribute('aria-checked')).toBe('false');

    // Once SET has settled, a window focus event asks MAIN again and applies the reply.
    act(() => {
      window.dispatchEvent(new Event('focus'));
    });
    const getsAfter = posted.filter((m) => m.type === STATUS_ICON_GET_MESSAGE);
    expect(getsAfter).toHaveLength(2);
    deliverReply({ type: STATUS_ICON_MESSAGE, requestId: getsAfter[1]!.requestId, show: true });
    expect(toggle.getAttribute('aria-checked')).toBe('true');
    expect(section!.textContent).toContain(SETTINGS.statusIcon.on.other);
  });

  it('uses macOS menu bar wording on mac platforms and reconciles MAIN reply', async () => {
    mockDesktopWebView(true);
    vi.spyOn(navigator, 'platform', 'get').mockReturnValue('MacIntel');
    const posted = capturePostedMessages();

    const container = mount(createElement(AppearanceTab));
    await flush();
    const section = statusIconSection(container)!;
    expect(section.textContent).toContain(SETTINGS.statusIcon.label.mac);

    const getId = posted.find((m) => m.type === STATUS_ICON_GET_MESSAGE)!.requestId;
    deliverReply({ type: STATUS_ICON_MESSAGE, requestId: getId, show: false });
    expect(section.textContent).toContain(SETTINGS.statusIcon.off.mac);

    const toggle = section.querySelector<HTMLButtonElement>('button[role="switch"]')!;
    act(() => {
      toggle.click();
    });
    expect(toggle.getAttribute('aria-checked')).toBe('true');
    expect(section.textContent).toContain(SETTINGS.statusIcon.on.mac);

    // If MAIN rejects or clamps the toggle and replies with false, UI reconciles back to false.
    const setId = posted.find((m) => m.type === STATUS_ICON_SET_MESSAGE)!.requestId;
    deliverReply({ type: STATUS_ICON_MESSAGE, requestId: setId, show: false });
    expect(toggle.getAttribute('aria-checked')).toBe('false');
    expect(section.textContent).toContain(SETTINGS.statusIcon.off.mac);
  });
});
