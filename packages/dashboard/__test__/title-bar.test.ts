/**
 * @vitest-environment happy-dom
 */

import { MotionGlobalConfig } from 'motion/react';
import { act, createElement, useState } from 'react';
import { MemoryRouter, useLocation } from 'react-router-dom';
import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

MotionGlobalConfig.skipAnimations = true;

import { BROWSER } from '../ui/src/lib/browser-strings.js';
import { hasInsetTrafficLights, isMacPlatform, type PlatformNavigator } from '../ui/src/lib/platform.js';
import { WEB } from '../ui/src/lib/web-strings.js';
import type { AgentLive, AgentTab } from '../ui/src/lib/web-view.js';
import { AgentBar, PeekLiveDot } from '../ui/src/shell/agent-bar.js';
import { TitleBar } from '../ui/src/shell/title-bar.js';
import { TabPage } from '../ui/src/shell/web-page.js';
import { WindowDragStrip } from '../ui/src/shell/window-chrome.js';
import { cssRules, cssValue } from './helpers/css-rules.js';
import { flush, mount, unmountAll } from './helpers/mount.js';

afterEach(() => {
  unmountAll();
  vi.unstubAllGlobals();
});

describe('platform detection', () => {
  it.each<[string, PlatformNavigator, boolean]>([
    ['macOS via userAgentData', { userAgentData: { platform: 'macOS' } }, true],
    ['macOS via userAgentData (mixed case)', { userAgentData: { platform: 'MACOS' }, platform: 'Win32' }, true],
    ['macOS via navigator.platform MacIntel', { platform: 'MacIntel' }, true],
    ['macOS via navigator.platform MacARM64', { platform: 'MacARM64' }, true],
    [
      'macOS via userAgent Macintosh fallback',
      { platform: '', userAgent: 'Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36' },
      true,
    ],
    [
      'macOS via userAgent Mac OS fallback when hint and platform are empty',
      { userAgentData: { platform: '' }, platform: '', userAgent: 'Mozilla/5.0 (Mac OS X 14_0)' },
      true,
    ],
    ['Windows via userAgentData', { userAgentData: { platform: 'Windows' }, platform: 'MacIntel' }, false],
    ['Windows via navigator.platform Win32', { platform: 'Win32' }, false],
    [
      'Windows via userAgent fallback',
      { userAgent: 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36' },
      false,
    ],
    ['Linux via userAgentData', { userAgentData: { platform: 'Linux' } }, false],
    ['Linux via navigator.platform', { platform: 'Linux x86_64' }, false],
    ['HappyDOM on macOS CI (X11; Darwin arm64)', { platform: 'X11; Darwin arm64' }, false],
    [
      'HappyDOM on macOS CI userAgent (Darwin)',
      { userAgent: 'Mozilla/5.0 (X11; Darwin arm64) AppleWebKit/537.36' },
      false,
    ],
    ['HappyDOM on Windows CI (X11; Win32 arm64)', { platform: 'X11; Win32 arm64' }, false],
    ['empty navigator object', {}, false],
  ])('%s → %s', (_label, nav, expected) => {
    expect(isMacPlatform(nav)).toBe(expected);
    expect(hasInsetTrafficLights(nav)).toBe(expected);
  });

  it('returns false under default HappyDOM and when global navigator is undefined', () => {
    expect(isMacPlatform()).toBe(false);
    expect(hasInsetTrafficLights()).toBe(false);
    expect(isMacPlatform(undefined)).toBe(false);
    expect(hasInsetTrafficLights(undefined)).toBe(false);

    vi.stubGlobal('navigator', undefined);
    expect(isMacPlatform()).toBe(false);
    expect(hasInsetTrafficLights()).toBe(false);
    expect(isMacPlatform(undefined)).toBe(false);
  });

  it('reads global navigator when no argument is supplied', () => {
    vi.stubGlobal('navigator', { userAgentData: { platform: 'macOS' }, platform: 'MacIntel', userAgent: '' });
    expect(isMacPlatform()).toBe(true);
    expect(hasInsetTrafficLights()).toBe(true);
  });
});

describe('TitleBar', () => {
  function mountTitleBar(overrides: { insetTrafficLights?: boolean; narrow?: boolean; rail?: boolean } = {}) {
    return mount(
      createElement(TitleBar, {
        crumbs: [{ label: 'Engine' }],
        narrow: overrides.narrow ?? false,
        rail: overrides.rail ?? false,
        insetTrafficLights: overrides.insetTrafficLights,
        onToggleSidebar: () => {},
        onSearch: () => {},
      }),
    );
  }

  function shortcutKeys(container: HTMLElement): string[] {
    return [...container.querySelectorAll('kbd')].map((node) => (node.textContent ?? '').trim());
  }

  function hasLightsSpacer(header: HTMLElement): boolean {
    return [...header.children].some(
      (child) => child.tagName === 'DIV' && child.getAttribute('aria-hidden') === 'true',
    );
  }

  it('renders inset traffic-light spacer, data-inset-lights and ⌘K when insetTrafficLights is true', () => {
    const container = mountTitleBar({ insetTrafficLights: true });
    const header = container.querySelector<HTMLElement>('header[data-titlebar]')!;
    expect(header.hasAttribute('data-inset-lights')).toBe(true);
    expect(hasLightsSpacer(header)).toBe(true);
    expect(header.firstElementChild?.tagName).toBe('DIV');
    expect(header.firstElementChild?.getAttribute('aria-hidden')).toBe('true');
    expect(shortcutKeys(container)).toEqual(['⌘', 'K']);
  });

  it('omits traffic-light spacer and data-inset-lights and shows Ctrl+K when insetTrafficLights is false', () => {
    const container = mountTitleBar({ insetTrafficLights: false });
    const header = container.querySelector<HTMLElement>('header[data-titlebar]')!;
    expect(header.hasAttribute('data-inset-lights')).toBe(false);
    expect(hasLightsSpacer(header)).toBe(false);
    expect(header.firstElementChild?.tagName).toBe('BUTTON');
    expect(header.firstElementChild?.getAttribute('aria-label')).toBe('Collapse sidebar');
    expect(shortcutKeys(container)).toEqual(['Ctrl', 'K']);
  });

  it('defaults to non-inset (Ctrl+K, no spacer) under HappyDOM and inset (⌘K, spacer) on macOS navigator', () => {
    const nonMac = mountTitleBar();
    const nonMacHeader = nonMac.querySelector<HTMLElement>('header[data-titlebar]')!;
    expect(nonMacHeader.hasAttribute('data-inset-lights')).toBe(false);
    expect(hasLightsSpacer(nonMacHeader)).toBe(false);
    expect(shortcutKeys(nonMac)).toEqual(['Ctrl', 'K']);

    vi.stubGlobal('navigator', { userAgentData: { platform: 'macOS' }, platform: 'MacIntel', userAgent: '' });
    const mac = mountTitleBar();
    const macHeader = mac.querySelector<HTMLElement>('header[data-titlebar]')!;
    expect(macHeader.hasAttribute('data-inset-lights')).toBe(true);
    expect(hasLightsSpacer(macHeader)).toBe(true);
    expect(shortcutKeys(mac)).toEqual(['⌘', 'K']);
  });

  it('omits both spacer and sidebar toggle in narrow non-inset mode', () => {
    const container = mountTitleBar({ insetTrafficLights: false, narrow: true, rail: true });
    const header = container.querySelector<HTMLElement>('header[data-titlebar]')!;
    expect(header.hasAttribute('data-inset-lights')).toBe(false);
    expect(hasLightsSpacer(header)).toBe(false);
    expect(header.querySelector('button[aria-label="Expand sidebar"]')).toBeNull();
    expect(header.querySelector('button[aria-label="Search"]')).not.toBeNull();
  });
});

describe('WindowDragStrip', () => {
  it('sets data-inset-lights iff insetTrafficLights is true', () => {
    const withInset = mount(createElement(WindowDragStrip, { insetTrafficLights: true }));
    const insetStrip = withInset.firstElementChild!;
    expect(insetStrip.tagName).toBe('DIV');
    expect(insetStrip.getAttribute('aria-hidden')).toBe('true');
    expect(insetStrip.hasAttribute('data-inset-lights')).toBe(true);

    const withoutInset = mount(createElement(WindowDragStrip, { insetTrafficLights: false }));
    const plainStrip = withoutInset.firstElementChild!;
    expect(plainStrip.tagName).toBe('DIV');
    expect(plainStrip.getAttribute('aria-hidden')).toBe('true');
    expect(plainStrip.hasAttribute('data-inset-lights')).toBe(false);
  });

  it('follows the host platform when insetTrafficLights is omitted', () => {
    const defaultStrip = mount(createElement(WindowDragStrip)).firstElementChild!;
    expect(defaultStrip.hasAttribute('data-inset-lights')).toBe(false);

    vi.stubGlobal('navigator', { platform: 'MacIntel' });
    const macStrip = mount(createElement(WindowDragStrip)).firstElementChild!;
    expect(macStrip.hasAttribute('data-inset-lights')).toBe(true);
  });
});

describe('app-shell titlebar and drag strip CSS rules', () => {
  it('scopes left-inset zero padding and drag region to [data-inset-lights]', () => {
    const rules = cssRules('shell/app-shell.module.css');

    expect(cssValue(rules, '.titlebar', 'padding-inline')).toBe('12px');
    expect(cssValue(rules, '.titlebar', 'padding-right')).toBeUndefined();
    expect(cssValue(rules, '.titlebar', '-webkit-app-region')).toBeUndefined();

    expect(cssValue(rules, '.titlebar[data-inset-lights]', 'padding-left')).toBe('0');
    expect(cssValue(rules, '.titlebar[data-inset-lights]', '-webkit-app-region')).toBe('drag');
    expect(cssValue(rules, '.lights', 'width')).toBe('74px');

    expect(cssValue(rules, '.dragStrip', 'height')).toBe('var(--shell-titlebar-height)');
    expect(cssValue(rules, '.dragStrip', 'padding-left')).toBeUndefined();
    expect(cssValue(rules, '.dragStrip', '-webkit-app-region')).toBeUndefined();

    expect(cssValue(rules, '.dragStrip[data-inset-lights]', 'padding-left')).toBe('78px');
    expect(cssValue(rules, '.dragStrip[data-inset-lights]', '-webkit-app-region')).toBe('drag');
  });
});

describe('AgentBar and PeekLiveDot', () => {
  const LIVE: AgentLive = {
    state: 'driving',
    action: { verb: 'open', target: 'example.com' },
    busy: true,
    outcome: null,
    blocked: null,
    nudge: 0,
    crash: 0,
  };

  it('PeekLiveDot shows success dot for driving and warning dot for asking', () => {
    const driving = mount(createElement(PeekLiveDot));
    const drivingDot = driving.querySelector('[data-tone]')!;
    expect(drivingDot.getAttribute('data-tone')).toBe('success');
    expect(drivingDot.getAttribute('aria-label')).toBe(BROWSER.titleDot);

    const asking = mount(createElement(PeekLiveDot, { view: 'asking' }));
    const askingDot = asking.querySelector('[data-tone]')!;
    expect(askingDot.getAttribute('data-tone')).toBe('warning');
    expect(askingDot.getAttribute('aria-label')).toBe(BROWSER.titleDotAsking);
  });

  it('AgentBar renders Go to chat when onOpenChat is given and rescues focus when folding to idle', () => {
    const onOpenChat = vi.fn();
    const onFoldFocus = vi.fn();
    const container = mount(
      createElement(AgentBar, {
        view: 'asking',
        live: LIVE,
        nudge: 0,
        onTakeOver: () => undefined,
        onHandBack: () => undefined,
        onStop: () => undefined,
        onOpenChat,
        onFoldFocus,
      }),
    );
    const chatButton = container.querySelector<HTMLButtonElement>('[data-agent-control="chat"]')!;
    expect(chatButton).not.toBeNull();
    expect(chatButton.textContent).toBe(BROWSER.bar.goToChat);
    act(() => chatButton.click());
    expect(onOpenChat).toHaveBeenCalledTimes(1);

    // Without onOpenChat, Go to chat is omitted (WhatsNew demo compatibility).
    const plain = mount(
      createElement(AgentBar, {
        view: 'asking',
        live: LIVE,
        nudge: 0,
        onTakeOver: () => undefined,
        onHandBack: () => undefined,
        onStop: () => undefined,
      }),
    );
    expect(plain.querySelector('[data-agent-control="chat"]')).toBeNull();

    // Focus inside the bar moves via onFoldFocus when view flips to idle.
    let setView: ((view: 'driving' | 'idle') => void) | undefined;
    function Switchable() {
      const [view, update] = useState<'driving' | 'idle'>('driving');
      setView = update;
      return createElement(AgentBar, {
        view,
        live: LIVE,
        nudge: 0,
        onTakeOver: () => undefined,
        onHandBack: () => undefined,
        onStop: () => undefined,
        onFoldFocus,
      });
    }
    const barHost = mount(createElement(Switchable));
    const takeButton = barHost.querySelector<HTMLButtonElement>('[data-agent-control="take"]')!;
    act(() => takeButton.focus());
    expect(document.activeElement).toBe(takeButton);
    act(() => setView!('idle'));
    expect(onFoldFocus).toHaveBeenCalledTimes(1);

    // Folding when focus is outside the bar must not call onFoldFocus.
    act(() => setView!('driving'));
    const outside = document.createElement('button');
    document.body.appendChild(outside);
    act(() => outside.focus());
    act(() => setView!('idle'));
    expect(onFoldFocus).toHaveBeenCalledTimes(1);
    outside.remove();
  });
});

describe('TabPage agent UX fixes', () => {
  const AGENT_TAB: AgentTab = {
    id: 42,
    kind: 'agent',
    src: 'about:blank',
    mount: 0,
    ticket: 'eeeeeeeeeeeeeeeeeeeeeeeeeeeeeeee',
    conv: 'conv-agent-1',
    mode: 'work',
  };
  const DRIVING: AgentLive = {
    state: 'driving',
    action: { verb: 'open', target: 'example.com' },
    busy: true,
    outcome: null,
    blocked: null,
    nudge: 0,
    crash: 0,
  };

  it('disables Copy link and Open in Browser on about:blank, guards crashed Reload while locked, and jumps to chat on asking shield click', async () => {
    let currentPath = '';
    function Spy() {
      const loc = useLocation();
      currentPath = `${loc.pathname}${loc.search}`;
      return null;
    }
    const container = mount(
      createElement(
        MemoryRouter,
        { initialEntries: ['/engine'] },
        createElement(Spy),
        createElement(TabPage, {
          tab: AGENT_TAB,
          active: true,
          focusSerial: null,
          register: () => undefined,
          agent: { ...DRIVING, crash: 1 },
          waiting: true,
        }),
      ),
    );
    // On about:blank, Copy link and Open in Browser are disabled.
    const copy = container.querySelector<HTMLButtonElement>(`button[aria-label="${WEB.copyLink}"]`)!;
    expect(copy.disabled).toBe(true);
    const open = container.querySelector<HTMLButtonElement>('button[aria-label^="Open in "]')!;
    expect(open.disabled).toBe(true);

    // While locked (asking) on a crashed page, Reload button is hidden while Close tab remains.
    expect(container.textContent).toContain(WEB.crashedTitle);
    const reload = [...container.querySelectorAll('button')].find((b) => b.textContent === WEB.reloadPage);
    expect(reload).toBeUndefined();
    const closeBtn = [...container.querySelectorAll('button')].find((b) => b.textContent === WEB.pane.closeTab);
    expect(closeBtn).not.toBeUndefined();

    // Clicking the asking shield off the tab's conversation navigates to its chat.
    const shield = container.querySelector<HTMLElement>('[class*="agentShield"]')!;
    expect(shield).not.toBeNull();
    act(() => {
      shield.dispatchEvent(new PointerEvent('pointerdown', { bubbles: true, cancelable: true }));
    });
    expect(currentPath).toBe('/chat?c=conv-agent-1');

    // When unlocked (stopped) on a crashed page, Reload button is shown.
    const unlocked = mount(
      createElement(
        MemoryRouter,
        { initialEntries: ['/chat?c=conv-agent-1'] },
        createElement(TabPage, {
          tab: AGENT_TAB,
          active: true,
          focusSerial: null,
          register: () => undefined,
          agent: { ...DRIVING, state: 'stopped', crash: 1 },
          waiting: false,
        }),
      ),
    );
    const unlockedReload = [...unlocked.querySelectorAll('button')].find((b) => b.textContent === WEB.reloadPage);
    expect(unlockedReload).not.toBeUndefined();
    // The second mount's exits end inside an `act`, not after the test.
    await flush();
  });
});
