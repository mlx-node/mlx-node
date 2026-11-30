/**
 * @vitest-environment happy-dom
 */

import { createElement } from 'react';
import { afterEach, describe, expect, it, vi } from 'vite-plus/test';

import { hasInsetTrafficLights, isMacPlatform, type PlatformNavigator } from '../ui/src/lib/platform.js';
import { TitleBar } from '../ui/src/shell/title-bar.js';
import { WindowDragStrip } from '../ui/src/shell/window-chrome.js';
import { cssRules, cssValue } from './helpers/css-rules.js';
import { mount, unmountAll } from './helpers/mount.js';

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
