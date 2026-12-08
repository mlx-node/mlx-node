/**
 * The keys `browser_press` and `browser_type … press` send. CDP keys go to whatever the embedder has focused, so a real
 * key goes only while the SPA holds its key guard with the agent tab focused; otherwise the page gets events from the
 * page agent instead. Tab and Shift+Tab always go as page events: a real Tab on the page's last field moves the app's
 * focus out of the tab.
 */

import type { BrowserKey } from '@mlx-node/dashboard';

import type { PageKey } from './page-agent.js';

export interface CdpKey {
  key: string;
  code: string;
  windowsVirtualKeyCode: number;
  /** The character a key down types. */
  text: string | null;
  /** CDP modifier bits: Shift is 8. */
  modifiers: number;
}

export const KEY_TABLE: Readonly<Record<BrowserKey, CdpKey>> = {
  Enter: { key: 'Enter', code: 'Enter', windowsVirtualKeyCode: 13, text: '\r', modifiers: 0 },
  Escape: { key: 'Escape', code: 'Escape', windowsVirtualKeyCode: 27, text: null, modifiers: 0 },
  Tab: { key: 'Tab', code: 'Tab', windowsVirtualKeyCode: 9, text: null, modifiers: 0 },
  'Shift+Tab': { key: 'Tab', code: 'Tab', windowsVirtualKeyCode: 9, text: null, modifiers: 8 },
  ArrowLeft: { key: 'ArrowLeft', code: 'ArrowLeft', windowsVirtualKeyCode: 37, text: null, modifiers: 0 },
  ArrowUp: { key: 'ArrowUp', code: 'ArrowUp', windowsVirtualKeyCode: 38, text: null, modifiers: 0 },
  ArrowRight: { key: 'ArrowRight', code: 'ArrowRight', windowsVirtualKeyCode: 39, text: null, modifiers: 0 },
  ArrowDown: { key: 'ArrowDown', code: 'ArrowDown', windowsVirtualKeyCode: 40, text: null, modifiers: 0 },
  PageUp: { key: 'PageUp', code: 'PageUp', windowsVirtualKeyCode: 33, text: null, modifiers: 0 },
  PageDown: { key: 'PageDown', code: 'PageDown', windowsVirtualKeyCode: 34, text: null, modifiers: 0 },
  End: { key: 'End', code: 'End', windowsVirtualKeyCode: 35, text: null, modifiers: 0 },
  Home: { key: 'Home', code: 'Home', windowsVirtualKeyCode: 36, text: null, modifiers: 0 },
  Backspace: { key: 'Backspace', code: 'Backspace', windowsVirtualKeyCode: 8, text: null, modifiers: 0 },
  Space: { key: ' ', code: 'Space', windowsVirtualKeyCode: 32, text: ' ', modifiers: 0 },
};

/** The `Input.dispatchKeyEvent` params of one press: key down (with its text), then key up. */
export function keyEvents(name: BrowserKey): [Record<string, unknown>, Record<string, unknown>] {
  const k = KEY_TABLE[name];
  const base = { key: k.key, code: k.code, windowsVirtualKeyCode: k.windowsVirtualKeyCode, modifiers: k.modifiers };
  return [
    { type: 'keyDown', ...base, ...(k.text === null ? {} : { text: k.text }) },
    { type: 'keyUp', ...base },
  ];
}

/** True when the key may go as a real key; false sends it as page events. */
export function realKeyAllowed(name: BrowserKey): boolean {
  return name !== 'Tab' && name !== 'Shift+Tab';
}

/** The key as the page agent dispatches it. */
export function pageKeyOf(name: BrowserKey): PageKey {
  const k = KEY_TABLE[name];
  return { name, key: k.key, code: k.code, keyCode: k.windowsVirtualKeyCode, shift: (k.modifiers & 8) !== 0 };
}
