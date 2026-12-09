/**
 * Peek's shortcuts. A key pressed while the page has the focus never reaches the SPA: MAIN reads it and the desktop
 * preload posts it as a window message. Keep in sync with `WEB_COMMAND_MESSAGE`, `WEB_COMMANDS`, `pressedLetter` and
 * `webShortcut` in `packages/desktop/src/main/window-policy.ts`, and with the preload.
 */

export const WEB_COMMAND_MESSAGE = 'mlx:web-command';

/**
 * The desktop's other messages about links: a link the user chose Peek for in the native link menu, and the page's
 * request for the default browser with its answer. Keep in sync with `WEB_PEEK_MESSAGE`, `BROWSER_REQUEST_MESSAGE` and
 * `BROWSER_MESSAGE` in `packages/desktop/src/main/window-policy.ts`, and with the preload.
 */
export const WEB_PEEK_MESSAGE = 'mlx:web-peek';
export const BROWSER_REQUEST_MESSAGE = 'mlx:browser-request';
export const BROWSER_MESSAGE = 'mlx:browser';

export const WEB_COMMANDS = [
  'back',
  'forward',
  'reload',
  'find',
  'find-next',
  'find-previous',
  'close',
  'address',
  'devtools',
  'toggle-pane',
  'key-menu',
] as const;
export type WebCommand = (typeof WEB_COMMANDS)[number];

export function isWebCommand(value: unknown): value is WebCommand {
  return typeof value === 'string' && (WEB_COMMANDS as readonly string[]).includes(value);
}

/** The fields of a `KeyboardEvent` that {@link keyCommand} reads. */
export interface KeyPress {
  key: string;
  code: string;
  metaKey: boolean;
  ctrlKey: boolean;
  altKey: boolean;
  shiftKey: boolean;
}

/**
 * The letter a press names, lower case: its key when that is one ASCII letter, else the letter of the physical key.
 * ⌥ on macOS types another character (⌥⌘B is "∫"), as does a non-Latin layout. Other keys keep their key name.
 */
function pressedLetter(key: string, code: string): string {
  const lower = key.toLowerCase();
  if (lower.length === 1 && lower >= 'a' && lower <= 'z') return lower;
  if (code.length === 4 && code.startsWith('Key')) return code.slice(3).toLowerCase();
  return lower;
}

/** The same keys as MAIN's `webShortcut`, for a press while the SPA has the focus. */
export function keyCommand(press: KeyPress, mac: boolean): WebCommand | null {
  const key = pressedLetter(press.key, press.code);
  const plain = !press.metaKey && !press.ctrlKey && !press.altKey;
  if (key === 'f5' && plain && !press.shiftKey) return 'reload';
  if (key === 'f3' && plain) return press.shiftKey ? 'find-previous' : 'find-next';
  const command = mac ? press.metaKey && !press.ctrlKey : press.ctrlKey && !press.metaKey;
  if (command && press.altKey) {
    if (press.shiftKey) return null;
    if (key === 'i') return 'devtools';
    if (key === 'b') return 'toggle-pane';
    if (key === 'l') return 'key-menu';
    return null;
  }
  if (command) {
    if (key === 'g') return press.shiftKey ? 'find-previous' : 'find-next';
    if (press.shiftKey) return null;
    if (key === 'f') return 'find';
    if (key === 'r') return 'reload';
    if (key === 'w') return 'close';
    if (key === 'l') return 'address';
    if (mac && key === '[') return 'back';
    if (mac && key === ']') return 'forward';
    return null;
  }
  if (!mac && press.altKey && !press.metaKey && !press.ctrlKey && !press.shiftKey) {
    if (key === 'arrowleft') return 'back';
    if (key === 'arrowright') return 'forward';
  }
  return null;
}
