/**
 * The application menu's custom File and View contents, as pure decisions.
 *
 * File: `{ label: 'File', submenu: [{ role: 'close' }] }` rather than Electron's
 * built-in `fileMenu` role, because `fileMenu` expands to `quit` on non-macOS
 * instead of `close`. On macOS `{ role: 'close' }` provides `File -> Close
 * Window` (`⌘W`), which fires the window's `close` handler (hiding it to the
 * tray or Dock) while Peek's `<webview>` `before-input-event` and `WebPane`
 * `onKeyDown` still consume `⌘W` first when Peek is focused.
 *
 * View: not the `viewMenu` role, because that role ALWAYS carries Reload and
 * Toggle Developer Tools, even in a signed production build, where a stray ⌘⌥I
 * opens a debugging surface on the user's own sessions and models. Zoom and
 * fullscreen are standard and harmless, so they ship unconditionally; the
 * developer trio appears only in unpackaged runs or under `MLX_DEVTOOLS=1` —
 * the same gate as the detached-DevTools hook in `window.ts`.
 *
 * Electron-free plain data (cast at the call site) so a Node test can hold both
 * gates: `Menu.buildFromTemplate` cannot resolve outside an Electron process.
 */

export interface MenuEntry {
  role?: string;
  type?: string;
}

export interface MenuTemplate {
  label: string;
  submenu: MenuEntry[];
}

export type ViewMenuEntry = MenuEntry;
export type ViewMenuTemplate = MenuTemplate;

export function fileMenuTemplate(): MenuTemplate {
  return {
    label: 'File',
    submenu: [{ role: 'close' }],
  };
}

export function viewMenuTemplate(devAccess: boolean): ViewMenuTemplate {
  return {
    label: 'View',
    submenu: [
      ...(devAccess
        ? [{ role: 'reload' }, { role: 'forceReload' }, { role: 'toggleDevTools' }, { type: 'separator' }]
        : []),
      { role: 'resetZoom' },
      { role: 'zoomIn' },
      { role: 'zoomOut' },
      { type: 'separator' },
      { role: 'togglefullscreen' },
    ],
  };
}
