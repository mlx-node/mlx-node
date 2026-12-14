/**
 * The application menu's custom File and View contents, as pure decisions.
 *
 * File: `{ label: 'File', submenu: [{ label: 'Close Window', accelerator: 'CmdOrCtrl+W', click }] }`
 * rather than Electron's built-in `fileMenu` role (which expands to `quit` on non-macOS) or
 * `{ role: 'close' }` (which ignores `click` and closes the whole window on `⌘W` whenever
 * Peek's renderer chrome — such as `AgentBar`, `.agentShield`, or the tab strip — holds focus).
 * Passing `onClose` lets MAIN inspect `event.triggeredByAccelerator` and ask the renderer
 * whether Peek holds focus before closing the window.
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

export interface MenuClickEvent {
  triggeredByAccelerator?: boolean;
}

export type MenuClick = (item: unknown, focusedWindow: unknown, event: MenuClickEvent) => void;

export interface MenuEntry {
  role?: string;
  type?: string;
  label?: string;
  accelerator?: string;
  click?: MenuClick;
}

export interface MenuTemplate {
  label: string;
  submenu: MenuEntry[];
}

export type ViewMenuEntry = MenuEntry;
export type ViewMenuTemplate = MenuTemplate;

export function fileMenuTemplate(onClose?: MenuClick): MenuTemplate {
  return {
    label: 'File',
    submenu: [{ label: 'Close Window', accelerator: 'CmdOrCtrl+W', ...(onClose ? { click: onClose } : {}) }],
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
