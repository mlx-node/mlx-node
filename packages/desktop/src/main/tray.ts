/**
 * The menubar item: an icon, a status line, and the window. Starting and
 * stopping the engine lives on the Control Panel's Engine page only.
 *
 * No decisions here — `tray-view.ts` turns a supervisor snapshot into what
 * should be on screen, and this file puts it there. `import { Tray } from
 * 'electron'` cannot resolve outside an Electron process, so anything written in
 * this file is unprovable.
 */

import type { PersonalCommand } from '@mlx-node/dashboard';
import { Menu, nativeImage, Tray, type MenuItemConstructorOptions } from 'electron';

import { APP_NAME } from '../app-name.js';
import type { SupervisorSnapshot } from './supervisor/types.js';
import { type PersonalPresentation, presentTray, type TrayPresentation } from './tray-view.js';
import type { UpdatePresentation } from './updates.js';

export interface TrayActions {
  openControlPanel(): void;
  /** Put a ready-to-paste Claude Code command carrying the URL and token on the clipboard. */
  copyClaudeConnectCommand(): void;
  /** Put a ready-to-paste Codex command carrying the URL and token on the clipboard. */
  copyCodexConnectCommand(): void;
  setShowInDock(next: boolean): void;
  updateApp(): void;
  /** Check for / install an MLX Agent binary update (the `mlx agent update` flow). */
  updateAgent(): void;
  /** Pause or Resume of Personal. */
  personal(command: PersonalCommand): void;
  quit(): void;
}

export interface TrayOptions {
  /**
   * Path to the tray icon (`iconTemplate.png` on macOS, `icon.ico` on Windows).
   * On macOS, the `Template` suffix makes the OS treat it as a mask — black +
   * alpha, recoloured for light/dark and inverted while the menu is open — and
   * `iconTemplate@2x.png` beside it is picked up by name for Retina.
   * {@link nativeImage.setTemplateImage} is set explicitly on macOS anyway,
   * because the filename convention is silently lost if the file is ever renamed
   * during packaging.
   */
  iconPath: string;
  showInDock(): boolean;
  appUpdate(): UpdatePresentation | null;
  agentUpdate(): UpdatePresentation | null;
  /** Optional read-only remote access status line shown under inference status. */
  remoteStatus?: () => string | null;
  /** The rows of Personal; null while it is off. */
  personal(): PersonalPresentation | null;
  actions: TrayActions;
}

export interface TrayController {
  update(snapshot: SupervisorSnapshot): void;
  dispose(): void;
}

export function createTray(options: TrayOptions): TrayController {
  const isDarwin = process.platform === 'darwin';
  const icon = nativeImage.createFromPath(options.iconPath);
  if (icon.isEmpty()) {
    // A tray built from an empty image is a menubar item with no icon and no
    // hit area: the app is running and there is nothing to click. Worth a loud
    // line, because nothing else in the app will look wrong.
    console.error(`[mlx] tray icon missing or unreadable: ${options.iconPath}`);
  }
  if (isDarwin) icon.setTemplateImage(true);

  // Held in the closure deliberately. A `Tray` that becomes unreachable is
  // garbage-collected and vanishes from the menubar — the single most common way
  // an Electron menubar app "randomly" loses its icon.
  const tray = new Tray(icon);
  if (isDarwin) tray.setIgnoreDoubleClickEvents(true);
  if (process.platform === 'win32') {
    tray.on('click', () => {
      options.actions.openControlPanel();
    });
  }

  let rendered: string | null = null;

  function render(
    presentation: TrayPresentation,
    appUpdate: UpdatePresentation | null,
    agentUpdate: UpdatePresentation | null,
    remoteStatus: string | null,
    personal: PersonalPresentation | null,
  ): void {
    if (isDarwin) tray.setTitle(presentation.title);
    tray.setToolTip(presentation.tooltip);

    const dockItems: MenuItemConstructorOptions[] = isDarwin
      ? [
          { type: 'separator' },
          {
            label: 'Show in Dock',
            type: 'checkbox',
            checked: options.showInDock(),
            click: (item) => {
              options.actions.setShowInDock(item.checked);
            },
          },
        ]
      : [];

    const updateItems: MenuItemConstructorOptions[] = [
      ...(appUpdate === null
        ? []
        : [
            {
              ...appUpdate,
              click: () => {
                options.actions.updateApp();
              },
            },
          ]),
      ...(agentUpdate === null
        ? []
        : [
            {
              ...agentUpdate,
              click: () => {
                options.actions.updateAgent();
              },
            },
          ]),
    ];

    const personalItems: MenuItemConstructorOptions[] =
      personal === null
        ? []
        : [
            { type: 'separator' },
            ...personal.lines.map((label) => ({ label, enabled: false })),
            ...personal.items.map(({ label, command }) => ({
              label,
              click: () => {
                options.actions.personal(command);
              },
            })),
          ];

    // Every `click` is wrapped rather than passed by reference: a method handed
    // straight to Electron is called with the menu item as `this`, and the
    // wrapper is also what keeps `actions` free to be reassigned later.
    const items: MenuItemConstructorOptions[] = [
      { label: presentation.statusLabel, enabled: false },
      ...(presentation.detail === null ? [] : [{ label: presentation.detail, enabled: false }]),
      ...(remoteStatus === null ? [] : [{ label: remoteStatus, enabled: false }]),
      ...personalItems,
      { type: 'separator' },
      {
        label: 'Open Control Panel…',
        enabled: presentation.canOpenControlPanel,
        click: () => {
          options.actions.openControlPanel();
        },
      },
      // The URL alone is not a capability — every inference route is gated —
      // so both commands carry the token too. Client-specific rows matter:
      // Claude Code reads Anthropic environment variables while Codex requires
      // a custom Responses API provider.
      {
        label: 'Copy Claude Code Command',
        enabled: presentation.canCopyConnect,
        click: () => {
          options.actions.copyClaudeConnectCommand();
        },
      },
      {
        label: 'Copy Codex Command',
        enabled: presentation.canCopyConnect,
        click: () => {
          options.actions.copyCodexConnectCommand();
        },
      },
      ...dockItems,
      ...(updateItems.length > 0 ? [{ type: 'separator' as const }, ...updateItems] : []),
      { type: 'separator' },
      // The accelerator is display-only on a tray menu, which is why an
      // application menu with the standard roles is also installed — see
      // `index.ts`.
      {
        label: `Quit ${APP_NAME}`,
        ...(isDarwin ? { accelerator: 'Command+Q' } : {}),
        click: () => {
          options.actions.quit();
        },
      },
    ];

    tray.setContextMenu(Menu.buildFromTemplate(items));
  }

  return {
    update(snapshot: SupervisorSnapshot): void {
      if (tray.isDestroyed()) return;
      const presentation = presentTray(snapshot);
      const appUpdate = options.appUpdate();
      const agentUpdate = options.agentUpdate();
      const remoteStatus = options.remoteStatus?.() ?? null;
      const personal = options.personal();
      // The supervisor emits a state event for every health poll and every
      // trace line. Rebuilding the menu closes it if it happens to be open, so
      // an unchanged presentation is not re-rendered.
      const key = `${JSON.stringify(presentation)}|${String(options.showInDock())}|${JSON.stringify(appUpdate)}|${JSON.stringify(agentUpdate)}|${JSON.stringify(remoteStatus)}|${JSON.stringify(personal)}`;
      if (key === rendered) return;
      rendered = key;
      render(presentation, appUpdate, agentUpdate, remoteStatus, personal);
    },
    dispose(): void {
      if (!tray.isDestroyed()) tray.destroy();
    },
  };
}
