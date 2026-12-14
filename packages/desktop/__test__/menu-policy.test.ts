import { describe, expect, it } from 'vite-plus/test';

import { fileMenuTemplate, viewMenuTemplate } from '../src/main/menu-policy.js';

describe('fileMenuTemplate', () => {
  it('exposes File -> Close Window with CmdOrCtrl+W without Electron fileMenu quit or close role', () => {
    const menu = fileMenuTemplate();
    expect(menu).toEqual({
      label: 'File',
      submenu: [{ label: 'Close Window', accelerator: 'CmdOrCtrl+W' }],
    });
    expect(menu.submenu.map((item) => item.role)).not.toContain('quit');
    expect(menu.submenu.map((item) => item.role)).not.toContain('close');
  });

  it('wires the provided click handler onto the Close Window entry', () => {
    const calls: Array<{ focusedWindow: unknown; triggeredByAccelerator?: boolean }> = [];
    const onClose = (_item: unknown, focusedWindow: unknown, event: { triggeredByAccelerator?: boolean }): void => {
      calls.push({ focusedWindow, triggeredByAccelerator: event.triggeredByAccelerator });
    };
    const menu = fileMenuTemplate(onClose);
    expect(menu.submenu).toHaveLength(1);
    const entry = menu.submenu[0]!;
    expect(entry.label).toBe('Close Window');
    expect(entry.accelerator).toBe('CmdOrCtrl+W');
    expect(entry.role).toBeUndefined();
    expect(entry.click).toBe(onClose);

    const win = { id: 'cp' };
    entry.click?.(entry, win, { triggeredByAccelerator: true });
    entry.click?.(entry, win, { triggeredByAccelerator: false });
    expect(calls).toEqual([
      { focusedWindow: win, triggeredByAccelerator: true },
      { focusedWindow: win, triggeredByAccelerator: false },
    ]);
  });
});

describe('viewMenuTemplate', () => {
  it('gates the developer trio behind dev access', () => {
    const roles = viewMenuTemplate(true).submenu.map((item) => item.role);
    expect(roles).toContain('reload');
    expect(roles).toContain('forceReload');
    expect(roles).toContain('toggleDevTools');
    // The debugging trio leads the menu, before the always-on zoom controls.
    expect(roles.indexOf('toggleDevTools')).toBeLessThan(roles.indexOf('resetZoom'));
  });

  it('never ships devtools in a production menu', () => {
    const roles = viewMenuTemplate(false).submenu.map((item) => item.role);
    expect(roles).not.toContain('reload');
    expect(roles).not.toContain('forceReload');
    expect(roles).not.toContain('toggleDevTools');
    // Zoom and fullscreen are standard and harmless: always present.
    expect(roles).toEqual(['resetZoom', 'zoomIn', 'zoomOut', undefined, 'togglefullscreen']);
  });
});
