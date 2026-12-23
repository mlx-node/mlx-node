/**
 * Opening Portato at login. The system keeps the switch and the person can change it there too, so it is read each time
 * and never stored. Electron-free: `app` comes in.
 */

import type { LoginItemSettings } from 'electron';

import type { OpenAtLogin } from './window-policy.js';

/** Windows starts the app with it at login; macOS says so itself. */
export const AT_LOGIN_ARG = '--at-login';

export interface LoginItemApp {
  getLoginItemSettings(options?: { args?: string[] }): LoginItemSettings;
  setLoginItemSettings(settings: { openAtLogin: boolean; args?: string[] }): void;
}

export interface LoginItemOptions {
  platform: NodeJS.Platform;
  /** An installed build outside the Microsoft Store, whose package has its own switch. */
  installed: boolean;
  /** The command line of this process. */
  argv: readonly string[];
  app: LoginItemApp;
}

export interface LoginItem {
  /** Null where Portato cannot do it. */
  state(): OpenAtLogin | null;
  set(on: boolean): void;
  /** The system started this process at login. */
  startedThisProcess(): boolean;
}

export function createLoginItem({ platform, installed, argv, app }: LoginItemOptions): LoginItem {
  const supported = installed && (platform === 'darwin' || platform === 'win32');
  const args = platform === 'win32' ? { args: [AT_LOGIN_ARG] } : {};

  return {
    state() {
      if (!supported) return null;
      const settings = app.getLoginItemSettings(args);
      if (platform === 'win32') {
        // The Task Manager turns an entry off without taking it away.
        return { on: settings.openAtLogin && settings.executableWillLaunchAtLogin, needsApproval: false };
      }
      const needsApproval = settings.status === 'requires-approval';
      return { on: settings.openAtLogin || needsApproval, needsApproval };
    },
    set(on) {
      if (supported) app.setLoginItemSettings({ openAtLogin: on, ...args });
    },
    startedThisProcess() {
      if (platform === 'win32') return argv.includes(AT_LOGIN_ARG);
      return supported && app.getLoginItemSettings().wasOpenedAtLogin;
    },
  };
}

/** The command line for the next process, which a person asked for: the system did not start it at login. */
export function argsAfterRestart(argv: readonly string[]): string[] {
  return argv.slice(1).filter((arg) => arg !== AT_LOGIN_ARG);
}
