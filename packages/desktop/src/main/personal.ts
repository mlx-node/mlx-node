/**
 * MAIN's part of Personal: whether it is on, what the menu bar says, and the way of a press to the Control Panel, which
 * does all of the work. Electron-free: the broker, the settings and the timer come in.
 */

import type { PersonalCommand, PersonalControl } from '@mlx-node/dashboard';

/** How long a press on a notification waits for a Control Panel that has to start first. */
export const PANEL_WAIT_MS = 60_000;

type PersonalState = Omit<Extract<PersonalControl, { action: 'state' }>, 'action' | 'on'>;

/** For the menu bar. `starting` and `stopped`: no Control Panel has told its state. */
export type PersonalView = { phase: 'starting' } | { phase: 'stopped' } | ({ phase: 'on' } & PersonalState);

export interface PersonalMainDeps {
  /** What the last Control Panel said, also before this start of the app. */
  isOn(): boolean;
  keepOn(on: boolean): void;
  /** Lets the system ask the person now whether Portato may show notifications. */
  askToNotify(): void;
  /** Starts the Control Panel when it does not run. */
  start(): void;
  /** False without a Control Panel to take it. */
  send(command: PersonalCommand): boolean;
  keepAwake(on: boolean): void;
  /** What {@link PersonalMain.view} answers changed. */
  changed(): void;
  /** `setTimeout`, returning its cancel. */
  delay(fn: () => void, ms: number): () => void;
}

export interface PersonalMain {
  control(control: PersonalControl): void;
  /** The Control Panel ended. The broker may start another one. */
  panelGone(): void;
  /** No other one starts before the app does. */
  panelGaveUp(): void;
  /** Null while Personal is off. */
  view(): PersonalView | null;
  /** From the menu bar, which offers it only while a Control Panel tells its state. */
  command(command: PersonalCommand): void;
  /** Done or Later on a notification. False: no Control Panel took it. */
  answer(messageId: string, answer: 'done' | 'later'): Promise<boolean>;
  dispose(): void;
}

export function createPersonalMain(deps: PersonalMainDeps): PersonalMain {
  let state: (PersonalState & { on: boolean }) | null = null;
  let gaveUp = false;
  const waiting = new Set<(ready: boolean) => void>();

  function settle(ready: boolean): void {
    for (const resolve of waiting) resolve(ready);
  }

  /** Resolves once a Control Panel told its state. */
  function ready(): Promise<boolean> {
    if (state !== null) return Promise.resolve(true);
    if (gaveUp) return Promise.resolve(false);
    return new Promise((resolve) => {
      const done = (ok: boolean): void => {
        waiting.delete(done);
        cancel();
        resolve(ok);
      };
      const cancel = deps.delay(() => done(false), PANEL_WAIT_MS);
      waiting.add(done);
      deps.start();
    });
  }

  return {
    control(control) {
      if (control.action === 'awake') {
        deps.keepAwake(control.on);
        return;
      }
      const { action: _action, ...told } = control;
      state = told;
      if (deps.isOn() !== told.on) {
        deps.keepOn(told.on);
        // The person who turned it on is at the window. The question must not wait for the first reminder.
        if (told.on) deps.askToNotify();
      }
      deps.changed();
      settle(true);
    },
    panelGone() {
      state = null;
      deps.keepAwake(false);
      deps.changed();
    },
    panelGaveUp() {
      gaveUp = true;
      settle(false);
      deps.changed();
    },
    view() {
      if (state === null) return deps.isOn() ? { phase: gaveUp ? 'stopped' : 'starting' } : null;
      const { on, ...told } = state;
      return on ? { phase: 'on', ...told } : null;
    },
    command(command) {
      deps.send(command);
    },
    async answer(messageId, answer) {
      return (await ready()) && deps.send({ action: 'answer', messageId, answer });
    },
    dispose() {
      settle(false);
    },
  };
}
