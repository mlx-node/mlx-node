/**
 * Turn macOS launch/activation events into a visible Control Panel.
 *
 * LaunchServices normally re-activates an already-running accessory app instead
 * of starting a second process. The target is installed only after async
 * bootstrap, though, so an activation that arrives first has to be remembered
 * rather than dropped. A process launch is itself an open request: the app may
 * rest in the tray after the user closes the window, but explicitly opening it
 * must never produce an invisible process. Only a start by the system at login is
 * no such request ({@link LaunchVisibility.quietLaunch}).
 */

import type { HandoffTarget } from './single-instance.js';

export interface LaunchSurface {
  show(): void;
}

export interface LaunchVisibility {
  /** Record a Finder/Dock/second-instance request and surface it when possible. */
  activate(): void;
  /** The system started the process, not the user: {@link ready} shows a window only for an activation before it. */
  quietLaunch(): void;
  /** Install the Control Panel created by bootstrap and satisfy any pending launch. */
  ready(surface: LaunchSurface): void;
  /** Stop surfacing windows; a later activation now means "open again after quit". */
  beginShutdown(): void;
  /** Request a post-quit relaunch into another packaged executable (version handoff). */
  requestHandoff(target: HandoffTarget): void;
  /** Consume the relaunch request, once, immediately before the process exits. */
  takeRelaunchRequest(): boolean;
  /** Consume the approved handoff target, once, immediately before relaunching. */
  takeHandoffTarget(): HandoffTarget | null;
}

export function createLaunchVisibility(): LaunchVisibility {
  let surface: LaunchSurface | null = null;
  // Starting the process means the user opened the app. Do not infer intent from
  // the presence of a settings file: another build may already have created it.
  let launched = true;
  let activated = false;
  let shuttingDown = false;
  let relaunchRequested = false;
  let handoffTarget: HandoffTarget | null = null;

  return {
    activate(): void {
      if (shuttingDown) {
        // The new process loses the singleton race and exits. Carry its intent
        // across our graceful shutdown instead of leaving no process behind.
        relaunchRequested = true;
        return;
      }
      if (surface === null) {
        activated = true;
        return;
      }
      surface.show();
    },
    quietLaunch(): void {
      launched = false;
    },
    ready(next): void {
      surface = next;
      if (!launched && !activated) return;
      launched = false;
      activated = false;
      next.show();
    },
    beginShutdown(): void {
      shuttingDown = true;
    },
    requestHandoff(target: HandoffTarget): void {
      relaunchRequested = true;
      handoffTarget = { ...target };
    },
    takeRelaunchRequest(): boolean {
      const requested = relaunchRequested;
      relaunchRequested = false;
      return requested;
    },
    takeHandoffTarget(): HandoffTarget | null {
      const target = handoffTarget;
      handoffTarget = null;
      return target;
    },
  };
}
