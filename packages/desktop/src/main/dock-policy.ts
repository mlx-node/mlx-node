/**
 * macOS Dock icon visibility controller.
 *
 * Electron-free so the timing and retry transitions can be tested with a fake
 * clock. On macOS, Electron intentionally ignores `app.dock.hide()` for ~1 s
 * after `app.dock.show()` (and after startup), so rapid status-icon or Dock
 * toggles must defer `hide()` across the cooldown rather than caching a stale
 * boolean and leaving the Dock icon stuck visible.
 */

/** Margin above Electron's ~1 s macOS `dock.hide()` cooldown. */
export const DOCK_HIDE_COOLDOWN_MS = 1_100;

export interface DockPolicyDeps {
  isVisible(): boolean;
  show(): Promise<void>;
  hide(): void;
  /** Called right after `hide()` transitions visibility from visible to hidden. */
  onHidden?(): void;
  now(): number;
  /** Schedule a callback after `ms` and return a cancel function. */
  schedule(fn: () => void, ms: number): () => void;
}

export interface DockPolicyController {
  apply(show: boolean): void;
  dispose(): void;
}

export function createDockPolicyController(deps: DockPolicyDeps): DockPolicyController {
  let desired: boolean | null = null;
  let showInFlight = false;
  let lastShowAt: number | null = null;
  let cancelRetry: (() => void) | null = null;
  let retried = false;
  let disposed = false;

  function clearRetry(): void {
    if (cancelRetry !== null) {
      cancelRetry();
      cancelRetry = null;
    }
  }

  function reconcile(): void {
    if (disposed || desired === null) return;
    if (desired) {
      if (showInFlight || deps.isVisible()) return;
      showInFlight = true;
      lastShowAt = deps.now();
      void deps
        .show()
        .catch(() => undefined)
        .finally(() => {
          showInFlight = false;
          if (disposed) return;
          lastShowAt = deps.now();
          if (desired === false) reconcile();
        });
      return;
    }

    if (showInFlight) return;
    if (lastShowAt !== null) {
      const remaining = DOCK_HIDE_COOLDOWN_MS - (deps.now() - lastShowAt);
      if (remaining > 0) {
        clearRetry();
        cancelRetry = deps.schedule(() => {
          cancelRetry = null;
          reconcile();
        }, remaining);
        return;
      }
      lastShowAt = null;
    }

    if (!deps.isVisible()) return;

    deps.hide();
    if (!deps.isVisible()) {
      retried = false;
      deps.onHidden?.();
      return;
    }
    if (!retried) {
      retried = true;
      clearRetry();
      cancelRetry = deps.schedule(() => {
        cancelRetry = null;
        reconcile();
      }, DOCK_HIDE_COOLDOWN_MS);
    }
  }

  return {
    apply(want: boolean): void {
      if (disposed) return;
      desired = want;
      retried = false;
      clearRetry();
      reconcile();
    },
    dispose(): void {
      disposed = true;
      clearRetry();
    },
  };
}
