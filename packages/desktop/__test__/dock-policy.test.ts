import { describe, expect, it } from 'vite-plus/test';

import { createDockPolicyController, DOCK_HIDE_COOLDOWN_MS } from '../src/main/dock-policy.js';

interface ScheduledTask {
  id: number;
  at: number;
  fn: () => void;
  cancelled: boolean;
}

function createHarness(
  options: {
    initialVisible?: boolean;
    /** Electron's macOS cooldown: ignore `hide()` for this many ms after `show()`. */
    cooldownMs?: number;
    /** Keep ignoring `hide()` until `now >= hideBlockedUntil`. */
    hideBlockedUntil?: number;
    /** When true, `show()` returns a manually controlled promise instead of resolving immediately. */
    manualShow?: boolean;
    /**
     * When true, `show()` resolves without flipping `isVisible()` to `true` yet
     * (matching macOS `app.dock.show()` resolving before the activation policy
     * change completes); caller flips visibility via `setVisible(true)`.
     */
    delayedVisibility?: boolean;
  } = {},
) {
  let time = 0;
  let visible = options.initialVisible ?? false;
  const cooldownMs = options.cooldownMs ?? 1_000;
  let hideBlockedUntil = options.hideBlockedUntil ?? Number.NEGATIVE_INFINITY;
  let nextTaskId = 1;
  const tasks: ScheduledTask[] = [];
  let showCalls = 0;
  let hideCalls = 0;
  let hiddenCallbacks = 0;
  const pendingShows: Array<{ resolve: () => void; reject: (error: unknown) => void }> = [];

  const controller = createDockPolicyController({
    isVisible: () => visible,
    show: () => {
      showCalls += 1;
      if (options.manualShow) {
        return new Promise<void>((resolve, reject) => {
          pendingShows.push({
            resolve: () => {
              if (!options.delayedVisibility) visible = true;
              hideBlockedUntil = Math.max(hideBlockedUntil, time + cooldownMs);
              resolve();
            },
            reject,
          });
        });
      }
      if (!options.delayedVisibility) visible = true;
      hideBlockedUntil = Math.max(hideBlockedUntil, time + cooldownMs);
      return Promise.resolve();
    },
    hide: () => {
      hideCalls += 1;
      if (time < hideBlockedUntil) return;
      visible = false;
    },
    onHidden: () => {
      hiddenCallbacks += 1;
    },
    now: () => time,
    schedule: (fn, ms) => {
      const task: ScheduledTask = { id: nextTaskId++, at: time + ms, fn, cancelled: false };
      tasks.push(task);
      return () => {
        task.cancelled = true;
      };
    },
  });

  const flushMicrotasks = async (): Promise<void> => {
    for (let i = 0; i < 4; i += 1) await Promise.resolve();
  };

  const advance = async (ms: number): Promise<void> => {
    const target = time + ms;
    while (true) {
      let earliest: ScheduledTask | null = null;
      for (const task of tasks) {
        if (task.cancelled || task.at > target) continue;
        if (earliest === null || task.at < earliest.at || (task.at === earliest.at && task.id < earliest.id)) {
          earliest = task;
        }
      }
      if (earliest === null) break;
      time = earliest.at;
      earliest.cancelled = true;
      earliest.fn();
      await flushMicrotasks();
    }
    time = target;
    await flushMicrotasks();
  };

  const activeTimers = (): number => tasks.filter((task) => !task.cancelled).length;

  return {
    controller,
    advance,
    flushMicrotasks,
    activeTimers,
    isVisible: () => visible,
    setVisible: (next: boolean): void => {
      visible = next;
    },
    showCalls: () => showCalls,
    hideCalls: () => hideCalls,
    hiddenCallbacks: () => hiddenCallbacks,
    resolveNextShow: async (): Promise<void> => {
      const next = pendingShows.shift();
      if (next === undefined) throw new Error('no pending show()');
      next.resolve();
      await flushMicrotasks();
    },
  };
}

describe('createDockPolicyController', () => {
  it('shows when hidden and hides immediately once the cooldown has elapsed', async () => {
    const h = createHarness({ initialVisible: false });

    h.controller.apply(true);
    await h.flushMicrotasks();
    expect(h.isVisible()).toBe(true);
    expect(h.showCalls()).toBe(1);

    // Repeating apply(true) while already visible does not re-trigger show().
    h.controller.apply(true);
    await h.flushMicrotasks();
    expect(h.showCalls()).toBe(1);

    await h.advance(DOCK_HIDE_COOLDOWN_MS);
    h.controller.apply(false);
    expect(h.hideCalls()).toBe(1);
    expect(h.isVisible()).toBe(false);
    expect(h.hiddenCallbacks()).toBe(1);
    expect(h.activeTimers()).toBe(0);
  });

  it('defers hide() across the cooldown after a rapid show -> hide toggle', async () => {
    const h = createHarness({ initialVisible: false });

    h.controller.apply(true);
    await h.flushMicrotasks();
    expect(h.isVisible()).toBe(true);

    await h.advance(100);
    h.controller.apply(false);
    expect(h.hideCalls()).toBe(0);
    expect(h.isVisible()).toBe(true);
    expect(h.activeTimers()).toBe(1);

    // Still before cooldown expiry: no premature hide attempt.
    await h.advance(DOCK_HIDE_COOLDOWN_MS - 101);
    expect(h.hideCalls()).toBe(0);
    expect(h.isVisible()).toBe(true);

    await h.advance(1);
    expect(h.hideCalls()).toBe(1);
    expect(h.isVisible()).toBe(false);
    expect(h.hiddenCallbacks()).toBe(1);
    expect(h.activeTimers()).toBe(0);
  });

  it('waits for an in-flight show() to settle before deferring through the cooldown and hiding', async () => {
    const h = createHarness({ initialVisible: false, manualShow: true });

    h.controller.apply(true);
    expect(h.showCalls()).toBe(1);
    expect(h.isVisible()).toBe(false);

    // User flips back to hidden before show() settles.
    await h.advance(25);
    h.controller.apply(false);
    expect(h.hideCalls()).toBe(0);
    expect(h.activeTimers()).toBe(0);

    // Once show() finishes, the cooldown starts from settlement time.
    await h.advance(25);
    await h.resolveNextShow();
    expect(h.isVisible()).toBe(true);
    expect(h.hideCalls()).toBe(0);
    expect(h.activeTimers()).toBe(1);

    await h.advance(DOCK_HIDE_COOLDOWN_MS - 1);
    expect(h.hideCalls()).toBe(0);
    expect(h.isVisible()).toBe(true);

    await h.advance(1);
    expect(h.hideCalls()).toBe(1);
    expect(h.isVisible()).toBe(false);
    expect(h.hiddenCallbacks()).toBe(1);
  });

  it('schedules the post-show cooldown check even when show() resolves immediately before isVisible() flips to true (apply(false) while in flight)', async () => {
    const h = createHarness({ initialVisible: false, delayedVisibility: true });

    h.controller.apply(true);
    expect(h.showCalls()).toBe(1);
    expect(h.isVisible()).toBe(false);

    // User flips back to hidden while show() is still in flight.
    h.controller.apply(false);
    expect(h.hideCalls()).toBe(0);
    expect(h.activeTimers()).toBe(0);

    // show() resolves immediately while isVisible() is still false; cooldown check must still be scheduled.
    await h.flushMicrotasks();
    expect(h.isVisible()).toBe(false);
    expect(h.hideCalls()).toBe(0);
    expect(h.activeTimers()).toBe(1);

    // macOS finishes showing the Dock icon 50 ms later.
    await h.advance(50);
    h.setVisible(true);
    expect(h.hideCalls()).toBe(0);

    // Still inside cooldown: no premature hide().
    await h.advance(DOCK_HIDE_COOLDOWN_MS - 51);
    expect(h.hideCalls()).toBe(0);
    expect(h.isVisible()).toBe(true);

    // Once cooldown expires, hide() runs and invokes onHidden.
    await h.advance(1);
    expect(h.hideCalls()).toBe(1);
    expect(h.isVisible()).toBe(false);
    expect(h.hiddenCallbacks()).toBe(1);
    expect(h.activeTimers()).toBe(0);
  });

  it('schedules the post-show cooldown check even when show() resolves immediately before isVisible() flips to true (apply(false) right after settlement)', async () => {
    const h = createHarness({ initialVisible: false, delayedVisibility: true });

    h.controller.apply(true);
    await h.flushMicrotasks();
    expect(h.showCalls()).toBe(1);
    expect(h.isVisible()).toBe(false);

    // apply(false) arrives immediately after show() settled while isVisible() is still false.
    h.controller.apply(false);
    expect(h.hideCalls()).toBe(0);
    expect(h.activeTimers()).toBe(1);

    // macOS finishes showing the Dock icon 50 ms later.
    await h.advance(50);
    h.setVisible(true);
    expect(h.hideCalls()).toBe(0);

    // Advancing past DOCK_HIDE_COOLDOWN_MS hides the Dock icon and invokes onHidden.
    await h.advance(DOCK_HIDE_COOLDOWN_MS - 50);
    expect(h.hideCalls()).toBe(1);
    expect(h.isVisible()).toBe(false);
    expect(h.hiddenCallbacks()).toBe(1);
    expect(h.activeTimers()).toBe(0);
  });

  it('does not call hide() after the cooldown if isVisible() stays false after show() resolves', async () => {
    const h = createHarness({ initialVisible: false, delayedVisibility: true });

    h.controller.apply(true);
    await h.flushMicrotasks();
    expect(h.isVisible()).toBe(false);

    h.controller.apply(false);
    expect(h.hideCalls()).toBe(0);
    expect(h.activeTimers()).toBe(1);

    // Visibility never flipped to true; once cooldown expires, reconcile sees !isVisible() and stops.
    await h.advance(DOCK_HIDE_COOLDOWN_MS);
    expect(h.hideCalls()).toBe(0);
    expect(h.hiddenCallbacks()).toBe(0);
    expect(h.activeTimers()).toBe(0);
  });

  it('cancels a pending deferred hide when toggled back to visible', async () => {
    const h = createHarness({ initialVisible: false });

    h.controller.apply(true);
    await h.flushMicrotasks();
    await h.advance(100);
    h.controller.apply(false);
    expect(h.activeTimers()).toBe(1);

    await h.advance(200);
    h.controller.apply(true);
    expect(h.activeTimers()).toBe(0);
    expect(h.showCalls()).toBe(1);

    await h.advance(DOCK_HIDE_COOLDOWN_MS * 2);
    expect(h.hideCalls()).toBe(0);
    expect(h.isVisible()).toBe(true);
    expect(h.hiddenCallbacks()).toBe(0);
  });

  it('retries once after DOCK_HIDE_COOLDOWN_MS when hide() leaves the Dock visible (e.g. startup cooldown)', async () => {
    const h = createHarness({ initialVisible: true, hideBlockedUntil: 1_000 });

    h.controller.apply(false);
    expect(h.hideCalls()).toBe(1);
    expect(h.isVisible()).toBe(true);
    expect(h.hiddenCallbacks()).toBe(0);
    expect(h.activeTimers()).toBe(1);

    await h.advance(DOCK_HIDE_COOLDOWN_MS);
    expect(h.hideCalls()).toBe(2);
    expect(h.isVisible()).toBe(false);
    expect(h.hiddenCallbacks()).toBe(1);
    expect(h.activeTimers()).toBe(0);
  });

  it('does not loop infinitely if hide() still leaves the Dock visible after its single retry', async () => {
    const h = createHarness({ initialVisible: true, hideBlockedUntil: Number.POSITIVE_INFINITY });

    h.controller.apply(false);
    expect(h.hideCalls()).toBe(1);
    expect(h.activeTimers()).toBe(1);

    await h.advance(DOCK_HIDE_COOLDOWN_MS);
    expect(h.hideCalls()).toBe(2);
    expect(h.isVisible()).toBe(true);
    expect(h.hiddenCallbacks()).toBe(0);
    expect(h.activeTimers()).toBe(0);

    await h.advance(DOCK_HIDE_COOLDOWN_MS * 5);
    expect(h.hideCalls()).toBe(2);
  });

  it('cancels pending timers and suppresses in-flight show() completion after dispose()', async () => {
    // Pending deferred-hide timer is cancelled on dispose().
    const deferred = createHarness({ initialVisible: false });
    deferred.controller.apply(true);
    await deferred.flushMicrotasks();
    await deferred.advance(100);
    deferred.controller.apply(false);
    expect(deferred.activeTimers()).toBe(1);

    deferred.controller.dispose();
    expect(deferred.activeTimers()).toBe(0);
    await deferred.advance(DOCK_HIDE_COOLDOWN_MS * 2);
    expect(deferred.hideCalls()).toBe(0);
    expect(deferred.hiddenCallbacks()).toBe(0);

    // An in-flight show() settling after dispose() neither schedules nor hides.
    const inFlight = createHarness({ initialVisible: false, manualShow: true });
    inFlight.controller.apply(true);
    inFlight.controller.apply(false);
    inFlight.controller.dispose();

    await inFlight.resolveNextShow();
    expect(inFlight.activeTimers()).toBe(0);
    expect(inFlight.hideCalls()).toBe(0);

    // Subsequent apply() calls after dispose() are ignored.
    inFlight.controller.apply(false);
    expect(inFlight.hideCalls()).toBe(0);
    expect(inFlight.activeTimers()).toBe(0);
  });
});
