/**
 * Follow the end of a growing thread. While pinned, content growth smoothly chases the scroll root to its end via rAF
 * (or writes directly under reduced motion / width reflows). Only the user releases it: a wheel up, an upward touch
 * swipe or PageUp / ArrowUp / Home outside a text field, clicking/dragging the scrollbar backward, or a scroll that
 * ends more than `PIN_SLACK` px from the end. Scrolling back near the end pins again. A place that moved because the
 * page around it changed its size is not a scroll of the user. `holdPlace` keeps the place while something that the user
 * opened gets its height.
 */

import { useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react';

import { useStaticMotion } from '../components/arc-x/motion/use-static-motion';

export const PIN_SLACK = 48;
/** The jump button shows without new content once the end is this far away. */
export const JUMP_FAR = 400;
/** Exponential smoothing time constant for auto-scroll chase (ms). */
export const CHASE_TAU_MS = 85;
/** Snap directly to target and stop the chase loop below this distance (px). */
export const CHASE_SNAP_PX = 0.75;
const HOLD = 'thread:hold';
/** The place is kept until the thread has one height for this long. */
export const HOLD_MS = 400;
/** An answer that streams never has one height for long. */
export const HOLD_MOST_MS = 1_600;

/** The user opens something at `node`: it stays where it is, and what is new shows under it. */
export function holdPlace(node: Element | null): void {
  node?.dispatchEvent(new Event(HOLD, { bubbles: true }));
}

/** Clamp large frame deltas (e.g. backgrounded tabs) so a single tick never teleports. */
const MAX_DT_MS = 50;
/** The first content of a thread comes in steps; it has all come once no step followed for this long. */
export const SETTLE_QUIET_MS = 300;
/** An answer that streams already is no first content: after this long the end is chased in any case. */
export const SETTLE_MAX_MS = 1_500;
/** This close to the end a step up was no scroll away from it. */
const NUDGE_PX = 2;
/** The longest a smooth scroll to a place takes. */
const AWAY_MS = 1_000;
/** A Tab scrolls to what it focuses, at the latest this long after the key. */
const TAB_MS = 250;

export function nextChaseTop(current: number, target: number, dtMs: number): number {
  const diff = target - current;
  if (Math.abs(diff) <= CHASE_SNAP_PX) return target;
  const dt = Math.max(0, Math.min(dtMs, MAX_DT_MS));
  const alpha = 1 - Math.exp(-dt / CHASE_TAU_MS);
  const next = current + diff * alpha;
  return Math.abs(target - next) <= CHASE_SNAP_PX ? target : next;
}

export interface ScrollMetrics {
  scrollTop: number;
  scrollHeight: number;
  clientHeight: number;
}

export type ScrollCause = 'self' | 'scroll' | 'wheel-up' | 'key-up';

export function distanceToEnd(m: ScrollMetrics): number {
  return Math.max(0, m.scrollHeight - m.clientHeight - m.scrollTop);
}

/** Pinned after this event? */
export function nextPinned(pinned: boolean, m: ScrollMetrics, cause: ScrollCause): boolean {
  if (cause === 'wheel-up' || cause === 'key-up') return false;
  if (cause === 'self') return pinned;
  return distanceToEnd(m) <= PIN_SLACK;
}

export function jumpVisible(pinned: boolean, fresh: boolean, m: ScrollMetrics): boolean {
  return !pinned && (fresh || distanceToEnd(m) > JUMP_FAR);
}

const RELEASE_KEYS = new Set(['PageUp', 'ArrowUp', 'Home']);
const DOWN_KEYS = new Set(['PageDown', 'ArrowDown', 'End']);

function editable(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  return target.isContentEditable || target.tagName === 'TEXTAREA' || target.tagName === 'INPUT';
}

function activatesOnSpace(target: EventTarget | null): boolean {
  const el = target instanceof HTMLElement ? target : target instanceof Node ? target.parentElement : null;
  if (el === null) return false;
  return (
    el.closest(
      'button, summary, select, option, [role="button"], [role="checkbox"], [role="radio"], [role="switch"], [role="menuitem"], [role="option"], [role="tab"]',
    ) !== null
  );
}

function ownsVerticalScroll(target: EventTarget | null, root: HTMLElement, direction: 'up' | 'down' = 'up'): boolean {
  let node: HTMLElement | null =
    target instanceof HTMLElement ? target : target instanceof Node ? target.parentElement : null;
  if (node !== null && node.isConnected && !root.contains(node)) return false;
  while (node !== null && node !== root) {
    const style = getComputedStyle(node);
    const overflowY = style.overflowY || style.overflow;
    const scrollsY = overflowY === 'auto' || overflowY === 'scroll' || overflowY === 'overlay';
    const isScrollContainer = scrollsY || overflowY === 'hidden';
    if (isScrollContainer) {
      const y = style.overscrollBehaviorY || style.overscrollBehavior;
      if (y === 'contain' || y === 'none') return false;
    }
    if (scrollsY && node.scrollHeight > node.clientHeight + 1) {
      if (direction === 'up' && node.scrollTop > 0) return false;
      if (direction === 'down' && node.scrollTop + node.clientHeight < node.scrollHeight - 1) return false;
    }
    node = node.parentElement;
  }
  return true;
}

function touchTarget(point: Touch, fallback: EventTarget | null): EventTarget | null {
  return (point.target as EventTarget | null | undefined) ?? fallback;
}

/** Scroll place per conversation, for this window only. */
const places = new Map<string, { top: number; pinned: boolean }>();

/** Mounted threads per scroll root. */
const placing = new WeakMap<HTMLElement, number>();

/** A mounted thread places this root itself (its end, or where it was left), so the shell's page swap must not. */
export function placesOwnScroll(root: HTMLElement): boolean {
  return (placing.get(root) ?? 0) > 0;
}

/** What lets go of the end of the thread in a root. */
const leaving = new WeakMap<HTMLElement, () => void>();

/**
 * Before a place away from the end is shown for the user: a card they go to, a report they open there. The thread stays
 * where it is put, also while it grows, until they come back to its end.
 */
export function leaveEnd(root: HTMLElement | null): void {
  if (root !== null) leaving.get(root)?.();
}

export interface StickToBottom {
  /** The node whose size changes are followed (the message column). */
  contentRef: (node: HTMLElement | null) => void;
  pinned: boolean;
  /** New content arrived while released. */
  fresh: boolean;
  showJump: boolean;
  /** Scroll to the end (smooth unless `instant`) and pin. */
  jump: (instant?: boolean) => void;
  /** Pin and go to the end at once (a send). */
  pin: () => void;
  /** The message box, when it stands in the scroll root: a box that gets taller does not cover the end. */
  dockRef: (node: HTMLElement | null) => void;
}

export interface StickOptions {
  /**
   * What stands at the end now, by identity: `fresh` is set when one of these changes, not when the column grows.
   * Null while nothing is loaded: the first content is then shown at its end at once, also when it comes in steps.
   * Left out, each growth is new content.
   */
  newest?: readonly unknown[] | null;
}

const isSame = (a: readonly unknown[], b: readonly unknown[]): boolean =>
  a.length === b.length && a.every((item, index) => Object.is(item, b[index]));

/**
 * Whether a backward jump during an active chase came from the user rather than a layout shrink (scroll anchoring or
 * clamping to a shorter end). A shrink of `shrink` px can explain a drop of up to `shrink` px (plus rounding).
 */
function isUserScrollBack(m: ScrollMetrics, lastWritten: number, lastScrollHeight: number): boolean {
  const drop = lastWritten - m.scrollTop;
  if (drop <= 2) return false;
  const shrink = Math.max(0, lastScrollHeight - m.scrollHeight);
  return drop > shrink + 2 && distanceToEnd(m) > 2;
}

/** A place that `holdPlace` keeps. */
interface Hold {
  timer: number | undefined;
  /** When it ends at the latest. */
  latest: number;
  /** Something new came at the end meanwhile. */
  isNew: boolean;
}

interface ChaseState {
  frame: number;
  pos: number;
  lastTs: number | null;
  lastWritten: number;
  lastScrollHeight: number;
  prevOverflowAnchor: string;
}

export function useStickToBottom(root: HTMLElement | null, key: string, { newest }: StickOptions = {}): StickToBottom {
  const staticMotion = useStaticMotion();
  const staticMotionRef = useRef(staticMotion);
  staticMotionRef.current = staticMotion;
  useLayoutEffect(() => {
    staticMotionRef.current = staticMotion;
  }, [staticMotion]);

  const [pinned, setPinned] = useState(true);
  const [fresh, setFresh] = useState(false);
  const [far, setFar] = useState(false);
  /** Something stands below the window. */
  const [below, setBelow] = useState(false);
  const pinnedRef = useRef(true);
  const chase = useRef<ChaseState | null>(null);
  const ownTop = useRef<number | null>(null);
  /**
   * The user went up, by touch or by wheel, key or scrollbar: a place near the end pins again only on the way down. So
   * a slow scroll gets away from an answer that streams.
   */
  const upHold = useRef<'touch' | 'step' | null>(null);
  /** Until when a scroll away from the end is on its way: its first steps are still near the end. */
  const awayUntil = useRef(0);
  const hold = useRef<Hold | null>(null);
  /** Held on the scrollbar, or elsewhere on the page. */
  const pointer = useRef<'bar' | 'page' | null>(null);
  const tabbedAt = useRef(-TAB_MS);
  /** The root as last seen. */
  const last = useRef<ScrollMetrics>({ scrollTop: 0, scrollHeight: 0, clientHeight: 0 });
  /** Until when growth is the first content, and the last moment it can be. */
  const settling = useRef({ until: 0, latest: 0 });
  /** The place a left thread is put back to. */
  const [restored, setRestored] = useState<{ top: number } | null>(null);
  const newestRef = useRef<readonly unknown[] | null>(null);
  const tracks = useRef(false);
  tracks.current = newest !== undefined;
  // The node lives in a ref: in state, or in a closure an older render left, it would keep a left thread's DOM alive.
  const contentNode = useRef<HTMLElement | null>(null);
  const [contentSet, setContentSet] = useState(0);
  const contentRef = useCallback((node: HTMLElement | null): void => {
    contentNode.current = node;
    setContentSet((count) => count + 1);
  }, []);
  const dockNode = useRef<HTMLElement | null>(null);
  const [dockSet, setDockSet] = useState(0);
  const dockRef = useCallback((node: HTMLElement | null): void => {
    dockNode.current = node;
    setDockSet((count) => count + 1);
  }, []);

  const metrics = useCallback(
    (): ScrollMetrics =>
      root === null
        ? { scrollTop: 0, scrollHeight: 0, clientHeight: 0 }
        : { scrollTop: root.scrollTop, scrollHeight: root.scrollHeight, clientHeight: root.clientHeight },
    [root],
  );

  const look = useCallback((m: ScrollMetrics): void => {
    const distance = distanceToEnd(m);
    setFar(distance > JUMP_FAR);
    setBelow(distance > NUDGE_PX);
  }, []);

  const apply = useCallback(
    (next: boolean): void => {
      pinnedRef.current = next;
      setPinned(next);
      if (next) setFresh(false);
      look(metrics());
    },
    [metrics, look],
  );

  const measure = useCallback((): void => {
    last.current = metrics();
  }, [metrics]);

  const endHold = useCallback((): boolean => {
    const held = hold.current;
    if (held === null) return false;
    window.clearTimeout(held.timer);
    hold.current = null;
    if (held.isNew) setFresh(true);
    return true;
  }, []);

  /** Starts the wait for one height again; the end is followed after it when it is still near. */
  const keepHold = useCallback(
    (held: Hold): void => {
      window.clearTimeout(held.timer);
      held.timer = window.setTimeout(
        () => {
          endHold();
          if (!pinnedRef.current) apply(distanceToEnd(metrics()) <= PIN_SLACK);
        },
        Math.min(HOLD_MS, held.latest - performance.now()),
      );
    },
    [endHold, apply, metrics],
  );

  /** The page around the place changed its size and no hand is on it: that moved the place, not the user. */
  const isLayout = useCallback(
    (m: ScrollMetrics): boolean =>
      (m.scrollHeight !== last.current.scrollHeight || m.clientHeight !== last.current.clientHeight) &&
      pointer.current === null &&
      performance.now() - tabbedAt.current >= TAB_MS,
    [],
  );

  const stopChase = useCallback((): void => {
    const state = chase.current;
    if (state === null) return;
    if (typeof cancelAnimationFrame === 'function') cancelAnimationFrame(state.frame);
    if (root !== null) root.style.overflowAnchor = state.prevOverflowAnchor;
    chase.current = null;
  }, [root]);

  const putAt = useCallback(
    (top: number): void => {
      if (root === null) return;
      ownTop.current = top;
      root.scrollTop = top;
      ownTop.current = root.scrollTop;
      measure();
    },
    [root, measure],
  );

  const toEnd = useCallback((): void => {
    stopChase();
    if (root !== null) putAt(Math.max(0, root.scrollHeight - root.clientHeight));
  }, [root, stopChase, putAt]);

  const chaseToEnd = useCallback((): void => {
    if (root === null) return;
    if (staticMotionRef.current || typeof requestAnimationFrame !== 'function') {
      toEnd();
      return;
    }
    const target = Math.max(0, root.scrollHeight - root.clientHeight);
    if (Math.abs(target - root.scrollTop) <= CHASE_SNAP_PX) {
      toEnd();
      return;
    }
    if (chase.current !== null) return;

    const startTop = root.scrollTop;
    const state: ChaseState = {
      frame: 0,
      pos: startTop,
      lastTs: null,
      lastWritten: startTop,
      lastScrollHeight: root.scrollHeight,
      prevOverflowAnchor: root.style.overflowAnchor,
    };
    root.style.overflowAnchor = 'none';
    chase.current = state;

    const step = (now: number): void => {
      if (chase.current !== state) return;
      if (staticMotionRef.current) {
        toEnd();
        return;
      }
      const m = metrics();
      const maxTop = Math.max(0, m.scrollHeight - m.clientHeight);

      if (m.scrollTop < state.lastWritten - 2) {
        if (!isLayout(m) && isUserScrollBack(m, state.lastWritten, state.lastScrollHeight)) {
          stopChase();
          apply(false);
          return;
        }
        state.pos = m.scrollTop;
        state.lastWritten = m.scrollTop;
        state.lastScrollHeight = m.scrollHeight;
      } else if (m.scrollTop > state.lastWritten + 2) {
        state.pos = m.scrollTop;
      }

      const dt = state.lastTs === null ? 16 : now - state.lastTs;
      state.lastTs = now;
      const next = nextChaseTop(state.pos, maxTop, dt);
      state.pos = next;
      ownTop.current = next;
      state.lastWritten = next;
      state.lastScrollHeight = m.scrollHeight;
      root.scrollTop = next;
      const applied = root.scrollTop;
      ownTop.current = applied;
      state.lastWritten = applied;
      state.lastScrollHeight = root.scrollHeight;
      measure();

      if (Math.abs(maxTop - next) <= CHASE_SNAP_PX || Math.abs(maxTop - applied) <= CHASE_SNAP_PX) {
        stopChase();
        if (Math.abs(maxTop - applied) > 0) {
          ownTop.current = maxTop;
          root.scrollTop = maxTop;
          ownTop.current = root.scrollTop;
        }
        return;
      }
      state.frame = requestAnimationFrame(step);
    };

    state.frame = requestAnimationFrame(step);
  }, [root, metrics, measure, isLayout, apply, toEnd, stopChase]);

  /** The end moved: at once while the first content comes, with the chase after it. */
  const follow = useCallback((): void => {
    // The scrollbar under the pointer moves by hand alone.
    if (pointer.current === 'bar') return;
    const running = chase.current;
    if (running !== null && root !== null && isLayout(metrics())) {
      running.pos = root.scrollTop;
      running.lastWritten = root.scrollTop;
      running.lastScrollHeight = root.scrollHeight;
    }
    const now = performance.now();
    if (now < settling.current.until) {
      settling.current.until = Math.min(settling.current.latest, now + SETTLE_QUIET_MS);
      toEnd();
    } else chaseToEnd();
  }, [root, metrics, isLayout, toEnd, chaseToEnd]);

  useLayoutEffect(() => {
    if (root === null) return;
    placing.set(root, (placing.get(root) ?? 0) + 1);
    return () => {
      const count = (placing.get(root) ?? 1) - 1;
      if (count > 0) placing.set(root, count);
      else placing.delete(root);
    };
  }, [root]);

  useLayoutEffect(() => {
    stopChase();
    setFresh(false);
    upHold.current = null;
    awayUntil.current = 0;
    pointer.current = null;
    newestRef.current = null;
    settling.current = tracks.current ? { until: Infinity, latest: Infinity } : { until: 0, latest: 0 };
    measure();
    const place = places.get(key);
    if (place !== undefined && !place.pinned && root !== null) {
      putAt(place.top);
      setRestored({ top: place.top });
      apply(false);
    } else {
      apply(true);
      toEnd();
    }
    return () => {
      stopChase();
      endHold();
      upHold.current = null;
      if (root !== null) places.set(key, { top: root.scrollTop, pinned: pinnedRef.current });
    };
  }, [key, root, apply, putAt, toEnd, stopChase, endHold, measure]);

  // Again in the render that follows at once: a message can be shorter once it has measured itself, and it stands above.
  useLayoutEffect(() => {
    if (restored !== null && !pinnedRef.current) putAt(restored.top);
  }, [restored, putAt]);

  useLayoutEffect(() => {
    if (newest === undefined || newest === null) return;
    const before = newestRef.current;
    newestRef.current = newest;
    if (before === null) {
      const now = performance.now();
      settling.current = { until: now + SETTLE_QUIET_MS, latest: now + SETTLE_MAX_MS };
    } else if (!pinnedRef.current && !isSame(before, newest)) {
      if (hold.current !== null) hold.current.isNew = true;
      else setFresh(true);
    }
  });

  useEffect(() => {
    if (root === null) return;
    const targetWindow = root.ownerDocument.defaultView ?? window;
    const release = (by: 'touch' | 'step'): void => {
      upHold.current = by;
      stopChase();
      endHold();
      if (pinnedRef.current) apply(false);
    };
    const onHold = (): void => {
      let held = hold.current;
      if (held === null) {
        if (!pinnedRef.current) return;
        upHold.current = null;
        stopChase();
        apply(false);
        held = { timer: undefined, latest: 0, isNew: false };
        hold.current = held;
      }
      held.latest = performance.now() + HOLD_MOST_MS;
      keepHold(held);
    };
    const clearUpHold = (): void => {
      awayUntil.current = 0;
      const held = endHold();
      if (upHold.current === null && !held) return;
      upHold.current = null;
      if (!pinnedRef.current && distanceToEnd(metrics()) <= PIN_SLACK) apply(true);
    };
    const onWheel = (event: WheelEvent): void => {
      if (event.ctrlKey) return;
      if (event.deltaY < 0) {
        if (ownsVerticalScroll(event.target, root, 'up')) release('step');
      } else if (event.deltaY > 0) {
        if (ownsVerticalScroll(event.target, root, 'down')) clearUpHold();
      }
    };
    const onKey = (event: KeyboardEvent): void => {
      if (event.defaultPrevented) return;
      if (!(event.target instanceof Node) || !root.contains(event.target)) return;
      if (event.key === 'Tab') {
        tabbedAt.current = performance.now();
        if (upHold.current === 'step') upHold.current = null;
      }
      if (editable(event.target)) return;
      if (event.key === ' ' && activatesOnSpace(event.target)) return;
      if (RELEASE_KEYS.has(event.key) || (event.key === ' ' && event.shiftKey)) {
        if (ownsVerticalScroll(event.target, root, 'up')) release('step');
      } else if (DOWN_KEYS.has(event.key) || (event.key === ' ' && !event.shiftKey)) {
        if (ownsVerticalScroll(event.target, root, 'down')) clearUpHold();
      }
    };
    const letGo = (): void => {
      targetWindow.removeEventListener('pointerup', letGo);
      targetWindow.removeEventListener('pointercancel', letGo);
      targetWindow.removeEventListener('pointermove', onPointerMove);
      const held = pointer.current;
      pointer.current = null;
      if (held === 'bar' && pinnedRef.current) follow();
    };
    // Some scrollbars keep the end of a press to themselves.
    const onPointerMove = (event: PointerEvent): void => {
      if (event.buttons === 0) letGo();
    };
    const onPointerDown = (event: PointerEvent): void => {
      pointer.current = 'page';
      targetWindow.addEventListener('pointerup', letGo);
      targetWindow.addEventListener('pointercancel', letGo);
      targetWindow.addEventListener('pointermove', onPointerMove);
      if (event.target !== root) return;
      const rect = root.getBoundingClientRect();
      const onScrollbar =
        event.clientX >= rect.left + root.clientLeft + root.clientWidth || event.clientX < rect.left + root.clientLeft;
      if (onScrollbar) {
        pointer.current = 'bar';
        awayUntil.current = 0;
        upHold.current = null;
        endHold();
        if (chase.current !== null) stopChase();
      }
    };
    const touch: {
      active: boolean;
      id: number;
      minY: number;
      anchorX: number;
      maxY: number;
      downAnchorX: number;
      target: EventTarget | null;
    } = {
      active: false,
      id: 0,
      minY: 0,
      anchorX: 0,
      maxY: 0,
      downAnchorX: 0,
      target: null,
    };
    const canTrackTouch = (target: EventTarget | null, direction: 'up' | 'down' = 'up'): boolean =>
      !editable(target) && ownsVerticalScroll(target, root, direction);
    const canStartTouch = (target: EventTarget | null): boolean =>
      !editable(target) && (ownsVerticalScroll(target, root, 'up') || ownsVerticalScroll(target, root, 'down'));
    const resetTouch = (point: Touch, target: EventTarget | null): void => {
      touch.active = true;
      touch.id = point.identifier;
      touch.minY = point.clientY;
      touch.anchorX = point.clientX;
      touch.maxY = point.clientY;
      touch.downAnchorX = point.clientX;
      touch.target = target;
    };
    const findTouch = (list: TouchList, id: number): Touch | undefined => {
      for (let i = 0; i < list.length; i += 1) {
        const item = list[i];
        if (item !== undefined && item.identifier === id) return item;
      }
      return undefined;
    };
    const onTouchStart = (event: TouchEvent): void => {
      const first = event.touches[0];
      if (first === undefined || !canStartTouch(event.target)) {
        touch.active = false;
        touch.target = null;
        return;
      }
      const target = touchTarget(first, event.target);
      if (target !== event.target && !canStartTouch(target)) {
        touch.active = false;
        touch.target = null;
        return;
      }
      resetTouch(first, target);
    };
    const onTouchMove = (event: TouchEvent): void => {
      if (!touch.active) return;
      const point = findTouch(event.touches, touch.id);
      if (point === undefined) {
        const fallback = event.touches[0];
        const fallbackTarget = fallback === undefined ? null : touchTarget(fallback, event.target);
        if (fallback === undefined || !canStartTouch(fallbackTarget)) {
          touch.active = false;
          touch.target = null;
          return;
        }
        resetTouch(fallback, fallbackTarget);
        return;
      }
      if (point.clientY > touch.maxY) {
        touch.maxY = point.clientY;
        touch.downAnchorX = point.clientX;
      }
      if (point.clientY < touch.minY) {
        touch.minY = point.clientY;
        touch.anchorX = point.clientX;
      }
      const dyDown = touch.maxY - point.clientY;
      const dxDown = Math.abs(point.clientX - touch.downAnchorX);
      if (dyDown > 2 && dyDown >= dxDown) {
        const currentTarget = touchTarget(point, touch.target);
        if (!canTrackTouch(currentTarget, 'down')) {
          touch.maxY = point.clientY;
          touch.downAnchorX = point.clientX;
          return;
        }
        clearUpHold();
        touch.minY = point.clientY;
        touch.anchorX = point.clientX;
        touch.maxY = point.clientY;
        touch.downAnchorX = point.clientX;
        return;
      }
      const dy = point.clientY - touch.minY;
      const dx = Math.abs(point.clientX - touch.anchorX);
      if (dy > 2 && dy >= dx) {
        const currentTarget = touchTarget(point, touch.target);
        if (!canTrackTouch(currentTarget, 'up')) {
          touch.minY = point.clientY;
          touch.anchorX = point.clientX;
          return;
        }
        release('touch');
      }
    };
    const onTouchEnd = (event: TouchEvent): void => {
      if (!touch.active) return;
      if (findTouch(event.touches, touch.id) !== undefined) return;
      const remaining = event.touches[0];
      const remainingTarget = remaining === undefined ? null : touchTarget(remaining, event.target);
      if (remaining !== undefined && canStartTouch(remainingTarget)) {
        resetTouch(remaining, remainingTarget);
      } else {
        touch.active = false;
        touch.target = null;
      }
    };
    const onScroll = (): void => {
      const m = metrics();
      const before = last.current;
      const isMoved = isLayout(m);
      last.current = m;
      const activeChase = chase.current;
      if (activeChase !== null) {
        if (Math.abs(m.scrollTop - activeChase.lastWritten) <= 1.5) return;
        if (m.scrollTop < activeChase.lastWritten - 2) {
          if (!isMoved && isUserScrollBack(m, activeChase.lastWritten, activeChase.lastScrollHeight)) {
            stopChase();
            apply(false);
          } else {
            activeChase.pos = m.scrollTop;
            activeChase.lastWritten = m.scrollTop;
            activeChase.lastScrollHeight = m.scrollHeight;
          }
          return;
        }
        activeChase.pos = Math.max(activeChase.pos, m.scrollTop);
        activeChase.lastWritten = m.scrollTop;
        activeChase.lastScrollHeight = m.scrollHeight;
        return;
      }
      if (ownTop.current !== null && Math.abs(m.scrollTop - ownTop.current) <= 1.5) {
        ownTop.current = null;
        return;
      }
      ownTop.current = null;
      if (pinnedRef.current && isMoved) {
        follow();
        return;
      }
      if (hold.current !== null || performance.now() < awayUntil.current) {
        look(m);
        return;
      }
      if (pointer.current === 'bar') upHold.current = m.scrollTop < before.scrollTop ? 'step' : null;
      if (upHold.current === 'touch' || (upHold.current === 'step' && distanceToEnd(m) > NUDGE_PX)) {
        if (pinnedRef.current) apply(false);
        else look(m);
        return;
      }
      const next = nextPinned(pinnedRef.current, m, 'scroll');
      if (next !== pinnedRef.current) apply(next);
      else look(m);
    };
    root.addEventListener('wheel', onWheel, { passive: true });
    targetWindow.addEventListener('keydown', onKey);
    root.addEventListener('pointerdown', onPointerDown, { passive: true });
    root.addEventListener('touchstart', onTouchStart, { passive: true });
    root.addEventListener('touchmove', onTouchMove, { passive: true });
    root.addEventListener('touchend', onTouchEnd, { passive: true });
    root.addEventListener('touchcancel', onTouchEnd, { passive: true });
    root.addEventListener('scroll', onScroll, { passive: true });
    root.addEventListener(HOLD, onHold);
    return () => {
      pointer.current = null;
      letGo();
      root.removeEventListener('wheel', onWheel);
      targetWindow.removeEventListener('keydown', onKey);
      root.removeEventListener('pointerdown', onPointerDown);
      root.removeEventListener('touchstart', onTouchStart);
      root.removeEventListener('touchmove', onTouchMove);
      root.removeEventListener('touchend', onTouchEnd);
      root.removeEventListener('touchcancel', onTouchEnd);
      root.removeEventListener('scroll', onScroll);
      root.removeEventListener(HOLD, onHold);
    };
  }, [root, metrics, isLayout, look, apply, follow, stopChase, endHold, keepHold]);

  useEffect(() => {
    // Follow the node from the render after the ref set it, not from the first one.
    const content = contentSet === 0 ? null : contentNode.current;
    if (content === null || typeof ResizeObserver !== 'function') return;
    const first = content.getBoundingClientRect();
    let lastHeight = first.height;
    let lastWidth = first.width;
    const observer = new ResizeObserver(() => {
      const box = content.getBoundingClientRect();
      // A column that got narrower is taller without any new message.
      const widthChanged = box.width !== lastWidth;
      const grew = box.height > lastHeight && !widthChanged;
      const shrank = box.height < lastHeight;
      lastHeight = box.height;
      lastWidth = box.width;
      if (pinnedRef.current) {
        if (widthChanged) toEnd();
        else follow();
      } else if (hold.current !== null) {
        keepHold(hold.current);
      } else if (shrank && upHold.current === null && distanceToEnd(metrics()) <= NUDGE_PX) {
        // What was opened at the end is closed again, and no scroll tells that this is the end.
        apply(true);
      } else {
        look(metrics());
        if (grew && !tracks.current) setFresh(true);
      }
      measure();
    });
    observer.observe(content);
    return () => observer.disconnect();
  }, [contentSet, metrics, measure, look, apply, toEnd, follow, keepHold]);

  useEffect(() => {
    const dock = dockSet === 0 ? null : dockNode.current;
    if (dock === null || root === null || typeof ResizeObserver !== 'function') return;
    // At once: a chase after each line that is typed would move the thread all the time.
    const observer = new ResizeObserver(() => {
      if (pinnedRef.current && chase.current === null && pointer.current !== 'bar') toEnd();
      else {
        look(metrics());
        measure();
      }
    });
    observer.observe(dock);
    observer.observe(root);
    return () => observer.disconnect();
  }, [root, dockSet, metrics, measure, look, toEnd]);

  const jump = useCallback(
    (instant = false): void => {
      upHold.current = null;
      settling.current.until = 0;
      awayUntil.current = 0;
      endHold();
      apply(true);
      if (instant || staticMotionRef.current || typeof requestAnimationFrame !== 'function') toEnd();
      else chaseToEnd();
    },
    [apply, endHold, toEnd, chaseToEnd],
  );

  const pin = useCallback((): void => {
    upHold.current = null;
    settling.current.until = 0;
    awayUntil.current = 0;
    endHold();
    apply(true);
    chaseToEnd();
  }, [apply, endHold, chaseToEnd]);

  useLayoutEffect(() => {
    if (root === null) return;
    const leave = (): void => {
      stopChase();
      endHold();
      upHold.current = null;
      settling.current.until = 0;
      awayUntil.current = performance.now() + AWAY_MS;
      if (pinnedRef.current) apply(false);
    };
    leaving.set(root, leave);
    return () => {
      if (leaving.get(root) === leave) leaving.delete(root);
    };
  }, [root, apply, stopChase, endHold]);

  return {
    contentRef,
    pinned,
    fresh,
    showJump: !pinned && ((fresh && below) || far),
    jump,
    pin,
    dockRef,
  };
}
