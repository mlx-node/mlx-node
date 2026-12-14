import { AppWindow, Bot, Globe, Hand, PanelRight, PanelRightClose, Plus, Server, Square, X } from 'lucide-react';
import {
  animate,
  AnimatePresence,
  type AnimationPlaybackControls,
  motion,
  type MotionValue,
  useMotionValue,
  useTransform,
} from 'motion/react';
import {
  type KeyboardEvent,
  type MouseEvent,
  type ReactElement,
  useCallback,
  useEffect,
  useId,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  useSyncExternalStore,
} from 'react';
import { useLocation } from 'react-router-dom';

import { IconButton } from '../components/arc-x/icon-button/icon-button';
import { LiveDot } from '../components/arc-x/live-dot/live-dot';
import { motionX } from '../components/arc-x/motion/motion';
import { useStaticMotion } from '../components/arc-x/motion/use-static-motion';
import { PaneDivider } from '../components/arc-x/pane-divider/pane-divider';
import { motionTokens } from '../components/arc/motion-tokens';
import { Tooltip } from '../components/arc/tooltip/tooltip';
import { BROWSER } from '../lib/browser-strings';
import { fill } from '../lib/chat-strings';
import { isMacPlatform } from '../lib/platform';
import { useRemoteSnapshot } from '../lib/remote';
import { hostLabel } from '../lib/web-address';
import { keyCommand, type WebCommand } from '../lib/web-commands';
import {
  defaultPaneWidth,
  fitPaneWidth,
  PANE_HIDE_PAST_PX,
  paneLimits,
  readPaneWidth,
  storePaneWidth,
} from '../lib/web-pane-size';
import { WEB, withKeys } from '../lib/web-strings';
import {
  activateTab,
  agentTabAction,
  agentTabOf,
  applyAgentTabMessage,
  closeTab,
  dropAgentTabs,
  onAgentTab,
  onWebCommand,
  onWebPeek,
  openEmptyTab,
  openWebView,
  setPaneShown,
  setScreenConversation,
  showAgentTab,
  type TabMeta,
  togglePane,
  useWebPane,
  type WebPaneState,
  type WebTab,
  webViewAvailable,
} from '../lib/web-view';
import { useChatHost } from '../pages/chat/use-chat-host';
import { agentDot, agentView, type AgentView } from './agent-bar';
import { type AppCommand, useCommands } from './commands';
import { tabButtonId, tabPanelId, TabPage, type TabRunner } from './web-page';
import styles from './web-pane.module.css';

/** px a tab grows to; past the room of the row the tabs share it. */
const TAB_WIDTH = 184;
/** px the surface travels as it comes in and goes. */
const SLIDE = 24;

function subscribeResize(listener: () => void): () => void {
  window.addEventListener('resize', listener);
  return () => window.removeEventListener('resize', listener);
}

function windowWidth(): number {
  return window.innerWidth;
}

function tabTitle(tab: WebTab, meta: TabMeta | undefined): string {
  if (tab.kind === 'empty') return WEB.empty.tab;
  if (meta !== undefined && meta.title !== '') return meta.title;
  if (tab.kind === 'preview') return WEB.preview.title;
  // An agent tab before its first page: `about:blank` has no host.
  const host = hostLabel(meta?.url ?? tab.src);
  return host === '' ? WEB.pane.newTab : host;
}

function TabIcon({ tab }: { tab: WebTab }): ReactElement {
  const props = { size: 14, strokeWidth: 1.75, 'aria-hidden': true } as const;
  if (tab.kind === 'local') return <Server {...props} />;
  if (tab.kind === 'preview') return <AppWindow {...props} />;
  if (tab.kind === 'agent') return <Bot {...props} />;
  return <Globe {...props} />;
}

const AGENT_SUFFIX: Readonly<Partial<Record<AgentView, string>>> = {
  driving: BROWSER.tabSuffix.driving,
  asking: BROWSER.tabSuffix.asking,
  user: BROWSER.tabSuffix.user,
};

/** The conversations that wait on the user now: an agent tab of one that the agent drives is `asking`. */
function useWaitingConversations(): ReadonlySet<string> {
  const active = useChatHost().state?.active;
  return useMemo(() => {
    const out = new Set<string>();
    for (const item of active ?? []) if (item.waiting) out.add(item.conversationId);
    return out;
  }, [active]);
}

/** The conversation the window shows: the Chat page's `c`. */
function useScreenConversation(): string | null {
  const location = useLocation();
  if (location.pathname !== '/chat') return null;
  const id = new URLSearchParams(location.search).get('c');
  return id === null || id === '' ? null : id;
}

/** The row of tabs: each a tab with its icon, its title and a close button; then New tab and Hide. */
/**
 * The tab in front's highlight: one element under the tabs that glides to the tab brought up. It follows the tabs as
 * they grow, shrink and move, measured, never by a layout animation: tabs that open and close change the row's layout
 * while a shared-layout animation would be measuring it.
 */
function useIndicator(
  list: { current: HTMLDivElement | null },
  active: number | null,
  count: number,
  still: boolean,
): { x: MotionValue<number>; width: MotionValue<number> } {
  const x = useMotionValue(0);
  const width = useMotionValue(0);
  const gliding = useRef<AnimationPlaybackControls[]>([]);
  const shown = useRef<number | null>(null);

  const measure = useCallback((): { x: number; width: number } | null => {
    if (active === null) return null;
    const slot = list.current?.querySelector<HTMLElement>(`#${tabButtonId(active)}`)?.parentElement ?? null;
    return slot === null ? null : { x: slot.offsetLeft, width: slot.offsetWidth };
  }, [list, active]);

  const jump = useCallback((): void => {
    const rect = measure();
    if (rect === null) return;
    x.jump(rect.x);
    width.jump(rect.width);
  }, [measure, x, width]);

  useLayoutEffect(() => {
    const from = shown.current;
    shown.current = active;
    for (const controls of gliding.current) controls.stop();
    gliding.current = [];
    const rect = measure();
    // A tab that just opened grows from nothing: the highlight grows with it instead of gliding to a sliver.
    if (rect === null || from === null || from === active || still || rect.width < 8) {
      jump();
      return;
    }
    const settle = (): void => {
      gliding.current = [];
      jump();
    };
    gliding.current = [
      animate(x, rect.x, motionTokens.spring.morph),
      animate(width, rect.width, { ...motionTokens.spring.morph, onComplete: settle }),
    ];
  }, [active, measure, jump, still, x, width]);

  useEffect(() => {
    const row = list.current;
    if (row === null || typeof ResizeObserver === 'undefined') return;
    const observer = new ResizeObserver(() => {
      if (gliding.current.length === 0) jump();
    });
    for (const child of row.children) observer.observe(child);
    return () => observer.disconnect();
  }, [list, count, jump]);

  useEffect(
    () => () => {
      for (const controls of gliding.current) controls.stop();
    },
    [],
  );
  return { x, width };
}

function TabStrip({
  pane,
  mac,
  waiting,
}: {
  pane: WebPaneState;
  mac: boolean;
  waiting: ReadonlySet<string>;
}): ReactElement {
  const still = useStaticMotion();
  const list = useRef<HTMLDivElement | null>(null);
  const indicator = useIndicator(list, pane.active, pane.tabs.length, still);

  const onListKey = (event: KeyboardEvent<HTMLDivElement>): void => {
    const at = pane.tabs.findIndex((tab) => tab.id === pane.active);
    let next: number | null = null;
    if (event.key === 'ArrowRight') next = (at + 1) % pane.tabs.length;
    else if (event.key === 'ArrowLeft') next = (at - 1 + pane.tabs.length) % pane.tabs.length;
    else if (event.key === 'Home') next = 0;
    else if (event.key === 'End') next = pane.tabs.length - 1;
    const tab = next === null ? undefined : pane.tabs[next];
    if (tab === undefined) return;
    event.preventDefault();
    activateTab(tab.id);
    list.current?.querySelector<HTMLElement>(`#${tabButtonId(tab.id)}`)?.focus();
  };

  const grow = still
    ? { duration: motionTokens.duration.fast, ease: motionTokens.ease.standard }
    : motionTokens.spring.snappy;
  const collapse = { duration: motionTokens.duration.fast, ease: motionTokens.ease.standard };
  return (
    <div className={styles.strip}>
      <div ref={list} className={styles.tabs} role="tablist" aria-label={WEB.pane.tabs} onKeyDown={onListKey}>
        <motion.span
          className={styles.indicator}
          style={{ x: indicator.x, width: indicator.width }}
          aria-hidden="true"
        />
        <AnimatePresence initial={false}>
          {pane.tabs.map((tab) => {
            const active = tab.id === pane.active;
            const meta = pane.meta[tab.id];
            const title = tabTitle(tab, meta);
            const dot = tab.kind === 'local' && meta !== undefined && meta.status !== 'loading' ? meta.status : null;
            const view = tab.kind === 'agent' ? agentView(pane.agents[tab.id], waiting.has(tab.conv)) : null;
            const live = view === null ? null : agentDot(view);
            const suffix = view === null ? undefined : AGENT_SUFFIX[view];
            const closeTip =
              view === 'driving' || view === 'asking' || view === 'user'
                ? BROWSER.closeLive
                : withKeys(WEB.pane.closeTab, WEB.keys.closeTab, mac);
            return (
              <motion.div
                key={tab.id}
                className={styles.tabSlot}
                data-active={active ? '' : undefined}
                initial={still ? { opacity: 0 } : { maxWidth: 0, opacity: 0 }}
                animate={{ maxWidth: TAB_WIDTH, opacity: 1, transition: grow }}
                exit={still ? { opacity: 0, transition: collapse } : { maxWidth: 0, opacity: 0, transition: collapse }}
                onAuxClick={(event: MouseEvent<HTMLDivElement>) => {
                  if (event.button === 1) closeTab(tab.id);
                }}
              >
                <button
                  type="button"
                  role="tab"
                  id={tabButtonId(tab.id)}
                  aria-selected={active}
                  aria-controls={tabPanelId(tab.id)}
                  tabIndex={active ? 0 : -1}
                  className={styles.tab}
                  title={title}
                  onClick={() => activateTab(tab.id)}
                >
                  <span className={styles.tabIcon} data-idle={view === 'idle' ? '' : undefined}>
                    <TabIcon tab={tab} />
                  </span>
                  <span className={styles.tabTitle}>{title}</span>
                  {live !== null && suffix !== undefined ? (
                    <LiveDot tone={live.tone} pulse={live.pulse} size={6} label={suffix} className={styles.agentDot} />
                  ) : null}
                  {dot !== null ? (
                    <span
                      className={styles.dot}
                      data-tone={dot === 'failed' ? 'danger' : 'success'}
                      role="img"
                      aria-label={dot === 'failed' ? WEB.local.down : WEB.local.up}
                    />
                  ) : null}
                </button>
                <Tooltip content={closeTip}>
                  <button
                    type="button"
                    className={styles.tabClose}
                    aria-label={fill(WEB.pane.closeNamed, { title })}
                    tabIndex={-1}
                    onClick={() => closeTab(tab.id)}
                  >
                    <X size={12} strokeWidth={2} aria-hidden="true" />
                  </button>
                </Tooltip>
              </motion.div>
            );
          })}
        </AnimatePresence>
      </div>
      <IconButton label={WEB.pane.newTab} icon={<Plus size={16} strokeWidth={1.75} />} onClick={() => openEmptyTab()} />
      <IconButton
        label={WEB.pane.hide}
        tooltip={withKeys(WEB.pane.hide, WEB.keys.pane, mac)}
        icon={<PanelRightClose size={16} strokeWidth={1.75} />}
        onClick={() => setPaneShown(false)}
      />
    </div>
  );
}

/** Command palette actions for Peek and the active agent browser tab. */
export function peekCommands(input: {
  pane: WebPaneState;
  waiting: ReadonlySet<string>;
  screen: string | null;
  mac: boolean;
}): AppCommand[] {
  const { pane, waiting, screen, mac } = input;
  const commands: AppCommand[] = [
    {
      id: 'peek:toggle',
      label: pane.shown ? WEB.pane.hide : WEB.pane.show,
      group: WEB.pane.region,
      keywords: ['peek', 'browser', 'pane', 'web'],
      shortcut: mac ? '⌥ ⌘ B' : 'Ctrl Alt B',
      icon: pane.shown ? <PanelRightClose size={16} strokeWidth={1.75} /> : <PanelRight size={16} strokeWidth={1.75} />,
      run: () => togglePane(),
    },
    {
      id: 'peek:new-tab',
      label: WEB.commands.newTab,
      group: WEB.pane.region,
      keywords: ['peek', 'browser', 'tab', 'open', 'web'],
      icon: <Plus size={16} strokeWidth={1.75} />,
      run: () => openEmptyTab(),
    },
  ];
  if (pane.shown && pane.active !== null) {
    const activeId = pane.active;
    commands.push({
      id: 'peek:close-tab',
      label: WEB.commands.closeTab,
      group: WEB.pane.region,
      keywords: ['peek', 'browser', 'tab', 'close'],
      shortcut: mac ? '⌘ W' : 'Ctrl W',
      icon: <X size={16} strokeWidth={1.75} />,
      run: () => closeTab(activeId),
    });
  }
  const activeTab = pane.active === null ? null : (pane.tabs.find((tab) => tab.id === pane.active) ?? null);
  const screenAgentTab = screen === null ? null : agentTabOf(screen, pane);
  if (screenAgentTab !== null && !(pane.shown && pane.active === screenAgentTab.id)) {
    const conv = screenAgentTab.conv;
    commands.push({
      id: 'peek:agent-show',
      label: BROWSER.commands.showTab,
      group: WEB.pane.region,
      keywords: ['peek', 'agent', 'browser', 'tab', 'show'],
      icon: <Bot size={16} strokeWidth={1.75} />,
      run: () => showAgentTab(conv),
    });
  }
  const targetAgentTab =
    pane.shown && activeTab?.kind === 'agent'
      ? activeTab
      : (screenAgentTab ?? (activeTab?.kind === 'agent' ? activeTab : null));
  if (targetAgentTab !== null) {
    const targetView = agentView(pane.agents[targetAgentTab.id], waiting.has(targetAgentTab.conv));
    if (targetView === 'driving' || targetView === 'user') {
      const id = targetAgentTab.id;
      const isUser = targetView === 'user';
      commands.push({
        id: 'peek:agent-take',
        label: isUser ? BROWSER.commands.handBack : BROWSER.commands.takeOver,
        description: isUser ? BROWSER.bar.handBackTip : BROWSER.bar.takeOverTip,
        group: WEB.pane.region,
        keywords: isUser
          ? ['peek', 'agent', 'browser', 'hand back', 'resume']
          : ['peek', 'agent', 'browser', 'take over', 'control'],
        icon: <Hand size={16} strokeWidth={1.75} />,
        run: () => {
          if (!isUser) activateTab(id);
          agentTabAction(id, isUser ? 'hand-back' : 'take-over');
        },
      });
    }
    if (targetView === 'driving' || targetView === 'asking' || targetView === 'user') {
      const id = targetAgentTab.id;
      commands.push({
        id: 'peek:agent-stop',
        label: BROWSER.commands.stop,
        description: BROWSER.bar.stopTip,
        group: WEB.pane.region,
        keywords: ['peek', 'agent', 'browser', 'stop'],
        icon: <Square size={14} strokeWidth={1.75} />,
        run: () => agentTabAction(id, 'stop'),
      });
    }
  }
  return commands;
}

/** Where the focus goes when the pane hides from under it: the composer, else the page. */
function focusMain(): void {
  const composer = document.querySelector<HTMLElement>('main [data-composer-input]');
  if (composer !== null) composer.focus();
  else document.querySelector<HTMLElement>('main')?.focus({ preventScroll: true });
}

/**
 * Peek: the shell's third column, beside the main column on every page. Tabs of in-app pages: web pages, servers on
 * this machine, code-block previews. Opened by `openWebView` and its kin, the native link menu's Peek, the title bar's
 * toggle and ⌥⌘B. Hidden, its tabs stay alive. Mounted once in the shell grid; `sidebar` is the sidebar's width.
 */
export function WebPane({ sidebar }: { sidebar: number }): ReactElement | null {
  const pane = useWebPane();
  const still = useStaticMotion();
  const mac = isMacPlatform();
  const id = useId();
  const room = useSyncExternalStore(subscribeResize, windowWidth, () => 1280) - sidebar;
  const [chosen, setChosen] = useState<number | null>(readPaneWidth);
  const limits = paneLimits(room);
  const target = fitPaneWidth(chosen, room);
  const shown = pane.shown;

  const size = useMotionValue(target);
  const reveal = useMotionValue(shown ? 1 : 0);
  const width = useTransform(() => size.get() * reveal.get());
  const dragging = useRef(false);
  const [shield, setShield] = useState(false);
  /** The pane is out of sight and still: its surface is hidden and out of reach. */
  const [away, setAway] = useState(!shown);
  // The tab row of a pane that closed its last tab, kept while it slides away. Its page is not: the page goes with its
  // tab, so MAIN, which learns a page is gone only when its guest is destroyed, fills nothing into a closed tab.
  const [held, setHeld] = useState<WebPaneState>(pane);
  if (pane.tabs.length > 0 && held !== pane) setHeld(pane);
  const view = pane.tabs.length > 0 ? pane : held;
  const closedLast = useRef(false);
  closedLast.current = pane.tabs.length === 0 && held.tabs.length > 0;

  const aside = useRef<HTMLElement | null>(null);
  const runners = useRef(new Map<number, TabRunner>());
  const register = useCallback((tab: number, run: TabRunner | null): void => {
    if (run === null) runners.current.delete(tab);
    else runners.current.set(tab, run);
  }, []);

  useEffect(() => {
    if (!dragging.current && !size.isAnimating()) size.jump(target);
  }, [size, target]);

  const targetRef = useRef(target);
  targetRef.current = target;
  useEffect(() => {
    if (shown) {
      setAway(false);
      size.jump(targetRef.current);
      if (still) {
        reveal.jump(1);
        return;
      }
      const controls = animate(reveal, 1, motionX.spring.glide);
      return () => controls.stop();
    }
    // The last tab's page went at once, and the focus it held with it.
    const dropped = closedLast.current && document.activeElement === document.body;
    if (dropped || aside.current?.contains(document.activeElement) === true) focusMain();
    const done = (): void => {
      setAway(true);
      size.jump(targetRef.current);
    };
    if (still) {
      reveal.jump(0);
      done();
      return;
    }
    const controls = animate(reveal, 0, {
      duration: motionTokens.duration.standard,
      ease: motionTokens.ease.standard,
      onComplete: done,
    });
    return () => controls.stop();
  }, [shown, still, reveal, size]);

  const paneState = useRef(pane);
  paneState.current = pane;
  const run = useCallback((command: WebCommand, tabId?: number): void => {
    if (command === 'toggle-pane') {
      togglePane();
      return;
    }
    const state = paneState.current;
    if (!state.shown || state.active === null) return;
    if (command === 'close' && tabId !== undefined) {
      closeTab(tabId);
      return;
    }
    runners.current.get(state.active)?.(command);
  }, []);

  useEffect(() => onWebCommand(run), [run]);
  useEffect(() => onWebPeek((url) => openWebView(url, { via: 'menu' })), []);
  const screen = useScreenConversation();
  useEffect(() => setScreenConversation(screen), [screen]);
  useEffect(() => onAgentTab(applyAgentTabMessage), []);
  const isRemoteControl = useRemoteSnapshot()?.active?.mode === 'remote-control';
  useEffect(() => {
    if (isRemoteControl) dropAgentTabs();
  }, [isRemoteControl]);
  const waiting = useWaitingConversations();
  const [canPeekPane, setCanPeekPane] = useState(webViewAvailable);
  useEffect(() => {
    if (canPeekPane) return;
    const check = (): void => {
      if (webViewAvailable()) setCanPeekPane(true);
    };
    check();
    if (document.readyState !== 'loading') return;
    document.addEventListener('DOMContentLoaded', check, { once: true });
    return () => document.removeEventListener('DOMContentLoaded', check);
  }, [canPeekPane]);
  const commands = useMemo<AppCommand[]>(
    () => (canPeekPane ? peekCommands({ pane, waiting, screen, mac }) : []),
    [canPeekPane, pane, waiting, screen, mac],
  );
  useCommands(commands);
  useEffect(() => {
    const onKey = (event: globalThis.KeyboardEvent): void => {
      if (event.defaultPrevented || keyCommand(event, mac) !== 'toggle-pane') return;
      event.preventDefault();
      togglePane();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [mac]);

  const onKeyDown = (event: KeyboardEvent<HTMLElement>): void => {
    const command = keyCommand(event, mac);
    if (command === null || command === 'toggle-pane') return;
    event.preventDefault();
    run(command);
  };

  if (pane.tabs.length === 0 && away) return null;
  const hidden = !shown && away;
  const surface = shown
    ? {
        x: 0,
        opacity: 1,
        transition: still
          ? { duration: motionTokens.duration.fast, ease: motionTokens.ease.enter }
          : motionTokens.spring.smooth,
      }
    : {
        x: still ? 0 : SLIDE,
        opacity: 0,
        transition: { duration: motionTokens.duration.fast, ease: motionTokens.ease.standard },
      };
  return (
    <motion.aside
      ref={aside}
      id={id}
      data-web-pane=""
      data-shown={shown ? '' : undefined}
      data-active-tab={shown && pane.active !== null ? String(pane.active) : undefined}
      data-away={hidden ? '' : undefined}
      aria-label={WEB.pane.region}
      className={styles.pane}
      style={{ width }}
      onKeyDown={onKeyDown}
    >
      {shown ? (
        <PaneDivider
          width={size}
          min={limits.min}
          max={limits.max}
          defaultWidth={defaultPaneWidth(room)}
          hidePast={PANE_HIDE_PAST_PX}
          label={WEB.pane.resize}
          controls={id}
          onResize={(next, reset) => {
            const kept = reset ? null : next;
            storePaneWidth(kept);
            setChosen(kept);
          }}
          onHide={() => setPaneShown(false)}
          onDragChange={(on) => {
            dragging.current = on;
            setShield(on);
          }}
        />
      ) : null}
      <div className={styles.clip}>
        <motion.div
          className={styles.surface}
          style={{ width: size }}
          initial={{ x: still ? 0 : SLIDE, opacity: 0 }}
          animate={surface}
          inert={hidden}
        >
          <TabStrip pane={view} mac={mac} waiting={waiting} />
          <div className={styles.body}>
            {pane.tabs.map((tab) => (
              <TabPage
                key={`${tab.id}:${tab.kind}:${tab.kind === 'empty' ? 0 : tab.mount}`}
                tab={tab}
                active={tab.id === pane.active}
                focusSerial={pane.focus?.tab === tab.id ? pane.focus.serial : null}
                register={register}
                agent={tab.kind === 'agent' ? pane.agents[tab.id] : undefined}
                waiting={tab.kind === 'agent' && waiting.has(tab.conv)}
              />
            ))}
            {shield ? <div className={styles.shield} aria-hidden="true" /> : null}
          </div>
        </motion.div>
      </div>
    </motion.aside>
  );
}
