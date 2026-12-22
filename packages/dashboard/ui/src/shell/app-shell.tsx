import { AnimatePresence, animate, motion, useMotionValue, useTransform } from 'motion/react';
import {
  type CSSProperties,
  type ReactElement,
  type ReactNode,
  useCallback,
  useContext,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  useSyncExternalStore,
} from 'react';
import {
  type Navigator,
  UNSAFE_LocationContext,
  UNSAFE_NavigationContext,
  useLocation,
  useNavigate,
  useNavigationType,
  useOutlet,
} from 'react-router-dom';

import { motionX } from '../components/arc-x/motion/motion';
import { TimedExit } from '../components/arc-x/motion/timed-exit';
import { useStaticMotion } from '../components/arc-x/motion/use-static-motion';
import { RemoteFolderDialog } from '../components/remote-folder-dialog';
import { mutate } from '../lib/api';
import { errMessage } from '../lib/errors';
import { FONTS } from '../lib/fonts-strings';
import { OpenInImages } from '../lib/images/open-in-images';
import { ensureModelColors, resetModelColors } from '../lib/model-colors';
import { deviceKindNoun } from '../lib/remote';
import { SETTINGS } from '../lib/settings-strings';
import { toast } from '../lib/toast';
import type { MetricsModels, ModelsResponse } from '../lib/types';
import { reloadMountedQueries, useJson } from '../lib/use-api';
import { pinOpenWorkFolder, storedMode } from '../pages/chat/drafts';
import { chatEntryPath, chatHostSnapshot } from '../pages/chat/use-chat-host';
import { takePicture } from '../pages/images/draft';
import { resetFonts } from '../theme/fonts';
import { useTheme } from '../theme/theme';
import styles from './app-shell.module.css';
import { CommandMenu } from './command-menu';
import { globalCommands } from './commands';
import { ConnectionBanner } from './connection-banner';
import { routeCrumbs, useCurrentCrumbs } from './crumbs';
import { GmailConnectDialog } from './gmail-connect-dialog';
import { type Hotkey, focusPageSearch, useHotkeys } from './hotkeys';
import { LinkBar } from './link-bar';
import { type LiveLocation, readLiveLocation } from './live-location';
import { PairRequestDialog } from './pair-request-dialog';
import { frameOf, navRoutes } from './routes';
import { CoverContext, ScrollRootContext, useScrollMemory } from './scroll-root';
import { Sidebar } from './sidebar';
import { TitleBar } from './title-bar';
import { useUpdateToast } from './update-notice';
import { useShellStatus } from './use-shell-status';
import { WebPane } from './web-pane';
import { openWhatsNew, WhatsNew } from './whats-new';

export const SIDEBAR_STORAGE_KEY = 'mlx-node:sidebar:v1';
/** Below this window width the sidebar is always the rail. */
export const NARROW_BELOW_PX = 880;
const EXPANDED_WIDTH_PX = 208;
const RAIL_WIDTH_PX = 52;

type SidebarPreference = 'expanded' | 'rail';

function resetFontsWithToast(): void {
  resetFonts();
  toast.success(FONTS.resetDone);
}

function resetColorsWithToast(): void {
  resetModelColors();
  toast.success(SETTINGS.colors.resetDone);
}

function readSidebarPreference(): SidebarPreference {
  try {
    return globalThis.localStorage?.getItem(SIDEBAR_STORAGE_KEY) === 'rail' ? 'rail' : 'expanded';
  } catch {
    return 'expanded';
  }
}

function storeSidebarPreference(preference: SidebarPreference): void {
  try {
    globalThis.localStorage?.setItem(SIDEBAR_STORAGE_KEY, preference);
  } catch {
    // The choice still applies to this window.
  }
}

/**
 * Seeds the color registry in a fixed order: traced models in first-seen order, then every served id (a model with
 * none contributes its name), sorted. The second seed waits for the first to answer or fail.
 */
function useModelColorSeed(): void {
  const traced = useJson<MetricsModels>('/metrics/models');
  const local = useJson<ModelsResponse>('/models');
  const tracedSettled = traced.data !== undefined || traced.error !== undefined;
  useEffect(() => {
    if (traced.data !== undefined) ensureModelColors(traced.data.models.map((entry) => entry.model));
    if (!tracedSettled || local.data === undefined) return;
    const served: string[] = [];
    for (const model of local.data.models) {
      const ids = model.servedIds ?? [];
      if (ids.length === 0) served.push(model.name);
      else served.push(...ids);
    }
    served.sort();
    ensureModelColors(served);
  }, [traced.data, tracedSettled, local.data]);
}

function subscribeResize(listener: () => void): () => void {
  window.addEventListener('resize', listener);
  return () => window.removeEventListener('resize', listener);
}

function isNarrow(): boolean {
  return window.innerWidth < NARROW_BELOW_PX;
}

interface LiveNavigator extends Navigator {
  readonly location?: unknown;
}

function sameLiveLocation(a: LiveLocation, b: LiveLocation): boolean {
  if (a.pathname !== b.pathname || a.search !== b.search || a.hash !== b.hash) return false;
  if (a.key !== undefined && b.key !== undefined && a.key !== b.key) return false;
  return true;
}

/**
 * Keeps an exiting page on its own location during the exit animation so search-param readers do not flip mid-fade,
 * and drops `replace` calls from an exiting, unmounted, or pre-commit stale subtree so late responses cannot overwrite
 * the destination route.
 */
function FrozenLocation({ frame, children }: { frame: string; children: ReactNode }): ReactElement {
  const current = useContext(UNSAFE_LocationContext);
  const navigation = useContext(UNSAFE_NavigationContext);
  const [held, setHeld] = useState(current);
  const active = frameOf(current.location.pathname) === frame;
  if (active && held !== current) {
    setHeld(current);
  }
  const mountedRef = useRef(true);
  const activeRef = useRef(active);
  const basenameRef = useRef(navigation.basename);
  const committedLocRef = useRef<LiveLocation>({
    pathname: current.location.pathname,
    search: current.location.search,
    hash: current.location.hash,
    key: current.location.key,
  });
  const acceptedReplaceRef = useRef<{ from: LiveLocation; location: LiveLocation } | null>(null);
  useLayoutEffect(() => {
    activeRef.current = active;
    basenameRef.current = navigation.basename;
    if (active) {
      const nextCommitted: LiveLocation = {
        pathname: current.location.pathname,
        search: current.location.search,
        hash: current.location.hash,
        key: current.location.key,
      };
      if (!sameLiveLocation(committedLocRef.current, nextCommitted)) {
        committedLocRef.current = nextCommitted;
        acceptedReplaceRef.current = null;
      }
    } else {
      acceptedReplaceRef.current = null;
    }
  }, [
    active,
    navigation.basename,
    current.location.pathname,
    current.location.search,
    current.location.hash,
    current.location.key,
  ]);
  useLayoutEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  const baseNavigator = navigation.navigator;
  const guardedNavigator = useMemo<LiveNavigator>(
    () => ({
      get location() {
        return (baseNavigator as { location?: unknown }).location;
      },
      createHref: (to) => baseNavigator.createHref(to),
      ...(baseNavigator.createURL !== undefined ? { createURL: (to) => baseNavigator.createURL!(to) } : {}),
      ...(baseNavigator.encodeLocation !== undefined
        ? { encodeLocation: (to) => baseNavigator.encodeLocation!(to) }
        : {}),
      go: (delta) => baseNavigator.go(delta),
      push: (to, state, opts) => baseNavigator.push(to, state, opts),
      replace: (to, state, opts) => {
        if (!mountedRef.current || !activeRef.current) return;
        const live = readLiveLocation(baseNavigator, basenameRef.current);
        if (live !== null) {
          const accepted = acceptedReplaceRef.current;
          const expected =
            accepted !== null && sameLiveLocation(accepted.from, committedLocRef.current)
              ? accepted.location
              : committedLocRef.current;
          if (!sameLiveLocation(live, expected)) return;
        }
        baseNavigator.replace(to, state, opts);
        const after = readLiveLocation(baseNavigator, basenameRef.current);
        if (after !== null && frameOf(after.pathname) === frame) {
          acceptedReplaceRef.current = { from: committedLocRef.current, location: after };
        } else {
          acceptedReplaceRef.current = null;
        }
      },
    }),
    [baseNavigator, frame],
  );
  const guardedNavigation = useMemo(
    () => ({ ...navigation, navigator: guardedNavigator }),
    [navigation, guardedNavigator],
  );

  const value = active ? current : held;
  return (
    <UNSAFE_NavigationContext.Provider value={guardedNavigation}>
      <UNSAFE_LocationContext.Provider value={value}>{children}</UNSAFE_LocationContext.Provider>
    </UNSAFE_NavigationContext.Provider>
  );
}

/**
 * The route element, swapped with the `page` motion: the old page leaves, then the new one mounts and enters. The swap
 * waits for the exit's time, not for its fade to report the end (TimedExit).
 */
function PageFrame({ pathname, onSwap }: { pathname: string; onSwap: () => void }): ReactElement {
  const outlet = useOutlet();
  const still = useStaticMotion();
  const frame = frameOf(pathname);
  if (still) {
    return (
      <div key={frame} className={styles.pageFrame}>
        <FrozenLocation frame={frame}>{outlet}</FrozenLocation>
      </div>
    );
  }
  const { in: enter, out } = motionX.page;
  return (
    // One page stands here at a time, so no beat of the engine has to draw every moving part of it again.
    <AnimatePresence mode="wait" initial={false} presenceAffectsLayout={false} onExitComplete={onSwap}>
      <TimedExit key={frame} seconds={out.duration}>
        <motion.div
          className={styles.pageFrame}
          initial={{ opacity: 0, y: enter.y }}
          animate={{ opacity: 1, y: 0 }}
          exit={{
            opacity: 0,
            y: out.y,
            filter: `blur(${out.blur}px)`,
            transition: { duration: out.duration, ease: [...out.ease] },
          }}
          transition={{ duration: enter.duration, ease: [...enter.ease] }}
        >
          <FrozenLocation frame={frame}>{outlet}</FrozenLocation>
        </motion.div>
      </TimedExit>
    </AnimatePresence>
  );
}

/** The frame around every page but `/welcome`: title bar, sidebar, the one scroll root, the palette. */
export function AppShell(): ReactElement {
  const location = useLocation();
  const pathnameRef = useRef(location.pathname);
  pathnameRef.current = location.pathname;
  const navigationType = useNavigationType();
  const navigate = useNavigate();
  const still = useStaticMotion();
  const theme = useTheme();
  const status = useShellStatus();
  useModelColorSeed();
  useUpdateToast();

  const narrow = useSyncExternalStore(subscribeResize, isNarrow, () => false);
  const [preference, setPreference] = useState<SidebarPreference>(readSidebarPreference);
  const rail = narrow || preference === 'rail';
  const toggleSidebar = useCallback(() => {
    setPreference((current) => {
      const next: SidebarPreference = current === 'rail' ? 'expanded' : 'rail';
      storeSidebarPreference(next);
      return next;
    });
  }, []);

  const width = useMotionValue(rail ? RAIL_WIDTH_PX : EXPANDED_WIDTH_PX);
  const sidebarWidth = useTransform(width, (value) => `${value}px`);
  useEffect(() => {
    const target = rail ? RAIL_WIDTH_PX : EXPANDED_WIDTH_PX;
    if (still) {
      width.jump(target);
      return;
    }
    const controls = animate(width, target, motionX.spring.glide);
    return () => controls.stop();
  }, [rail, still, width]);

  const [paletteOpen, setPaletteOpen] = useState(false);
  const [main, setMain] = useState<HTMLElement | null>(null);
  const [cover, setCover] = useState<HTMLElement | null>(null);

  const refresh = useCallback(async () => {
    try {
      await mutate('POST', '/ingest');
      reloadMountedQueries();
      toast.success('Data refreshed');
    } catch (err) {
      toast.error('Could not refresh data', { description: errMessage(err) });
    }
  }, []);

  const device = deviceKindNoun(status.remote?.deviceKind);
  const hasPersonal = status.personal?.isMissing !== true;
  const commands = useMemo(
    () =>
      globalCommands({
        navigate: (to) => void navigate(to),
        device,
        chatPath: () => chatEntryPath(chatHostSnapshot(), pathnameRef.current),
        hasPersonal,
        refresh,
        toggleSidebar: narrow ? undefined : toggleSidebar,
        theme: theme.preference,
        setTheme: theme.setPreference,
        resetColors: resetColorsWithToast,
        resetFonts: resetFontsWithToast,
        openWhatsNew,
      }),
    [navigate, device, hasPersonal, refresh, narrow, toggleSidebar, theme.preference, theme.setPreference],
  );
  const navigateTo = useCallback((to: string) => void navigate(to), [navigate]);

  const onSettings = location.pathname === '/settings';
  const hotkeys = useMemo<Hotkey[]>(
    () => [
      { key: 'k', meta: true, allowInInput: true, run: () => setPaletteOpen((open) => !open) },
      ...navRoutes(hasPersonal)
        .slice(0, 9)
        .map((route, index) => ({
          key: String(index + 1),
          meta: true,
          allowInInput: true,
          run: () =>
            void navigate(route.id === 'chat' ? chatEntryPath(chatHostSnapshot(), pathnameRef.current) : route.path),
        })),
      {
        key: 'o',
        meta: true,
        shift: true,
        allowInInput: true,
        run: () => {
          const target = storedMode();
          if (target === 'work') pinOpenWorkFolder();
          void navigate(`/chat?mode=${target}`);
        },
      },
      { key: 'b', meta: true, allowInInput: true, run: () => (narrow ? undefined : toggleSidebar()) },
      {
        key: ',',
        meta: true,
        allowInInput: true,
        // Already there: a second navigation would drop the open tab's `?section=`.
        run: () => {
          if (!onSettings) void navigate('/settings');
        },
      },
      { key: '/', run: () => focusPageSearch() },
    ],
    [navigate, narrow, toggleSidebar, onSettings, hasPersonal],
  );
  useHotkeys(hotkeys);

  const crumbs = useCurrentCrumbs(location.pathname);

  const scroll = useScrollMemory(main);
  const shownPath = useRef(location.pathname);
  const shownKey = useRef(location.key);
  const latest = useRef({ key: location.key, pop: navigationType === 'POP' });
  const [swaps, setSwaps] = useState(0);
  const [announcement, setAnnouncement] = useState('');

  const afterSwap = useCallback(() => {
    const { key, pop } = latest.current;
    scroll.settle(pop ? 'pop' : 'push', key);
    main?.focus({ preventScroll: true });
    setSwaps((count) => count + 1);
  }, [scroll, main]);

  /** Between the addresses of one page: the focus stays on the tab that was pressed. */
  const afterTurn = useCallback(() => {
    if (main !== null && main !== document.activeElement && main.contains(document.activeElement)) {
      scroll.settle(latest.current.pop ? 'pop' : 'push', latest.current.key);
    } else {
      afterSwap();
    }
  }, [scroll, main, afterSwap]);

  const actions = useRef({ remember: scroll.remember, afterSwap, afterTurn });
  useLayoutEffect(() => {
    actions.current = { remember: scroll.remember, afterSwap, afterTurn };
  });

  const { key, pathname } = location;
  const pop = navigationType === 'POP';
  useLayoutEffect(() => {
    latest.current = { key, pop };
    if (shownPath.current === pathname) {
      shownKey.current = key;
      return;
    }
    actions.current.remember(shownKey.current);
    const isSamePage = frameOf(shownPath.current) === frameOf(pathname);
    shownPath.current = pathname;
    shownKey.current = key;
    if (isSamePage) actions.current.afterTurn();
    else if (still) actions.current.afterSwap();
  }, [key, pathname, pop, still]);

  useEffect(() => {
    if (swaps === 0) return;
    const heading = main?.querySelector('h1')?.textContent?.trim();
    const fallback = routeCrumbs(shownPath.current).at(-1)?.label ?? '';
    setAnnouncement(heading !== undefined && heading.length > 0 ? heading : fallback);
  }, [swaps, main]);

  const openInImages = useCallback(
    (blob: Blob, name: string) => {
      takePicture(blob, name);
      navigateTo('/images');
    },
    [navigateTo],
  );

  const shellStyle = { '--sidebar-w': sidebarWidth } as unknown as CSSProperties;
  return (
    <ScrollRootContext.Provider value={main}>
      <motion.div data-shell="" className={styles.shell} style={shellStyle} data-sidebar={rail ? 'rail' : 'expanded'}>
        <SkipLink target={main} />
        <TitleBar
          crumbs={crumbs}
          narrow={narrow}
          rail={rail}
          onToggleSidebar={toggleSidebar}
          onSearch={() => setPaletteOpen(true)}
        />
        <Sidebar status={status} rail={rail} />
        <main ref={setMain} data-scroll-root="" tabIndex={-1} className={styles.main} id="content">
          <ConnectionBanner connected={status.connected} remote={status.remote} />
          <OpenInImages.Provider value={openInImages}>
            <CoverContext.Provider value={cover}>
              <PageFrame pathname={location.pathname} onSwap={afterSwap} />
            </CoverContext.Provider>
          </OpenInImages.Provider>
        </main>
        <div ref={setCover} className={styles.cover} />
        <WebPane sidebar={rail ? RAIL_WIDTH_PX : EXPANDED_WIDTH_PX} />
        <div className={styles.announcer} aria-live="polite" role="status">
          {announcement}
        </div>
      </motion.div>
      <CommandMenu open={paletteOpen} onOpenChange={setPaletteOpen} commands={commands} navigate={navigateTo} />
      <WhatsNew paletteOpen={paletteOpen} />
      <GmailConnectDialog />
      <RemoteFolderDialog />
      <PairRequestDialog />
      <LinkBar />
    </ScrollRootContext.Provider>
  );
}

function SkipLink({ target }: { target: HTMLElement | null }): ReactNode {
  return (
    <a
      href="#content"
      className={styles.skip}
      onClick={(event) => {
        event.preventDefault();
        target?.focus();
      }}
    >
      Skip to content
    </a>
  );
}
