// The Control Panel around its pages, as the app's shell (shell/app-shell.tsx) puts it together: title bar, sidebar,
// the page with the app's `page` motion, the sidebar's width glide and an announcer. The shell itself is not drawn:
// it holds the command palette, the hotkeys and the Chat host. check-portato-mock compares the shared motion lines.
import { motionX } from '@dashboard/components/arc-x/motion/motion';
import { MotionGate } from '@dashboard/components/arc-x/motion/use-entrance';
import { useStaticMotion } from '@dashboard/components/arc-x/motion/use-static-motion';
import { ArcProvider } from '@dashboard/components/arc/lib/arc-provider';
import shellStyles from '@dashboard/shell/app-shell.module.css';
import { ArcLink } from '@dashboard/shell/arc-link';
import { useCurrentCrumbs } from '@dashboard/shell/crumbs';
import { Sidebar } from '@dashboard/shell/sidebar';
import { TitleBar } from '@dashboard/shell/title-bar';
import type { ShellStatus } from '@dashboard/shell/use-shell-status';
import {
  AnimatePresence,
  animate,
  motion,
  PresenceContext,
  useMotionValue,
  usePresence,
  useTransform,
} from 'motion/react';
import {
  createContext,
  useContext,
  useEffect,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type ComponentProps,
  type CSSProperties,
  type MouseEvent,
  type ReactElement,
  type ReactNode,
  type Ref,
} from 'react';
import { Router, UNSAFE_LocationContext, useLocation } from 'react-router-dom';

import { cp } from './answers';
import { OFF_BUTTONS, OFF_GROUPS } from './limits';
import { useRuntimeLive } from './live.mock';
import '../portato.css';

const noop = (): void => {};
const EXPANDED_WIDTH_PX = 208;
const RAIL_WIDTH_PX = 52;
// The app's page scroller, except that its end hands the wheel on to the site's page around the frame.
const MAIN_STYLE: CSSProperties = { overscrollBehavior: 'auto' };
const PAGE_STYLE: CSSProperties = { height: '100vh', overflowY: 'auto', background: 'var(--background)' };

export type PanelForm = 'window' | 'page';
export type PanelLocation = ComponentProps<typeof Router>['location'];
export type PanelNavigator = ComponentProps<typeof Router>['navigator'];

/** The sidebar's status line, as the app's `useShellStatus` builds it from the live snapshot. */
function useStatus(): ShellStatus {
  const live = useRuntimeLive();
  const running = live?.processes.find((process) => process.status === 'running');
  return {
    engine: live?.status,
    primary:
      running === undefined
        ? null
        : {
            port: running.port,
            modelCount: running.models.length,
            inFlight: running.models.reduce((sum, model) => sum + model.inFlight, 0),
          },
    runningDownloads: cp.downloads.jobs.length,
    connected: true,
    // The answers of the replay are Chat answers.
    chat: { running: running?.turns.length ?? 0, waiting: 0 },
  };
}

const PageContext = createContext('');

/**
 * Keeps a leaving page on the location it was drawn at, so its tab and its query do not flip while it fades (the
 * app's `FrozenLocation`). A drawn page is the current one while the location still asks for it.
 */
function Held({ page, children }: { page: string; children: ReactNode }): ReactElement {
  const now = useContext(UNSAFE_LocationContext);
  const current = useContext(PageContext) === page;
  const [held, setHeld] = useState(now);
  if (current && held !== now) setHeld(now);
  return <UNSAFE_LocationContext.Provider value={current ? now : held}>{children}</UNSAFE_LocationContext.Provider>;
}

const joinNothing = (): (() => void) => noop;

/**
 * One page of the swap, with the app's `PageFrame` motion. The swap goes on when the exit's time is up, not when its
 * composited fade reports the end, which can come long after: the page and its parts see the presence without joining
 * it, so this timer is all the swap waits for.
 */
function PageLayer({ page, children }: { page: string; children: ReactNode }): ReactElement {
  const presence = useContext(PresenceContext);
  const [present, safeToRemove] = usePresence();
  const apart = useMemo(
    () => (presence === null ? null : { ...presence, register: joinNothing, onExitComplete: undefined }),
    [presence],
  );
  const { in: enter, out } = motionX.page;
  useLayoutEffect(() => {
    if (present || safeToRemove === undefined) return;
    const timer = window.setTimeout(safeToRemove, out.duration * 1000);
    return () => window.clearTimeout(timer);
  }, [present, safeToRemove, out.duration]);
  return (
    <PresenceContext.Provider value={apart}>
      <motion.div
        className={shellStyles.pageFrame}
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
        <Held page={page}>{children}</Held>
      </motion.div>
    </PresenceContext.Provider>
  );
}

/**
 * `PageFrame` of the app's shell: the old page leaves, then the new one mounts and enters. `page` is the key of the
 * swap; two views of one page (the Metrics tabs) share it.
 */
function PageSwap({ page, children }: { page: string; children: ReactNode }): ReactElement {
  const still = useStaticMotion();
  if (still) {
    return (
      <div key={page} className={shellStyles.pageFrame}>
        <Held page={page}>{children}</Held>
      </div>
    );
  }
  return (
    <AnimatePresence mode="wait" initial={false}>
      <PageLayer key={page} page={page}>
        {children}
      </PageLayer>
    </AnimatePresence>
  );
}

export interface PanelWindowProps {
  location: PanelLocation;
  navigator: PanelNavigator;
  /** `window`: title bar, sidebar and page. `page`: the page alone (narrow figure). */
  form: PanelForm;
  /** The page the location asks for; `children` draw it. */
  page: string;
  /** False: nothing moves (reduced motion). */
  moving: boolean;
  /** The element that holds the drawn page: a swap changes its children. */
  measure: Ref<HTMLDivElement>;
  /** Whether a link of the app leads somewhere in the tour: `inPage` for a link of the page, not of the sidebar. */
  goes: (href: string, inPage: boolean) => boolean;
  children: ReactNode;
}

function Shell({
  form,
  page,
  measure,
  children,
}: Pick<PanelWindowProps, 'form' | 'page' | 'measure' | 'children'>): ReactElement {
  const still = useStaticMotion();
  const status = useStatus();
  const crumbs = useCurrentCrumbs(useLocation().pathname);
  const [rail, setRail] = useState(false);
  const width = useMotionValue(EXPANDED_WIDTH_PX);
  const sidebarWidth = useTransform(width, (value) => `${String(value)}px`);
  useEffect(() => {
    const target = rail ? RAIL_WIDTH_PX : EXPANDED_WIDTH_PX;
    if (still) {
      width.jump(target);
      return;
    }
    const controls = animate(width, target, motionX.spring.glide);
    return () => controls.stop();
  }, [rail, still, width]);

  // As the app's announcer: the name of a page that was switched to, never of the first one.
  const name = crumbs.at(-1)?.label ?? '';
  const first = useRef(name);
  const [announced, setAnnounced] = useState('');
  useEffect(() => {
    if (name === first.current && announced === '') return;
    setAnnounced(name);
  }, [name, announced]);

  const pages = (
    <div ref={measure}>
      <PageSwap page={page}>{children}</PageSwap>
    </div>
  );
  if (form === 'page')
    return (
      <div data-scroll-root="" style={PAGE_STYLE}>
        {pages}
      </div>
    );
  const shellStyle = { '--sidebar-w': sidebarWidth } as unknown as CSSProperties;
  return (
    <motion.div
      data-shell=""
      className={shellStyles.shell}
      style={shellStyle}
      data-sidebar={rail ? 'rail' : 'expanded'}
    >
      <TitleBar
        crumbs={crumbs}
        narrow={false}
        rail={rail}
        insetTrafficLights
        onToggleSidebar={() => setRail((value) => !value)}
        onSearch={noop}
      />
      <Sidebar status={status} rail={rail} />
      <main data-scroll-root="" className={shellStyles.main} style={MAIN_STYLE}>
        {pages}
      </main>
      <div className={shellStyles.announcer} aria-live="polite" role="status">
        {announced}
      </div>
    </motion.div>
  );
}

/**
 * Turns off what leads nowhere here: the buttons of limits.ts (they would write, ask the runtime again, or open a
 * part the frame does not hold), and the links to a place the tour does not draw. The app's parts stay as they are,
 * so this works on what they drew: a button is disabled (the app's own disabled look), a link is marked off for
 * assistive technology, leaves the tab order and takes no pointer (PanelViews.css). Nothing is faked: an action that
 * is off cannot report a success.
 */
function limit(root: HTMLElement, goes: PanelWindowProps['goes']): void {
  for (const button of root.querySelectorAll('button')) {
    if (button.disabled) continue;
    const name = (button.getAttribute('aria-label') ?? button.textContent).trim();
    const group = button.closest('[role="group"]')?.getAttribute('aria-label') ?? '';
    if (
      OFF_BUTTONS.some((off) => name.startsWith(off.label)) ||
      (OFF_GROUPS.some((off) => off.label === group) && button.getAttribute('aria-pressed') === 'false')
    )
      button.disabled = true;
  }
  for (const link of root.querySelectorAll<HTMLAnchorElement>('a[href]')) {
    const href = link.getAttribute('href') ?? '';
    const off = !href.startsWith('#') || !goes(href.slice(1), link.closest('[data-nav]') === null);
    if (off === (link.getAttribute('aria-disabled') === 'true')) continue;
    if (off) {
      link.setAttribute('aria-disabled', 'true');
      link.tabIndex = -1;
    } else {
      link.removeAttribute('aria-disabled');
      link.removeAttribute('tabindex');
    }
  }
}

/** A link that is off goes nowhere by the keyboard or a script either: the catalog's Hugging Face links among them. */
function stay(event: MouseEvent<HTMLDivElement>): void {
  const link = event.target instanceof Element ? event.target.closest('a[href]') : null;
  if (link?.getAttribute('aria-disabled') === 'true') event.preventDefault();
}

/** The Control Panel around the tour's pages: the app's router on the frame's own location, live. */
export function PanelWindow({ location, navigator, form, page, moving, measure, goes, children }: PanelWindowProps) {
  const root = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    const node = root.current;
    if (!node) return;
    let queued = 0;
    const run = (): void => {
      queued = 0;
      limit(node, goes);
    };
    run();
    // The pages redraw as the replay runs (a turn row, a table row): what they add is limited before it is painted.
    const observer = new MutationObserver(() => {
      if (queued === 0) queued = requestAnimationFrame(run);
    });
    observer.observe(node, { childList: true, subtree: true, attributes: true, attributeFilter: ['disabled', 'href'] });
    return () => {
      observer.disconnect();
      cancelAnimationFrame(queued);
    };
  }, [goes]);
  return (
    <Router location={location} navigator={navigator}>
      <ArcProvider link={ArcLink}>
        <MotionGate open={moving}>
          <div
            ref={root}
            className="portato"
            data-portato-mock=""
            data-portato-live={moving ? '' : undefined}
            data-cp-root=""
            data-cp-form={form}
            onClickCapture={stay}
          >
            <PageContext.Provider value={page}>
              <Shell form={form} page={page} measure={measure}>
                {children}
              </Shell>
            </PageContext.Provider>
          </div>
        </MotionGate>
      </ArcProvider>
    </Router>
  );
}
