import { CloudOff, Sparkles } from 'lucide-react';
import { motion } from 'motion/react';
import {
  createContext,
  type ReactElement,
  type ReactNode,
  useContext,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
} from 'react';
import { createPortal } from 'react-dom';
import { useNavigate } from 'react-router-dom';

import { motionX } from '../../components/arc-x/motion/motion';
import { useStaticMotion } from '../../components/arc-x/motion/use-static-motion';
import { Placeholder } from '../../components/arc-x/placeholder/placeholder';
import { EmptyState } from '../../components/arc/empty-state/empty-state';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '../../components/arc/tabs/tabs';
import { PERSONAL } from '../../lib/personal/personal-strings';
import { problemWords } from '../../lib/personal/problem-words';
import { type PersonalSnapshot, usePersonal } from '../../lib/personal/state';
import { useScrollRoot } from '../../shell/scroll-root';
import { FirstRun } from './first-run';
import styles from './layout.module.css';
import { LookAgain } from './look-again';
import { NoticesBlocked } from './notices-blocked';
import { Off } from './off';
import { StoreProblem } from './store-problem';

export type PersonalTab = 'thread' | 'routines' | 'memory' | 'activity';

const TABS: ReadonlyArray<{ value: PersonalTab; path: string; label: string }> = [
  { value: 'thread', path: '/personal', label: PERSONAL.tabs.thread },
  { value: 'routines', path: '/personal/routines', label: PERSONAL.tabs.routines },
  { value: 'memory', path: '/personal/memory', label: PERSONAL.tabs.memory },
  { value: 'activity', path: '/personal/activity', label: PERSONAL.tabs.activity },
];

export function personalTabOf(pathname: string): PersonalTab {
  return TABS.find(({ path }) => path === pathname)?.value ?? 'thread';
}

const BarContext = createContext<HTMLElement | null>(null);

/** The buttons and the search of a tab, at the right end of the tab row. */
export function PersonalBarActions({ children }: { children: ReactNode }): ReactNode {
  const bar = useContext(BarContext);
  return bar === null ? null : createPortal(children, bar);
}

type View = 'loading' | 'failed' | 'missing' | 'problem' | 'first-run' | 'off' | 'tabs';

function viewOf({ state, isMissing, error }: PersonalSnapshot): View {
  if (isMissing) return 'missing';
  if (state === null) return error === null ? 'loading' : 'failed';
  if (state.problem !== null) return 'problem';
  if (!state.isSetUp) return 'first-run';
  return state.on ? 'tabs' : 'off';
}

/** What stands in the place of the tabs until they can be used. */
function Instead({ view, snapshot }: { view: Exclude<View, 'tabs'>; snapshot: PersonalSnapshot }): ReactElement {
  switch (view) {
    case 'loading':
      return (
        <div className={styles.loading} aria-busy="true">
          <span className="sr-only">{PERSONAL.loading}</span>
          <Placeholder height="1.75rem" width="18rem" radius="control" />
          <Placeholder height="6rem" radius="panel" />
          <Placeholder height="6rem" radius="panel" />
        </div>
      );
    case 'failed':
      return (
        <EmptyState
          icon={<CloudOff size={20} strokeWidth={1.75} />}
          title={PERSONAL.load.title}
          description={problemWords(snapshot.error)}
          action={<LookAgain />}
        />
      );
    case 'missing':
      return (
        <EmptyState
          icon={<Sparkles size={20} strokeWidth={1.75} />}
          title={PERSONAL.missing.title}
          description={PERSONAL.missing.description}
        />
      );
    case 'problem':
      return <StoreProblem problem={snapshot.state!.problem!} />;
    case 'first-run':
      return <FirstRun />;
    case 'off':
      return <Off />;
  }
}

/** The tab row and the tab under it; in their place the first run, the Off page or what is wrong. */
export function PersonalLayout({ tab, children }: { tab: PersonalTab; children: ReactNode }): ReactElement {
  const navigate = useNavigate();
  const root = useScrollRoot();
  const still = useStaticMotion();
  const snapshot = usePersonal();
  const view = viewOf(snapshot);
  const [actions, setActions] = useState<HTMLElement | null>(null);
  const title = view === 'tabs' ? PERSONAL.tabs[tab] : PERSONAL.title;

  useEffect(() => {
    document.title = `${title} — Portato`;
  }, [title]);

  // The button that ended a view goes away with it: the keyboard goes on from the page.
  const shownView = useRef(view);
  useLayoutEffect(() => {
    if (shownView.current === view) return;
    shownView.current = view;
    if (document.activeElement === null || document.activeElement === document.body) {
      root?.focus({ preventScroll: true });
    }
  }, [view, root]);

  /**
   * The keyboard or the mouse is in the tab row. A tab also gets the focus when a dialog closes or the window comes back,
   * and that must not open its address.
   */
  const isByHand = useRef(false);
  /** A click asks twice for its tab, with the press and with the focus. */
  const asked = useRef<string | null>(null);
  useLayoutEffect(() => {
    asked.current = null;
  }, [tab]);

  const heading = <h1 className="sr-only font-heading">{title}</h1>;
  if (view !== 'tabs') {
    return (
      <div className={styles.instead}>
        {heading}
        <Instead view={view} snapshot={snapshot} />
      </div>
    );
  }
  const { in: enter } = motionX.page;
  return (
    <BarContext.Provider value={actions}>
      {heading}
      <Tabs
        value={tab}
        onValueChange={(value) => {
          const next = TABS.find((item) => item.value === value);
          if (next === undefined || !isByHand.current || asked.current === next.path) return;
          asked.current = next.path;
          void navigate(next.path);
        }}
      >
        <div
          className={styles.bar}
          onKeyDownCapture={() => {
            isByHand.current = true;
          }}
          onMouseDownCapture={() => {
            isByHand.current = true;
          }}
          onBlurCapture={({ currentTarget, relatedTarget }) => {
            if (!(relatedTarget instanceof Node && currentTarget.contains(relatedTarget))) isByHand.current = false;
          }}
        >
          <TabsList aria-label={PERSONAL.tabs.label} className={styles.tabList}>
            {TABS.map(({ value, label }) => (
              <TabsTrigger key={value} value={value} className={styles.tab}>
                {label}
              </TabsTrigger>
            ))}
          </TabsList>
          <div ref={setActions} className={styles.actions} />
        </div>
        <NoticesBlocked />
        <TabsContent key={tab} value={tab} forceMount className={styles.panel}>
          <motion.div
            initial={still ? false : { opacity: 0, y: enter.y }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ duration: enter.duration, ease: [...enter.ease] }}
          >
            {children}
          </motion.div>
        </TabsContent>
      </Tabs>
    </BarContext.Provider>
  );
}
