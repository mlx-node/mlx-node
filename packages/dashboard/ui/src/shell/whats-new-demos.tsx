// The newest version's demos. Older versions' demos live on the website (website/src/portato/past-demos.tsx), built
// from the parts this file exports.
import { AppWindow, Compass, Globe, Link as LinkIcon, PanelRight, Server, Sparkles } from 'lucide-react';
import { AnimatePresence, animate, motion, useMotionValue, useTransform } from 'motion/react';
import { useEffect, type ReactElement, type ReactNode } from 'react';

import { motionX } from '../components/arc-x/motion/motion';
import { useStaticMotion } from '../components/arc-x/motion/use-static-motion';
import {
  ExpandingButtonGroup,
  type ExpandingButtonGroupItem,
} from '../components/arc/expanding-button-group/expanding-button-group';
import { motionTokens } from '../components/arc/motion-tokens';
import type { DemoKey } from '../lib/changelog';
import { WEB } from '../lib/web-strings';
import { WHATS_NEW } from '../lib/whats-new-strings';
import { REMOTE_PAIR_POSTER, REMOTE_SWITCH_POSTER, RemotePair, RemoteSwitch } from './remote-demo';
import styles from './whats-new-demos.module.css';

const DEMO = WHATS_NEW.demo;

export const INSTANT = { duration: 0 } as const;
const PRESS_MS = 160;
/** px the pane's surface travels as it comes in, as the real pane's does. */
const SLIDE = 24;

export function pressedAt(time: number, at: number): boolean {
  return time >= at && time < at + PRESS_MS;
}

export type PeekKind = 'web' | 'local' | 'preview';

function KindIcon({ kind }: { kind: PeekKind }): ReactElement {
  const props = { size: 12, strokeWidth: 1.75, 'aria-hidden': true } as const;
  if (kind === 'local') return <Server {...props} />;
  if (kind === 'preview') return <AppWindow {...props} />;
  return <Globe {...props} />;
}

/**
 * A small window: the chat column, and Peek beside it with one tab. The pane opens as the real one does: its width on
 * the glide spring, its surface 24 px in and faded in on the smooth spring. Inert, so nothing in it can be reached.
 */
export function PeekWindow({
  open,
  kind,
  title,
  chat,
  page,
}: {
  open: boolean;
  kind: PeekKind;
  title: string;
  chat: ReactNode;
  page: ReactNode;
}): ReactElement {
  const still = useStaticMotion();
  const reveal = useMotionValue(open ? 1 : 0);
  const width = useTransform(reveal, (value) => `calc(var(--pane) * ${value})`);
  useEffect(() => {
    if (still) {
      reveal.jump(open ? 1 : 0);
      return;
    }
    const controls = open
      ? animate(reveal, 1, motionX.spring.glide)
      : animate(reveal, 0, { duration: motionTokens.duration.standard, ease: motionTokens.ease.standard });
    return () => controls.stop();
  }, [open, still, reveal]);
  const surface = open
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
    <div className={styles.panel} data-window="" inert>
      <div className={styles.chat}>
        <div className={styles.chatBody}>{chat}</div>
      </div>
      <motion.div className={styles.pane} style={{ width }}>
        <motion.div className={styles.paneSurface} initial={false} animate={surface}>
          <div className={styles.paneTabs}>
            <span className={styles.paneTab}>
              <span className={styles.paneTabIcon}>
                <KindIcon kind={kind} />
              </span>
              <span className={styles.paneTabTitle}>{title}</span>
              {kind === 'local' ? <span className={styles.statusDot} /> : null}
            </span>
          </div>
          <div className={styles.page} data-kind={kind}>
            {page}
          </div>
        </motion.div>
      </motion.div>
    </div>
  );
}

const LINK_ITEMS: readonly ExpandingButtonGroupItem[] = [
  { id: 'peek', label: WEB.peek, icon: <PanelRight /> },
  { id: 'browser', label: WEB.browserFallback, icon: <Compass /> },
  { id: 'copy', label: WEB.copy, icon: <LinkIcon /> },
];

/** The link bar, as it rises over a hovered link and fades once a choice is made. */
const LINK_BAR = {
  before: { opacity: 0, y: 4, transition: INSTANT },
  shown: { opacity: 1, y: 0, transition: { duration: motionTokens.duration.fast, ease: motionTokens.ease.enter } },
  after: {
    opacity: 0,
    y: 0,
    transition: { duration: motionTokens.duration.instant, ease: motionTokens.ease.standard },
  },
} as const;

/** A docs link (a GitHub link gets its hover card instead): its link bar shows, Peek is pressed, and the page opens beside the chat. */
function PeekLinks({ time }: { time: number }): ReactElement {
  const still = useStaticMotion();
  const bar = time < 900 ? 'before' : time < 1900 ? 'shown' : 'after';
  return (
    <PeekWindow
      open={time >= 1900}
      kind="web"
      title={DEMO.docsTab}
      chat={
        <>
          <p className={styles.userBubble}>{DEMO.docsAsk}</p>
          <p className={styles.chatText}>{DEMO.docsAnswer}</p>
          <div className={styles.linkLine}>
            <span className={styles.chatLink}>{DEMO.docsLink}</span>
            {/* Mounted only while it shows: a still's HTML holds no hidden part (the site's mock check). */}
            <AnimatePresence initial={false}>
              {bar === 'shown' && (
                <motion.div
                  key="bar"
                  className={styles.linkBar}
                  initial={still ? false : LINK_BAR.before}
                  animate={LINK_BAR.shown}
                  exit={LINK_BAR.after}
                >
                  <span className={styles.linkHost}>{DEMO.docsHost}</span>
                  <span className={styles.linkRule} aria-hidden="true" />
                  <motion.div
                    className={styles.linkPress}
                    initial={false}
                    animate={{ '--press': pressedAt(time, 1700) ? 0.97 : 1 }}
                    transition={still ? INSTANT : motionTokens.spring.snappy}
                  >
                    <ExpandingButtonGroup
                      className={styles.linkGroup}
                      label={WEB.linkActions}
                      size="sm"
                      items={LINK_ITEMS}
                      defaultExpanded="peek"
                    />
                  </motion.div>
                </motion.div>
              )}
            </AnimatePresence>
          </div>
        </>
      }
      page={
        <div className={styles.prPage} aria-hidden="true">
          <span className={styles.skelTitle} />
          <span className={styles.skelLine} />
          <span className={styles.skelLine} data-width="long" />
          <span className={styles.skelLine} />
          <span className={styles.skelLine} data-width="short" />
        </div>
      }
    />
  );
}

/** A highlight with no demo: one icon on the stage. */
export function IconTile(): ReactElement {
  return (
    <div className={styles.iconTile}>
      <Sparkles size={24} strokeWidth={1.75} aria-hidden="true" />
    </div>
  );
}

/** The demo of a highlight, as a function of the loop time; a still icon tile when it has none. */
export function demoFor(key: DemoKey | undefined): ReactNode | ((time: number) => ReactNode) {
  switch (key) {
    case 'peek-links':
      return (time: number) => <PeekLinks time={time} />;
    case 'remote-pair':
      return (time: number) => <RemotePair time={time} />;
    case 'remote-switch':
      return (time: number) => <RemoteSwitch time={time} />;
    case undefined:
      return <IconTile />;
  }
}

/** The still frame of each demo under reduced motion: the moment that shows the change. */
export function posterFor(key: DemoKey | undefined): number | undefined {
  switch (key) {
    case 'peek-links':
      return 3600;
    case 'remote-pair':
      return REMOTE_PAIR_POSTER;
    case 'remote-switch':
      return REMOTE_SWITCH_POSTER;
    case undefined:
      return undefined;
  }
}
