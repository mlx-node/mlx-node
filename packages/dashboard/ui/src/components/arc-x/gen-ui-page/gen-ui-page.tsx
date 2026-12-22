import { X } from 'lucide-react';
import { AnimatePresence, motion, useIsPresent } from 'motion/react';
import {
  useCallback,
  useEffect,
  useId,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
  type KeyboardEvent as ReactKeyboardEvent,
  type ReactElement,
  type ReactNode,
  type RefObject,
} from 'react';
import { createPortal, flushSync } from 'react-dom';

import { CHAT } from '../../../lib/chat-strings';
import type { UiEcho } from '../../../lib/ui-echo';
import type { UiEntries, UiFenceState } from '../../../lib/ui-store';
import { motionTokens } from '../../arc/motion-tokens';
import type { UiAct } from '../gen-ui/scope';
import { UiEchoContext, useView, ViewParts } from '../gen-ui/use-view';
import { IconButton } from '../icon-button/icon-button';
import { TimedExit } from '../motion/timed-exit';
import { useStaticMotion } from '../motion/use-static-motion';
import styles from './gen-ui-page.module.css';
import { pageFence, pageTitle } from './page-view';
import { UiPagesContext, type UiPageRequest, type UiPages } from './pages';

export interface UiPagesOptions {
  /** Names the conversation: its page closes when another one shows; null: no page opens. */
  id: string | null;
  ui: UiEntries | undefined;
  act: UiAct | undefined;
  echo: UiEcho | null;
  /** The box that a page fills; null: no page opens. */
  cover: HTMLElement | null;
  /** Takes the focus when what opened the page is gone. */
  fallbackFocus: () => HTMLElement | null;
}

export interface UiPagesState {
  /** For {@link UiViews}. */
  pages: UiPages | null;
  /** What the page covers has to be `inert`. */
  covered: boolean;
  /** The page, drawn into the `cover`. */
  page: ReactNode;
}

interface Opened {
  id: string | null;
  request: UiPageRequest;
  opener: HTMLElement;
}

/** The page of one view of a conversation: a view that asks for it opens over the whole `cover`. */
export function useUiPages(options: UiPagesOptions): UiPagesState {
  const { id, ui, act, echo, cover } = options;
  const still = useStaticMotion();
  const [opened, setOpened] = useState<Opened | null>(null);
  const fence = opened !== null && opened.id === id && cover !== null ? pageFence(ui, opened.request.ref) : undefined;
  if (opened !== null && fence === undefined) setOpened(null);
  const request = fence === undefined || opened === null ? null : opened.request;

  const close = useCallback(() => setOpened(null), []);
  const pages = useMemo<UiPages | null>(
    () =>
      id === null || cover === null
        ? null
        : { open: request, show: (next, opener) => setOpened({ id, request: next, opener }) },
    [id, cover, request],
  );
  const pageAct = useMemo<UiAct | undefined>(
    () =>
      act === undefined
        ? undefined
        : {
            // The answer comes in the chat, so the person has to see the chat. It is there before the message goes: the
            // way to its end needs the place of the view, and that needs the focus back in it.
            send: (text, event) => {
              flushSync(close);
              act.send(text, event);
            },
            input: (ref, name, value) => act.input(ref, name, value),
            pass: (ref) => act.pass(ref),
          },
    [act, close],
  );

  const node = useRef<HTMLDivElement>(null);
  const covering = useRef<HTMLElement | null>(null);
  const opener = request === null ? null : (opened?.opener ?? null);
  const fallbackFocus = useRef(options.fallbackFocus);
  useLayoutEffect(() => {
    fallbackFocus.current = options.fallbackFocus;
  });
  useLayoutEffect(() => {
    const before = covering.current;
    covering.current = opener;
    if (opener !== null || before === null) return;
    const at = document.activeElement;
    if (at !== null && at !== document.body && node.current?.contains(at) !== true) return;
    (before.isConnected ? before : fallbackFocus.current())?.focus({ preventScroll: true });
  }, [opener]);

  const page =
    cover === null
      ? null
      : createPortal(
          <UiEchoContext.Provider value={echo}>
            <AnimatePresence>
              {request !== null && fence !== undefined ? (
                <TimedExit key="page" seconds={still ? leave.still : leave.move}>
                  <div className={styles.shield} />
                  <Page node={node} fence={fence} request={request} act={pageAct} still={still} onClose={close} />
                </TimedExit>
              ) : null}
            </AnimatePresence>
          </UiEchoContext.Provider>,
          cover,
        );
  return { pages, covered: request !== null, page };
}

/** Around the views of a conversation: their controls move, and they open as a page. */
export function UiViews(props: { echo: UiEcho | null; pages: UiPages | null; children: ReactNode }): ReactElement {
  return (
    <UiEchoContext.Provider value={props.echo}>
      <UiPagesContext.Provider value={props.pages}>{props.children}</UiPagesContext.Provider>
    </UiEchoContext.Provider>
  );
}

const { duration, ease, spring } = motionTokens;
const leave = { move: duration.standard, still: duration.instant };

function Page(props: {
  node: RefObject<HTMLDivElement | null>;
  fence: UiFenceState;
  request: UiPageRequest;
  act: UiAct | undefined;
  still: boolean;
  onClose: () => void;
}): ReactElement {
  const { node, fence, request, still, onClose } = props;
  const titleId = useId();
  const { scope, problem } = useView({
    fence,
    entry: request.ref.entry,
    act: props.act,
    draws: true,
    choices: request.choices,
    watched: request.watched,
    covered: false,
    markdown: request.markdown,
    source: request.source,
  });

  const present = useIsPresent();
  useLayoutEffect(() => {
    if (present) node.current?.focus({ preventScroll: true });
  }, [node, present]);
  const bar = useRef<HTMLElement>(null);
  useLayoutEffect(() => {
    const head = bar.current;
    if (head === null) return;
    // A long title takes more lines, and what stays under the bar goes down with it.
    const read = (): void => node.current?.style.setProperty('--page-bar', `${String(head.offsetHeight)}px`);
    read();
    if (typeof ResizeObserver === 'undefined') return;
    const observer = new ResizeObserver(read);
    observer.observe(head);
    return () => observer.disconnect();
  }, [node]);
  // What had the focus can go away, and the focus with it: Escape then reaches no part of the page.
  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent): void => {
      if (event.target === document.body && isClose(event)) onClose();
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [onClose]);

  return (
    <motion.div
      ref={node}
      role="dialog"
      aria-labelledby={titleId}
      tabIndex={-1}
      className={styles.page}
      data-ui-page=""
      inert={!present}
      initial={still ? { opacity: 0 } : { y: '100%' }}
      animate={still ? { opacity: 1 } : { y: 0 }}
      exit={
        still
          ? { opacity: 0, transition: { duration: leave.still } }
          : { y: '100%', transition: { duration: leave.move, ease: [...ease.standard] } }
      }
      transition={still ? { duration: duration.instant } : spring.smooth}
      // A part that uses Escape itself (a picker, a number that is being typed, a picked mark of a chart) takes it first.
      onKeyDown={(event: ReactKeyboardEvent) => {
        if (isClose(event.nativeEvent)) onClose();
      }}
    >
      <header ref={bar} className={styles.bar}>
        <h2 id={titleId} className={styles.title}>
          {pageTitle(fence)}
        </h2>
        <IconButton
          label={CHAT.genui.closePage}
          tooltip={false}
          icon={<X size={16} strokeWidth={1.75} aria-hidden="true" />}
          onClick={onClose}
        />
      </header>
      <div className={styles.column}>
        <ViewParts scope={scope} />
        {problem}
      </div>
    </motion.div>
  );
}

function isClose(event: KeyboardEvent): boolean {
  return event.key === 'Escape' && !event.defaultPrevented && !event.isComposing;
}
