import { Hand, MessageSquare, Square, TriangleAlert } from 'lucide-react';
import { type ReactElement, type Ref, useCallback, useEffect, useLayoutEffect, useRef, useState } from 'react';

import { fetchAllowed } from '../../../src/chat/web/url-policy.js';
import { IconButton } from '../components/arc-x/icon-button/icon-button';
import { LiveDot, type LiveDotProps } from '../components/arc-x/live-dot/live-dot';
import { Button } from '../components/arc/button/button';
import { Tooltip } from '../components/arc/tooltip/tooltip';
import { BROWSER } from '../lib/browser-strings';
import { fill } from '../lib/chat-strings';
import { isLoopbackHost } from '../lib/web-address';
import { oneLine } from '../lib/web-tools';
import { type AgentAction, type AgentLive, type AgentOutcome, captionForm } from '../lib/web-view';
import styles from './agent-bar.module.css';
import pane from './web-pane.module.css';

/** How long a press on the page, or a key it did not take, shows the Take over hint. */
const NUDGE_MS = 2_000;
/** Characters of a name in the caption; the whole caption is its hover text. */
const NAME_CHARS = 60;

/** The agent tab as the bar and the strip draw it: `asking` is `driving` while its conversation waits on the user. */
export type AgentView = 'driving' | 'asking' | 'user' | 'stopped' | 'idle';

export function agentView(live: AgentLive | undefined, waiting: boolean): AgentView {
  if (live === undefined) return 'idle';
  if (live.state === 'driving') return waiting ? 'asking' : 'driving';
  return live.state;
}

/** The dot of a view in the strip and the bar; null: no dot. */
export function agentDot(view: AgentView): { tone: LiveDotProps['tone']; pulse: boolean } | null {
  if (view === 'driving') return { tone: 'success', pulse: true };
  if (view === 'asking') return { tone: 'warning', pulse: true };
  if (view === 'user') return { tone: 'neutral', pulse: false };
  return null;
}

function cutName(text: string): string {
  const line = oneLine(text).trim();
  let n = 0;
  let kept = '';
  for (const ch of line) {
    n += 1;
    if (n < NAME_CHARS) kept += ch;
  }
  return n <= NAME_CHARS ? line : `${kept}…`;
}

/** The caption of a step, in the form {@link captionForm} picks. */
export function actionCaption(action: AgentAction | null, busy: boolean, outcome: AgentOutcome | null): string {
  if (action === null) return BROWSER.busyTab;
  const c = BROWSER.caption;
  const form = captionForm(busy, outcome);
  const pick = (words: Record<typeof form, string>): string => words[form];
  const target = action.target === null ? null : cutName(action.target);
  switch (action.verb) {
    case 'open':
      return target === null ? pick(c.openOn) : fill(pick(c.open), { host: target });
    case 'read':
      return pick(c.read);
    case 'click':
      return target === null ? pick(c.clickOn) : fill(pick(c.click), { name: target });
    case 'type':
      return target === null ? pick(c.typeOn) : fill(pick(c.type), { name: target });
    case 'pick':
      return target === null ? pick(c.pickOn) : fill(pick(c.pick), { option: target });
    case 'press':
      return target === null ? pick(c.pressOn) : fill(pick(c.press), { key: target });
    case 'scroll':
      return pick(c.scroll);
    case 'screenshot':
      return pick(c.screenshot);
    case 'back':
      return pick(c.back);
  }
}

function captionOf(view: AgentView, live: AgentLive): string {
  if (view === 'asking') return BROWSER.bar.asking;
  if (view === 'user') return BROWSER.bar.user;
  if (view === 'stopped') return BROWSER.bar.stopped;
  return actionCaption(live.action, live.busy, live.outcome);
}

/** The line said when control changes hands; null for no change worth saying. */
function announceOf(from: AgentView | null, to: AgentView): string | null {
  const was = from === 'asking' ? 'driving' : from;
  const now = to === 'asking' ? 'driving' : to;
  if (was === now) return null;
  if (now === 'driving') return was === 'user' ? BROWSER.announce.back : BROWSER.announce.driving;
  if (now === 'user') return BROWSER.announce.user;
  if (now === 'stopped') return BROWSER.announce.stopped;
  return null;
}

export interface AgentBarProps {
  view: AgentView;
  live: AgentLive;
  /** Changes on each press on the page while the agent drives, and on each key the page did not take. */
  nudge: number;
  rootRef?: Ref<HTMLDivElement>;
  onTakeOver: () => void;
  onHandBack: () => void;
  onStop: () => void;
  /** Jump to the tab's conversation (e.g. while asking or viewing another screen). */
  onOpenChat?: () => void;
  /** Where focus moves when the bar folds to `idle` while holding focus. */
  onFoldFocus?: () => void;
}

/**
 * The fold line under an agent tab's toolbar: who has the tab and the agent's last step, Go to chat when relevant, Take
 * over or Hand back (one button, so the focus stays on it), and Stop. Folds away when no turn uses the tab.
 */
export function AgentBar({
  view,
  live,
  nudge,
  rootRef,
  onTakeOver,
  onHandBack,
  onStop,
  onOpenChat,
  onFoldFocus,
}: AgentBarProps): ReactElement {
  const innerRef = useRef<HTMLDivElement | null>(null);
  const setRoot = useCallback(
    (node: HTMLDivElement | null): void => {
      innerRef.current = node;
      if (typeof rootRef === 'function') rootRef(node);
      else if (rootRef !== undefined && rootRef !== null) {
        (rootRef as { current: HTMLDivElement | null }).current = node;
      }
    },
    [rootRef],
  );

  const [nudging, setNudging] = useState(false);
  const seenNudge = useRef(nudge);
  useEffect(() => {
    if (nudge === seenNudge.current) return;
    seenNudge.current = nudge;
    setNudging(true);
    const timer = setTimeout(() => setNudging(false), NUDGE_MS);
    return () => clearTimeout(timer);
  }, [nudge]);

  const [said, setSaid] = useState('');
  const lastView = useRef<AgentView | null>(null);
  useEffect(() => {
    const line = announceOf(lastView.current, view);
    lastView.current = view;
    if (line !== null) setSaid(line);
  }, [view]);

  // The last view with a line, kept while the bar folds away.
  const [shownView, setShownView] = useState<Exclude<AgentView, 'idle'>>(view === 'idle' ? 'stopped' : view);
  if (view !== 'idle' && view !== shownView) setShownView(view);
  const open = view !== 'idle';
  const openRef = useRef(open);
  openRef.current = open;
  const heldFocus = useRef(false);
  const wasOpen = useRef(open);
  useLayoutEffect(() => {
    const closing = wasOpen.current && !open;
    wasOpen.current = open;
    if (!closing) return;
    const active = document.activeElement;
    const inside = active !== null && innerRef.current?.contains(active) === true;
    if (inside || (heldFocus.current && (active === null || active === document.body))) {
      heldFocus.current = false;
      if (onFoldFocus !== undefined) onFoldFocus();
      else if (inside && active instanceof HTMLElement) active.blur();
    }
  }, [open, onFoldFocus]);

  const nudged = nudging && shownView === 'driving';
  const caption = nudged ? BROWSER.bar.nudge : captionOf(shownView, live);
  const dot = agentDot(shownView);
  const user = shownView === 'user';
  const controls = shownView === 'driving' || shownView === 'user';
  const showChat = open && onOpenChat !== undefined;
  const take = {
    label: user ? BROWSER.bar.handBack : BROWSER.bar.takeOver,
    name: user ? BROWSER.bar.handBackName : BROWSER.bar.takeOverName,
    tip: user ? BROWSER.bar.handBackTip : BROWSER.bar.takeOverTip,
    run: user ? onHandBack : onTakeOver,
  };
  const stopGlyph = <Square size={10} strokeWidth={0} fill="currentColor" aria-hidden="true" />;

  return (
    <div className={pane.foldWrap} data-open={open ? '' : undefined}>
      <div className={pane.foldInner} inert={!open}>
        <div
          ref={setRoot}
          className={styles.bar}
          data-view={shownView}
          onFocus={() => {
            heldFocus.current = true;
          }}
          onBlur={(event) => {
            if (!openRef.current) return;
            if (!(event.relatedTarget instanceof Node) || innerRef.current?.contains(event.relatedTarget) !== true) {
              heldFocus.current = false;
            }
          }}
        >
          <span className={styles.caption} title={caption}>
            {dot === null ? (
              <span className={styles.plain}>{caption}</span>
            ) : (
              <LiveDot
                tone={dot.tone}
                pulse={dot.pulse}
                size={6}
                label={caption}
                showLabel
                shimmer={shownView === 'driving' && live.busy && !nudged}
                className={styles.dot}
              />
            )}
          </span>
          {showChat ? (
            <span className={styles.wide}>
              <Tooltip content={BROWSER.bar.goToChatTip}>
                <Button
                  variant="ghost"
                  size="sm"
                  aria-label={BROWSER.bar.goToChatName}
                  data-agent-control="chat"
                  onClick={onOpenChat}
                >
                  {BROWSER.bar.goToChat}
                </Button>
              </Tooltip>
            </span>
          ) : null}
          {controls ? (
            <span className={styles.wide}>
              <Tooltip content={take.tip}>
                <Button variant="ghost" size="sm" aria-label={take.name} data-agent-control="take" onClick={take.run}>
                  {take.label}
                </Button>
              </Tooltip>
            </span>
          ) : null}
          {open && shownView !== 'stopped' ? (
            <span className={styles.wide}>
              <Tooltip content={BROWSER.bar.stopTip}>
                <Button variant="secondary" size="sm" aria-label={BROWSER.bar.stopName} onClick={onStop}>
                  {stopGlyph}
                  {BROWSER.bar.stop}
                </Button>
              </Tooltip>
            </span>
          ) : null}
          {showChat ? (
            <span className={styles.narrow}>
              <IconButton
                label={BROWSER.bar.goToChatName}
                tooltip={BROWSER.bar.goToChatTip}
                icon={<MessageSquare size={16} strokeWidth={1.75} />}
                data-agent-control="chat"
                onClick={onOpenChat}
              />
            </span>
          ) : null}
          {controls ? (
            <span className={styles.narrow}>
              <IconButton
                label={take.name}
                tooltip={take.tip}
                icon={<Hand size={16} strokeWidth={1.75} />}
                data-agent-control="take"
                onClick={take.run}
              />
            </span>
          ) : null}
          {open && shownView !== 'stopped' ? (
            <span className={styles.narrow}>
              <IconButton
                variant="secondary"
                label={BROWSER.bar.stopName}
                tooltip={BROWSER.bar.stopTip}
                icon={stopGlyph}
                onClick={onStop}
              />
            </span>
          ) : null}
          <span role="status" className={styles.srOnly}>
            {said}
          </span>
        </div>
      </div>
    </div>
  );
}

/** Focus goes to the Take over button the bar shows at its width. */
export function focusTakeOver(root: HTMLElement | null): void {
  for (const button of root?.querySelectorAll<HTMLButtonElement>('[data-agent-control="take"]') ?? []) {
    if (button.getClientRects().length > 0) {
      button.focus({ preventScroll: true });
      return;
    }
  }
}

/** Focus goes to the primary visible action button in the bar (Go to chat, Take over, or Stop). */
export function focusBarAction(root: HTMLElement | null): void {
  if (root === null) return;
  const selectors = ['[data-agent-control="chat"]', '[data-agent-control="take"]', 'button'];
  for (const selector of selectors) {
    for (const button of root.querySelectorAll<HTMLButtonElement>(selector)) {
      if (!button.disabled && button.getClientRects().length > 0) {
        button.focus({ preventScroll: true });
        return;
      }
    }
  }
  root.querySelector<HTMLButtonElement>('button:not([disabled])')?.focus({ preventScroll: true });
}

/** The words of an address the agent tab did not open, by why MAIN refused it. */
export function blockedText(url: string | null, mode: 'chat' | 'work', mac: boolean): string {
  const b = BROWSER.blocked;
  const rule = mode === 'chat' ? b.chat : mac ? b.work.mac : b.work.other;
  if (url === null) return rule;
  let parsed: URL | null;
  try {
    parsed = new URL(url);
  } catch {
    parsed = null;
  }
  if (parsed !== null && isLoopbackHost(parsed.hostname)) {
    if (mode === 'chat') return mac ? b.chatLoopback.mac : b.chatLoopback.other;
  } else if (parsed !== null && !fetchAllowed(`https://${parsed.host}/`)) {
    return b.localNetwork;
  }
  return `${fill(b.tried, { address: url })} ${rule}`;
}

/** The fold line under the agent bar: an address the agent tried and its tab did not open. */
export function AgentBlocked({
  url,
  mode,
  mac,
  open,
  browser,
  onOpen,
  onDismiss,
}: {
  url: string | null;
  mode: 'chat' | 'work';
  mac: boolean;
  open: boolean;
  /** The user's browser button's words, or null when there is no address to open. */
  browser: string | null;
  onOpen: () => void;
  onDismiss: () => void;
}): ReactElement {
  const text = blockedText(url, mode, mac);
  return (
    <div className={pane.foldWrap} data-open={open ? '' : undefined}>
      <div className={pane.foldInner} inert={!open}>
        <div className={styles.blocked}>
          <TriangleAlert className={styles.warn} size={14} strokeWidth={1.75} aria-hidden="true" />
          <p className={styles.blockedText} role={open ? 'status' : undefined} title={url ?? undefined}>
            {text}
          </p>
          {browser !== null && url !== null ? (
            <Button variant="ghost" size="sm" onClick={onOpen}>
              {browser}
            </Button>
          ) : null}
          <Button variant="ghost" size="sm" onClick={onDismiss}>
            {BROWSER.blocked.dismiss}
          </Button>
        </div>
      </div>
    </div>
  );
}

/** The title bar's dot on Peek's toggle while the pane is hidden and the agent drives or waits on a tab. */
export function PeekLiveDot({ view = 'driving' }: { view?: 'driving' | 'asking' }): ReactElement {
  const asking = view === 'asking';
  return (
    <span className={styles.peekDot}>
      <LiveDot
        tone={asking ? 'warning' : 'success'}
        pulse
        size={6}
        label={asking ? BROWSER.titleDotAsking : BROWSER.titleDot}
      />
    </span>
  );
}

/** The title bar's Peek toggle with room for {@link PeekLiveDot} over it. */
export const PEEK_TOGGLE_CLASS = styles.peekToggle;
