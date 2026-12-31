import type { UiValue } from '@mlx-node/genui/types';
import { PresenceContext } from 'motion/react';
import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useMemo,
  useState,
  useSyncExternalStore,
  type ReactElement,
  type ReactNode,
} from 'react';

import { CHAT } from '../../../lib/chat-strings';
import type { UiEcho, UiFenceLocal } from '../../../lib/ui-echo';
import type { UiFenceRef, UiFenceState } from '../../../lib/ui-store';
import { drawnNodes } from '../gen-ui-page/page-view';
import { motionX } from '../motion/motion';
import { NoticeLine } from '../notice-line/notice-line';
import styles from './gen-ui.module.css';
import { UiKids } from './parts';
import { UiScopeContext, type UiAct, type UiChoices, type UiScope } from './scope';

/** The local echo of the open conversation's views; null where nothing can move. */
export const UiEchoContext = createContext<UiEcho | null>(null);

const NO_LOCAL: UiFenceLocal = { values: null, problem: null };
const NO_VALUES: Readonly<Record<string, UiValue>> = {};
const NO_IDS: readonly string[] = [];
const NO_SET: ReadonlySet<string> = new Set();
const NO_DELAYS: ReadonlyMap<string, number> = new Map();

interface Arrivals {
  known: ReadonlySet<string>;
  /** The newest batch, until all of it is in: a part that is drawn anew later (its tab comes back) stands still. */
  delays: ReadonlyMap<string, number>;
  started: boolean;
}

interface SentMarks {
  seen: ReadonlySet<string>;
  fresh: ReadonlySet<string>;
}

export interface ViewOptions {
  fence: UiFenceState;
  /** The answer's entry index: what an event and the routes name. */
  entry: number;
  act: UiAct | undefined;
  /** False while something else stands in the place of the parts. */
  draws: boolean;
  choices: UiChoices;
  watched: boolean;
  covered: boolean;
  /** Inline Markdown, drawn as the answer draws its words. */
  markdown: (text: string) => ReactNode;
  /** The fence's text, for "Show source". */
  source: string;
}

export interface View {
  scope: UiScope;
  /** Its name for the host, also before it settled. */
  place: UiFenceRef | null;
  /** Why the last action on it failed. */
  problem: ReactElement | null;
}

/** All that a view shows besides its tree: the values, the sent marks, what arrives, and the last problem. */
export function useView(options: ViewOptions): View {
  const { fence, entry, act, draws, choices, watched, covered, markdown, source } = options;
  const { meta } = fence;
  const key = meta.key;
  const echo = useContext(UiEchoContext);
  const subscribe = useCallback(
    (listener: () => void) => (echo === null ? () => undefined : echo.subscribe(listener)),
    [echo],
  );
  const readLocal = (): UiFenceLocal => (echo !== null && key !== undefined ? echo.local(key) : NO_LOCAL);
  // The site renders What's new on a server.
  const local = useSyncExternalStore(subscribe, readLocal, readLocal);

  const place = useMemo<UiFenceRef | null>(
    () => (key === undefined ? null : { entry, ordinal: fence.f, key }),
    [entry, fence.f, key],
  );
  const ref = meta.status === 'settled' ? place : null;

  const hostValues = fence.live?.values;
  const values = useMemo(
    () => (local.values === null ? (hostValues ?? NO_VALUES) : { ...hostValues, ...local.values }),
    [hostValues, local.values],
  );

  const sentList = fence.live?.sent ?? NO_IDS;
  const sent = useMemo(() => new Set(sentList), [sentList]);
  const [marks, setMarks] = useState<SentMarks>(() => ({ seen: new Set(sentList), fresh: NO_SET }));
  const added = sentList.filter((id) => !marks.seen.has(id));
  if (added.length > 0)
    setMarks({ seen: new Set([...marks.seen, ...added]), fresh: new Set([...marks.fresh, ...added]) });
  useEffect(() => {
    if (marks.fresh.size === 0) return undefined;
    const timer = setTimeout(() => setMarks((now) => ({ seen: now.seen, fresh: NO_SET })), motionX.sentHold * 1_000);
    return () => clearTimeout(timer);
  }, [marks.fresh]);

  const order = useMemo(() => (draws ? drawnNodes(fence).map((node) => node.id) : NO_IDS), [draws, fence]);
  const [arrivals, setArrivals] = useState<Arrivals>({ known: NO_SET, delays: NO_DELAYS, started: false });
  const arrived = order.filter((id) => !arrivals.known.has(id));
  if (arrived.length > 0) {
    // Parts there at the first look enter only while the answer streams: a reloaded view stands still.
    const enters = arrivals.started || meta.status === 'streaming';
    const delays = new Map<string, number>();
    if (enters) {
      arrived.forEach((id, index) => delays.set(id, Math.min(index, motionX.reveal.maxSteps) * motionX.reveal.step));
    }
    setArrivals({
      known: new Set([...arrivals.known, ...arrived]),
      delays: delays.size > 0 ? delays : arrivals.delays,
      started: true,
    });
  }

  useEffect(() => {
    if (arrivals.delays.size === 0) return undefined;
    const last = Math.max(...arrivals.delays.values());
    const timer = setTimeout(
      () => setArrivals((now) => (now.delays === arrivals.delays ? { ...now, delays: NO_DELAYS } : now)),
      (last + motionX.reveal.over) * 1_000,
    );
    return () => clearTimeout(timer);
  }, [arrivals.delays]);

  const { opened, steps } = choices;
  const scope = useMemo<UiScope>(
    () => ({
      fence,
      ref,
      act,
      values,
      sent,
      fresh: marks.fresh,
      delays: arrivals.delays,
      opened,
      steps,
      watched,
      covered,
      markdown,
      source,
    }),
    [fence, ref, act, values, sent, marks.fresh, arrivals.delays, opened, steps, watched, covered, markdown, source],
  );

  const problem =
    local.problem === null ? null : (
      <NoticeLine
        tone="warning"
        text={local.problem}
        wrap
        onClose={
          echo === null || place === null
            ? undefined
            : { label: CHAT.genui.close, run: () => echo.problem(place, null) }
        }
      />
    );
  return { scope, place, problem };
}

/**
 * What stands around a view (a stage swap, a page) mounts with `initial={false}` or moves itself in, and motion holds
 * that for every motion part mounted in it later too. The parts decide their own entrance (`Arrive`), so they see the
 * presence without that hold.
 */
function OwnEntrances({ children }: { children: ReactNode }): ReactElement {
  const presence = useContext(PresenceContext);
  const value = useMemo(() => (presence === null ? null : { ...presence, initial: undefined }), [presence]);
  return <PresenceContext.Provider value={value}>{children}</PresenceContext.Provider>;
}

/** The parts of a view, from its roots down. */
export function ViewParts({ scope }: { scope: UiScope }): ReactElement {
  return (
    <UiScopeContext.Provider value={scope}>
      <OwnEntrances>
        <div className={styles.column}>
          <UiKids ids={scope.fence.meta.roots} depth={0} />
        </div>
      </OwnEntrances>
    </UiScopeContext.Provider>
  );
}
