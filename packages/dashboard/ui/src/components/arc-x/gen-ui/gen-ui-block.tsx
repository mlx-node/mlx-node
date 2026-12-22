import type { UiFenceMeta, UiValue } from '@mlx-node/genui/types';
import { PresenceContext } from 'motion/react';
import {
  createContext,
  memo,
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
import { Button } from '../../arc/button/button';
import { LiveLabel } from '../live-label/live-label';
import { motionX } from '../motion/motion';
import { NoticeLine } from '../notice-line/notice-line';
import { Panel } from '../panel/panel';
import { StageSwap } from '../stage-swap/stage-swap';
import styles from './gen-ui.module.css';
import { SourceNotice, UiKids } from './parts';
import { UiScopeContext, type UiAct, type UiScope } from './scope';

export type { UiAct } from './scope';

/** The local echo of the open conversation's views; null where nothing can move. */
export const UiEchoContext = createContext<UiEcho | null>(null);

export interface GenUiBlockProps {
  fence: UiFenceState;
  /** The answer's entry index: what an event and the routes name. */
  entry: number;
  act: UiAct | undefined;
  /** The fence's text, for "Show source". */
  source: string;
  /** The fence drawn as code, for a view that drew nothing. */
  panel: ReactNode;
  /** Inline Markdown, drawn as the answer draws its words. */
  markdown: (text: string) => ReactNode;
}

type Look = 'nothing' | 'parts' | 'code' | 'building' | 'failed';

function lookOf(meta: UiFenceMeta): Look {
  const parts = meta.roots.length > 0;
  if (meta.kind === 'inline') {
    if (meta.status === 'broken' || meta.status === 'failed') return 'code';
    if (meta.status === 'waiting') return 'nothing';
    return parts ? 'parts' : 'nothing';
  }
  if (meta.status === 'broken' || meta.status === 'failed') return 'failed';
  if (meta.status === 'waiting') return 'building';
  return parts ? 'parts' : 'building';
}

/** Where a stage sits in the pass: building, then failed or the view. An inline view keeps one stage. */
const STAGE_ORDER: Readonly<Record<string, number>> = { building: 0, failed: 1, view: 2, code: 2 };

const NO_LOCAL: UiFenceLocal = { values: null, problem: null };
const NO_VALUES: Readonly<Record<string, UiValue>> = {};
const NO_IDS: readonly string[] = [];
const NO_SET: ReadonlySet<string> = new Set();
const NO_DELAYS: ReadonlyMap<string, number> = new Map();

/**
 * The stage swap mounts its pane with `initial={false}`, and motion holds that for every motion part mounted in the pane
 * later too. The parts decide their own entrance (`Arrive`), so they see the presence without that hold.
 */
function OwnEntrances({ children }: { children: ReactNode }): ReactElement {
  const presence = useContext(PresenceContext);
  const value = useMemo(() => (presence === null ? null : { ...presence, initial: undefined }), [presence]);
  return <PresenceContext.Provider value={value}>{children}</PresenceContext.Provider>;
}

/** The ids that draw, from the top down in the order they are read. */
function readOrder(fence: UiFenceState): string[] {
  const out: string[] = [];
  const seen = new Set<string>();
  const visit = (id: string, depth: number): void => {
    const node = fence.nodes.get(id);
    if (node === undefined || node.hidden === true || depth > 64 || seen.has(id)) return;
    seen.add(id);
    out.push(id);
    for (const kid of node.kids ?? []) visit(kid, depth + 1);
  };
  for (const root of fence.meta.roots) visit(root, 0);
  return out;
}

interface Arrivals {
  known: ReadonlySet<string>;
  /** The newest batch: it stays until the next one, so a part that draws again in it does not jump. */
  delays: ReadonlyMap<string, number>;
  started: boolean;
}

interface SentMarks {
  seen: ReadonlySet<string>;
  fresh: ReadonlySet<string>;
}

/**
 * A view of the generated UI in place of its fence: the parts by the catalog of docs/intelligent-ui-components.md, or
 * the state of a view that is not there yet. Inputs and buttons wait until the view settled.
 */
export const GenUiBlock = memo(function GenUiBlock(props: GenUiBlockProps): ReactElement | null {
  const { fence, entry, act } = props;
  const { meta } = fence;
  const key = meta.key;
  const echo = useContext(UiEchoContext);
  const subscribe = useCallback(
    (listener: () => void) => (echo === null ? () => undefined : echo.subscribe(listener)),
    [echo],
  );
  const local = useSyncExternalStore(subscribe, () =>
    echo !== null && key !== undefined ? echo.local(key) : NO_LOCAL,
  );
  const look = lookOf(meta);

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

  const order = useMemo(() => (look === 'parts' ? readOrder(fence) : NO_IDS), [look, fence]);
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

  const [opened] = useState(() => new Map<string, boolean>());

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
      markdown: props.markdown,
      source: props.source,
    }),
    [fence, ref, act, values, sent, marks.fresh, arrivals.delays, opened, props.markdown, props.source],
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
  if (look === 'nothing' && problem === null) return null;

  let body: ReactNode = null;
  if (look === 'parts') {
    body = (
      <UiScopeContext.Provider value={scope}>
        <OwnEntrances>
          <div className={styles.column}>
            <UiKids ids={meta.roots} depth={0} />
          </div>
        </OwnEntrances>
      </UiScopeContext.Provider>
    );
  } else if (look === 'code') {
    body = (
      <div className={styles.broken}>
        {props.panel}
        <NoticeLine
          tone="warning"
          text={CHAT.genui.notDrawn}
          wrap
          action={
            act === undefined ? undefined : (
              <Button
                variant="secondary"
                size="sm"
                onClick={() =>
                  act.send(CHAT.genui.fixText, { entry, ordinal: fence.f, key: key ?? '', node: '', kind: 'fix' })
                }
              >
                {CHAT.genui.fix}
              </Button>
            )
          }
        />
      </div>
    );
  } else if (look === 'building') {
    body = (
      <Panel ariaLabel={CHAT.genui.building} busy className={styles.building}>
        <LiveLabel active>{CHAT.genui.building}</LiveLabel>
      </Panel>
    );
  } else if (look === 'failed') {
    body = (
      <SourceNotice
        text={CHAT.genui.notBuilt}
        source={meta.source ?? props.source}
        action={
          act === undefined || place === null ? undefined : (
            <Button variant="secondary" size="sm" onClick={() => act.pass(place)}>
              {CHAT.genui.tryAgain}
            </Button>
          )
        }
      />
    );
  }

  const stage = meta.kind === 'inline' ? (look === 'code' ? 'code' : 'view') : look === 'parts' ? 'view' : look;
  return (
    <div className={styles.block} data-gen-ui="" data-status={meta.status}>
      <StageSwap className={styles.swap} stage={stage} order={STAGE_ORDER[stage] ?? 0}>
        <div className={styles.stage}>
          {body}
          {problem}
        </div>
      </StageSwap>
    </div>
  );
});
