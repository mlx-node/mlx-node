import { TriangleAlert } from 'lucide-react';
import {
  Fragment,
  useId,
  useLayoutEffect,
  useRef,
  useState,
  type FocusEvent,
  type ReactElement,
  type ReactNode,
} from 'react';
import { createPortal } from 'react-dom';

import { CHAT, fill } from '../../../lib/chat-strings';
import type { CompactionReason, ContextParts } from '../../../lib/chat-types';
import { cn } from '../../../lib/cn';
import {
  formatClock,
  formatCount,
  formatDay,
  formatDuration,
  formatNumber,
  formatTokenSize,
} from '../../../lib/format';
import { parseModelDisplay } from '../../../lib/model-display';
import type { SessionUsage } from '../../../lib/session-usage';
import { Button } from '../../arc/button/button';
import { Tooltip } from '../../arc/tooltip/tooltip';
import { CellGrid, type CellSegment, type CellSubRow } from '../cell-grid/cell-grid';
import { KeyValue, type KeyValueItem } from '../key-value/key-value';
import { LiveLabel } from '../live-label/live-label';
import { MotionGate } from '../motion/use-entrance';
import { NumberValue } from '../number-value/number-value';
import { SwapText } from '../swap-text/swap-text';
import { AutoCompactField } from './auto-compact-field';
import styles from './context-window.module.css';

export interface ContextWindowProps {
  /** Tokens in the context now; null while unknown (no head, no grid). */
  used: number | null;
  /** The listed window of the conversation's model; null while unknown (no grid). */
  window: number | null;
  /** The agent's parts: undefined while the first read runs, null when no read gave them. */
  parts: ContextParts | null | undefined;
  /** The newest read failed; while no parts are known the panel says so. */
  failed?: boolean;
  /** The conversation's model id: the grid's accessible name only. */
  model: string;
  /** `used` is an estimate: it and every number derived from it carry `~`. */
  usedApprox: boolean;
  /** Tokens the draft's files would add: hatched cells after the messages when above 0. */
  draft?: number;
  /** A compaction runs now: its phase and the words of what its request does. */
  compaction?: { phase: 'running' | 'stopping'; detail: string | null; reason?: CompactionReason } | null;
  /** The newest finished compaction; its counts and its summary's size are the agent's estimates. */
  lastCompaction?: { ts: number; before?: number; after?: number; summary?: number; reason?: CompactionReason } | null;
  usage: SessionUsage;
  compact: {
    /** Why Compact now is off: its tooltip and description. Null when it may run. */
    off: string | null;
    /** A manual compaction runs: the button is off and the status line describes it. */
    busy?: boolean;
    onCompact: () => void;
  };
  /** The saved auto-compact limit (null: Auto); absent while it is not known, or on a computer without the setting. */
  autoCompact?: { model: string; tokens: number | null; onChange: (tokens: number | null) => void };
}

type Status =
  | { kind: 'compacting'; active: boolean; detail: string | null; reason?: CompactionReason }
  | { kind: 'warning' | 'plain'; shown: string; said: string; tip?: string };

const COLORS = {
  system: 'var(--model-7)',
  tools: 'var(--model-4)',
  files: 'var(--model-2)',
  summary: 'var(--model-6)',
  messages: 'var(--model-1)',
  used: 'var(--info)',
  free: 'var(--border)',
} as const;

/** The ring's rule: `<1%` above 0 and under 1%, else rounded. */
function shareText(fraction: number): string {
  return fraction > 0 && fraction < 0.01
    ? CHAT.contextUnderOne
    : fill(CHAT.contextPercent, { n: Math.round(fraction * 100) });
}

function approxShown(text: string, approx: boolean): string {
  return approx ? fill(CHAT.history.contextApprox, { n: text }) : text;
}

function approxSaid(text: string, approx: boolean): string {
  return approx ? fill(CHAT.history.contextApproxSaid, { n: text }) : text;
}

/** `template` with every `{name}` replaced by its node; a name with no node stays as written. */
function fillNodes(template: string, values: Readonly<Record<string, ReactNode>>): ReactNode[] {
  const out: ReactNode[] = [];
  let i = 0;
  while (i < template.length) {
    const open = template.indexOf('{', i);
    const close = open === -1 ? -1 : template.indexOf('}', open + 1);
    if (open === -1 || close === -1) break;
    if (open > i) out.push(template.slice(i, open));
    const name = template.slice(open + 1, close);
    out.push(
      <Fragment key={`${name}@${String(open)}`}>
        {name in values ? values[name] : template.slice(open, close + 1)}
      </Fragment>,
    );
    i = close + 1;
  }
  if (i < template.length) out.push(template.slice(i));
  return out;
}

/** `values` scaled to sum to `total`, whole numbers by largest remainder; all zero when they sum to none. */
function scaleTo(values: readonly number[], total: number): number[] {
  const sum = values.reduce((a, b) => a + b, 0);
  if (sum <= 0 || total <= 0) return values.map(() => 0);
  const exact = values.map((value) => (value * total) / sum);
  const out = exact.map(Math.floor);
  let left = total - out.reduce((a, b) => a + b, 0);
  const order = exact
    .map((value, index) => ({ index, rest: value - Math.floor(value) }))
    .sort((a, b) => b.rest - a.rest);
  for (const { index } of order) {
    if (left <= 0) break;
    out[index] = (out[index] ?? 0) + 1;
    left -= 1;
  }
  return out;
}

interface Split {
  system: number;
  tools: number;
  files: number;
  summary: number;
  messages: number;
}

/**
 * System, tools, files and the summary keep their estimates; messages are the rest of `used`. Above `used`, the four
 * scale down to it.
 */
function splitOf(parts: ContextParts, used: number): Split {
  const total = Math.max(0, used);
  const files = parts.files === null ? 0 : parts.files.rules + parts.files.skills + parts.files.mcp;
  const fixed = [parts.systemTokens, parts.toolTokens, files, parts.summaryTokens ?? 0].map((n) => Math.max(0, n));
  const sum = fixed.reduce((a, b) => a + b, 0);
  const [system = 0, tools = 0, filesShown = 0, summary = 0] = sum <= total ? fixed : scaleTo(fixed, total);
  return { system, tools, files: filesShown, summary, messages: Math.max(0, total - sum) };
}

/** The parts are the engine's sizes and sum to `used`: no part is scaled and none carries `~`. */
function exactOf(parts: ContextParts, used: number): boolean {
  if (!parts.exact || parts.files === null || parts.kinds === null) return false;
  const { files, kinds } = parts;
  const sum =
    parts.systemTokens +
    parts.toolTokens +
    files.rules +
    files.skills +
    files.mcp +
    (parts.summaryTokens ?? 0) +
    Object.values(kinds).reduce((a, b) => a + b, 0);
  return sum === used;
}

function filesRows(parts: ContextParts, value: number, approx: boolean): CellSubRow[] {
  if (parts.files === null) return [];
  const { rules, skills, mcp } = parts.files;
  const [r = 0, s = 0, m = 0] = scaleTo([rules, skills, mcp], value);
  return [
    { key: 'rules', label: CHAT.history.partRules, value: r, approx },
    { key: 'skills', label: CHAT.history.partSkills, value: s, approx },
    { key: 'mcp', label: CHAT.history.partMcp, value: m, approx },
  ];
}

/** The sizes of each kind scaled into the messages part, largest first. */
function messageRows(parts: ContextParts, value: number, approx: boolean): CellSubRow[] {
  const { kinds, counts } = parts;
  if (kinds === null || counts === null) return [];
  const rows = [
    { key: 'user', label: CHAT.history.partUser, raw: kinds.user },
    { key: 'attachments', label: CHAT.history.partAttachments, raw: kinds.attachments },
    { key: 'pictures', label: fill(CHAT.history.partPictures, { n: counts.pictures }), raw: kinds.pictures },
    { key: 'replies', label: CHAT.history.partReplies, raw: kinds.replies },
    { key: 'thinking', label: CHAT.history.partThinking, raw: kinds.thinking },
    { key: 'toolCalls', label: fill(CHAT.history.partToolCalls, { n: counts.toolCalls }), raw: kinds.toolCalls },
    {
      key: 'toolResults',
      label: fill(CHAT.history.partToolResults, { n: counts.toolResults }),
      raw: kinds.toolResults,
    },
    { key: 'background', label: CHAT.history.partBackground, raw: kinds.background },
  ];
  const scaled = scaleTo(
    rows.map((row) => row.raw),
    value,
  );
  const split = parts.bytesSplit === true;
  return rows
    .map((row, index) => ({
      key: row.key,
      label: row.label,
      value: scaled[index] ?? 0,
      approx: approx || (split && (row.key === 'user' || row.key === 'attachments')),
    }))
    .sort((a, b) => b.value - a.value);
}

function sameDay(a: number, b: number): boolean {
  const x = new Date(a);
  const y = new Date(b);
  return x.getFullYear() === y.getFullYear() && x.getMonth() === y.getMonth() && x.getDate() === y.getDate();
}

/** The counts show only when `after` is at least 1% below `before`, the thread mark's rule; the summary's size when told. */
function lastLine(last: { ts: number; before?: number; after?: number; summary?: number; reason?: CompactionReason }): {
  shown: string;
  said: string;
  tip?: string;
} {
  let line = lastCounts(last);
  const modelSwitch = last.reason === 'model-switch';
  if (modelSwitch) {
    line = {
      shown: fill(CHAT.history.contextLastModelSwitch, { line: line.shown }),
      said: fill(CHAT.history.contextLastModelSwitch, { line: line.said }),
    };
  }
  if (last.summary !== undefined) {
    const n = formatTokenSize(last.summary);
    line = {
      shown: fill(CHAT.history.contextLastSummary, { line: line.shown, n: approxShown(n, true) }),
      said: fill(CHAT.history.contextLastSummary, { line: line.said, n: approxSaid(n, true) }),
    };
  }
  return modelSwitch ? { ...line, tip: CHAT.compactingModelSwitchHelp } : line;
}

function lastCounts(last: { ts: number; before?: number; after?: number }): { shown: string; said: string } {
  const time = formatClock(last.ts);
  const day = formatDay(last.ts);
  const today = sameDay(last.ts, Date.now());
  const { before, after } = last;
  if (before === undefined || after === undefined || after * 100 > before * 99) {
    const text = today
      ? fill(CHAT.history.contextLastAtBare, { time })
      : fill(CHAT.history.contextLastOnBare, { day, time });
    return { shown: text, said: text };
  }
  const template = today ? CHAT.history.contextLastAt : CHAT.history.contextLastOn;
  const b = formatTokenSize(before);
  const a = formatTokenSize(after);
  return {
    shown: fill(template, { time, day, before: approxShown(b, true), after: approxShown(a, true) }),
    said: fill(template, { time, day, before: approxSaid(b, true), after: approxSaid(a, true) }),
  };
}

/** First match wins: compacting, past the line, within one grid row of it, the last compaction. */
function statusOf(props: ContextWindowProps, threshold: number | null): Status | null {
  const compaction = props.compaction ?? null;
  if (compaction !== null) {
    return {
      kind: 'compacting',
      active: compaction.phase === 'running',
      detail: compaction.detail,
      ...(compaction.reason === undefined ? {} : { reason: compaction.reason }),
    };
  }
  const { used, window } = props;
  if (threshold !== null && threshold > 0 && used !== null && window !== null && window > 0) {
    const left = (window * threshold) / 100 - used;
    if (left <= 0) {
      const text = fill(CHAT.history.contextPast, { n: threshold });
      return { kind: 'warning', shown: text, said: text };
    }
    if (left <= window / 10) {
      const n = formatTokenSize(left);
      return {
        kind: 'warning',
        shown: fill(CHAT.history.contextNear, { n: approxShown(n, props.usedApprox) }),
        said: fill(CHAT.history.contextNear, { n: approxSaid(n, props.usedApprox) }),
      };
    }
  }
  const last = props.lastCompaction ?? null;
  if (last !== null) return { kind: 'plain', ...lastLine(last) };
  return null;
}

/** Not a live region: the page announces a compaction's start and end itself. */
function StatusLine({ status, id }: { status: Status; id: string }): ReactElement {
  if (status.kind === 'compacting') {
    const modelSwitch = status.reason === 'model-switch';
    const label = (
      <LiveLabel active={status.active} className={styles.busyLabel}>
        {modelSwitch ? CHAT.compactingModelSwitch : CHAT.compacting}
      </LiveLabel>
    );
    const line = (
      <p id={modelSwitch ? undefined : id} className={styles.status}>
        <span>
          {status.detail === null
            ? label
            : fillNodes(CHAT.history.contextBusy, { label, detail: <SwapText text={status.detail} /> })}
        </span>
      </p>
    );
    if (!modelSwitch) return line;
    return (
      <div id={id} className={styles.statusStack}>
        {line}
        <p className={styles.note}>{CHAT.compactingModelSwitchHelp}</p>
      </div>
    );
  }
  const text = (
    <>
      <span aria-hidden="true">
        <SwapText text={status.shown} />
      </span>
      <span className={styles.srOnly}>{status.said}</span>
    </>
  );
  return (
    <p id={id} className={styles.status}>
      {status.kind === 'warning' ? <TriangleAlert size={14} strokeWidth={1.75} aria-hidden="true" /> : null}
      {status.kind === 'plain' && status.tip !== undefined ? (
        <Tooltip content={status.tip}>
          <span className={styles.tip} tabIndex={0}>
            {text}
          </span>
        </Tooltip>
      ) : (
        text
      )}
    </p>
  );
}

function usageItems(usage: SessionUsage): KeyValueItem[] {
  const read =
    usage.readTokens === null
      ? null
      : usage.cachedTokens !== null && usage.cachedTokens > 0
        ? fill(CHAT.history.usageReadValue, {
            n: formatCount(usage.readTokens),
            cached: formatCount(usage.cachedTokens),
          })
        : fill(CHAT.history.usageTokens, { n: formatCount(usage.readTokens) });
  return [
    { key: 'turns', label: CHAT.history.usageTurns, value: formatNumber(usage.turns), numeric: true },
    {
      key: 'calls',
      label: CHAT.history.usageCalls,
      value: usage.modelCalls === null ? null : formatNumber(usage.modelCalls),
      numeric: true,
    },
    { key: 'read', label: CHAT.history.usageRead, value: read, numeric: true },
    {
      key: 'written',
      label: CHAT.history.usageWritten,
      value:
        usage.writtenTokens === null ? null : fill(CHAT.history.usageTokens, { n: formatCount(usage.writtenTokens) }),
      numeric: true,
    },
    {
      key: 'time',
      label: CHAT.history.usageTime,
      value: usage.elapsedMs === null ? null : formatDuration(usage.elapsedMs),
      numeric: true,
    },
  ];
}

/**
 * The context window: how full it is (head), what fills it (a 200-cell grid with its legend beside), where the agent
 * compacts by itself, one status line, Compact now, the auto-compact limit, and the conversation's totals. Only data
 * the app reads gets a cell; every estimate carries `~`, read aloud as "about". Compact now and the limit follow the
 * grid in the DOM, so the legend rows come first in tab order, and the grid areas place them above it.
 */
export function ContextWindow(props: ContextWindowProps): ReactElement {
  const statusId = useId();
  const reasonId = useId();
  const [slot, setSlot] = useState<HTMLDivElement | null>(null);
  const action = useRef<HTMLDivElement | null>(null);
  const actionFocused = useRef(false);

  const { used, window, usedApprox } = props;
  const known = props.parts ?? null;
  const threshold = known?.autoCompactPercent ?? null;
  const gridShown = used !== null && window !== null && window > 0;
  const status = statusOf(props, threshold);

  const busy = props.compact.busy === true;
  const describedByStatus = busy && status?.kind === 'compacting';
  const tip = describedByStatus ? null : props.compact.off;
  const off = busy || props.compact.off !== null;
  const tipShown = tip !== null;

  // Adding or removing the tooltip remounts the button; keep the focus it had.
  useLayoutEffect(() => {
    if (!actionFocused.current) return;
    const button = action.current?.querySelector('button') ?? null;
    const active = document.activeElement;
    if (button !== null && active !== button && (active === null || active === document.body)) {
      button.focus({ preventScroll: true });
    }
  }, [tipShown]);

  let head: ReactElement | null = null;
  if (used !== null) {
    const usedText = formatTokenSize(used);
    const usedNode = <NumberValue text={usedText} countUp={false} />;
    const usedShown = usedApprox ? fillNodes(CHAT.history.contextApprox, { n: usedNode }) : usedNode;
    const usedSaid = approxSaid(usedText, usedApprox);
    let shown: ReactNode[];
    let said: string;
    if (window !== null && window > 0) {
      const percent = shareText(Math.max(0, used) / window);
      const windowText = formatTokenSize(window);
      shown = fillNodes(CHAT.history.contextHead, {
        used: usedShown,
        window: windowText,
        percent: <NumberValue text={percent} countUp={false} />,
      });
      said = fill(CHAT.history.contextHead, { used: usedSaid, window: windowText, percent });
    } else {
      shown = fillNodes(CHAT.history.usageTokens, { n: usedShown });
      said = fill(CHAT.history.usageTokens, { n: usedSaid });
    }
    head = (
      <p className={styles.head}>
        <span aria-hidden="true">{shown}</span>
        <span className={styles.srOnly}>{said}</span>
      </p>
    );
  }

  const statusLine = status === null ? null : <StatusLine status={status} id={statusId} />;
  const partsNote = props.failed === true ? CHAT.history.contextFailed : CHAT.history.contextCold;

  let body: ReactElement | null = null;
  if (gridShown) {
    const draft = props.draft !== undefined && props.draft > 0 ? Math.round(props.draft) : 0;
    const segments: CellSegment[] = [];
    if (known !== null) {
      const split = splitOf(known, used);
      const approx = usedApprox || !exactOf(known, used);
      segments.push(
        { key: 'system', label: CHAT.history.partSystem, value: split.system, color: COLORS.system, approx },
        {
          key: 'tools',
          label: fill(CHAT.history.partTools, { n: known.toolCount }),
          value: split.tools,
          color: COLORS.tools,
          approx,
        },
      );
      if (split.files > 0) {
        segments.push({
          key: 'files',
          label: CHAT.history.partFiles,
          value: split.files,
          color: COLORS.files,
          approx,
          rows: filesRows(known, split.files, approx),
        });
      }
      if (known.summaryTokens !== null) {
        segments.push({
          key: 'summary',
          label: CHAT.history.partSummary,
          value: split.summary,
          color: COLORS.summary,
          approx,
        });
      }
      segments.push({
        key: 'messages',
        label: CHAT.history.partMessages,
        value: split.messages,
        color: COLORS.messages,
        approx,
        rows: messageRows(known, split.messages, approx),
      });
    } else {
      segments.push({
        key: 'used',
        label: CHAT.history.partInUse,
        value: Math.max(0, used),
        color: COLORS.used,
        approx: usedApprox,
      });
    }
    if (draft > 0) {
      segments.push({
        key: 'draft',
        label: CHAT.history.partDraft,
        value: draft,
        color: COLORS.messages,
        pattern: 'hatch',
        approx: true,
      });
    }
    const unmarked = threshold !== null && (threshold <= 0 || threshold >= 100);
    const auto =
      threshold === null
        ? null
        : unmarked
          ? fill(CHAT.history.contextAuto, { n: threshold })
          : fill(CHAT.history.contextAutoPast, {
              n: threshold,
              x: formatTokenSize(Math.round((window * (100 - threshold)) / 100)),
            });
    const coldNote = known === null && props.parts === null ? partsNote : null;
    const hasNote = unmarked || statusLine !== null || coldNote !== null;
    body = (
      <div className={styles.body} aria-busy={props.parts === undefined || undefined}>
        <MotionGate open={false}>
          <CellGrid
            label={fill(CHAT.history.contextGrid, { model: parseModelDisplay(props.model).name })}
            capacity={window}
            segments={segments}
            threshold={
              threshold === null || auto === null ? undefined : { value: (window * threshold) / 100, label: auto }
            }
            unit={{ one: CHAT.history.contextUnitOne, other: CHAT.history.contextUnitOther }}
            freeLabel={draft > 0 ? CHAT.history.partFreeDraft : CHAT.history.partFree}
            freeApprox={usedApprox || draft > 0}
            freeColor={COLORS.free}
            formatValue={formatTokenSize}
            formatCell={formatTokenSize}
            formatShare={shareText}
            legend="beside"
            caption="tooltip"
            thresholdKey="legend"
            busy={(props.compaction ?? null) !== null && known !== null ? ['messages', 'summary'] : undefined}
            legendNote={
              hasNote ? (
                <>
                  {unmarked ? <p className={styles.note}>{auto}</p> : null}
                  {statusLine !== null ? <div ref={setSlot} className={styles.slot} /> : null}
                  {coldNote !== null ? <p className={styles.note}>{coldNote}</p> : null}
                </>
              ) : null
            }
          />
        </MotionGate>
        {slot !== null && statusLine !== null ? createPortal(statusLine, slot) : null}
      </div>
    );
  } else {
    body = (
      <div className={cn(styles.body, styles.notes)}>
        {statusLine}
        <p className={styles.note}>{used === null ? partsNote : CHAT.history.contextNoWindow}</p>
      </div>
    );
  }

  const button = (
    <Button
      variant="secondary"
      size="sm"
      className={styles.compact}
      aria-disabled={off || undefined}
      aria-describedby={describedByStatus ? statusId : tip !== null ? reasonId : undefined}
      onClick={() => {
        if (!off) props.compact.onCompact();
      }}
    >
      {CHAT.history.compact}
    </Button>
  );

  return (
    <div className={styles.root}>
      {head}
      {body}
      <div
        ref={action}
        className={styles.action}
        onFocus={() => {
          actionFocused.current = true;
        }}
        onBlur={(event: FocusEvent<HTMLDivElement>) => {
          if (event.relatedTarget !== null) actionFocused.current = false;
        }}
      >
        {/* Radix adds the open tooltip's id to aria-describedby; its text is aria-hidden so the span below is read once. */}
        {tip !== null ? (
          <Tooltip content={<span aria-hidden="true">{tip}</span>} side="bottom">
            {button}
          </Tooltip>
        ) : (
          button
        )}
        {tip !== null ? (
          <span id={reasonId} hidden>
            {tip}
          </span>
        ) : null}
      </div>
      {props.autoCompact !== undefined && window !== null && window > 0 ? (
        <div className={styles.limit}>
          <AutoCompactField
            model={props.autoCompact.model}
            tokens={props.autoCompact.tokens}
            window={window}
            used={used}
            waits={known?.nextCompactPercent !== undefined}
            onChange={props.autoCompact.onChange}
          />
        </div>
      ) : null}
      <section className={styles.usage}>
        <h2 className={styles.title}>{CHAT.history.usage}</h2>
        <KeyValue items={usageItems(props.usage)} ariaLabel={CHAT.history.usage} className={styles.kv} />
      </section>
    </div>
  );
}
