import { ChevronDown, CircleX } from 'lucide-react';
import { AnimatePresence, motion } from 'motion/react';
import { type CSSProperties, type ReactElement, type Ref, useState } from 'react';

import { ModelLogo } from '../../components/arc-x/model-badge/model-logos';
import { useStaticMotion } from '../../components/arc-x/motion/use-static-motion';
import { NumberValue } from '../../components/arc-x/number-value/number-value';
import { Meter } from '../../components/arc-x/split-bar/split-bar';
import { WaitLine } from '../../components/arc-x/wait-line/wait-line';
import { Button } from '../../components/arc/button/button';
import { motionTokens } from '../../components/arc/motion-tokens';
import { WaitClock } from '../../components/wait-clock';
import { formatClock, formatCount, formatDurationParts, formatPercent, NO_VALUE } from '../../lib/format';
import { parseModelDisplay } from '../../lib/model-display';
import type { SystemOneMode } from '../../lib/system-one';
import styles from './system-one.module.css';

export interface RunStripFailure {
  seq: number;
  title: string;
  text: string;
}

export interface FieldConfidence {
  name: string;
  color: string;
  confidence: number;
}

export interface RunStripProps {
  /** The head: the status box that decides whether a failure also needs a toast. */
  headRef: Ref<HTMLDivElement>;
  mode: SystemOneMode;
  /** The model of the shown run, or of the run in flight, or the picked one. */
  modelId: string | null;
  modelName: string;
  /** A run of this mode is in flight. */
  running: boolean;
  /** The words of the running face. */
  runningText: string;
  runningOrb: 'load' | 'think';
  runningSince: number | null;
  failure: RunStripFailure | null;
  /** The shown run, or null before one. */
  done: { elapsedMs: number | null; at: number | null } | null;
  routing: { autoCount: number; reviewCount: number; missingCount: number; totalCount: number } | null;
  tokens: { input: number | null; output: number | null; image: number | null } | null;
  meanConfidence: number | null;
  truncated: boolean;
  fieldConfidence: readonly FieldConfidence[];
}

const INSTANT = { duration: 0 } as const;

function Cell({
  label,
  value,
  unit,
  hint,
  footer,
}: {
  label: string;
  value: string | null;
  unit?: string;
  hint?: string;
  footer?: ReactElement | null;
}): ReactElement {
  return (
    <div className={styles.runCell}>
      <span className={styles.runCellLabel}>{label}</span>
      <span className={styles.runCellValue}>
        <NumberValue text={value ?? NO_VALUE} unit={value === null ? undefined : unit} countUp={false} />
        {value !== null && unit !== undefined ? <span className={styles.runCellUnit}>{unit}</span> : null}
      </span>
      {footer ?? (
        <span className={styles.runCellHint} title={hint}>
          {hint === undefined || hint === '' ? ' ' : hint}
        </span>
      )}
    </div>
  );
}

/** The bottom of the workspace: what the shown run cost and how its answers route, with a breakdown on demand. */
export function RunStrip(props: RunStripProps): ReactElement {
  const staticMotion = useStaticMotion();
  const [detailsOpen, setDetailsOpen] = useState(false);
  const hasRun = props.done !== null;
  const latency = formatDurationParts(props.done?.elapsedMs ?? null);
  const tokenTotal =
    props.tokens === null || (props.tokens.input === null && props.tokens.output === null)
      ? null
      : (props.tokens.input ?? 0) + (props.tokens.output ?? 0);
  const routing = props.routing;
  const rest =
    props.done === null
      ? 'No run yet'
      : [
          props.done.elapsedMs !== null ? `Done in ${latency.value} ${latency.unit}` : 'Done',
          props.done.at !== null ? formatClock(props.done.at) : null,
        ]
          .filter((part): part is string => part !== null)
          .join(' · ');
  const sortedConfidence = [...props.fieldConfidence].sort((a, b) => a.confidence - b.confidence);
  const open = detailsOpen && hasRun;
  const displayModelName = parseModelDisplay(props.modelName).name;

  return (
    <section className={styles.runStrip} aria-label="Run" data-held={props.running ? '' : undefined}>
      <div className={styles.runStripTop}>
        <div ref={props.headRef} className={styles.runHead}>
          <span className={styles.runWho}>
            {props.modelId !== null ? <ModelLogo model={props.modelId} className={styles.runLogo} /> : null}
            <span className={styles.runModel} title={displayModelName}>
              {displayModelName}
            </span>
          </span>
          {/* Three faces in one cell: rest, failed and running. The face of the last run stays under a short run. */}
          <span className={styles.runFaces}>
            {props.failure !== null ? (
              <span
                key={props.failure.seq}
                className={styles.runFailed}
                role={props.running ? undefined : 'alert'}
                aria-hidden={props.running ? true : undefined}
                data-leaving={props.running ? '' : undefined}
                title={props.failure.text}
              >
                <CircleX size={14} strokeWidth={1.75} aria-hidden="true" />
                <span className={styles.runFailedText}>
                  <strong>{props.failure.title}</strong> {props.failure.text}
                </span>
              </span>
            ) : (
              <span
                key={rest}
                className={styles.runRest}
                aria-hidden={props.running ? true : undefined}
                data-leaving={props.running ? '' : undefined}
              >
                {rest}
              </span>
            )}
            {props.running ? (
              <span className={styles.runWait} role="status" aria-live="polite">
                <WaitLine orb={props.runningOrb} text={props.runningText} />
                {props.runningSince !== null ? <WaitClock since={props.runningSince} /> : null}
              </span>
            ) : null}
          </span>
        </div>
        <Button
          type="button"
          variant="ghost"
          size="sm"
          className={styles.runDetailsButton}
          aria-expanded={open}
          disabled={!hasRun}
          onClick={() => setDetailsOpen((prev) => !prev)}
        >
          Details
          <ChevronDown size={13} strokeWidth={1.75} aria-hidden="true" className={styles.runDetailsChevron} />
        </Button>
      </div>

      <div className={styles.runCells}>
        <Cell
          label="Latency"
          value={hasRun && props.done?.elapsedMs != null ? latency.value : null}
          unit={latency.unit}
        />
        <Cell
          label="Routing"
          value={
            routing === null || routing.totalCount === 0
              ? null
              : `${formatCount(routing.autoCount)} / ${formatCount(routing.totalCount)}`
          }
          hint={
            routing === null
              ? undefined
              : [
                  `${formatCount(routing.autoCount)} auto`,
                  `${formatCount(routing.reviewCount)} review`,
                  props.mode === 'extract' ? `${formatCount(routing.missingCount)} missing` : null,
                  props.truncated ? 'truncated' : null,
                ]
                  .filter((part): part is string => part !== null)
                  .join(' · ')
          }
        />
        <Cell
          label="Tokens"
          value={tokenTotal === null ? null : formatCount(tokenTotal)}
          hint={
            props.tokens === null
              ? undefined
              : [
                  props.tokens.input !== null ? `${formatCount(props.tokens.input)} in` : null,
                  props.tokens.output !== null ? `${formatCount(props.tokens.output)} out` : null,
                  props.tokens.image !== null && props.tokens.image > 0
                    ? `${formatCount(props.tokens.image)} img`
                    : null,
                ]
                  .filter((part): part is string => part !== null)
                  .join(' · ')
          }
        />
        <Cell
          label="Confidence"
          value={props.meanConfidence === null ? null : formatPercent(props.meanConfidence)}
          footer={
            <span className={styles.runCellMeter}>
              <Meter
                label="Mean confidence"
                value={(props.meanConfidence ?? 0) * 100}
                max={100}
                unit="%"
                size="thin"
                warnAt={1.01}
                dangerAt={1.01}
              />
            </span>
          }
        />
      </div>

      <AnimatePresence initial={false}>
        {open ? (
          <motion.div
            key="details"
            className={styles.runDetailsClip}
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: 'auto', opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            transition={
              staticMotion
                ? INSTANT
                : { height: motionTokens.spring.smooth, opacity: { duration: motionTokens.duration.fast } }
            }
          >
            <div className={styles.runDetails}>
              <table className={styles.runTokenTable}>
                <caption>Tokens</caption>
                <tbody>
                  <tr>
                    <th scope="row">Input</th>
                    <td>{props.tokens?.input == null ? NO_VALUE : formatCount(props.tokens.input)}</td>
                  </tr>
                  <tr>
                    <th scope="row">Image, in input</th>
                    <td>{props.tokens?.image == null ? NO_VALUE : formatCount(props.tokens.image)}</td>
                  </tr>
                  <tr>
                    <th scope="row">Output</th>
                    <td>{props.tokens?.output == null ? NO_VALUE : formatCount(props.tokens.output)}</td>
                  </tr>
                  <tr data-total="">
                    <th scope="row">Total</th>
                    <td>{tokenTotal === null ? NO_VALUE : formatCount(tokenTotal)}</td>
                  </tr>
                </tbody>
              </table>
              <div className={styles.runConfList}>
                <span className={styles.runConfCaption}>
                  {props.mode === 'decide' ? 'Confidence per question' : 'Confidence per field'}
                </span>
                {sortedConfidence.length === 0 ? (
                  <span className={styles.runCellHint}>No answer has a confidence.</span>
                ) : (
                  sortedConfidence.map((entry) => (
                    <div key={entry.name} className={styles.runConfRow}>
                      <span className={styles.runConfName} title={entry.name}>
                        {entry.name}
                      </span>
                      <span className={styles.runConfTrack} aria-hidden="true">
                        <span
                          className={styles.runConfFill}
                          style={
                            {
                              '--c': entry.color,
                              width: `${String(Math.round(entry.confidence * 100))}%`,
                            } as CSSProperties
                          }
                        />
                      </span>
                      <span className={styles.runConfPct}>{formatPercent(entry.confidence)}</span>
                    </div>
                  ))
                )}
              </div>
            </div>
          </motion.div>
        ) : null}
      </AnimatePresence>
    </section>
  );
}
