import { AlertTriangle } from 'lucide-react';
import type { CSSProperties, ReactElement } from 'react';

import type { ChartPoint } from '../../components/arc-x/chart/types';
import { KeyValue, type KeyValueItem } from '../../components/arc-x/key-value/key-value';
import { RangeBar } from '../../components/arc-x/range-bar/range-bar';
import { TrendChart } from '../../components/arc-x/trend-chart/trend-chart';
import { Badge } from '../../components/arc/badge/badge';
import { EmptyState } from '../../components/arc/empty-state/empty-state';
import { Tooltip } from '../../components/arc/tooltip/tooltip';
import { formatPercent } from '../../lib/format';
import {
  type ClairicForecastAnswer,
  clampUnit,
  type ClefAnswer,
  type DecisionPolicy,
  evaluateClairicAnswerRoute,
  evaluateClefAnswerRoute,
  fieldAccentColor,
  isClefResult,
  isEstimateAnswer,
  isForecastAnswer,
  isListAnswer,
  isPlainObject,
  type SystemOneMode,
} from '../../lib/system-one';
import { RouteChip } from './route-chip';
import styles from './system-one.module.css';

export function friendlyFieldType(rawType: string | undefined): string | undefined {
  if (rawType === undefined) return undefined;
  if (rawType === 'boolean') return 'yes / no';
  if (rawType === 'enum') return 'choice';
  if (rawType === 'datetime') return 'date & time';
  if (rawType === 'compute') return 'calculate';
  if (rawType === 'object') return 'nested';
  return rawType;
}

function formatCellValue(value: unknown): string {
  if (value === null || value === undefined) return 'null';
  if (typeof value === 'string') return value;
  if (typeof value === 'number') return Number.isInteger(value) ? String(value) : value.toFixed(2);
  if (typeof value === 'boolean') return value ? 'true' : 'false';
  return JSON.stringify(value);
}

function toNumeric(value: number | string): number | null {
  if (typeof value === 'number') return Number.isFinite(value) ? value : null;
  const num = Number(value);
  return Number.isFinite(num) ? num : null;
}

function ForecastDisplay({
  fieldName,
  answer,
  spec,
  color,
}: {
  fieldName: string;
  answer: ClairicForecastAnswer;
  spec: Record<string, unknown> | null;
  color: string;
}): ReactElement {
  const unit = typeof spec?.unit === 'string' ? spec.unit : '';
  const interval = typeof spec?.interval === 'string' ? spec.interval : 'step';
  const minVal = typeof spec?.min === 'number' || typeof spec?.min === 'string' ? spec.min : undefined;
  const maxVal = typeof spec?.max === 'number' || typeof spec?.max === 'string' ? spec.max : undefined;

  const chartData: ChartPoint[] = answer.median.map((med, index) => ({
    key: String(index),
    label: `${interval} ${String(index + 1)}`,
    axisLabel: `+${String(index + 1)}`,
    values: {
      median: toNumeric(med),
      p10: toNumeric(answer.p10[index] ?? med),
      p90: toNumeric(answer.p90[index] ?? med),
    },
  }));
  const hasNumericChart = chartData.some((pt) => pt.values.median !== null);

  return (
    <div className={styles.forecastWrap}>
      {hasNumericChart ? (
        <TrendChart
          label={`${fieldName} forecast`}
          unit={unit || interval}
          height={148}
          data={chartData}
          series={[{ key: 'median', label: 'Median', color }]}
          band={{ lowKey: 'p10', highKey: 'p90' }}
          yMin="auto"
          curve="monotone"
        />
      ) : null}
      <div className={styles.flatTableWrap}>
        <table className={styles.flatTable}>
          <thead>
            <tr>
              <th>Step</th>
              {minVal !== undefined ? <th>Min</th> : null}
              <th>Low (P10)</th>
              <th>Expected</th>
              <th>High (P90)</th>
              {maxVal !== undefined ? <th>Max</th> : null}
            </tr>
          </thead>
          <tbody>
            {answer.median.map((med, index) => {
              const step = answer.steps[index];
              return (
                <tr key={index}>
                  <td>{`${interval} +${String(index + 1)}`}</td>
                  {minVal !== undefined ? <td className="text-muted">{formatCellValue(minVal)}</td> : null}
                  <td>{formatCellValue(step?.p10 ?? answer.p10[index])}</td>
                  <td className="font-medium text-foreground">{formatCellValue(step?.median ?? med)}</td>
                  <td>{formatCellValue(step?.p90 ?? answer.p90[index])}</td>
                  {maxVal !== undefined ? <td className="text-muted">{formatCellValue(maxVal)}</td> : null}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}

function ListAnswerDisplay({ items }: { items: readonly unknown[] }): ReactElement {
  if (items.length === 0) {
    return <span className="text-caption text-muted">Empty list</span>;
  }
  const objectRows = items.filter((item): item is Record<string, unknown> => isPlainObject(item));
  if (objectRows.length === items.length) {
    const colSet = new Set<string>();
    for (const row of objectRows) {
      for (const key of Object.keys(row)) colSet.add(key);
    }
    const cols = [...colSet];
    return (
      <div className={styles.flatTableWrap}>
        <table className={styles.flatTable}>
          <thead>
            <tr>
              {cols.map((col) => (
                <th key={col}>{col}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {objectRows.map((row, rowIdx) => (
              <tr key={rowIdx}>
                {cols.map((col) => (
                  <td key={col}>{formatCellValue(row[col])}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    );
  }
  return (
    <div className={styles.chipList}>
      {items.map((item, idx) => (
        <Badge key={idx} size="sm" outline>
          {formatCellValue(item)}
        </Badge>
      ))}
    </div>
  );
}

function asAnswerObject(rawAnswer: unknown): Record<string, unknown> {
  return isPlainObject(rawAnswer) ? rawAnswer : { value: rawAnswer };
}

function isNullAnswer(answer: Record<string, unknown>): boolean {
  return (
    !isForecastAnswer(answer) &&
    !isEstimateAnswer(answer) &&
    !isListAnswer(answer) &&
    (answer.value === null || answer.value === undefined)
  );
}

/** The value of one Clairic answer: forecast, range, list, "Not found", nested fields or a scalar with its unit. */
export function ClairicAnswerValue({
  name,
  answer: rawAnswer,
  spec,
  color,
}: {
  name: string;
  answer: unknown;
  spec: Record<string, unknown> | null;
  color: string;
}): ReactElement {
  const answer = asAnswerObject(rawAnswer);
  const unit = typeof answer.unit === 'string' ? answer.unit : typeof spec?.unit === 'string' ? spec.unit : undefined;
  if (isForecastAnswer(answer)) return <ForecastDisplay fieldName={name} answer={answer} spec={spec} color={color} />;
  if (isEstimateAnswer(answer)) {
    return (
      <RangeBar
        label={name}
        min={typeof spec?.min === 'number' || typeof spec?.min === 'string' ? spec.min : undefined}
        max={typeof spec?.max === 'number' || typeof spec?.max === 'string' ? spec.max : undefined}
        p10={answer.p10}
        median={answer.median}
        p90={answer.p90}
        mean={answer.mean}
        unit={unit}
        pBelow={answer.p_below}
        pAbove={answer.p_above}
        quantiles={answer.quantiles}
        color={color}
      />
    );
  }
  if (isListAnswer(answer)) return <ListAnswerDisplay items={answer.value} />;
  if (isNullAnswer(answer)) {
    return (
      <span className={styles.nullWrap}>
        <span className={styles.nullLabel}>Not found</span>
        {answer.guess !== undefined && answer.guess !== null ? (
          <span className="text-caption text-muted">{`best guess: ${formatCellValue(answer.guess)}`}</span>
        ) : null}
      </span>
    );
  }
  if (isPlainObject(answer.value)) {
    return (
      <KeyValue
        layout="rows"
        ariaLabel={name}
        items={Object.entries(answer.value).map(([k, v]): KeyValueItem => ({
          key: k,
          label: k,
          value: formatCellValue(v),
          mono: typeof v === 'string' && v.length > 0 && !v.includes(' '),
          numeric: typeof v === 'number',
        }))}
      />
    );
  }
  return (
    <span className={styles.scalarValue}>
      {formatCellValue(answer.value)}
      {unit !== undefined && unit !== '' ? <span className={styles.scalarUnit}>{unit}</span> : null}
    </span>
  );
}

/** True when the answer is routed to review under `policy`: the row takes the warning rule. */
export function clairicNeedsReview(rawAnswer: unknown, policy: DecisionPolicy): boolean {
  return evaluateClairicAnswerRoute(rawAnswer, policy).route === 'review';
}

/** The badges right of a Clairic answer: review with its percent, or the plain percent; then invalid, incomplete, missing. */
export function ClairicAnswerBadges({
  answer: rawAnswer,
  policy,
}: {
  answer: unknown;
  policy: DecisionPolicy;
}): ReactElement {
  const answer = asAnswerObject(rawAnswer);
  const routed = evaluateClairicAnswerRoute(rawAnswer, policy);
  const confidence = typeof answer.confidence === 'number' ? answer.confidence : undefined;
  const pNull = typeof answer.p_null === 'number' ? answer.p_null : undefined;
  const isNull = isNullAnswer(answer);
  const shown = isNull ? (pNull ?? confidence) : confidence;
  const showPNull = pNull !== undefined && !isNull && pNull >= 0.05;
  const isInvalid = answer.valid === false;
  const isIncomplete = answer.complete === false;
  const tip =
    shown === undefined
      ? undefined
      : isNull
        ? `${formatPercent(shown)} sure this field is missing from the document`
        : `${formatPercent(shown)} model confidence`;

  return (
    <span className={styles.answerPills}>
      {isInvalid ? (
        <Badge size="sm" tone="danger" icon={<AlertTriangle size={11} aria-hidden="true" />}>
          invalid
        </Badge>
      ) : null}
      {isIncomplete ? (
        <Badge size="sm" tone="warning" icon={<AlertTriangle size={11} aria-hidden="true" />}>
          incomplete
        </Badge>
      ) : null}
      {showPNull ? (
        <Badge size="sm" tone={pNull >= 0.5 ? 'warning' : 'neutral'} outline>
          {`${formatPercent(pNull)} chance missing`}
        </Badge>
      ) : null}
      {routed.route === 'review' && !isInvalid && !isIncomplete ? (
        <Tooltip content={tip ?? routed.label}>
          <span className={styles.badgeWrap}>
            <Badge size="sm" tone="warning">
              {shown === undefined ? routed.label : `${routed.label} ${formatPercent(shown)}`}
            </Badge>
          </span>
        </Tooltip>
      ) : shown !== undefined ? (
        <Tooltip content={tip}>
          <span className={styles.confText}>{formatPercent(shown)}</span>
        </Tooltip>
      ) : null}
    </span>
  );
}

/** The head of a CLEF answer: where it goes, and its value. */
export function ClefAnswerHead({ answer, policy }: { answer: ClefAnswer; policy: DecisionPolicy }): ReactElement {
  const routed = evaluateClefAnswerRoute(answer, policy);
  if (answer.type === 'noul') {
    return (
      <span className={styles.answerPills}>
        <span className={styles.clefValue}>{`Yes ${formatPercent(answer.noul)}`}</span>
        <RouteChip route={routed.route} decide />
      </span>
    );
  }
  return (
    <span className={styles.answerPills}>
      <Badge size="sm" outline>
        {answer.type === 'choice' ? answer.choice : `Rating ${answer.score.toFixed(2)}`}
      </Badge>
      <span className={styles.confText}>{formatPercent(answer.confidence)}</span>
      <RouteChip route={routed.route} decide />
    </span>
  );
}

function ProbBars({
  rows,
  top,
  color,
  cutoff,
}: {
  rows: ReadonlyArray<{ key: string; label: string; prob: number }>;
  top: string | null;
  color: string;
  cutoff: number;
}): ReactElement {
  return (
    <div className={styles.probList}>
      {rows.map((row) => {
        const pct = clampUnit(row.prob) * 100;
        return (
          <div key={row.key} className={styles.probRow} data-top={row.key === top ? '' : undefined}>
            <span className={styles.probLabel} title={row.label}>
              {row.label}
            </span>
            <span className={styles.probTrack} role="img" aria-label={`${row.label}: ${formatPercent(row.prob)}`}>
              <span
                className={styles.probFill}
                style={{ width: `${String(pct)}%`, '--c': color } as CSSProperties}
                aria-hidden="true"
              />
              <span className={styles.probTick} style={{ left: `${String(cutoff)}%` }} aria-hidden="true" />
            </span>
            <span className={styles.probPct}>{formatPercent(row.prob)}</span>
          </div>
        );
      })}
    </div>
  );
}

/** The body of a CLEF answer: one routed track for yes/no, one bar per option or level for choice and rating. */
export function ClefAnswerVisual({
  name,
  answer,
  policy,
  color,
}: {
  name: string;
  answer: ClefAnswer;
  policy: DecisionPolicy;
  color: string;
}): ReactElement {
  const routed = evaluateClefAnswerRoute(answer, policy);
  if (answer.type === 'noul') {
    const noPct = clampUnit(policy.noThreshold) * 100;
    const yesPct = clampUnit(policy.yesThreshold) * 100;
    const pipPct = clampUnit(answer.noul) * 100;
    return (
      <div className={styles.decisionTrackWrap}>
        <div
          className={styles.decisionTrack}
          role="img"
          aria-label={`${name}: Yes ${formatPercent(answer.noul)}, routed as ${routed.label}`}
        >
          <span className={styles.decisionZoneNo} style={{ width: `${String(noPct)}%` }} />
          <span className={styles.decisionZoneReview} style={{ width: `${String(Math.max(0, yesPct - noPct))}%` }} />
          <span className={styles.decisionZoneYes} style={{ width: `${String(Math.max(0, 100 - yesPct))}%` }} />
          <span className={styles.decisionTick} style={{ left: `${String(noPct)}%` }} aria-hidden="true" />
          <span className={styles.decisionTick} style={{ left: `${String(yesPct)}%` }} aria-hidden="true" />
          <span
            className={styles.decisionPip}
            style={{ left: `${String(pipPct)}%` }}
            data-route={routed.route}
            aria-hidden="true"
          />
        </div>
        <div className={styles.decisionAxis} aria-hidden="true">
          <span>{`No ≤ ${String(Math.round(noPct))}%`}</span>
          <span>{`Yes ≥ ${String(Math.round(yesPct))}%`}</span>
        </div>
      </div>
    );
  }
  const cutoff = clampUnit(policy.minConfidence) * 100;
  if (answer.type === 'choice') {
    const rows = Object.entries(answer.probabilities)
      .sort((a, b) => b[1] - a[1])
      .map(([option, prob]) => ({ key: option, label: option, prob }));
    return <ProbBars rows={rows} top={answer.choice} color={color} cutoff={cutoff} />;
  }
  const rows = Object.entries(answer.probabilities).map(([level, prob]) => ({
    key: level,
    label: `${level}: ${answer.legend[level] ?? level}`,
    prob,
  }));
  const topLevel = rows.reduce<{ key: string; prob: number } | null>(
    (best, row) => (best === null || row.prob > best.prob ? row : best),
    null,
  );
  return <ProbBars rows={rows} top={topLevel?.key ?? null} color={color} cutoff={cutoff} />;
}

export interface ResultsViewProps {
  result: Record<string, unknown>;
  /** Request fields, so ranges and forecasts can show their configured min, max, unit and interval. */
  requestFields: Record<string, unknown>;
  mode: SystemOneMode;
  policy: DecisionPolicy;
}

/** A read-only list of one result's answers, as the Batch case drawer shows them. */
export function ResultsView({ result, requestFields, mode, policy }: ResultsViewProps): ReactElement {
  const entries = isPlainObject(result.answers) ? Object.entries(result.answers) : [];
  if (entries.length === 0) {
    return (
      <div className={styles.emptyCenter}>
        <EmptyState title="No answers" description="The model returned no answers for this case." />
      </div>
    );
  }
  const clef = mode === 'decide' && isClefResult(result);
  return (
    <div className={styles.answerList}>
      {entries.map(([name, raw], index) => {
        const color = fieldAccentColor(index);
        const spec = isPlainObject(requestFields[name]) ? requestFields[name] : null;
        const fieldType = clef
          ? (raw as ClefAnswer).type === 'noul'
            ? 'yes / no'
            : (raw as ClefAnswer).type === 'choice'
              ? 'choice'
              : 'rating'
          : friendlyFieldType(typeof spec?.type === 'string' ? spec.type : undefined);
        const review = clef
          ? evaluateClefAnswerRoute(raw as ClefAnswer, policy).route === 'review'
          : clairicNeedsReview(raw, policy);
        return (
          <article key={name} className={styles.readRow} data-review={review ? '' : undefined}>
            <div className={styles.readHead}>
              <span className={styles.rowDot} style={{ background: color }} aria-hidden="true" />
              <span className={styles.rowName}>{name}</span>
              {fieldType !== undefined ? <span className={styles.rowType}>{fieldType}</span> : null}
              <span className={styles.rowEnd}>
                {clef ? (
                  <ClefAnswerHead answer={raw as ClefAnswer} policy={policy} />
                ) : (
                  <ClairicAnswerBadges answer={raw} policy={policy} />
                )}
              </span>
            </div>
            <div className={styles.rowValue}>
              {clef ? (
                <ClefAnswerVisual name={name} answer={raw as ClefAnswer} policy={policy} color={color} />
              ) : (
                <ClairicAnswerValue name={name} answer={raw} spec={spec} color={color} />
              )}
            </div>
          </article>
        );
      })}
    </div>
  );
}
