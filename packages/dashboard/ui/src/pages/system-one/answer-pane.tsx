import { AlertTriangle, BookmarkPlus, Pencil, Plus, Sparkles, Trash2 } from 'lucide-react';
import { AnimatePresence, motion } from 'motion/react';
import { type CSSProperties, type KeyboardEvent, type ReactElement, useEffect, useRef, useState } from 'react';

import { IconButton } from '../../components/arc-x/icon-button/icon-button';
import { useStaticMotion } from '../../components/arc-x/motion/use-static-motion';
import { Placeholder } from '../../components/arc-x/placeholder/placeholder';
import { SwapText } from '../../components/arc-x/swap-text/swap-text';
import { Button } from '../../components/arc/button/button';
import { motionTokens } from '../../components/arc/motion-tokens';
import { NO_VALUE } from '../../lib/format';
import {
  clampUnit,
  type ClefAnswer,
  type ClefQuestionDraft,
  type DecisionPolicy,
  evaluateClefAnswerRoute,
  type FieldDraft,
  type SystemOneMode,
} from '../../lib/system-one';
import { nextQuestionDraft, QuestionEditor } from './clef-builder';
import {
  ClairicAnswerBadges,
  ClairicAnswerValue,
  clairicNeedsReview,
  ClefAnswerHead,
  ClefAnswerVisual,
} from './results-view';
import { FieldEditor, nextFieldDraft } from './schema-builder';
import styles from './system-one.module.css';

/** One line of the merged list: a field or question of the schema, with its answer when the shown run has one. */
export interface AnswerRow {
  /** The link key: the answer name, or `draft:<id>` for a draft with no name yet. */
  key: string;
  name: string;
  /** Index in the drafts; null for an answer the drafts no longer hold. */
  draftIndex: number | null;
  color: string;
  typeLabel: string | undefined;
  description: string;
  warnings: readonly string[];
  /** The answer of the shown run; undefined when it has none for this row. */
  answer: unknown;
  /** The request in flight asks for this row and no answer is shown yet: a loading value. */
  pending: boolean;
  /** The last run failed and asked for this row: the value reads as no value. */
  failed: boolean;
  /** The Clairic request field, so ranges and forecasts show their min, max, unit and interval. */
  spec: Record<string, unknown> | null;
}

/** Value bar widths of the loading rows, so the list does not read as one block. */
const PENDING_WIDTHS = ['46%', '24%', '32%', '58%', '20%'] as const;

const INSTANT = { duration: 0 } as const;

export interface AnswerListProps {
  mode: SystemOneMode;
  rows: readonly AnswerRow[];
  fields: readonly FieldDraft[];
  clefQuestions: readonly ClefQuestionDraft[];
  fieldWarnings: Readonly<Record<string, string[]>>;
  clefWarnings: Readonly<Record<string, string[]>>;
  onFieldsChange: (next: FieldDraft[]) => void;
  onClefQuestionsChange: (next: ClefQuestionDraft[]) => void;
  disabled: boolean;
  policy: DecisionPolicy;
  /** A run of this mode is in flight over the answers of the run before: they dim. */
  held: boolean;
  /** Changes when a new result lands: its values rise in, staggered. */
  landKey: string;
  activeKey: string | null;
  selectedKey: string | null;
  onHoverKey: (key: string | null) => void;
  onSelectKey: (key: string | null) => void;
  /** Increments to open the first row with validation warnings. */
  focusInvalidNonce: number;
  onAutoDetect: () => void;
  canAutoDetect: boolean;
  autoDetecting: boolean;
  onSaveSpec: () => void;
}

/** The schema and the answers as one list: a row opens its editor before a run and links to its source after one. */
export function AnswerList(props: AnswerListProps): ReactElement {
  const { mode, rows, disabled } = props;
  const staticMotion = useStaticMotion();
  const [expandedId, setExpandedId] = useState<string | null>(null);
  const [mountLandKey] = useState(props.landKey);
  const lastNonce = useRef(0);
  const drafts: ReadonlyArray<{ id: string }> = mode === 'decide' ? props.clefQuestions : props.fields;
  const warningsOf = mode === 'decide' ? props.clefWarnings : props.fieldWarnings;

  useEffect(() => {
    if (props.focusInvalidNonce <= 0 || props.focusInvalidNonce === lastNonce.current) return;
    lastNonce.current = props.focusInvalidNonce;
    const firstInvalid = drafts.find((draft) => (warningsOf[draft.id]?.length ?? 0) > 0);
    if (firstInvalid !== undefined) setExpandedId(firstInvalid.id);
  }, [props.focusInvalidNonce, drafts, warningsOf]);

  const addDraft = (): void => {
    if (mode === 'decide') {
      const created = nextQuestionDraft(props.clefQuestions);
      props.onClefQuestionsChange([...props.clefQuestions, created]);
      setExpandedId(created.id);
    } else {
      const created = nextFieldDraft(props.fields);
      props.onFieldsChange([...props.fields, created]);
      setExpandedId(created.id);
    }
  };

  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>): void => {
    if (event.key === 'Escape' && props.selectedKey !== null) {
      event.stopPropagation();
      props.onSelectKey(null);
    }
  };

  const canSave = drafts.length > 0 && drafts.every((draft) => (warningsOf[draft.id]?.length ?? 0) === 0);
  const addLabel = mode === 'decide' ? 'Add question' : 'Add field';
  const addButton = (
    <Button type="button" variant="ghost" size="sm" disabled={disabled} onClick={addDraft}>
      <Plus size={14} strokeWidth={1.75} aria-hidden="true" />
      {addLabel}
    </Button>
  );
  const detectButton =
    mode === 'extract' ? (
      <Button
        type="button"
        variant="ghost"
        size="sm"
        loading={props.autoDetecting}
        disabled={disabled || !props.canAutoDetect}
        onClick={props.onAutoDetect}
      >
        <Sparkles size={13} strokeWidth={1.75} aria-hidden="true" />
        Auto-detect
      </Button>
    ) : null;

  if (rows.length === 0) {
    return (
      <div className={styles.listEmpty}>
        <p className={styles.listEmptyTitle}>{mode === 'decide' ? 'No questions yet' : 'No fields yet'}</p>
        <p className={styles.listEmptyText}>
          {mode === 'decide'
            ? 'Add a yes/no, choice or rating question.'
            : 'Run with no fields and the model picks them.'}
        </p>
        <div className={styles.listEmptyActions}>
          {detectButton}
          {addButton}
        </div>
      </div>
    );
  }

  return (
    <div className={styles.listWrap}>
      <div
        className={styles.answerList}
        role="list"
        aria-label={mode === 'decide' ? 'Questions' : 'Fields'}
        aria-busy={rows.some((row) => row.pending) ? 'true' : undefined}
        data-held={props.held ? '' : undefined}
        onKeyDown={onKeyDown}
      >
        {rows.map((row, position) => {
          const draftId = row.draftIndex === null ? null : (drafts[row.draftIndex]?.id ?? null);
          const open = draftId !== null && expandedId === draftId;
          const hasAnswer = row.answer !== undefined;
          const selected = hasAnswer && props.selectedKey === row.key;
          const active = hasAnswer && props.activeKey === row.key;
          const clef = mode === 'decide' && hasAnswer ? (row.answer as ClefAnswer) : null;
          const review = !hasAnswer
            ? false
            : clef !== null
              ? evaluateClefAnswerRoute(clef, props.policy).route === 'review'
              : clairicNeedsReview(row.answer, props.policy);
          const landing = hasAnswer && props.landKey !== mountLandKey;
          const toggleEditor = (): void => {
            if (draftId !== null) setExpandedId(open ? null : draftId);
          };

          return (
            <div
              key={draftId !== null ? `draft:${draftId}` : `answer:${row.key}`}
              role="listitem"
              className={styles.row}
              style={{ '--c': row.color } as CSSProperties}
              data-link-from={row.key}
              data-review={review ? '' : undefined}
              data-active={active ? '' : undefined}
              data-selected={selected ? '' : undefined}
              data-open={open ? '' : undefined}
              onPointerEnter={hasAnswer ? () => props.onHoverKey(row.key) : undefined}
              onPointerLeave={hasAnswer ? () => props.onHoverKey(null) : undefined}
              onClick={hasAnswer ? () => props.onSelectKey(row.key) : undefined}
            >
              <div className={styles.rowHead}>
                <button
                  type="button"
                  className={styles.rowMain}
                  aria-expanded={hasAnswer ? undefined : draftId !== null ? open : undefined}
                  aria-pressed={hasAnswer ? selected : undefined}
                  onFocus={hasAnswer ? () => props.onSelectKey(row.key) : undefined}
                  onClick={(event) => {
                    event.stopPropagation();
                    if (hasAnswer) props.onSelectKey(row.key);
                    else toggleEditor();
                  }}
                >
                  <span className={styles.rowDot} aria-hidden="true" />
                  <span className={row.name === '' ? styles.rowNameEmpty : styles.rowName}>
                    {row.name === '' ? 'untitled' : row.name}
                  </span>
                  {row.typeLabel !== undefined ? <span className={styles.rowType}>{row.typeLabel}</span> : null}
                  {!hasAnswer && row.description !== '' ? (
                    <span className={styles.rowDesc} title={row.description}>
                      {row.description}
                    </span>
                  ) : null}
                  {row.warnings.length > 0 ? (
                    <AlertTriangle
                      size={13}
                      strokeWidth={1.75}
                      className={styles.rowWarnIcon}
                      aria-label={row.warnings[0]}
                    />
                  ) : null}
                </button>
                <span className={styles.rowEnd}>
                  {clef !== null ? (
                    <ClefAnswerHead answer={clef} policy={props.policy} />
                  ) : hasAnswer ? (
                    <ClairicAnswerBadges answer={row.answer} policy={props.policy} />
                  ) : row.pending ? (
                    <Placeholder width="4ch" />
                  ) : null}
                </span>
                {draftId !== null ? (
                  <span className={styles.rowAction} data-shown={open ? '' : undefined}>
                    {hasAnswer ? (
                      <IconButton
                        label={`Edit ${row.name === '' ? 'untitled' : row.name}`}
                        icon={<Pencil size={13} strokeWidth={1.75} aria-hidden="true" />}
                        aria-expanded={open}
                        onClick={(event) => {
                          event.stopPropagation();
                          toggleEditor();
                        }}
                      />
                    ) : (
                      <IconButton
                        label={`Remove ${row.name === '' ? 'untitled' : row.name}`}
                        icon={<Trash2 size={13} strokeWidth={1.75} aria-hidden="true" />}
                        disabled={disabled}
                        onClick={(event) => {
                          event.stopPropagation();
                          if (open) setExpandedId(null);
                          if (mode === 'decide') {
                            props.onClefQuestionsChange(props.clefQuestions.filter((q) => q.id !== draftId));
                          } else {
                            props.onFieldsChange(props.fields.filter((f) => f.id !== draftId));
                          }
                        }}
                      />
                    )}
                  </span>
                ) : null}
              </div>

              {hasAnswer ? (
                <div
                  key={props.landKey}
                  className={styles.rowValue}
                  data-land={landing ? '' : undefined}
                  style={{ '--i': Math.min(position, 8) } as CSSProperties}
                >
                  {clef !== null ? (
                    <ClefAnswerVisual name={row.name} answer={clef} policy={props.policy} color={row.color} />
                  ) : (
                    <ClairicAnswerValue name={row.name} answer={row.answer} spec={row.spec} color={row.color} />
                  )}
                </div>
              ) : row.pending ? (
                <div className={styles.rowValue}>
                  <Placeholder width={PENDING_WIDTHS[position % PENDING_WIDTHS.length]} />
                </div>
              ) : row.failed ? (
                <div className={styles.rowValue}>
                  <span className={styles.answerNoValue}>{NO_VALUE}</span>
                </div>
              ) : null}

              <AnimatePresence initial={false}>
                {open && row.draftIndex !== null ? (
                  <motion.div
                    key="editor"
                    className={styles.editorClip}
                    initial={{ height: 0, opacity: 0 }}
                    animate={{ height: 'auto', opacity: 1 }}
                    exit={{ height: 0, opacity: 0 }}
                    transition={
                      staticMotion
                        ? INSTANT
                        : { height: motionTokens.spring.smooth, opacity: { duration: motionTokens.duration.fast } }
                    }
                    onClick={(event) => event.stopPropagation()}
                  >
                    {mode === 'decide' ? (
                      <QuestionEditor
                        questions={props.clefQuestions}
                        index={row.draftIndex}
                        warnings={row.warnings}
                        disabled={disabled}
                        onChange={props.onClefQuestionsChange}
                        onClose={() => setExpandedId(null)}
                      />
                    ) : (
                      <FieldEditor
                        fields={props.fields}
                        index={row.draftIndex}
                        warnings={row.warnings}
                        disabled={disabled}
                        onChange={props.onFieldsChange}
                        onClose={() => setExpandedId(null)}
                      />
                    )}
                  </motion.div>
                ) : null}
              </AnimatePresence>
            </div>
          );
        })}
      </div>

      <div className={styles.listFooter}>
        {addButton}
        {detectButton}
        <Button type="button" variant="ghost" size="sm" disabled={disabled || !canSave} onClick={props.onSaveSpec}>
          <BookmarkPlus size={13} strokeWidth={1.75} aria-hidden="true" />
          Save
        </Button>
      </div>
    </div>
  );
}

function rangeFillStyle(value: number, min: number, max: number): CSSProperties {
  const span = max - min;
  const pct = span > 0 ? Math.max(0, Math.min(100, ((value - min) / span) * 100)) : 0;
  return { '--range-pct': `${String(pct)}%` } as CSSProperties;
}

function PolicySlider(props: {
  label: string;
  sign: '≤' | '≥';
  value: number;
  min: number;
  max: number;
  step: number;
  ariaLabel: string;
  onChange: (pct: number) => void;
}): ReactElement {
  return (
    <label className={styles.policySlider}>
      <span className={styles.policySliderHead}>
        <span>{props.label}</span>
        <span className={styles.policySliderVal}>{`${props.sign} ${String(props.value)}%`}</span>
      </span>
      <input
        type="range"
        className={styles.policyRange}
        min={props.min}
        max={props.max}
        step={props.step}
        value={props.value}
        style={rangeFillStyle(props.value, props.min, props.max)}
        aria-label={props.ariaLabel}
        onChange={(event) => props.onChange(Number(event.target.value))}
      />
    </label>
  );
}

export interface PolicyRowProps {
  mode: SystemOneMode;
  policy: DecisionPolicy;
  onPolicyChange: (next: DecisionPolicy) => void;
  /** Decide: a yes/no question is in the list, so the Auto-No and Auto-Yes cutoffs apply. */
  yesNo: boolean;
  /** Decide: a choice or rating question is in the list, so the auto-route cutoff applies. */
  choice: boolean;
  /** Routing counts of the shown run; null before one. */
  counts: { autoCount: number; reviewCount: number; missingCount: number } | null;
}

/** The routing cutoffs of the list and where the shown answers go under them. */
export function PolicyRow({ mode, policy, onPolicyChange, yesNo, choice, counts }: PolicyRowProps): ReactElement {
  const noPct = Math.round(clampUnit(policy.noThreshold) * 100);
  const yesPct = Math.round(clampUnit(policy.yesThreshold) * 100);
  const minConfPct = Math.round(clampUnit(policy.minConfidence) * 100);
  return (
    <div className={styles.policyRow} role="group" aria-label="Routing policy">
      <div className={styles.policySliders}>
        {mode === 'extract' ? (
          <PolicySlider
            label="Auto-accept"
            sign="≥"
            value={minConfPct}
            min={50}
            max={99}
            step={1}
            ariaLabel="Auto-accept minimum confidence"
            onChange={(pct) => onPolicyChange({ ...policy, minConfidence: pct / 100 })}
          />
        ) : null}
        {mode === 'decide' && yesNo ? (
          <>
            <PolicySlider
              label="Auto-No"
              sign="≤"
              value={noPct}
              min={0}
              max={95}
              step={5}
              ariaLabel="Auto-No threshold"
              onChange={(pct) => onPolicyChange({ ...policy, noThreshold: Math.min(pct / 100, policy.yesThreshold) })}
            />
            <PolicySlider
              label="Auto-Yes"
              sign="≥"
              value={yesPct}
              min={5}
              max={100}
              step={5}
              ariaLabel="Auto-Yes threshold"
              onChange={(pct) => onPolicyChange({ ...policy, yesThreshold: Math.max(pct / 100, policy.noThreshold) })}
            />
          </>
        ) : null}
        {mode === 'decide' && choice ? (
          <PolicySlider
            label="Auto-route"
            sign="≥"
            value={minConfPct}
            min={50}
            max={99}
            step={1}
            ariaLabel="Auto-route minimum confidence"
            onChange={(pct) => onPolicyChange({ ...policy, minConfidence: pct / 100 })}
          />
        ) : null}
      </div>
      {counts !== null ? (
        <span className={styles.policyCounts}>
          <span className={styles.countChip} data-tone="success">
            <SwapText text={`${String(counts.autoCount)} auto`} />
          </span>
          <span className={styles.countChip} data-tone="warning">
            <SwapText text={`${String(counts.reviewCount)} review`} />
          </span>
          {mode === 'extract' ? (
            <span className={styles.countChip} data-tone="neutral">
              <SwapText text={`${String(counts.missingCount)} missing`} />
            </span>
          ) : null}
        </span>
      ) : null}
    </div>
  );
}
