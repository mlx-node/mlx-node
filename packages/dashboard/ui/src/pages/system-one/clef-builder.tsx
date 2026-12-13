import { AlertTriangle, ArrowDown, ArrowUp, ChevronRight, Plus, Trash2 } from 'lucide-react';
import { type ReactElement, useState } from 'react';

import { CompactField } from '../../components/arc-x/compact-field/compact-field';
import { IconButton } from '../../components/arc-x/icon-button/icon-button';
import { Button } from '../../components/arc/button/button';
import { EmptyState } from '../../components/arc/empty-state/empty-state';
import { Input } from '../../components/arc/input/input';
import { Select } from '../../components/arc/select/select';
import {
  type ClefQuestionDraft,
  type ClefQuestionType,
  createEmptyClefQuestion,
  fieldAccentColor,
  nextDraftId,
} from '../../lib/system-one';
import styles from './system-one.module.css';

const QUESTION_TYPE_OPTIONS: Array<{ value: ClefQuestionType; label: string }> = [
  { value: 'noul', label: 'Yes / No' },
  { value: 'choice', label: 'Pick one' },
  { value: 'score', label: 'Rating scale' },
];

export function compactQuestionType(q: ClefQuestionDraft): string {
  if (q.type === 'noul') return 'yes / no';
  if (q.type === 'choice') return `${String(q.choices.length)} choices`;
  return `${String(q.scoreLevels.length)}-level rating`;
}

/** A new yes/no question named after its place in the list. */
export function nextQuestionDraft(questions: readonly ClefQuestionDraft[]): ClefQuestionDraft {
  return createEmptyClefQuestion('noul', `question_${String(questions.length + 1)}`);
}

export interface QuestionEditorProps {
  questions: readonly ClefQuestionDraft[];
  index: number;
  warnings: readonly string[];
  disabled?: boolean;
  onChange: (next: ClefQuestionDraft[]) => void;
  onClose: () => void;
}

/** The editor of one CLEF question: id, type, prompt and its yes/no criteria, options or rating levels. */
export function QuestionEditor({
  questions,
  index,
  warnings,
  disabled = false,
  onChange,
  onClose,
}: QuestionEditorProps): ReactElement | null {
  const q = questions[index];
  if (q === undefined) return null;

  const update = (patch: Partial<ClefQuestionDraft>): void => {
    onChange(questions.map((item) => (item.id === q.id ? { ...item, ...patch } : item)));
  };

  const moveQuestion = (delta: -1 | 1): void => {
    const target = index + delta;
    if (target < 0 || target >= questions.length) return;
    const copy = [...questions];
    const [item] = copy.splice(index, 1);
    copy.splice(target, 0, item!);
    onChange(copy);
  };

  const removeQuestion = (): void => {
    onClose();
    onChange(questions.filter((item) => item.id !== q.id));
  };

  return (
    <div className={styles.inlineEditor}>
      <div className={styles.editorTopGrid}>
        <Input
          label="Question ID"
          placeholder="question_id"
          value={q.name}
          disabled={disabled}
          className="font-mono"
          onChange={(event) => update({ name: event.target.value })}
        />
        <Select
          label="Type"
          options={QUESTION_TYPE_OPTIONS}
          value={q.type}
          disabled={disabled}
          onValueChange={(value) => update({ type: value as ClefQuestionType })}
        />
      </div>

      <Input
        label="Question prompt"
        placeholder="Question instructions…"
        value={q.instructions}
        disabled={disabled}
        onChange={(event) => update({ instructions: event.target.value })}
      />

      {q.type === 'noul' ? (
        <div className={styles.twoCol}>
          <Input
            label="When to answer Yes (optional)"
            placeholder="Criteria for a Yes answer"
            value={q.noulTrue}
            disabled={disabled}
            onChange={(event) => update({ noulTrue: event.target.value })}
          />
          <Input
            label="When to answer No (optional)"
            placeholder="Criteria for a No answer"
            value={q.noulFalse}
            disabled={disabled}
            onChange={(event) => update({ noulFalse: event.target.value })}
          />
        </div>
      ) : null}

      {q.type === 'choice' ? (
        <div className={styles.subOptions}>
          <span className={styles.smallLabel}>Options</span>
          {q.choices.map((opt) => (
            <div key={opt.id} className={styles.choiceRow}>
              <CompactField>
                <Input
                  label="Option key"
                  placeholder="option_key"
                  value={opt.key}
                  disabled={disabled}
                  className="font-mono"
                  onChange={(event) =>
                    update({
                      choices: q.choices.map((c) => (c.id === opt.id ? { ...c, key: event.target.value } : c)),
                    })
                  }
                />
              </CompactField>
              <CompactField>
                <Input
                  label="Option criteria"
                  placeholder="Criteria description"
                  value={opt.description}
                  disabled={disabled}
                  onChange={(event) =>
                    update({
                      choices: q.choices.map((c) => (c.id === opt.id ? { ...c, description: event.target.value } : c)),
                    })
                  }
                />
              </CompactField>
              <IconButton
                label={`Remove option ${opt.key}`}
                icon={<Trash2 size={13} strokeWidth={1.75} aria-hidden="true" />}
                disabled={disabled || q.choices.length <= 1}
                onClick={() => update({ choices: q.choices.filter((c) => c.id !== opt.id) })}
              />
            </div>
          ))}
          <div>
            <Button
              type="button"
              variant="ghost"
              size="sm"
              disabled={disabled}
              onClick={() =>
                update({
                  choices: [
                    ...q.choices,
                    {
                      id: nextDraftId('opt'),
                      key: `option_${String(q.choices.length + 1)}`,
                      description: '',
                    },
                  ],
                })
              }
            >
              <Plus size={13} strokeWidth={1.75} aria-hidden="true" />
              Add option
            </Button>
          </div>
        </div>
      ) : null}

      {q.type === 'score' ? (
        <div className={styles.subOptions}>
          <span className={styles.smallLabel}>Score rubric levels</span>
          <div className={styles.rubricList}>
            {q.scoreLevels.map((level, levelIndex) => (
              <div key={levelIndex} className={styles.rubricRow}>
                <span className={styles.rubricIndex}>{levelIndex}</span>
                <CompactField>
                  <Input
                    label={`Level ${String(levelIndex)} criteria`}
                    placeholder={`Criteria for score ${String(levelIndex)}…`}
                    value={level}
                    disabled={disabled}
                    onChange={(event) =>
                      update({
                        scoreLevels: q.scoreLevels.map((v, idx) => (idx === levelIndex ? event.target.value : v)),
                      })
                    }
                  />
                </CompactField>
                <IconButton
                  label={`Remove score level ${String(levelIndex)}`}
                  icon={<Trash2 size={13} strokeWidth={1.75} aria-hidden="true" />}
                  disabled={disabled || q.scoreLevels.length <= 2}
                  onClick={() =>
                    update({
                      scoreLevels: q.scoreLevels.filter((_, idx) => idx !== levelIndex),
                    })
                  }
                />
              </div>
            ))}
          </div>
          <div className={styles.rubricFooter}>
            <Button
              type="button"
              variant="ghost"
              size="sm"
              disabled={disabled || q.scoreLevels.length >= 10}
              onClick={() => update({ scoreLevels: [...q.scoreLevels, ''] })}
            >
              <Plus size={13} strokeWidth={1.75} aria-hidden="true" />
              Add level
            </Button>
            <span className={styles.sectionHint}>
              {`0 to ${String(Math.max(0, q.scoreLevels.length - 1))}, lowest to highest (2 to 10 levels)`}
            </span>
          </div>
        </div>
      ) : null}

      {warnings.length > 0 ? (
        <div className={styles.warningList} role="alert">
          {warnings.map((msg) => (
            <span key={msg} className={styles.warningLine}>
              <AlertTriangle size={12} strokeWidth={1.75} aria-hidden="true" />
              <span>{msg}</span>
            </span>
          ))}
        </div>
      ) : null}

      <div className={styles.editorFooter}>
        <div className={styles.editorMoveGroup}>
          <Button
            type="button"
            variant="ghost"
            size="sm"
            disabled={disabled || index === 0}
            onClick={() => moveQuestion(-1)}
          >
            <ArrowUp size={13} strokeWidth={1.75} aria-hidden="true" />
            Move up
          </Button>
          <Button
            type="button"
            variant="ghost"
            size="sm"
            disabled={disabled || index === questions.length - 1}
            onClick={() => moveQuestion(1)}
          >
            <ArrowDown size={13} strokeWidth={1.75} aria-hidden="true" />
            Move down
          </Button>
          <Button type="button" variant="ghost" size="sm" disabled={disabled} onClick={removeQuestion}>
            <Trash2 size={13} strokeWidth={1.75} aria-hidden="true" />
            Remove
          </Button>
        </div>
        <Button type="button" variant="ghost" size="sm" onClick={onClose}>
          Done
        </Button>
      </div>
    </div>
  );
}

export interface ClefBuilderProps {
  questions: readonly ClefQuestionDraft[];
  warnings: Readonly<Record<string, string[]>>;
  onChange: (next: ClefQuestionDraft[]) => void;
  disabled?: boolean;
}

/** The question list of the Batch rubric drawer: one row per question that opens its editor in place. */
export function ClefBuilder({ questions, warnings, onChange, disabled = false }: ClefBuilderProps): ReactElement {
  const [expandedId, setExpandedId] = useState<string | null>(null);

  const addQuestion = (): void => {
    const created = nextQuestionDraft(questions);
    onChange([...questions, created]);
    setExpandedId(created.id);
  };

  return (
    <div className={styles.fieldsSection}>
      <div className={styles.sectionHeader}>
        <span className={styles.sectionLabel}>
          Questions <span className={styles.sectionCount}>{questions.length}</span>
        </span>
        <Button type="button" variant="ghost" size="sm" disabled={disabled} onClick={addQuestion}>
          <Plus size={14} strokeWidth={1.75} aria-hidden="true" />
          Add question
        </Button>
      </div>

      {questions.length === 0 ? (
        <div className={styles.emptySection}>
          <EmptyState title="No questions yet" description="Add a yes/no, choice or rating question." />
        </div>
      ) : (
        <div className={styles.accordionList}>
          {questions.map((q, index) => {
            const expanded = expandedId === q.id;
            const qWarnings = warnings[q.id] ?? [];
            return (
              <div
                key={q.id}
                className={styles.accordionRow}
                data-open={expanded ? 'true' : undefined}
                data-invalid={qWarnings.length > 0 ? 'true' : undefined}
              >
                <div className={styles.rowHeaderWrap}>
                  <button
                    type="button"
                    className={styles.rowTrigger}
                    aria-expanded={expanded}
                    onClick={() => setExpandedId(expanded ? null : q.id)}
                  >
                    <span
                      className={styles.rowDot}
                      style={{ background: fieldAccentColor(index) }}
                      aria-hidden="true"
                    />
                    <span className={q.name.trim() === '' ? styles.rowNameEmpty : styles.rowName}>
                      {q.name.trim() || 'untitled'}
                    </span>
                    <span className={styles.rowType}>{compactQuestionType(q)}</span>
                    {q.instructions.trim() !== '' ? (
                      <span className={styles.rowDesc}>{q.instructions.trim()}</span>
                    ) : null}
                    {qWarnings.length > 0 ? (
                      <AlertTriangle
                        size={13}
                        strokeWidth={1.75}
                        className={styles.rowWarnIcon}
                        aria-label={qWarnings[0]}
                      />
                    ) : null}
                    <ChevronRight size={14} strokeWidth={1.75} className={styles.rowChevron} aria-hidden="true" />
                  </button>
                  <div className={styles.rowHoverAction}>
                    <IconButton
                      label={`Remove question ${q.name || String(index + 1)}`}
                      icon={<Trash2 size={13} strokeWidth={1.75} aria-hidden="true" />}
                      disabled={disabled}
                      onClick={() => {
                        if (expanded) setExpandedId(null);
                        onChange(questions.filter((item) => item.id !== q.id));
                      }}
                    />
                  </div>
                </div>
                {expanded ? (
                  <QuestionEditor
                    questions={questions}
                    index={index}
                    warnings={qWarnings}
                    disabled={disabled}
                    onChange={onChange}
                    onClose={() => setExpandedId(null)}
                  />
                ) : null}
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}
