import { Check, ChevronDown, Dices, SlidersHorizontal, Sparkles, Zap } from 'lucide-react';
import { useId, useState, type CSSProperties, type ReactElement, type ReactNode } from 'react';

import { IconButton } from '../../components/arc-x/icon-button/icon-button';
import { Button } from '../../components/arc/button/button';
import { Popover, PopoverContent, PopoverTrigger } from '../../components/arc/popover/popover';
import SegmentedControl from '../../components/arc/segmented-control/segmented-control';
import { fill } from '../../lib/chat-strings';
import { aboutText } from '../../lib/images/families';
import {
  DEFAULT_SHAPE,
  estimateMs,
  IMAGE_SHAPES,
  IMAGE_STEPS,
  ratioBox,
  shapeById,
  type ImageSize,
} from '../../lib/images/shapes';
import { IMAGES } from '../../lib/images/strings';
import type { ImageSpeed, ImagesState } from '../../lib/images/types';
import styles from './choices.module.css';
import { AUTO_SHAPE, type Choices } from './draft';

const W = IMAGES.composer;
const SPEEDS: readonly ImageSpeed[] = ['fine', 'fast'];

/** The outline of a ratio, its long side `side` px. */
function RatioMark({ ratio, side }: { ratio: readonly [number, number]; side: number }): ReactElement {
  const box = ratioBox(ratio, side);
  return (
    <span
      className={styles.ratio}
      data-small={side < 16 ? '' : undefined}
      style={{ '--w': `${box.width}px`, '--h': `${box.height}px` } as CSSProperties}
      aria-hidden="true"
    />
  );
}

function Chip({ label, name, icon }: { label: string; name: string; icon: ReactNode }): ReactElement {
  return (
    <PopoverTrigger type="button" className={styles.chip} aria-label={`${name}: ${label}`}>
      {icon}
      <span>{label}</span>
      <ChevronDown size={12} strokeWidth={1.75} aria-hidden="true" />
    </PopoverTrigger>
  );
}

export interface ChoiceProps {
  choices: Choices;
  onChange: (patch: Partial<Choices>) => void;
  /** The words change a picture: "Same shape" is there, and the edit model's steps and times count. */
  editing: boolean;
  timings: ImagesState['timings'];
}

export interface RunChoiceProps extends ChoiceProps {
  /** How many pictures are in the box. */
  pictures: number;
  size: ImageSize | null;
  /** True when prompt rewriting is enabled and available for the active task. */
  rewriteActive?: boolean;
}

export function ShapeChoice({
  choices,
  onChange,
  editing,
  timings,
  pictures,
  size,
  rewriteActive = false,
}: RunChoiceProps): ReactElement {
  const rawId = editing ? choices.editShape : choices.shape;
  const id = rawId === AUTO_SHAPE && !rewriteActive ? (editing ? null : DEFAULT_SHAPE.id) : rawId;
  const isAuto = id === AUTO_SHAPE;
  const same = pictures > 1 ? fill(W.likePicture, { n: pictures }) : W.sameShape;
  const estimate = estimateText(choices.speed, pictures, timings, size, rewriteActive);
  const pick = (next: string | null): void =>
    onChange(editing ? { editShape: next } : { shape: next ?? DEFAULT_SHAPE.id });
  return (
    <Popover>
      <Chip
        name={W.shape}
        label={isAuto ? W.autoShape : (id ?? same)}
        icon={
          isAuto ? (
            <Sparkles size={12} strokeWidth={1.75} aria-hidden="true" />
          ) : id === null ? (
            <span className={styles.ratio} data-small="" data-same="" aria-hidden="true" />
          ) : (
            <RatioMark ratio={shapeById(id).ratio} side={12} />
          )
        }
      />
      <PopoverContent side="top" align="start" className={styles.shapePanel} aria-label={W.shape}>
        {editing ? (
          <button type="button" className={styles.same} aria-pressed={id === null} onClick={() => pick(null)}>
            <span>{same}</span>
            {id === null ? <Check size={16} strokeWidth={1.75} aria-hidden="true" /> : null}
          </button>
        ) : null}
        {rewriteActive ? (
          <button type="button" className={styles.same} aria-pressed={isAuto} onClick={() => pick(AUTO_SHAPE)}>
            <span className={styles.autoLabel}>
              <Sparkles size={14} strokeWidth={1.75} aria-hidden="true" />
              {W.autoShape}
            </span>
            {isAuto ? <Check size={16} strokeWidth={1.75} aria-hidden="true" /> : null}
          </button>
        ) : null}
        <div className={styles.shapes} role="group" aria-label={W.shape}>
          {IMAGE_SHAPES.map((item) => (
            <button
              key={item.id}
              type="button"
              className={styles.shape}
              aria-pressed={item.id === id}
              onClick={() => pick(item.id)}
            >
              <RatioMark ratio={item.ratio} side={24} />
              {item.id}
            </button>
          ))}
        </div>
        <div className={styles.sizes} data-off={id === null ? '' : undefined} inert={id === null}>
          <SegmentedControl
            label={W.size}
            value={choices.large ? 'large' : 'standard'}
            onValueChange={(value) => onChange({ large: value === 'large' })}
            options={[
              { value: 'standard', label: W.standard },
              { value: 'large', label: W.large },
            ]}
          />
        </div>
        <p className={styles.facts}>
          <span>
            {isAuto
              ? choices.large
                ? W.autoShapeNoteLarge
                : W.autoShapeNote
              : size === null
                ? W.sameShapeNote
                : fill(W.dimensions, { width: size.width, height: size.height })}
          </span>
          <span>{estimate}</span>
        </p>
      </PopoverContent>
    </Popover>
  );
}

export function SpeedChoice({
  choices,
  onChange,
  editing,
  timings,
  pictures,
  size,
  rewriteActive = false,
}: RunChoiceProps): ReactElement {
  const [open, setOpen] = useState(false);
  const task = editing ? 'edit' : 'create';
  return (
    <Popover open={open} onOpenChange={setOpen}>
      <Chip
        name={W.speed}
        label={W.speeds[choices.speed].label}
        icon={<Zap size={14} strokeWidth={1.75} aria-hidden="true" />}
      />
      <PopoverContent side="top" align="start" className={styles.speedPanel} aria-label={W.speed}>
        {SPEEDS.map((speed) => (
          <button
            key={speed}
            type="button"
            className={styles.speed}
            aria-pressed={speed === choices.speed}
            onClick={() => {
              onChange({ speed });
              setOpen(false);
            }}
          >
            <span className={styles.speedText}>
              <span className={styles.speedHead}>
                <span>{W.speeds[speed].label}</span>
                <span className={styles.speedTime}>{estimateText(speed, pictures, timings, size, rewriteActive)}</span>
              </span>
              <span className={styles.note}>{fill(W.speeds[speed].note, { steps: IMAGE_STEPS[task][speed] })}</span>
            </span>
            <span className={styles.mark}>
              {speed === choices.speed ? <Check size={16} strokeWidth={1.75} aria-hidden="true" /> : null}
            </span>
          </button>
        ))}
      </PopoverContent>
    </Popover>
  );
}

/** A seed a person can read back: six digits. The engine takes any whole number. */
function newSeed(): number {
  return 100_000 + Math.floor(Math.random() * 900_000);
}

export function AdjustChoice({
  choices,
  onChange,
  lastSeed,
  promptRewriterReady = false,
  onModels,
}: Pick<ChoiceProps, 'choices' | 'onChange'> & {
  /** The seed of the open picture: the one "Keep" holds on to. */
  lastSeed: number | null;
  /** Whether the prompt rewriter for the active task is installed. */
  promptRewriterReady?: boolean;
  /** Opens the Picture models drawer so the user can download prompt rewriters. */
  onModels?: () => void;
}): ReactElement {
  const [open, setOpen] = useState(false);
  const fieldId = useId();
  const hintId = useId();
  const seed = choices.seed;
  return (
    <Popover open={open} onOpenChange={setOpen}>
      <PopoverTrigger asChild>
        <IconButton
          label={W.adjust}
          icon={<SlidersHorizontal size={16} strokeWidth={1.75} />}
          data-set={seed !== null || choices.leaveOut !== '' ? '' : undefined}
          className={styles.round}
        />
      </PopoverTrigger>
      <PopoverContent side="top" align="start" className={styles.adjustPanel} aria-label={W.adjust}>
        <div className={styles.field}>
          <div className={styles.seedRow}>
            <span className={styles.fieldLabel}>{W.rewritePrompt}</span>
            {promptRewriterReady ? (
              <Button
                type="button"
                variant="secondary"
                size="sm"
                aria-pressed={choices.rewritePrompt}
                onClick={() => onChange({ rewritePrompt: !choices.rewritePrompt })}
              >
                <Sparkles size={14} strokeWidth={1.75} aria-hidden="true" />
                {choices.rewritePrompt ? W.rewritePromptOn : W.rewritePromptOff}
              </Button>
            ) : (
              <span className={styles.note}>{W.rewritePromptOff}</span>
            )}
          </div>
          <p className={styles.note}>
            {promptRewriterReady ? (
              W.rewritePromptNote
            ) : onModels !== undefined ? (
              <button
                type="button"
                className={styles.linkButton}
                onClick={() => {
                  setOpen(false);
                  onModels();
                }}
              >
                {W.rewritePromptDownload}
              </button>
            ) : (
              W.rewritePromptDownload
            )}
          </p>
        </div>
        <div className={styles.seedRow}>
          <span className={styles.fieldLabel}>{W.seed}</span>
          <Button
            type="button"
            variant="secondary"
            size="sm"
            aria-pressed={seed !== null}
            onClick={() => onChange({ seed: seed === null ? (lastSeed ?? newSeed()) : null })}
          >
            <Dices size={14} strokeWidth={1.75} aria-hidden="true" />
            {seed === null ? W.seedNew : fill(W.seedKeep, { seed })}
          </Button>
        </div>
        <div className={styles.field}>
          <label htmlFor={fieldId} className={styles.fieldLabel}>
            {W.leaveOut}
          </label>
          <input
            id={fieldId}
            type="text"
            className={styles.input}
            value={choices.leaveOut}
            placeholder={W.leaveOutHint}
            aria-describedby={hintId}
            onChange={(event) => onChange({ leaveOut: event.target.value })}
          />
          <p id={hintId} className={styles.note}>
            {W.leaveOutFine}
          </p>
        </div>
      </PopoverContent>
    </Popover>
  );
}

/** The time a run over `pictures` pictures takes, by the runs before it. */
export function estimateText(
  speed: ImageSpeed,
  pictures: number,
  timings: ImagesState['timings'],
  size: ImageSize | null,
  rewriteActive = false,
): string {
  const task = pictures > 0 ? 'edit' : 'create';
  return aboutText(estimateMs(timings[task][speed], { task, speed, size, sources: pictures, rewrite: rewriteActive }));
}
