// Adapted from the Arc Pro component agent-routines (uiarc.dev). Arc Pro source, not MIT; see components/arc/PROVENANCE.md.
import { Check, ChevronDown } from 'lucide-react';
import { useEffect, useRef, useState, type KeyboardEvent, type ReactElement, type ReactNode } from 'react';

import { Input } from '../../arc/input/input';
import { Popover, PopoverContent, PopoverTrigger } from '../../arc/popover/popover';
import { TimePicker } from '../../arc/time-picker/time-picker';
import styles from './routine-form.module.css';
import { AutoWidth, cutTitle, Fade } from './routine-parts';
import { DRAFT_LIMITS } from './routine-plan';

export interface ChipProps {
  /** What the chip sets: "How often". */
  label: string;
  /** What it says now, as part of the sentence. */
  value: string;
  /** The panel. `close` also gives focus back to the chip. */
  children: (close: () => void) => ReactNode;
}

/** A word of the sentence that opens a small panel to change it. Its width follows the word. */
export function Chip({ label, value, children }: ChipProps): ReactElement {
  const [open, setOpen] = useState(false);
  const panel = useRef<HTMLDivElement>(null);
  return (
    <Popover open={open} onOpenChange={setOpen}>
      <PopoverTrigger type="button" className={styles.chip} aria-label={`${label}: ${value}`}>
        <AutoWidth>
          <Fade swapKey={value}>
            <span className={styles.chipValue} onPointerEnter={cutTitle}>
              {value}
            </span>
          </Fade>
        </AutoWidth>
        <ChevronDown size={12} strokeWidth={1.75} className={styles.chipChevron} aria-hidden="true" />
      </PopoverTrigger>
      <PopoverContent
        ref={panel}
        className={styles.panel}
        aria-label={label}
        onOpenAutoFocus={(event) => {
          const box = panel.current;
          const first = box?.querySelector<HTMLElement>('[data-first]') ?? box?.querySelector('input') ?? null;
          if (first === null) return;
          event.preventDefault();
          first.focus();
          // A number is there to be typed over.
          if (first instanceof HTMLInputElement && first.dataset.first === undefined) first.select();
        }}
      >
        {children(() => setOpen(false))}
      </PopoverContent>
    </Popover>
  );
}

export interface Choice<V extends string | number> {
  value: V;
  label: string;
  note?: string;
}

/** The options of a chip. The arrows move, Enter or Space picks, a letter goes to the next option that starts with it. */
export function Choices<V extends string | number>(props: {
  label: string;
  options: readonly Choice<V>[];
  value: V | null;
  onPick: (value: V) => void;
  /** Takes focus when the panel opens. Default true. */
  first?: boolean;
}): ReactElement {
  const { options, value } = props;
  const box = useRef<HTMLDivElement>(null);
  const picked = options.findIndex((option) => option.value === value);
  const [active, setActive] = useState<number | null>(null);
  const stop = active ?? Math.max(0, picked);

  const onKeyDown = (event: KeyboardEvent): void => {
    const count = options.length;
    let next = -1;
    if (event.key === 'ArrowDown') next = (stop + 1) % count;
    else if (event.key === 'ArrowUp') next = (stop - 1 + count) % count;
    else if (event.key === 'Home') next = 0;
    else if (event.key === 'End') next = count - 1;
    else if (event.key === 'Enter' || event.key === ' ') props.onPick(options[stop]!.value);
    else if (event.key.length === 1 && !event.ctrlKey && !event.metaKey && !event.altKey) {
      const letter = event.key.toLowerCase();
      for (let step = 1; step <= count && next === -1; step += 1) {
        const index = (stop + step) % count;
        if (options[index]!.label.toLowerCase().startsWith(letter)) next = index;
      }
    } else return;
    event.preventDefault();
    if (next === -1) return;
    setActive(next);
    (box.current?.children[next] as HTMLElement | undefined)?.focus();
  };

  return (
    <div ref={box} role="listbox" aria-label={props.label} className={styles.choices} onKeyDown={onKeyDown}>
      {options.map((option, index) => (
        <div
          key={option.value}
          role="option"
          aria-selected={option.value === value}
          tabIndex={index === stop ? 0 : -1}
          data-first={props.first !== false && index === stop ? '' : undefined}
          className={styles.choice}
          onClick={() => props.onPick(option.value)}
          onFocus={() => setActive(index)}
        >
          <span className={styles.choiceText}>
            <span>{option.label}</span>
            {option.note !== undefined && option.note !== '' ? (
              <span className={styles.choiceNote}>{option.note}</span>
            ) : null}
          </span>
          <Check size={14} strokeWidth={2} className={styles.choiceCheck} aria-hidden="true" />
        </div>
      ))}
    </div>
  );
}

/** A chip that is one pick from a list. */
export function ChoiceChip<V extends string | number>(props: {
  label: string;
  value: V;
  /** What the chip says. */
  text: string;
  options: readonly Choice<V>[];
  onChange: (value: V) => void;
}): ReactElement {
  return (
    <Chip label={props.label} value={props.text}>
      {(close) => (
        <Choices
          label={props.label}
          options={props.options}
          value={props.value}
          onPick={(value) => {
            close();
            if (value !== props.value) props.onChange(value);
          }}
        />
      )}
    </Chip>
  );
}

function ConditionPanel(props: ConditionChipProps & { close: () => void }): ReactElement {
  const { value, close } = props;
  const [isOwn, setOwn] = useState(value !== '');
  const field = useRef<HTMLInputElement>(null);
  const wasOwn = useRef(isOwn);
  useEffect(() => {
    if (isOwn && !wasOwn.current) field.current?.focus();
    wasOwn.current = isOwn;
  }, [isOwn]);
  return (
    <>
      <Choices
        label={props.label}
        first={!isOwn}
        value={isOwn ? 'own' : 'usual'}
        options={[
          { value: 'usual', label: props.usualChoice },
          { value: 'own', label: props.ownChoice },
        ]}
        onPick={(pick) => {
          setOwn(pick === 'own');
          if (pick === 'own') return field.current?.focus();
          if (value !== '') props.onChange('');
          close();
        }}
      />
      {isOwn ? (
        <div className={styles.own}>
          <Input
            ref={field}
            label={props.fieldLabel}
            value={value}
            placeholder={props.placeholder}
            maxLength={DRAFT_LIMITS.condition}
            autoComplete="off"
            data-first=""
            onChange={(event) => props.onChange(event.target.value)}
            onKeyDown={(event) => {
              if (event.key !== 'Enter' || event.nativeEvent.isComposing) return;
              event.preventDefault();
              close();
            }}
          />
        </div>
      ) : null}
    </>
  );
}

export interface ConditionChipProps {
  label: string;
  /** Empty: the usual. */
  value: string;
  /** What the chip says. */
  text: string;
  usualChoice: string;
  ownChoice: string;
  fieldLabel: string;
  placeholder: string;
  onChange: (value: string) => void;
}

/** A chip with one usual answer and one in the user's own words. */
export function ConditionChip(props: ConditionChipProps): ReactElement {
  return (
    <Chip label={props.label} value={props.text}>
      {(close) => <ConditionPanel {...props} close={close} />}
    </Chip>
  );
}

/** The time picker as a word of the sentence. */
export function TimeChip(props: { label: string; value: string; onChange: (value: string) => void }): ReactElement {
  return (
    <div className={styles.time}>
      <TimePicker label={props.label} value={props.value} onChange={props.onChange} format="24h" minuteStep={5} />
    </div>
  );
}
