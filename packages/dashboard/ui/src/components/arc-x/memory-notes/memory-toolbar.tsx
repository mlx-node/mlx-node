// Adapted from the Arc Pro component agent-memory (uiarc.dev). Arc Pro source, not MIT; see components/arc/PROVENANCE.md.
import { Search } from 'lucide-react';
import { useEffect, useId, useRef, useState, type ReactElement, type Ref } from 'react';

import { cn } from '../../../lib/cn';
import { SearchField } from '../../arc/search-field/search-field';
import SegmentedControl from '../../arc/segmented-control/segmented-control';
import { Switch } from '../../arc/switch/switch';
import { CompactField } from '../compact-field/compact-field';
import { Swap } from '../connector-list/connector-list';
import { IconButton } from '../icon-button/icon-button';
import styles from './memory-notes.module.css';
import { MEMORY, type MemoryKind } from './memory-words';

export interface MemoryToolbarProps<K extends string = string> {
  kinds: readonly MemoryKind<K>[];
  view: K | 'all';
  onViewChange: (view: K | 'all') => void;
  query: string;
  onQueryChange: (query: string) => void;
  /** The search input, for a page key that focuses it. */
  searchRef?: Ref<HTMLInputElement>;
}

/**
 * The kinds as a filter, and the search. On a narrow card the search is a button that widens into a field over the
 * filter; on a wide one both show.
 */
export function MemoryToolbar<K extends string>(props: MemoryToolbarProps<K>): ReactElement {
  const { query, onQueryChange, searchRef } = props;
  const [asked, setAsked] = useState(false);
  const open = asked || query !== '';
  const input = useRef<HTMLInputElement | null>(null);
  const toggle = useRef<HTMLButtonElement | null>(null);

  const back = useRef(false);

  // The field, and the button after Escape, take the focus only once they show.
  useEffect(() => {
    if (asked) input.current?.focus({ preventScroll: true });
  }, [asked]);
  useEffect(() => {
    if (open || !back.current) return;
    back.current = false;
    // On a wide card the button is not drawn, so the field keeps the focus.
    toggle.current?.focus({ preventScroll: true });
  }, [open]);

  const setInput = (node: HTMLInputElement | null): void => {
    input.current = node;
    if (typeof searchRef === 'function') searchRef(node);
    else if (searchRef !== undefined && searchRef !== null) searchRef.current = node;
  };

  return (
    <div className={cn(styles.part, styles.toolbar)} data-search={open ? '' : undefined}>
      <div className={styles.filters}>
        <SegmentedControl
          label={MEMORY.filter}
          options={[
            { value: 'all', label: MEMORY.all },
            ...props.kinds.map((kind) => ({ value: kind.id, label: kind.label })),
          ]}
          value={props.view}
          onValueChange={(view) => props.onViewChange(view as K | 'all')}
        />
      </div>
      <IconButton
        ref={toggle}
        className={styles.searchToggle}
        label={MEMORY.search}
        icon={<Search size={16} strokeWidth={1.75} aria-hidden="true" />}
        aria-expanded={open}
        onClick={() => setAsked(true)}
      />
      <CompactField className={styles.search}>
        <SearchField
          ref={setInput}
          label={MEMORY.search}
          placeholder={MEMORY.search}
          value={query}
          autoComplete="off"
          spellCheck={false}
          onValueChange={onQueryChange}
          onKeyDown={(event) => {
            if (event.key !== 'Escape' || (query === '' && !asked)) return;
            event.preventDefault();
            event.stopPropagation();
            onQueryChange('');
            setAsked(false);
            back.current = true;
          }}
          onBlur={() => setAsked(false)}
        />
      </CompactField>
    </div>
  );
}

export interface MemoryLearnProps {
  on: boolean;
  onChange: (on: boolean) => void;
  disabled?: boolean;
}

/** The switch for the notes that are made from what the person types. */
export function MemoryLearn({ on, onChange, disabled }: MemoryLearnProps): ReactElement {
  const id = useId();
  const text = on ? MEMORY.learnOn : MEMORY.learnOff;
  return (
    <div className={cn(styles.part, styles.learn)}>
      <div className={styles.learnText}>
        <label className={styles.learnLabel} htmlFor={id} id={`${id}-label`}>
          {MEMORY.learn}
        </label>
        <p className={styles.learnNote} id={`${id}-note`}>
          <Swap swapKey={text}>{text}</Swap>
        </p>
      </div>
      <Switch
        id={id}
        checked={on}
        disabled={disabled}
        onCheckedChange={onChange}
        aria-labelledby={`${id}-label`}
        aria-describedby={`${id}-note`}
      />
    </div>
  );
}
