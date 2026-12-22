import { Search } from 'lucide-react';
import { type KeyboardEvent, type ReactElement, useEffect, useImperativeHandle, useRef, useState } from 'react';

import { CompactField } from '../../../components/arc-x/compact-field/compact-field';
import { IconButton } from '../../../components/arc-x/icon-button/icon-button';
import { Matched, searchWords } from '../../../components/arc-x/memory-notes/memory-parts';
import { Placeholder } from '../../../components/arc-x/placeholder/placeholder';
import { Button } from '../../../components/arc/button/button';
import { Popover, PopoverContent, PopoverTrigger } from '../../../components/arc/popover/popover';
import { SearchField } from '../../../components/arc/search-field/search-field';
import { THREAD } from '../../../components/personal/thread-strings';
import { fill } from '../../../lib/chat-strings';
import { useThreadSearch } from '../../../lib/personal/lists';
import { withDetail } from '../../../lib/personal/problem-words';
import { useTimes } from '../../../lib/personal/times';
import type { ThreadHit } from '../../../lib/personal/types';
import { usePageSearch } from '../../../shell/hotkeys';
import styles from './search.module.css';

const WORDS = THREAD.search;
const WAIT_MS = 200;

function Hits({
  query,
  typed,
  name,
  onOpen,
}: {
  query: string;
  typed: string;
  name: string;
  onOpen: (hit: ThreadHit) => void;
}): ReactElement {
  const live = useThreadSearch(query);
  const times = useTimes();
  const { data, error } = live;
  const rows = data?.rows ?? [];
  const words = searchWords(query);
  let said = '';
  if (data !== null && query === typed) {
    if (rows.length === 0) said = fill(WORDS.none, { query });
    else if (rows.length === 1 && !data.hasMore) said = WORDS.foundOne;
    else said = fill(data.hasMore ? WORDS.foundMore : WORDS.found, { n: rows.length });
  }
  return (
    <>
      <p className="sr-only" role="status">
        {said}
      </p>
      {error !== null && data === null ? (
        <div className={styles.note} role="alert">
          <p>{withDetail(WORDS.failed, error)}</p>
          <Button type="button" size="sm" variant="secondary" loading={live.isRefreshing} onClick={live.reload}>
            {WORDS.again}
          </Button>
        </div>
      ) : data === null ? (
        <div className={styles.waiting} aria-busy="true">
          <Placeholder height="2.5rem" radius="control" />
          <Placeholder height="2.5rem" radius="control" />
        </div>
      ) : rows.length === 0 ? (
        <p className={styles.note} aria-hidden="true">
          {fill(WORDS.none, { query })}
        </p>
      ) : (
        <ul className={styles.hits} data-hits="">
          {rows.map((hit) => (
            <li key={`${hit.sessionId} ${hit.at} ${hit.who} ${hit.text}`}>
              <button type="button" className={styles.hit} onClick={() => onOpen(hit)}>
                <span className={styles.from}>
                  <span>{hit.who === 'user' ? WORDS.you : name}</span>
                  <time dateTime={new Date(hit.at).toISOString()}>{times.moment(hit.at)}</time>
                </span>
                <span className={styles.words}>
                  <Matched text={hit.text} words={words} />
                </span>
              </button>
            </li>
          ))}
          {data.hasMore ? (
            <li>
              {error === null ? null : (
                <p className={styles.note} role="alert">
                  {withDetail(WORDS.failed, error)}
                </p>
              )}
              <Button
                type="button"
                size="sm"
                variant="ghost"
                className={styles.more}
                loading={live.isLoadingMore}
                onClick={live.loadMore}
              >
                {WORDS.more}
              </Button>
            </li>
          ) : null}
        </ul>
      )}
    </>
  );
}

/** The search of the thread: a button of the tab row with the field and the matches under it. */
export function ThreadSearch({
  name,
  isBusy,
  onOpen,
}: {
  name: string;
  /** The thread is on its way to a place. */
  isBusy: boolean;
  onOpen: (hit: ThreadHit) => void;
}): ReactElement {
  const [isOpen, setOpen] = useState(false);
  const [typed, setTyped] = useState('');
  const [query, setQuery] = useState('');
  const field = useRef<HTMLInputElement>(null);
  const panel = useRef<HTMLDivElement>(null);
  const hasPicked = useRef(false);
  const key = useRef<Pick<HTMLElement, 'focus'>>(null);
  useImperativeHandle(key, () => ({
    focus: () => {
      setOpen(true);
      field.current?.focus();
    },
  }));
  usePageSearch(key);

  const wanted = typed.trim();
  useEffect(() => {
    if (wanted === query) return;
    const timer = setTimeout(() => setQuery(wanted), wanted === '' ? 0 : WAIT_MS);
    return () => clearTimeout(timer);
  }, [wanted, query]);

  const open = (hit: ThreadHit): void => {
    hasPicked.current = true;
    setOpen(false);
    onOpen(hit);
  };
  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>): void => {
    if (event.nativeEvent.isComposing) return;
    const step = event.key === 'ArrowDown' ? 1 : event.key === 'ArrowUp' ? -1 : 0;
    const isEnter = event.key === 'Enter' && event.target === field.current;
    if (step === 0 && !isEnter) return;
    const rows = [...(panel.current?.querySelectorAll<HTMLButtonElement>('[data-hits] button') ?? [])];
    if (rows.length === 0) return;
    event.preventDefault();
    if (isEnter) {
      // The matches of the words before stay on the screen until the new ones are there.
      if (wanted === query) rows[0]!.click();
      return;
    }
    const at = rows.indexOf(document.activeElement as HTMLButtonElement) + step;
    if (at < 0) field.current?.focus();
    else rows[Math.min(at, rows.length - 1)]!.focus();
  };

  return (
    <Popover open={isOpen} onOpenChange={setOpen}>
      <PopoverTrigger asChild>
        <IconButton label={WORDS.open} tooltip icon={<Search size={16} strokeWidth={1.75} />} loading={isBusy} />
      </PopoverTrigger>
      <PopoverContent
        ref={panel}
        align="end"
        className={styles.panel}
        aria-label={WORDS.label}
        onKeyDown={onKeyDown}
        onOpenAutoFocus={(event) => {
          event.preventDefault();
          hasPicked.current = false;
          field.current?.focus({ preventScroll: true });
          field.current?.select();
        }}
        onCloseAutoFocus={(event) => {
          // The place in the thread has the focus now; on a long way there the button keeps it until then.
          if (hasPicked.current && document.activeElement !== document.body) event.preventDefault();
        }}
      >
        <CompactField>
          <SearchField
            ref={field}
            label={WORDS.label}
            placeholder={WORDS.placeholder}
            value={typed}
            autoComplete="off"
            spellCheck={false}
            onValueChange={setTyped}
          />
        </CompactField>
        {query === '' ? null : <Hits query={query} typed={wanted} name={name} onOpen={open} />}
      </PopoverContent>
    </Popover>
  );
}
