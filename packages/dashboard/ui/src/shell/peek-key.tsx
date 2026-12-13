import { Book, KeyRound, Search, WandSparkles } from 'lucide-react';
import { type KeyboardEvent, type ReactElement, type ReactNode, useRef } from 'react';
import { Link } from 'react-router-dom';

import { CompactField } from '../components/arc-x/compact-field/compact-field';
import { IconButton } from '../components/arc-x/icon-button/icon-button';
import { LiveLabel } from '../components/arc-x/live-label/live-label';
import { SiteMark } from '../components/arc-x/site-mark/site-mark';
import { Button } from '../components/arc/button/button';
import { Popover, PopoverContent, PopoverTrigger } from '../components/arc/popover/popover';
import { SearchField } from '../components/arc/search-field/search-field';
import {
  type KeyButtonModel,
  type MakeRowEvent,
  makeRowStep,
  menuFocusesRow,
  type PickerModel,
  type SearchModel,
  type SignUpMenuModel,
} from '../lib/peek-signin-view';
import { WEB, withKeys } from '../lib/web-strings';
import { PASSWORD_BOOK_PATH } from '../pages/settings/onepassword-row';
import styles from './peek-signin.module.css';

function rowsOf(panel: HTMLElement | null): HTMLElement[] {
  return panel === null ? [] : [...panel.querySelectorAll<HTMLElement>('[data-peek-row]')];
}

/** ↑ ↓ Home End: the row to focus, or null for any other key. In the search field, Home and End stay its own. */
function rowFor(event: KeyboardEvent<HTMLElement>, panel: HTMLElement | null): HTMLElement | null {
  const rows = rowsOf(panel);
  const count = rows.length;
  if (count === 0) return null;
  const at = rows.indexOf(document.activeElement as HTMLElement);
  if (event.key === 'ArrowDown') return rows[at < 0 ? 0 : (at + 1) % count] ?? null;
  if (event.key === 'ArrowUp') return rows[at < 0 ? count - 1 : (at - 1 + count) % count] ?? null;
  if (event.target instanceof HTMLInputElement) return null;
  if (event.key === 'Home') return rows[0] ?? null;
  if (event.key === 'End') return rows[count - 1] ?? null;
  return null;
}

export interface PeekKeyProps {
  model: KeyButtonModel;
  picker: PickerModel;
  open: boolean;
  onOpenChange: (open: boolean) => void;
  /** A press on the key began: the page's field loses the focus to it before its click opens the menu. */
  onPress: () => void;
  /** A login row, by its book id. */
  onPick: (id: string) => void;
  mac: boolean;
  /** Null: the picker lists the book. */
  search: SearchModel | null;
  query: string;
  onSearchAll: () => void;
  onQuery: (query: string) => void;
  /** A login search found, by its key. */
  onPickFound: (key: string) => void;
  onOpenOnePassword: () => void;
  /** Remove from book, by the book id. */
  onRemove: (id: string) => void;
  /** Non-null on a sign-up page: the key opens the sign-up menu instead of the picker. */
  signUp: SignUpMenuModel | null;
  /** Make a strong password: a press on its row is the approval for the new item. */
  onMake: () => void;
  /**
   * Where the focus goes when the picker closes with no sheet taking it (Escape, Make, a link): the page for a picker
   * opened from inside the page, null for the key button.
   */
  closeFocus: () => HTMLElement | null;
}

/**
 * A login's mark, title and line; `user` follows the title in secondary text, where the title's ellipsis cuts it
 * first. `dimmed`, it is a plain row that cannot be picked. The picker's rows, and the hint's under a field (out of the
 * Tab order there: `tabIndex` -1).
 */
export function Row({
  letter,
  title,
  user,
  line,
  end,
  dimmed,
  tabIndex,
  onPick,
}: {
  letter: string;
  title: string;
  user?: string | null;
  line: string;
  end?: ReactNode;
  dimmed: boolean;
  tabIndex?: number;
  onPick: () => void;
}): ReactElement {
  const text = (
    <>
      <SiteMark letter={letter} size={28} />
      <span className={styles.pickText}>
        <span className={styles.pickTitle}>
          {title}
          {user === null || user === undefined ? null : <span className={styles.pickUser}>{user}</span>}
        </span>
        <span className={styles.pickLine}>{line}</span>
      </span>
      {end}
    </>
  );
  if (dimmed) {
    return (
      <div className={styles.pickRow} data-dimmed="">
        {text}
      </div>
    );
  }
  return (
    <button type="button" data-peek-row="" className={styles.pickRow} tabIndex={tabIndex} onClick={onPick}>
      {text}
    </button>
  );
}

/** A line under a dimmed row, and the one button that helps. */
function Help({ text, label, onClick }: { text: string; label: string; onClick: () => void }): ReactElement {
  return (
    <>
      <p className={styles.pickHint}>{text}</p>
      <div className={styles.pickActions}>
        <Button type="button" variant="secondary" size="sm" data-peek-row="" onClick={onClick}>
          {label}
        </Button>
      </div>
    </>
  );
}

/** Make a strong password: only a press begun on this row makes ({@link makeRowStep}), never a held key's repeat. */
function MakeRow({ menu, onMake }: { menu: SignUpMenuModel; onMake: () => void }): ReactElement {
  const pressed = useRef(false);
  const step = (event: MakeRowEvent): { prevent: boolean; make: boolean } => {
    const next = makeRowStep(pressed.current, event);
    pressed.current = next.pressed;
    return next;
  };
  return (
    <button
      type="button"
      data-peek-row=""
      className={styles.pickRow}
      onPointerDown={(event) => void step({ type: 'pointerdown', trusted: event.nativeEvent.isTrusted })}
      onKeyDown={(event) => {
        const { key, repeat, nativeEvent } = event;
        if (step({ type: 'keydown', trusted: nativeEvent.isTrusted, key, repeat }).prevent) event.preventDefault();
      }}
      onClick={(event) => {
        if (step({ type: 'click', trusted: event.nativeEvent.isTrusted }).make) onMake();
      }}
    >
      <WandSparkles size={16} strokeWidth={1.75} aria-hidden="true" />
      <span className={styles.pickText}>
        <span className={styles.pickTitle}>{menu.make}</span>
        <span className={styles.pickNote}>{menu.makeNote}</span>
      </span>
    </button>
  );
}

/**
 * The key button at the end of the address pill, and the menu it opens: the book logins for the page, or a search; on
 * a sign-up page, Make a strong password.
 */
export function PeekKey({
  model,
  picker,
  open,
  onOpenChange,
  onPress,
  onPick,
  mac,
  search,
  query,
  onSearchAll,
  onQuery,
  onPickFound,
  onOpenOnePassword,
  onRemove,
  signUp,
  onMake,
  closeFocus,
}: PeekKeyProps): ReactElement {
  const panel = useRef<HTMLDivElement | null>(null);
  const field = useRef<HTMLInputElement | null>(null);
  const S = WEB.signIn;
  return (
    <Popover open={open} onOpenChange={onOpenChange}>
      <PopoverTrigger asChild>
        <IconButton
          className={styles.key}
          label={model.label}
          tooltip={withKeys(S.keyMenu, WEB.keys.keyMenu, mac)}
          aria-keyshortcuts={mac ? 'Alt+Meta+L' : 'Control+Alt+L'}
          onPointerDown={onPress}
          icon={
            <span className={styles.keyIcon}>
              <KeyRound size={16} strokeWidth={1.75} aria-hidden="true" />
              {model.dot ? <span className={styles.keyDot} aria-hidden="true" /> : null}
            </span>
          }
        />
      </PopoverTrigger>
      <PopoverContent
        ref={panel}
        role="dialog"
        aria-label={signUp !== null ? signUp.label : search === null ? picker.header : search.label}
        side="bottom"
        align="end"
        className={styles.picker}
        onOpenAutoFocus={(event) => {
          event.preventDefault();
          const first = menuFocusesRow(signUp) ? rowsOf(panel.current)[0] : undefined;
          (first ?? panel.current)?.focus();
        }}
        onCloseAutoFocus={(event) => {
          // A pick moved the focus to the sheet: it stays there, not pulled back to the key.
          const active = document.activeElement;
          if (active !== null && active !== document.body && panel.current?.contains(active) !== true) {
            event.preventDefault();
            return;
          }
          const back = closeFocus();
          if (back === null) return;
          event.preventDefault();
          back.focus();
        }}
        onKeyDown={(event) => {
          const row = rowFor(event, panel.current);
          if (row === null) return;
          event.preventDefault();
          row.focus();
        }}
      >
        {signUp !== null ? (
          <>
            <p className={styles.pickHead}>{signUp.header}</p>
            {signUp.frame === null ? null : <p className={styles.pickHead}>{signUp.frame}</p>}
            {signUp.blocked === null ? (
              <>
                <MakeRow menu={signUp} onMake={onMake} />
                <p className={styles.pickHead}>{signUp.foot}</p>
              </>
            ) : (
              <p className={styles.pickHint}>{signUp.blocked}</p>
            )}
          </>
        ) : search === null ? (
          <>
            <p className={styles.pickHead}>{picker.empty?.text ?? picker.header}</p>
            {picker.rows.map((row) => (
              <div key={row.id} className={styles.pickGroup}>
                <Row
                  letter={row.letter}
                  title={row.title}
                  line={row.line}
                  end={row.methods === '' ? null : <span className={styles.pickMethods}>{row.methods}</span>}
                  dimmed={row.missing}
                  onPick={() => onPick(row.id)}
                />
                {row.missing ? (
                  <Help text={S.notFound} label={S.removeFromBook} onClick={() => onRemove(row.id)} />
                ) : null}
              </div>
            ))}
            <button
              type="button"
              data-peek-row=""
              className={styles.pickLink}
              onClick={() => {
                onSearchAll();
                requestAnimationFrame(() => field.current?.focus());
              }}
            >
              <Search size={14} strokeWidth={1.75} aria-hidden="true" />
              {picker.searchAll}
            </button>
            {picker.empty !== null ? (
              <p className={styles.pickHint}>{picker.empty.hint}</p>
            ) : (
              <Link
                to={PASSWORD_BOOK_PATH}
                data-peek-row=""
                className={styles.pickLink}
                onClick={() => onOpenChange(false)}
              >
                <Book size={14} strokeWidth={1.75} aria-hidden="true" />
                {S.passwordBook}
              </Link>
            )}
          </>
        ) : (
          <>
            <CompactField className={styles.searchField}>
              <SearchField
                ref={field}
                label={search.label}
                placeholder={search.label}
                value={query}
                onValueChange={onQuery}
                className={styles.searchInput}
                spellCheck={false}
                autoComplete="off"
              />
            </CompactField>
            {search.rows.map((row) => (
              <Row
                key={row.key}
                letter={row.letter}
                title={row.title}
                user={row.user}
                line={row.line}
                dimmed={!row.pickable}
                onPick={() => onPickFound(row.key)}
              />
            ))}
            <div role="status">
              {search.status === null ? null : (
                <LiveLabel as="p" active={search.status.live} className={styles.pickHint}>
                  {search.status.text}
                </LiveLabel>
              )}
              {search.found === null ? null : <span className={styles.srOnly}>{search.found}</span>}
            </div>
            {search.otherSites === null ? null : (
              <Help text={search.otherSites} label={S.openOnePassword} onClick={onOpenOnePassword} />
            )}
          </>
        )}
      </PopoverContent>
    </Popover>
  );
}
