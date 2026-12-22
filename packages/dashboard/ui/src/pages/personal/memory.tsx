import { type ReactElement, useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { useSearchParams } from 'react-router-dom';

import { MemoryAddRow } from '../../components/arc-x/memory-notes/memory-add';
import { type MemoryArrival, MemoryGroups } from '../../components/arc-x/memory-notes/memory-groups';
import type { MemoryEdit, MemoryNote } from '../../components/arc-x/memory-notes/memory-row';
import { MEMORY_KINDS } from '../../components/arc-x/memory-notes/memory-words';
import { Panel } from '../../components/arc-x/panel/panel';
import { type UndoEntry, UndoToast } from '../../components/arc-x/undo-toast/undo-toast';
import { personalProblem } from '../../lib/personal/api';
import { PERSONAL } from '../../lib/personal/personal-strings';
import { problemDetail, problemWords } from '../../lib/personal/problem-words';
import { usePersonalValue } from '../../lib/personal/state';
import { useTimes } from '../../lib/personal/times';
import type { NoteChange, NoteKind, PersonalNote } from '../../lib/personal/types';
import { NOTE_KINDS, PERSONAL_LIMITS } from '../../lib/personal/types';
import { addNote, changeNote, forgetNote, undoChange } from '../../lib/personal/writes';
import { toast } from '../../lib/toast';
import { usePageSearch } from '../../shell/hotkeys';
import { Page } from '../../shell/page';
import { partAddress } from './addresses';
import { PersonalBarActions } from './layout';
import { LiveList } from './live-list';
import { LeftWords } from './memory/left-words';
import { MemoryMenu } from './memory/memory-menu';
import { MemorySide } from './memory/memory-side';
import { MEMORY_PAGE } from './memory/memory-strings';
import styles from './memory/memory.module.css';
import { useNoteDrafts } from './memory/note-draft';
import { useKeptOrder } from './memory/note-order';
import { SearchBar } from './memory/search-bar';
import { type NoteLists, useMemoryNotes } from './memory/use-notes';

interface Deleted extends UndoEntry {
  kind: 'note';
  noteId: string;
  changeId: number;
}

type ShownNote = PersonalNote & MemoryNote<NoteKind>;

const UNDO_KINDS = { note: MEMORY_PAGE.undo };
/** Rows of one kind before "Show more": a few of each beside the others, a page of one alone. */
const FIRST = { all: 20, one: 60 };

function kindOf(value: string | null): NoteKind | 'all' {
  return NOTE_KINDS.find((kind) => kind === value) ?? 'all';
}

/** The part of the conversation that has the words of the note. */
function shownNote(note: PersonalNote): ShownNote {
  const { sessionId } = note;
  return { ...note, quoteTo: sessionId === null ? null : partAddress(sessionId) };
}

/** While a note moves to another kind, both lists can have it: the later one counts. */
function allOf(lists: NoteLists | undefined): PersonalNote[] {
  const notes = new Map<string, PersonalNote>();
  if (lists === undefined) return [];
  for (const kind of NOTE_KINDS) {
    for (const note of lists[kind].rows) {
      const other = notes.get(note.id);
      if (other === undefined || other.updatedAt < note.updatedAt) notes.set(note.id, note);
    }
  }
  return [...notes.values()];
}

/** Its words are still in the conversation when the note is deleted. */
function hasWords({ sessionId, quote }: PersonalNote): boolean {
  return sessionId !== null && quote !== null && quote !== '';
}

async function inWords<T>(call: Promise<T>): Promise<T> {
  try {
    return await call;
  } catch (error) {
    throw new Error(problemWords(error), { cause: error });
  }
}

/** What Personal knows about the user, by kind. `?n=` opens one note; `kind` and `q` survive a way back. */
export default function Memory(): ReactElement {
  const [params, setParams] = useSearchParams();
  const view = kindOf(params.get('kind'));
  const query = params.get('q') ?? '';
  const agent = usePersonalValue((state) => state?.agentName ?? PERSONAL.title);
  const { zone } = useTimes();
  const drafts = useNoteDrafts();
  const [arrival, setArrival] = useState<MemoryArrival | null>(null);
  const [deleted, setDeleted] = useState<readonly Deleted[]>([]);
  /** Deleted notes whose words the conversation still has; each one stands in its old place. */
  const [left, setLeft] = useState<readonly PersonalNote[]>([]);
  const search = useRef<Pick<HTMLElement, 'focus'>>(null);
  usePageSearch(search);
  const list = useRef<HTMLDivElement>(null);
  const focusList = (): HTMLElement | null => list.current?.querySelector<HTMLElement>('[role="region"]') ?? null;

  const live = useMemoryNotes(query);
  const lists = live.data?.lists;
  const found = useMemo(() => allOf(lists), [lists]);
  const rows = useKeptOrder(live.data?.query ?? '', { rows: found, left });
  const notes = useMemo(() => rows.map(shownNote), [rows]);
  const isLeft = useMemo(() => {
    const there = new Set(found.map((note) => note.id));
    return new Set(left.map((note) => note.id).filter((id) => !there.has(id)));
  }, [found, left]);

  const go = useCallback(
    (change: Record<string, string>): void => {
      setParams(
        (current) => {
          const next = new URLSearchParams(current);
          for (const [name, value] of Object.entries(change)) {
            if (value === '') next.delete(name);
            else next.set(name, value);
          }
          return next;
        },
        { replace: true },
      );
    },
    [setParams],
  );

  // A note that something points to: the filter and the search make way, and pages load until it is there.
  const wanted = params.get('n');
  const isAll = view === 'all' && query === '';
  const { data, error, isLoadingMore, loadMore } = live;
  /** The one that is done: its address goes away a moment later. */
  const opened = useRef<string | null>(null);
  useEffect(() => {
    if (wanted === null) opened.current = null;
    if (wanted === null || wanted === opened.current) return;
    if (!isAll) return go({ kind: '', q: '' });
    if (data === null || data.query !== '' || error !== null || isLoadingMore) return;
    if (found.some((note) => note.id === wanted)) setArrival({ id: wanted, from: null });
    else if (NOTE_KINDS.some((kind) => data.lists[kind].hasMore)) return loadMore();
    else toast.info(MEMORY_PAGE.notThere);
    opened.current = wanted;
    go({ n: '' });
  }, [wanted, isAll, data, error, isLoadingMore, loadMore, found, go]);

  const forgetLeft = (id: string): void => setLeft((current) => current.filter((note) => note.id !== id));
  const keepLeft = (note: PersonalNote): void => {
    if (hasWords(note)) setLeft((current) => [...current.filter(({ id }) => id !== note.id), note]);
  };

  const remove = (id: string): void => {
    const note = found.find((each) => each.id === id);
    if (note === undefined) return;
    keepLeft(note);
    forgetNote(id).then(
      (change) =>
        setDeleted((current) => [
          ...current,
          { key: String(change.id), kind: 'note', noteId: id, changeId: change.id },
        ]),
      (reason: unknown) => {
        forgetLeft(id);
        toast.error(MEMORY_PAGE.deleteFailed, { description: problemDetail(reason) });
      },
    );
  };

  const drop = (entries: readonly Deleted[]): void =>
    setDeleted((current) => current.filter((entry) => !entries.includes(entry)));

  const bringBack = async (entries: readonly Deleted[]): Promise<void> => {
    const back: Deleted[] = [];
    let failure: unknown = null;
    for (const entry of entries) {
      try {
        await undoChange(entry.changeId);
        back.push(entry);
      } catch (reason) {
        // An Undo whose answer got lost is not there a second time.
        if (personalProblem(reason) === 'gone') back.push(entry);
        else failure = reason;
      }
    }
    if (failure === null) return;
    drop(back);
    throw failure;
  };

  const undoLearned = async (change: NoteChange): Promise<void> => {
    const note = found.find((each) => each.id === change.noteId);
    const answer = await undoChange(change.id);
    if (answer === null && note !== undefined) keepLeft(note);
  };

  const edit = async (id: string, { text, kind }: MemoryEdit<NoteKind>): Promise<void> => {
    const note = found.find((each) => each.id === id);
    await inWords(
      changeNote(id, { ...(text === note?.text ? {} : { text }), ...(kind === note?.kind ? {} : { kind }) }),
    );
  };

  const total =
    lists === undefined || data?.query !== ''
      ? null
      : NOTE_KINDS.reduce((sum, kind) => sum + (lists[kind].total ?? 0), 0);
  return (
    <Page>
      <PersonalBarActions>
        <MemoryMenu
          notes={total}
          onDeleted={() => {
            setLeft([]);
            setDeleted([]);
          }}
        />
      </PersonalBarActions>
      <div className={styles.columns}>
        <MemorySide onUndo={undoLearned} onOpen={(n) => go({ n })} />
        <Panel padding="none" className={styles.list}>
          <div className={styles.tools}>
            <SearchBar
              view={view}
              onViewChange={(next) => {
                setArrival(null);
                go({ kind: next === 'all' ? '' : next });
              }}
              query={query}
              onQueryChange={(q) => go({ q })}
              searchRef={search}
            />
          </div>
          <MemoryAddRow
            key={drafts.host}
            kinds={MEMORY_KINDS}
            defaultKind={view === 'all' ? 'fact' : view}
            draft={drafts.add}
            onDraft={drafts.keepAdd}
            maxLength={PERSONAL_LIMITS.noteText}
            onAdd={async (input) => (await inWords(addNote(input))).id}
            onArrive={setArrival}
          />
          <div ref={list} className={styles.rows} data-busy={data !== null && data.query !== query ? '' : undefined}>
            <LiveList
              live={live}
              isEmpty={() => false}
              empty={{ title: '', description: '' }}
              failed={PERSONAL.load.notes}
              placeholder={<MemoryGroups notes={[]} kinds={MEMORY_KINDS} loading onEdit={edit} onDelete={remove} />}
            >
              {({ query: words, lists: shown }) => (
                <MemoryGroups
                  key={drafts.host}
                  notes={notes}
                  agent={agent}
                  zone={zone}
                  draft={drafts.edit}
                  onDraft={drafts.keepEdit}
                  kinds={MEMORY_KINDS}
                  view={view}
                  query={words}
                  isSearched
                  totals={Object.fromEntries(NOTE_KINDS.map((kind) => [kind, shown[kind].total ?? 0]))}
                  onMore={live.more}
                  loadingMore={live.loadingMore}
                  arrival={arrival}
                  limit={view === 'all' ? FIRST.all : FIRST.one}
                  maxLength={PERSONAL_LIMITS.noteText}
                  instead={(note) =>
                    isLeft.has(note.id) ? (
                      <LeftWords
                        note={left.find((each) => each.id === note.id)!}
                        onClose={() => forgetLeft(note.id)}
                        onRemoved={(sessionId) =>
                          setLeft((current) => current.filter((each) => each.sessionId !== sessionId))
                        }
                        returnFocus={focusList}
                      />
                    ) : null
                  }
                  onEdit={edit}
                  onPin={(id, pinned) => {
                    changeNote(id, { pinned }).catch((reason: unknown) => {
                      toast.error(MEMORY_PAGE.pinFailed, { description: problemDetail(reason) });
                    });
                  }}
                  onDelete={remove}
                  onClearSearch={() => go({ q: '' })}
                />
              )}
            </LiveList>
          </div>
        </Panel>
      </div>
      <UndoToast entries={deleted} kinds={UNDO_KINDS} onUndo={bringBack} onClose={drop} />
    </Page>
  );
}
