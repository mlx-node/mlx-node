import { ArrowUpRight, SearchX } from 'lucide-react';
import {
  type KeyboardEvent,
  memo,
  type ReactElement,
  type RefObject,
  useDeferredValue,
  useEffect,
  useId,
  useLayoutEffect,
  useMemo,
  useRef,
  useState,
} from 'react';

import { ButtonLink } from '../../components/arc-x/button-link/button-link';
import { CodePanel } from '../../components/arc-x/code-panel/code-panel';
import { CompactField } from '../../components/arc-x/compact-field/compact-field';
import { Disclosure } from '../../components/arc-x/disclosure/disclosure';
import { KeyValue } from '../../components/arc-x/key-value/key-value';
import { Placeholder } from '../../components/arc-x/placeholder/placeholder';
import { Alert } from '../../components/arc/alert/alert';
import { Button } from '../../components/arc/button/button';
import { EmptyState } from '../../components/arc/empty-state/empty-state';
import { SearchField } from '../../components/arc/search-field/search-field';
import { Select } from '../../components/arc/select/select';
import { fill } from '../../lib/chat-strings';
import {
  entryCount,
  entryKey,
  filterGroups,
  type LicenseData,
  type LicenseEntry,
  type LicenseGroup,
  licenseCounts,
  LICENSES_FILE,
  queryWords,
  readLicenseData,
} from '../../lib/licenses';
import { LICENSES } from '../../lib/licenses-strings';
import { usePageSearch } from '../../shell/hotkeys';
import { PageSection } from '../../shell/page';
import { useScrollRoot } from '../../shell/scroll-root';
import local from './licenses.module.css';
import styles from './settings.module.css';

const ALL = 'all';
const TEXT_LINES = 24;
const LOADING_ROWS = 8;

type Load = { state: 'loading' } | { state: 'failed'; retrying: boolean } | { state: 'ready'; data: LicenseData };

let cached: LicenseData | null = null;

async function fetchLicenses(): Promise<LicenseData | null> {
  try {
    const response = await fetch(`/${LICENSES_FILE}`, { cache: 'no-cache' });
    // A missing root file answers index.html with 200, so the type decides, not the status.
    const type = response.headers.get('content-type') ?? '';
    if (!response.ok || !type.startsWith('application/json')) return null;
    return readLicenseData(await response.json());
  } catch {
    return null;
  }
}

function useLicenses(): { load: Load; retry: () => void } {
  const [load, setLoad] = useState<Load>(() =>
    cached === null ? { state: 'loading' } : { state: 'ready', data: cached },
  );
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    if (cached !== null) return;
    let live = true;
    void fetchLicenses().then((data) => {
      if (!live) return;
      if (data !== null) cached = data;
      setLoad(data === null ? { state: 'failed', retrying: false } : { state: 'ready', data });
    });
    return () => {
      live = false;
    };
  }, [attempt]);
  // The alert stays while a retry runs, so its button keeps focus.
  const retry = (): void => {
    setLoad({ state: 'failed', retrying: true });
    setAttempt((value) => value + 1);
  };
  return { load, retry };
}

function versioned(entry: LicenseEntry): string {
  return entry.version === undefined ? entry.name : `${entry.name} ${entry.version}`;
}

function RowTitle({ entry }: { entry: LicenseEntry }): ReactElement {
  return (
    <span className={local.rowTitle}>
      <span className={local.name} title={entry.name}>
        {entry.name}
      </span>
      {entry.version === undefined ? null : (
        <>
          <span className={local.gap}> </span>
          <span className={local.version}>{entry.version}</span>
        </>
      )}
      <span className={local.gap}> </span>
      <span className={local.license}>{entry.license}</span>
    </span>
  );
}

function ExternalLink({ href, label, children }: { href: string; label: string; children: string }): ReactElement {
  return (
    <ButtonLink href={href} variant="ghost" size="sm" label={label}>
      {children}
      <ArrowUpRight size={14} strokeWidth={1.75} aria-hidden="true" />
    </ButtonLink>
  );
}

const Row = memo(function Row({ entry, texts }: { entry: LicenseEntry; texts: readonly string[] }): ReactElement {
  const links: ReactElement[] = [];
  if (entry.terms !== undefined) {
    links.push(
      <ExternalLink key="terms" href={entry.terms} label={fill(LICENSES.termsLabel, { name: entry.name })}>
        {LICENSES.terms}
      </ExternalLink>,
    );
  }
  if (entry.homepage !== undefined) {
    links.push(
      <ExternalLink key="homepage" href={entry.homepage} label={fill(LICENSES.homepageLabel, { name: entry.name })}>
        {LICENSES.homepage}
      </ExternalLink>,
    );
  }
  if (entry.source !== undefined) {
    links.push(
      <ExternalLink key="source" href={entry.source} label={fill(LICENSES.sourceLabel, { name: entry.name })}>
        {LICENSES.source}
      </ExternalLink>,
    );
  }
  return (
    <Disclosure title={<RowTitle entry={entry} />} stickyTop={`var(${BAR_HEIGHT}, 0px)`}>
      <div className={local.detail}>
        {entry.note === undefined ? null : <p className={local.note}>{entry.note}</p>}
        {links.length === 0 ? null : <div className={local.links}>{links}</div>}
        {entry.file === undefined ? null : (
          <KeyValue
            layout="rows"
            items={[
              {
                key: 'file',
                label: LICENSES.noticesFile,
                value: entry.file,
                hint: LICENSES.noticesFileHint,
                mono: true,
                copy: entry.file,
              },
            ]}
          />
        )}
        {entry.texts.map((index) => (
          <CodePanel
            key={index}
            code={texts[index] ?? ''}
            label={fill(LICENSES.textLabel, { name: versioned(entry) })}
            wrap
            maxLines={TEXT_LINES}
            keepToggleInPlace
          />
        ))}
      </div>
    </Disclosure>
  );
});

function GroupSection({
  group,
  total,
  texts,
}: {
  group: LicenseGroup;
  total: number;
  texts: readonly string[];
}): ReactElement {
  const id = useId();
  const words = LICENSES.groups[group.id];
  // A count in the line would read as the rows below it, so it shows only while every row of the group does.
  const counted = words.description.includes('{n}');
  const description = counted && group.entries.length !== total ? null : fill(words.description, { n: total });
  return (
    <section className={styles.group} aria-labelledby={id}>
      <div className={styles.groupHead}>
        <h3 id={id} className={styles.groupTitle}>
          {words.title}
        </h3>
        {description === null ? null : <p className={styles.groupDescription}>{description}</p>}
      </div>
      <ul className={local.list}>
        {group.entries.map((entry) => (
          <li key={entryKey(group.id, entry)} className={local.item}>
            <Row entry={entry} texts={texts} />
          </li>
        ))}
      </ul>
    </section>
  );
}

/** Up, Down, Home and End move between row headers, across groups; every header stays in the Tab order too. */
function moveBetweenRows(event: KeyboardEvent<HTMLDivElement>): void {
  const keys = ['ArrowDown', 'ArrowUp', 'Home', 'End'];
  if (!keys.includes(event.key) || event.altKey || event.metaKey || event.ctrlKey) return;
  const headers = [...event.currentTarget.querySelectorAll<HTMLButtonElement>('li > div > button[aria-expanded]')];
  const at = headers.indexOf(event.target as HTMLButtonElement);
  if (at === -1) return;
  const last = headers.length - 1;
  const next =
    event.key === 'Home'
      ? 0
      : event.key === 'End'
        ? last
        : event.key === 'ArrowDown'
          ? Math.min(last, at + 1)
          : Math.max(0, at - 1);
  event.preventDefault();
  headers[next]?.focus();
}

const BAR_HEIGHT = '--licenses-bar-height';

/**
 * Whether the bar is stuck, and its height on the scroll root: the open rows' headers pin under it, and the root's
 * scroll padding keeps a row that keyboard focus scrolls to out from under it. The padding is the bar alone, so a
 * pinned header counts as in view and focusing it does not scroll the page.
 */
function useStickyBar(): {
  sentinel: RefObject<HTMLDivElement | null>;
  bar: RefObject<HTMLDivElement | null>;
  stuck: boolean;
} {
  const root = useScrollRoot();
  const sentinel = useRef<HTMLDivElement | null>(null);
  const bar = useRef<HTMLDivElement | null>(null);
  const [stuck, setStuck] = useState(false);
  useLayoutEffect(() => {
    const node = bar.current;
    if (node === null || root === null) return;
    const write = (): void => {
      const height = Math.round(node.getBoundingClientRect().height);
      root.style.setProperty(BAR_HEIGHT, `${height}px`);
      root.style.scrollPaddingTop = `${height}px`;
    };
    write();
    const observer = typeof ResizeObserver === 'undefined' ? null : new ResizeObserver(write);
    observer?.observe(node, { box: 'border-box' });
    return () => {
      observer?.disconnect();
      root.style.removeProperty(BAR_HEIGHT);
      root.style.scrollPaddingTop = '';
    };
  }, [root]);
  useEffect(() => {
    const node = sentinel.current;
    if (node === null || typeof IntersectionObserver === 'undefined') return;
    const observer = new IntersectionObserver(
      (entries) => {
        const entry = entries[entries.length - 1];
        if (entry !== undefined) setStuck(!entry.isIntersecting);
      },
      { root },
    );
    observer.observe(node);
    return () => observer.disconnect();
  }, [root]);
  return { sentinel, bar, stuck };
}

function LicensesList({ data }: { data: LicenseData }): ReactElement {
  const [query, setQuery] = useState('');
  const [license, setLicense] = useState(ALL);
  const searchRef = useRef<HTMLInputElement | null>(null);
  usePageSearch(searchRef);
  const { sentinel, bar, stuck } = useStickyBar();

  const deferredQuery = useDeferredValue(query);
  const total = useMemo(() => entryCount(data.groups), [data]);
  const counts = useMemo(() => licenseCounts(data), [data]);
  const groupTotals = useMemo(() => new Map(data.groups.map((group) => [group.id, group.entries.length])), [data]);
  const words = useMemo(() => queryWords(deferredQuery), [deferredQuery]);
  const groups = useMemo(() => filterGroups(data, words, license), [data, words, license]);
  const shown = entryCount(groups);

  const options = useMemo(
    () => [
      { value: ALL, label: LICENSES.filterAll },
      ...counts.map((item) => ({
        value: item.license,
        label: fill(LICENSES.filterOption, { license: item.license, n: item.count }),
      })),
    ],
    [counts],
  );

  const clearSearch = (): void => {
    setQuery('');
    searchRef.current?.focus();
  };
  const showAll = (): void => setLicense(ALL);
  const clearBoth = (): void => {
    setLicense(ALL);
    clearSearch();
  };
  const trimmed = deferredQuery.trim();
  const countWidth = `${2 * String(total).length + 4}ch`;

  let empty: ReactElement | null = null;
  if (groups.length === 0) {
    const [description, action, onAction] =
      trimmed.length === 0
        ? [fill(LICENSES.emptyFilter, { license }), LICENSES.emptyFilterAction, showAll]
        : license === ALL
          ? [fill(LICENSES.emptyDescription, { query: trimmed, n: total }), LICENSES.emptyAction, clearSearch]
          : [fill(LICENSES.emptyBoth, { license, query: trimmed }), LICENSES.emptyBothAction, clearBoth];
    empty = (
      <EmptyState
        icon={<SearchX size={24} strokeWidth={1.5} />}
        title={LICENSES.emptyTitle}
        description={description}
        action={
          <Button variant="secondary" onClick={onAction}>
            {action}
          </Button>
        }
      />
    );
  }

  return (
    <>
      <div className={local.head}>
        <PageSection title={LICENSES.title} description={fill(LICENSES.description, { n: total })}>
          {null}
        </PageSection>
        <div ref={sentinel} className={local.sentinel} aria-hidden="true" />
      </div>
      <div ref={bar} className={local.toolbar} data-stuck={stuck ? '' : undefined}>
        <CompactField className={local.search}>
          <SearchField
            ref={searchRef}
            label={LICENSES.searchLabel}
            placeholder={LICENSES.searchPlaceholder}
            value={query}
            onValueChange={setQuery}
          />
        </CompactField>
        <CompactField className={local.filter}>
          <Select
            label={LICENSES.filterLabel}
            options={options}
            value={license}
            onValueChange={setLicense}
            menuWidth="content"
          />
        </CompactField>
        <p role="status" className={local.count} style={{ minWidth: countWidth }}>
          {fill(LICENSES.count, { shown, total })}
        </p>
      </div>
      {empty ?? (
        <div className={local.groups} onKeyDown={moveBetweenRows}>
          {groups.map((group) => (
            <GroupSection key={group.id} group={group} total={groupTotals.get(group.id) ?? 0} texts={data.texts} />
          ))}
        </div>
      )}
    </>
  );
}

/** The loaded page's boxes with bones in them, so nothing moves when the list lands. */
function LoadingList(): ReactElement {
  return (
    <>
      <div className={local.loadingHead}>
        <div className={local.loadingTitle}>
          <Placeholder width="40%" />
        </div>
        <Placeholder width="60%" />
      </div>
      <div className={local.toolbar}>
        <div className={local.search}>
          <Placeholder height="var(--control-height-md)" radius="control" />
        </div>
        <div className={local.filter}>
          <Placeholder height="var(--control-height-md)" radius="control" />
        </div>
        <div className={local.count}>
          <Placeholder width="8ch" />
        </div>
      </div>
      <div className={styles.group}>
        <div className={styles.groupHead}>
          <div className={styles.groupTitle}>
            <Placeholder width="30%" />
          </div>
          <div className={styles.groupDescription}>
            <Placeholder width="50%" />
          </div>
        </div>
        <div className={local.list}>
          {Array.from({ length: LOADING_ROWS }, (_, index) => (
            <div key={index} className={local.loadingRow}>
              <Placeholder width={`${40 + ((index * 17) % 35)}%`} />
              <Placeholder width={40} />
            </div>
          ))}
        </div>
      </div>
    </>
  );
}

/** Settings, Licenses: the third-party software Portato ships, from the build's `third-party-licenses.json`. */
export function LicensesTab(): ReactElement {
  const { load, retry } = useLicenses();
  return (
    <div className={`${styles.body} ${local.body}`} aria-busy={load.state === 'loading' ? 'true' : undefined}>
      {load.state === 'loading' ? <LoadingList /> : null}
      {load.state === 'failed' ? (
        <Alert tone="danger" title={LICENSES.errorTitle}>
          <span className={local.errorBody}>
            {LICENSES.errorBody}
            <Button variant="secondary" size="sm" loading={load.retrying} onClick={retry}>
              {LICENSES.errorAction}
            </Button>
          </span>
        </Alert>
      ) : null}
      {load.state === 'ready' ? <LicensesList data={load.data} /> : null}
    </div>
  );
}
