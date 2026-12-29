/** A call of the `mlx_github` tools as an activity row, with the inbox, list, item or checks it answered. */

import {
  Bell,
  CircleCheck,
  CircleDashed,
  CircleMinus,
  CircleQuestionMark,
  CircleSlash,
  CircleX,
  type LucideIcon,
} from 'lucide-react';
import type { ReactElement, ReactNode } from 'react';

import { CHAT, fill } from '../lib/chat-strings';
import { githubRef } from '../lib/github-ref';
import type {
  GithubBlock,
  GithubChecks,
  GithubCounts,
  GithubCheckState,
  GithubInbox,
  GithubItem,
  GithubNotification,
  GithubResult,
  GithubRow,
  GithubRowChecks,
  GithubSection,
} from '../lib/github-result-text';
import { GITHUB_THREAD } from '../lib/github-strings';
import type { GithubCall } from '../lib/github-tools';
import {
  checksDetail,
  githubErrorText,
  githubPage,
  hostOf,
  inboxDetail,
  isGithubPage,
  listDetail,
  unlistedChecks,
} from '../lib/github-view';
import { visibleText } from '../lib/link-rule';
import type { TranscriptEntry } from '../lib/types';
import { takeLinkClick } from '../lib/web-view';
import { GithubMark } from './arc-x/brand-mark/brand-mark';
import { CodePanel } from './arc-x/code-panel/code-panel';
import { GithubLink } from './arc-x/github-link/github-link';
import { itemLook, type Tone } from './arc-x/github-link/github-look';
import { ToolCall, type ToolStatus } from './arc-x/tool-call/tool-call';
import styles from './github-thread.module.css';
import { BlockedText, durationOf, toolStatus } from './tool-rows';

type ToolEntry = Extract<TranscriptEntry, { kind: 'tool' }>;

interface Mark {
  icon: LucideIcon;
  tone: Tone;
  words: string;
}

const CHECK_MARKS: Record<GithubCheckState | 'none' | 'not-available', Omit<Mark, 'words'>> = {
  failed: { icon: CircleX, tone: 'danger' },
  running: { icon: CircleDashed, tone: 'warning' },
  passed: { icon: CircleCheck, tone: 'success' },
  skipped: { icon: CircleSlash, tone: 'muted' },
  none: { icon: CircleMinus, tone: 'muted' },
  'not-available': { icon: CircleQuestionMark, tone: 'muted' },
};

const NOTIFICATION_MARK: Mark = { icon: Bell, tone: 'muted', words: GITHUB_THREAD.notification };

function checksMark(state: GithubRowChecks): Mark {
  return { ...CHECK_MARKS[state], words: GITHUB_THREAD.checkState[state] };
}

function checksState(counts: GithubCounts | null): GithubRowChecks {
  if (counts === null) return 'not-available';
  const { failed, running, passed, skipped } = counts;
  if (failed > 0) return 'failed';
  if (running > 0) return 'running';
  return passed + skipped > 0 ? 'passed' : 'none';
}

/** `2026-12-30T09:15` as the row writes it. */
function when(at: string | null): string | null {
  return at === null ? null : at.replace('T', ' ');
}

/** A reference: a pull request or an issue with its hover card, anything else as a plain link. */
function Ref({ text, type, href }: { text: string; type: string; href?: string }): ReactElement {
  const url = href ?? githubPage(text, type);
  const target = url === null ? null : githubRef(url);
  if (url === null) return <span>{text}</span>;
  if (target === null) {
    return (
      <a
        className={`link ${styles.link}`}
        href={url}
        target="_blank"
        rel="noreferrer"
        onClick={(event) => takeLinkClick(event, url)}
      >
        {text}
      </a>
    );
  }
  return (
    <GithubLink target={target} href={url} lookup={false} whole className={styles.link}>
      {text}
    </GithubLink>
  );
}

/** One line with its state mark: the title, then what else is known in small words. */
function Line(props: { mark: Mark; title: ReactNode; strong?: boolean; children?: ReactNode }): ReactElement {
  const { mark } = props;
  const { icon: Icon, tone, words } = mark;
  return (
    <div className={styles.row}>
      <Icon className={styles.icon} data-tone={tone} strokeWidth={2} aria-hidden="true" />
      <div className={styles.text}>
        <span className={styles.title} data-strong={props.strong === true ? '' : undefined}>
          {props.title}
        </span>
        <span className={styles.meta}>
          <span className="sr-only">{words}</span>
          {props.children}
        </span>
      </div>
    </div>
  );
}

function Meta({ words }: { words: ReadonlyArray<string | null | false> }): ReactNode {
  return words.map((word) => (word === null || word === false ? null : <span key={word}>{word}</span>));
}

function ItemRows({ rows }: { rows: readonly GithubRow[] }): ReactElement {
  return (
    <ul className={styles.list}>
      {rows.map((row) => (
        <li key={row.ref}>
          <Line mark={itemLook(row.type, row.state)} title={<bdi>{visibleText(row.title)}</bdi>}>
            <Ref text={row.ref} type={row.type} />
            <Meta
              words={[
                row.by !== null && fill(GITHUB_THREAD.by, { login: row.by }),
                row.review === null ? null : GITHUB_THREAD.review[row.review],
                row.checks === null ? null : GITHUB_THREAD.checkState[row.checks],
                row.private && GITHUB_THREAD.private,
                when(row.updated),
              ]}
            />
          </Line>
        </li>
      ))}
    </ul>
  );
}

function NotificationRows({ rows }: { rows: readonly GithubNotification[] }): ReactElement {
  return (
    <ul className={styles.list}>
      {rows.map((row, index) => (
        <li key={`${index}-${row.ref}`}>
          <Line mark={NOTIFICATION_MARK} strong={row.unread} title={<bdi>{visibleText(row.title)}</bdi>}>
            <Ref text={row.ref} type={row.type} />
            <Meta
              words={[
                row.unread && GITHUB_THREAD.unread,
                row.reason.split('-').join(' ').split('_').join(' '),
                row.private && GITHUB_THREAD.private,
                when(row.updated),
              ]}
            />
          </Line>
        </li>
      ))}
    </ul>
  );
}

function Section<T>(props: {
  title: string;
  section: GithubSection<T> | null;
  children: (rows: readonly T[]) => ReactNode;
}): ReactNode {
  const { section } = props;
  if (section !== null && section.total === 0) return null;
  return (
    <section className={styles.section} aria-label={props.title}>
      <p className={styles.sectionHead}>
        <span>{props.title}</span>
        <span className={styles.sectionNote}>
          {section === null
            ? GITHUB_THREAD.notAvailable
            : section.rows.length < section.total
              ? fill(GITHUB_THREAD.sectionShown, { shown: section.rows.length, total: section.total })
              : section.total}
        </span>
      </p>
      {section === null ? null : props.children(section.rows)}
    </section>
  );
}

function InboxBody({ inbox }: { inbox: GithubInbox }): ReactElement {
  const { sections } = GITHUB_THREAD;
  const items = (rows: readonly GithubRow[]): ReactNode => <ItemRows rows={rows} />;
  return (
    <div className={styles.body}>
      <Section title={sections.reviews} section={inbox.reviews}>
        {items}
      </Section>
      <Section title={sections.pulls} section={inbox.pulls}>
        {items}
      </Section>
      <Section title={sections.issues} section={inbox.issues}>
        {items}
      </Section>
      <Section title={sections.notifications} section={inbox.notifications}>
        {(rows) => <NotificationRows rows={rows} />}
      </Section>
    </div>
  );
}

function blockWords(block: GithubBlock): string {
  if (block.kind === 'text') return GITHUB_THREAD.description;
  return block.state === null ? GITHUB_THREAD.commented : GITHUB_THREAD.reviewState[block.state];
}

function ItemBody({ item }: { item: GithubItem }): ReactElement {
  const { pull } = item;
  return (
    <div className={styles.body}>
      <Line mark={itemLook(item.type, item.state)} strong title={<bdi>{visibleText(item.title)}</bdi>}>
        <Ref text={item.ref} type={item.type} />
        <Meta
          words={[
            item.by !== null && fill(GITHUB_THREAD.by, { login: item.by }),
            item.private && GITHUB_THREAD.private,
            when(item.updated),
            item.labels.length > 0 && item.labels.join(', '),
          ]}
        />
      </Line>
      {pull === null ? null : (
        <Line mark={checksMark(checksState(pull.checks))} title={checksDetail(pull.checks)}>
          <Meta
            words={[
              pull.review === null ? null : GITHUB_THREAD.review[pull.review],
              pull.merge === null ? null : GITHUB_THREAD.merge[pull.merge],
              fill(GITHUB_THREAD.changes, { added: pull.additions, removed: pull.deletions }),
              pull.files === 1 ? GITHUB_THREAD.oneFile : fill(GITHUB_THREAD.files, { n: pull.files }),
            ]}
          />
        </Line>
      )}
      {item.blocks.map((block, index) => (
        <div key={index} className={styles.block}>
          <p className={styles.blockHead}>
            <span>
              <span className={styles.blockBy}>{block.by ?? GITHUB_THREAD.someone}</span> {blockWords(block)}
              {block.continued ? `, ${GITHUB_THREAD.continued}` : ''}
            </span>
            <span>{when(block.at)}</span>
          </p>
          {block.text === '' ? null : (
            <CodePanel code={block.text} label={block.by ?? GITHUB_THREAD.someone} maxLines={8} wrap />
          )}
        </div>
      ))}
      <p className={styles.meta}>
        <Meta
          words={[
            item.comments === 1 ? GITHUB_THREAD.oneComment : fill(GITHUB_THREAD.comments, { n: item.comments }),
            item.parts > 1 && fill(GITHUB_THREAD.part, { part: item.part, parts: item.parts }),
          ]}
        />
      </p>
    </div>
  );
}

function ChecksBody({ checks }: { checks: GithubChecks }): ReactElement {
  const { counts } = checks;
  const total = counts.failed + counts.running + counts.passed + counts.skipped;
  const type = checks.target.includes('#') ? 'pull' : 'branch';
  const unlisted = unlistedChecks(checks);
  return (
    <div className={styles.body}>
      <Line mark={checksMark(checks.state)} strong title={<bdi>{visibleText(checks.title)}</bdi>}>
        <Ref text={checks.target} type={type} />
        <Meta words={[checks.commit, checks.private && GITHUB_THREAD.private]} />
      </Line>
      {checks.rows.length === 0 ? null : (
        <ul className={styles.list}>
          {checks.rows.map((row, index) => (
            <li key={`${index}-${row.name}`}>
              <Line
                mark={{ ...CHECK_MARKS[row.state], words: GITHUB_THREAD.check[row.state] }}
                title={
                  isGithubPage(row.link) ? (
                    <Ref text={visibleText(row.name)} type="check" href={row.link} />
                  ) : (
                    visibleText(row.name)
                  )
                }
              >
                {row.link === null || isGithubPage(row.link) ? null : (
                  <Ref text={hostOf(row.link)} type="check" href={row.link} />
                )}
                {row.about === null ? null : <span>{visibleText(row.about)}</span>}
              </Line>
            </li>
          ))}
        </ul>
      )}
      {unlisted === null ? null : <p className={styles.meta}>{unlisted}</p>}
      {checks.rows.length < total ? (
        <p className={styles.meta}>{fill(GITHUB_THREAD.listedChecks, { shown: checks.rows.length, n: total })}</p>
      ) : null}
    </div>
  );
}

function resultView(result: Exclude<GithubResult, { kind: 'error' }>): { detail: string; body: ReactNode } {
  switch (result.kind) {
    case 'inbox':
      return { detail: inboxDetail(result), body: <InboxBody inbox={result} /> };
    case 'list':
      return { detail: listDetail(result), body: result.rows.length > 0 ? <ItemRows rows={result.rows} /> : undefined };
    case 'item':
      return { detail: itemLook(result.type, result.state).words, body: <ItemBody item={result} /> };
    case 'checks':
      return { detail: checksDetail(result.counts), body: <ChecksBody checks={result} /> };
  }
}

export function GithubActivityRow(props: {
  entry: ToolEntry;
  call: GithubCall;
  result: GithubResult | null;
  live: boolean;
}): ReactElement {
  const { entry, call, result } = props;
  const mapped = toolStatus(entry.status);
  const words = GITHUB_THREAD[call.kind];
  const title =
    call.kind === 'search'
      ? call.query
      : call.kind === 'read'
        ? call.ref
        : call.kind === 'checks'
          ? call.target
          : undefined;

  let status: ToolStatus = mapped.status;
  let statusText: string | undefined;
  let name: string = words.done;
  let detail: string | undefined;
  let body: ReactNode = undefined;
  const raw = (): ReactNode =>
    entry.output === undefined || entry.output === '' ? undefined : (
      <CodePanel code={entry.output} label={CHAT.output} maxLines={8} wrap />
    );

  if (mapped.status === 'running' || mapped.status === 'pending') {
    if (props.live) name = words.running;
    else {
      status = 'other';
      statusText = 'not finished';
    }
  } else if (entry.blocked !== undefined) {
    status = 'failed';
    name = CHAT.hook.blockedWord;
    detail = CHAT.hook.blockedBy;
    body = <BlockedText text={entry.blocked} />;
  } else if (result?.kind === 'error') {
    status = 'failed';
    name = words.failed;
    detail = githubErrorText(result.code);
    body = <p className="m-0 text-body text-secondary">{githubErrorText(result.code)}</p>;
  } else if (mapped.status === 'failed' || mapped.status === 'other' || (result === null && entry.truncated !== true)) {
    status = 'failed';
    name = words.failed;
    detail = GITHUB_THREAD.failed;
    body = raw();
  } else if (result === null) {
    body = raw();
  } else {
    ({ detail, body } = resultView(result));
  }

  return (
    <ToolCall
      name={name}
      nameStyle="word"
      icon={<GithubMark size={14} />}
      title={title}
      status={status}
      statusText={statusText}
      detail={detail}
      durationMs={status === 'running' || status === 'pending' ? null : durationOf(entry)}
      ts={entry.ts}
      body={body}
      truncated={entry.truncated}
      defaultOpen={false}
      live={props.live && status === 'running'}
    />
  );
}
