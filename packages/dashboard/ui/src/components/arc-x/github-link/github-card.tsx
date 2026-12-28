import type { CSSProperties, ReactElement, ReactNode } from 'react';

import { fill } from '../../../lib/chat-strings';
import type { GithubRef } from '../../../lib/github-ref';
import { type GhRefStatus, useGithubRef, useGithubRefStatus } from '../../../lib/github-refs';
import { GITHUB } from '../../../lib/github-strings';
import type { GhLabel, GhRefInfo } from '../../../lib/github-types';
import { visibleText } from '../../../lib/link-rule';
import { webViewAvailable } from '../../../lib/web-view';
import { Badge, type BadgeColor, type BadgeTone } from '../../arc/badge/badge';
import { LinkActions } from '../link-actions/link-actions';
import styles from './github-card.module.css';
import { type Look, lookOf } from './github-look';

const DAY = new Intl.DateTimeFormat('en-US', { month: 'short', day: 'numeric' });
const DAY_YEAR = new Intl.DateTimeFormat('en-US', { month: 'short', day: 'numeric', year: 'numeric' });

/** "Nov 3" this year, "Nov 3, 2025" any other, as github.com writes them. */
function day(ms: number): string {
  return new Date(ms).getFullYear() === new Date().getFullYear() ? DAY.format(ms) : DAY_YEAR.format(ms);
}

interface Mark {
  text: string;
  tone?: BadgeTone;
  color?: BadgeColor;
}

/** The state badge (and an advisory's severity) of a rich card. */
function marks(info: GhRefInfo): Mark[] {
  switch (info.kind) {
    case 'pull': {
      const text = GITHUB.badge.pull[info.status];
      if (info.status === 'open') return [{ text, tone: 'success' }];
      if (info.status === 'merged') return [{ text, color: 'violet' }];
      if (info.status === 'closed') return [{ text, tone: 'danger' }];
      return [{ text }];
    }
    case 'issue': {
      const text = GITHUB.badge.issue[info.status];
      if (info.status === 'open') return [{ text, tone: 'success' }];
      if (info.status === 'completed') return [{ text, color: 'violet' }];
      return [{ text }];
    }
    case 'commit':
      return [];
    case 'release': {
      if (info.status === 'published') return [];
      const text = GITHUB.badge.release[info.status];
      if (info.status === 'latest') return [{ text, tone: 'success' }];
      return info.status === 'prerelease' ? [{ text, tone: 'warning' }] : [{ text }];
    }
    case 'advisory': {
      const state: Mark = { text: GITHUB.badge.advisory[info.status] };
      if (info.severity === null) return [state];
      const severity = GITHUB.severity[info.severity];
      if (info.severity === 'critical' || info.severity === 'high') return [state, { text: severity, tone: 'danger' }];
      if (info.severity === 'medium') return [state, { text: severity, tone: 'warning' }];
      return [state, { text: severity }];
    }
  }
}

/** The date of the top line: opened, committed, or published (else opened). */
function topDay(info: GhRefInfo): number | null {
  if (info.kind === 'commit') return info.committedAt;
  if (info.kind === 'advisory' || info.kind === 'release') return info.publishedAt ?? info.openedAt;
  return info.openedAt;
}

/** The muted words after the badges: who, and when it ended. */
function metaWords(info: GhRefInfo): string[] {
  const words: string[] = [];
  if (info.author !== null) {
    const by = info.kind === 'pull' || info.kind === 'issue' ? GITHUB.card.openedBy : GITHUB.card.by;
    words.push(fill(by, { login: info.author }));
  }
  if ((info.kind === 'pull' || info.kind === 'issue') && info.endedAt !== null) {
    const merged = info.kind === 'pull' && info.status === 'merged';
    words.push(fill(merged ? GITHUB.card.merged : GITHUB.card.closed, { date: day(info.endedAt) }));
  }
  if (info.kind === 'advisory' && info.cve !== null) words.push(info.cve);
  return words;
}

function Labels({ labels }: { labels: readonly GhLabel[] }): ReactNode {
  if (labels.length === 0) return null;
  return (
    <ul className={styles.labels}>
      {labels.map((label, index) => (
        <li
          key={`${index}-${label.name}`}
          className={styles.label}
          style={label.color === null ? undefined : ({ '--label-color': `#${label.color}` } as CSSProperties)}
        >
          <bdi>{label.name}</bdi>
        </li>
      ))}
    </ul>
  );
}

function Lines({ added, removed }: { added: number; removed: number }): ReactElement {
  return (
    <span className={styles.lines}>
      <span className={styles.hidden}>{fill(GITHUB.card.linesChanged, { added, removed })}</span>
      <span aria-hidden="true">
        <span className={styles.added}>{fill(GITHUB.card.added, { n: added })}</span>{' '}
        <span className={styles.removed}>{fill(GITHUB.card.removed, { n: removed })}</span>
      </span>
    </span>
  );
}

function Head({ look, children }: { look: Look; children: ReactNode }): ReactElement {
  const Icon = look.icon;
  return (
    <p className={styles.head}>
      <Icon className={styles.icon} data-tone={look.tone} strokeWidth={2} aria-hidden="true" />
      <span className={styles.title}>{children}</span>
    </p>
  );
}

/** The number or id after a title, as on github.com: `#886`, a GHSA id, a short sha, a tag. */
function idOf(target: GithubRef): ReactNode {
  if (target.kind === 'commit') return <span className={styles.code}>{target.id.slice(0, 7)}</span>;
  return target.kind === 'advisory' || target.kind === 'release' ? target.id : `#${target.id}`;
}

function Id({ target }: { target: GithubRef }): ReactElement {
  return <span className={target.kind === 'release' ? styles.tag : styles.id}>{idOf(target)}</span>;
}

function noteOf(status: GhRefStatus, ask: boolean): string {
  if (status === 'rich' || status === 'asking') return GITHUB.note.asking;
  if (status === 'idle') return ask ? GITHUB.note.asking : GITHUB.note.streaming;
  return GITHUB.note[status];
}

export interface GithubCardProps {
  target: GithubRef;
  /** The card may ask GitHub (once, then from the page store); false while the address may still be half typed. */
  ask: boolean;
  /** The address the link opens, for its Peek, browser and Copy actions. Null: no link, no actions. */
  href: string | null;
}

/** The link's actions as the card's last row, in the desktop app only. */
function Actions({ href }: { href: string | null }): ReactNode {
  if (href === null || !webViewAvailable()) return null;
  return <LinkActions url={href} className={styles.actions} />;
}

/**
 * What a GitHub link leads to, as a github.com hover card: repository and date with the state badge, state icon,
 * title and number, the start of the description, labels, then who opened it and when it ended. Read only. With no answer it names the kind,
 * the repository and the number, and why there is no more.
 */
export function GithubCard({ target, ask, href }: GithubCardProps): ReactElement {
  const info = useGithubRef(target.key, ask);
  const status = useGithubRefStatus(target.key);
  const look = lookOf(target.kind, info);
  const repo = `${target.owner}/${target.repo}`;
  if (info === null) {
    return (
      <div className={styles.card} data-github-card="parse-only">
        <p className={styles.repo}>
          <bdi>{repo}</bdi>
        </p>
        <Head look={look}>
          {GITHUB.parseOnly[target.kind]} <Id target={target} />
        </Head>
        <p className={styles.note}>{noteOf(status, ask)}</p>
        <Actions href={href} />
      </div>
    );
  }
  const date = topDay(info);
  const meta = metaWords(info);
  const badges = marks(info);
  const counted = info.kind === 'commit' || info.kind === 'pull' ? info : null;
  const lines = counted !== null && counted.additions !== null && counted.deletions !== null;
  return (
    <div className={styles.card} data-github-card="rich">
      <div className={styles.top}>
        <p className={styles.repo}>
          {date === null ? <bdi>{repo}</bdi> : fill(GITHUB.card.repoOn, { repo, date: day(date) })}
        </p>
        {badges.length > 0 ? (
          <span className={styles.badges}>
            {badges.map((mark) => (
              <Badge key={mark.text} size="sm" pill tone={mark.tone} color={mark.color}>
                {mark.text}
              </Badge>
            ))}
          </span>
        ) : null}
      </div>
      <Head look={look}>
        <bdi className={styles.titleText}>{visibleText(info.title)}</bdi>
        {/* A release with no name of its own is titled by its tag. */}
        {info.title === target.id ? null : (
          <>
            {' '}
            <Id target={target} />
          </>
        )}
      </Head>
      {info.excerpt === null ? null : <p className={styles.excerpt}>{visibleText(info.excerpt)}</p>}
      {info.kind === 'pull' || info.kind === 'issue' ? <Labels labels={info.labels} /> : null}
      {meta.length > 0 || lines ? (
        <div className={styles.foot}>
          {meta.length > 0 ? <span className={styles.meta}>{meta.join(GITHUB.card.separator)}</span> : null}
          {counted !== null && counted.additions !== null && counted.deletions !== null ? (
            <Lines added={counted.additions} removed={counted.deletions} />
          ) : null}
        </div>
      ) : null}
      <Actions href={href} />
    </div>
  );
}
