import {
  CircleCheck,
  CircleDot,
  CircleSlash,
  GitCommitHorizontal,
  GitMerge,
  GitPullRequest,
  GitPullRequestClosed,
  GitPullRequestDraft,
  type LucideIcon,
  Shield,
  ShieldEllipsis,
  ShieldExclamationPoint,
  ShieldOff,
  ShieldQuestionMark,
  ShieldX,
} from 'lucide-react';
import { type ReactElement, type ReactNode, useState } from 'react';

import { fill } from '../../../lib/chat-strings';
import { cn } from '../../../lib/cn';
import type { GithubRef } from '../../../lib/github-ref';
import { useGithubRef } from '../../../lib/github-refs';
import { GITHUB } from '../../../lib/github-strings';
import type { GhAdvisorySeverity, GhRefInfo, GhRefKind } from '../../../lib/github-types';
import { visibleText } from '../../../lib/link-rule';
import { Tooltip } from '../../arc/tooltip/tooltip';
import styles from './github-chip.module.css';

type Tone = 'secondary' | 'success' | 'violet' | 'danger' | 'warning' | 'muted';

interface Look {
  icon: LucideIcon;
  /** Changes with the glyph, so a new glyph mounts (and fades in) instead of recoloring the old one. */
  name: string;
  tone: Tone;
  /** What the chip is, for the tooltip and screen readers: "Merged pull request". */
  words: string;
}

const PARSE_ONLY: Record<GhRefKind, Look> = {
  pull: { icon: GitPullRequest, name: 'pull', tone: 'secondary', words: GITHUB.parseOnly.pull },
  issue: { icon: CircleDot, name: 'issue', tone: 'secondary', words: GITHUB.parseOnly.issue },
  commit: { icon: GitCommitHorizontal, name: 'commit', tone: 'secondary', words: GITHUB.parseOnly.commit },
  advisory: { icon: Shield, name: 'advisory', tone: 'secondary', words: GITHUB.parseOnly.advisory },
};

function severityTone(severity: GhAdvisorySeverity | null): Tone {
  if (severity === 'critical' || severity === 'high') return 'danger';
  if (severity === 'medium') return 'warning';
  return 'secondary';
}

function lookOf(kind: GhRefKind, info: GhRefInfo | null): Look {
  if (info === null) return PARSE_ONLY[kind];
  switch (info.kind) {
    case 'pull': {
      const words = GITHUB.pull[info.status];
      if (info.status === 'open') return { icon: GitPullRequest, name: 'pull-open', tone: 'success', words };
      if (info.status === 'draft') return { icon: GitPullRequestDraft, name: 'pull-draft', tone: 'muted', words };
      if (info.status === 'merged') return { icon: GitMerge, name: 'pull-merged', tone: 'violet', words };
      return { icon: GitPullRequestClosed, name: 'pull-closed', tone: 'danger', words };
    }
    case 'issue': {
      const words = GITHUB.issue[info.status];
      if (info.status === 'open') return { icon: CircleDot, name: 'issue-open', tone: 'success', words };
      if (info.status === 'completed') return { icon: CircleCheck, name: 'issue-completed', tone: 'violet', words };
      return { icon: CircleSlash, name: 'issue-not-planned', tone: 'muted', words };
    }
    case 'commit':
      return { icon: GitCommitHorizontal, name: 'commit-rich', tone: 'secondary', words: GITHUB.commit };
    case 'advisory': {
      const state = GITHUB.advisory[info.status];
      const words =
        info.severity === null
          ? state
          : fill(GITHUB.withSeverity, { words: state, level: GITHUB.severity[info.severity].toLowerCase() });
      const live = severityTone(info.severity);
      if (info.status === 'triage') return { icon: ShieldQuestionMark, name: 'advisory-triage', tone: live, words };
      if (info.status === 'draft') return { icon: ShieldEllipsis, name: 'advisory-draft', tone: live, words };
      if (info.status === 'published') {
        return { icon: ShieldExclamationPoint, name: 'advisory-published', tone: live, words };
      }
      if (info.status === 'closed') return { icon: ShieldX, name: 'advisory-closed', tone: 'muted', words };
      return { icon: ShieldOff, name: 'advisory-withdrawn', tone: 'muted', words };
    }
  }
}

export interface GithubChipProps {
  target: GithubRef;
  /** The address it opens; null: the same look, but not a link and not a tab stop. */
  href: string | null;
  /** 'full' (default): the chip is the link, with the title once GitHub answers. 'compact': after link words, ref only. */
  form?: 'full' | 'compact';
  /** False while the text around it still arrives: the chip shows the address alone and asks nothing. */
  lookup?: boolean;
  /** Compact only: the link words, drawn before the chip inside the one link. */
  children?: ReactNode;
  /** Compact only: the class of that link (not used when `href` is null). */
  className?: string;
}

/**
 * A github.com pull request, issue, commit or security advisory as GitHub draws it: the kind icon and `owner/repo#n`
 * from the address at once, then the state icon and the title when the host's `gh` lookup answers.
 */
export function GithubChip({
  target,
  href,
  form = 'full',
  lookup = true,
  children,
  className,
}: GithubChipProps): ReactElement {
  const info = useGithubRef(target.key, lookup);
  const [first] = useState(info);
  const look = lookOf(target.kind, info);
  const Icon = look.icon;
  const full = form === 'full';
  const title = info === null ? null : visibleText(info.title);
  const severity = full && info?.kind === 'advisory' ? info.severity : null;
  const tip = fill(GITHUB.tooltip, { words: look.words, text: title ?? target.label });
  const body = (
    <>
      <Icon key={look.name} className={styles.icon} data-tone={look.tone} strokeWidth={1.75} aria-hidden="true" />
      <bdi className={styles.ref}>{target.label}</bdi>
      {severity === null ? null : (
        <>
          <span className={styles.meta}>{GITHUB.severity[severity]}</span>
          <span className={styles.sep} aria-hidden="true">
            {GITHUB.separator}
          </span>
        </>
      )}
      {full && title !== null ? <bdi className={styles.title}>{title}</bdi> : null}
      <span className={styles.hidden}>{fill(GITHUB.hiddenTail, { words: look.words.toLowerCase() })}</span>
    </>
  );
  const chip = {
    className: styles.chip,
    'data-kind': target.kind,
    'data-form': form,
    'data-fresh': info !== null && info !== first ? '' : undefined,
  };
  if (full) {
    return (
      <Tooltip content={tip}>
        {href === null ? (
          <span {...chip}>{body}</span>
        ) : (
          <a {...chip} data-link="" href={href} target="_blank" rel="noreferrer">
            {body}
          </a>
        )}
      </Tooltip>
    );
  }
  const inner = (
    <>
      {children}
      <span {...chip}>{body}</span>
    </>
  );
  return (
    <Tooltip content={tip}>
      {href === null ? (
        <span className={styles.compact}>{inner}</span>
      ) : (
        <a className={cn(styles.compact, className)} data-link="" href={href} target="_blank" rel="noreferrer">
          {inner}
        </a>
      )}
    </Tooltip>
  );
}
