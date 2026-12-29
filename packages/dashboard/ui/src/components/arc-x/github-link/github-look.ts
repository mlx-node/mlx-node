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
  Tag,
} from 'lucide-react';

import { fill } from '../../../lib/chat-strings';
import { GITHUB } from '../../../lib/github-strings';
import type { GhAdvisorySeverity, GhIssueStatus, GhPullStatus, GhRefInfo, GhRefKind } from '../../../lib/github-types';

export type Tone = 'secondary' | 'success' | 'violet' | 'danger' | 'warning' | 'muted';

export interface Look {
  icon: LucideIcon;
  /** Changes with the glyph, so a new glyph mounts (and fades in) instead of recoloring the old one. */
  name: string;
  tone: Tone;
  /** What the ref is, for screen readers: "Merged pull request". */
  words: string;
}

const PARSE_ONLY: Record<GhRefKind, Look> = {
  pull: { icon: GitPullRequest, name: 'pull', tone: 'secondary', words: GITHUB.parseOnly.pull },
  issue: { icon: CircleDot, name: 'issue', tone: 'secondary', words: GITHUB.parseOnly.issue },
  commit: { icon: GitCommitHorizontal, name: 'commit', tone: 'secondary', words: GITHUB.parseOnly.commit },
  advisory: { icon: Shield, name: 'advisory', tone: 'secondary', words: GITHUB.parseOnly.advisory },
  release: { icon: Tag, name: 'release', tone: 'secondary', words: GITHUB.parseOnly.release },
};

export function severityTone(severity: GhAdvisorySeverity | null): Tone {
  if (severity === 'critical' || severity === 'high') return 'danger';
  if (severity === 'medium') return 'warning';
  return 'secondary';
}

function pullLook(status: GhPullStatus): Look {
  const words = GITHUB.pull[status];
  if (status === 'open') return { icon: GitPullRequest, name: 'pull-open', tone: 'success', words };
  if (status === 'draft') return { icon: GitPullRequestDraft, name: 'pull-draft', tone: 'muted', words };
  if (status === 'merged') return { icon: GitMerge, name: 'pull-merged', tone: 'violet', words };
  return { icon: GitPullRequestClosed, name: 'pull-closed', tone: 'danger', words };
}

function issueLook(status: GhIssueStatus): Look {
  const words = GITHUB.issue[status];
  if (status === 'open') return { icon: CircleDot, name: 'issue-open', tone: 'success', words };
  if (status === 'completed') return { icon: CircleCheck, name: 'issue-completed', tone: 'violet', words };
  return { icon: CircleSlash, name: 'issue-not-planned', tone: 'muted', words };
}

/** The mark of a pull request or an issue whose state is known. A state of the other kind reads as closed. */
export function itemLook(type: 'pull' | 'issue', state: GhPullStatus | GhIssueStatus): Look {
  if (type === 'pull') return pullLook(state === 'open' || state === 'draft' || state === 'merged' ? state : 'closed');
  return issueLook(state === 'open' || state === 'not-planned' ? state : 'completed');
}

/** The icon, its tone and the state words of a ref: from the address alone until GitHub answers. */
export function lookOf(kind: GhRefKind, info: GhRefInfo | null): Look {
  if (info === null) return PARSE_ONLY[kind];
  switch (info.kind) {
    case 'pull':
      return pullLook(info.status);
    case 'issue':
      return issueLook(info.status);
    case 'commit':
      return { icon: GitCommitHorizontal, name: 'commit-rich', tone: 'secondary', words: GITHUB.commit };
    case 'release':
      return { icon: Tag, name: 'release', tone: 'secondary', words: GITHUB.release[info.status] };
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
