import { Fragment, type ReactNode, useMemo } from 'react';

import { githubSegments } from '../lib/github-ref';
import { GithubChip } from './arc-x/github-chip/github-chip';

/** Sent text with each github.com pull request, issue, commit or advisory address drawn as a chip that opens it. */
export function GithubText({ text }: { text: string }): ReactNode {
  const parts = useMemo(() => githubSegments(text), [text]);
  if (parts.length === 1 && typeof parts[0] === 'string') return parts[0];
  return parts.map((part, index) =>
    typeof part === 'string' ? (
      <Fragment key={index}>{part}</Fragment>
    ) : (
      <GithubChip key={index} target={part.ref} href={part.href} />
    ),
  );
}
