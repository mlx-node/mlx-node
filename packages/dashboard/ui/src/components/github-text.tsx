import { Fragment, type ReactNode, useMemo } from 'react';

import { githubSegments } from '../lib/github-ref';
import { GithubLink } from './arc-x/github-link/github-link';

/** Sent text with each github.com pull request, issue, commit, release or advisory address drawn as a GitHub link. */
export function GithubText({ text }: { text: string }): ReactNode {
  const parts = useMemo(() => githubSegments(text), [text]);
  if (parts.length === 1 && typeof parts[0] === 'string') return parts[0];
  return parts.map((part, index) =>
    typeof part === 'string' ? (
      <Fragment key={index}>{part}</Fragment>
    ) : (
      <GithubLink key={index} target={part.ref} href={part.href} />
    ),
  );
}
