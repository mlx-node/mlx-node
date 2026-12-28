import { type KeyboardEvent, type ReactElement, type ReactNode, useState } from 'react';

import { fill } from '../../../lib/chat-strings';
import { cn } from '../../../lib/cn';
import type { GithubRef } from '../../../lib/github-ref';
import { useGithubRef } from '../../../lib/github-refs';
import { GITHUB } from '../../../lib/github-strings';
import type { GhRefInfo } from '../../../lib/github-types';
import { visibleText } from '../../../lib/link-rule';
import { takeLinkClick } from '../../../lib/web-view';
import { HoverCard } from '../../arc/hover-card/hover-card';
import { GithubCard } from './github-card';
import styles from './github-link.module.css';
import { type Look, lookOf } from './github-look';

/** U+2060 WORD JOINER, spelled by code point so no formatter turns it into an invisible literal. */
const JOIN = String.fromCharCode(0x2060);

export interface GithubLinkProps {
  target: GithubRef;
  /** The address it opens; null: the same words, not a link, a tab stop that opens only the card. */
  href: string | null;
  /** The link's own words, drawn as written. Absent: a bare address, drawn as github.com draws one. */
  children?: ReactNode;
  /** False while the text around it still arrives: the link shows the address alone and asks nothing. */
  lookup?: boolean;
  /** The address is whole, so its card may ask GitHub when it opens even while `lookup` is false. */
  whole?: boolean;
  /** The anchor's class: the link look of the text around it. */
  className?: string;
}

/**
 * The state icon, then a word joiner, in one unbreakable run: the joiner holds the next character on the icon's line
 * (Chromium breaks after an inline SVG even before a joiner, so the two share the run), and the words after it wrap as
 * text. Unselectable, so a copied sha or address does not start with the joiner.
 */
function Glyph({ look }: { look: Look }): ReactElement {
  const Icon = look.icon;
  return (
    <span className={styles.glyph} aria-hidden="true">
      <Icon key={look.name} className={styles.icon} data-tone={look.tone} strokeWidth={2} />
      {JOIN}
    </span>
  );
}

/**
 * A bare address as github.com draws it: the state icon, the title and `#n` once GitHub answers; the label before.
 * The icon stays outside the title's `bdi`, so it leads in the paragraph's direction, whatever the title's.
 */
function BareWords({ target, info, look }: { target: GithubRef; info: GhRefInfo | null; look: Look }): ReactElement {
  if (target.kind === 'commit') {
    const sha = target.id.slice(0, 7);
    return (
      <>
        <Glyph look={look} />
        <span className={styles.code}>{info === null ? `${target.owner}/${target.repo}@${sha}` : sha}</span>
      </>
    );
  }
  if (target.kind === 'advisory' && info === null) {
    // One run with the icon: an id wider than the line would otherwise leave the icon alone above it.
    return (
      <span className={styles.id}>
        <Glyph look={look} />
        {target.id}
      </span>
    );
  }
  // A release's name is often its version alone, so the repository and the tag stay; the card has the name.
  if (info === null || target.kind === 'release') {
    return (
      <>
        <Glyph look={look} />
        {target.label}
      </>
    );
  }
  return (
    <>
      <Glyph look={look} />
      <bdi>{visibleText(info.title)}</bdi>{' '}
      <span className={styles.id}>{target.kind === 'advisory' ? target.id : `#${target.id}`}</span>
    </>
  );
}

/** Link words that are only `#n` naming the address's own pull request or issue: the words to draw with the repo. */
export function isShortRef(words: string, target: GithubRef): boolean {
  if (target.kind !== 'pull' && target.kind !== 'issue') return false;
  const text = words.trim();
  return text.length > 1 && text[0] === '#' && text.slice(1) === target.id;
}

const REPO_MAX = 24;

/**
 * `#n` link words as `repo#n` in one run that never breaks. A long repo is cut in the text, not by `text-overflow`:
 * Blink draws no underline under that ellipsis, so the link would read as two.
 */
export function ShortRef({ target }: { target: GithubRef }): ReactElement {
  const cut = target.repo.length > REPO_MAX;
  const shown = cut ? `${target.repo.slice(0, REPO_MAX - 1)}…` : target.repo;
  return (
    <span className={styles.id}>
      <span aria-hidden={cut ? 'true' : undefined}>{shown}</span>
      {cut ? <span className={styles.hidden}>{target.repo}</span> : null}#{target.id}
    </span>
  );
}

/** Enter and Space open the card of a ref that does not open, as they press a button. */
function press(event: KeyboardEvent<HTMLElement>): void {
  if (event.key !== 'Enter' && event.key !== ' ') return;
  event.preventDefault();
  event.currentTarget.click();
}

/**
 * A github.com pull request, issue, commit, release or security advisory link. A bare address reads as github.com
 * draws it; link words stay as written. Hover, keyboard focus or a tap opens a card with what GitHub says about it.
 */
export function GithubLink({
  target,
  href,
  children,
  lookup = true,
  whole = lookup,
  className,
}: GithubLinkProps): ReactElement {
  const info = useGithubRef(target.key, lookup);
  const [first] = useState(info);
  const look = lookOf(target.kind, info);
  const bare = children === undefined;
  // A release's words are the same before and after the answer, so they do not fade in again.
  const fresh = info !== null && info !== first && target.kind !== 'release';
  const body = (
    <>
      {bare ? (
        <span className={styles.words} data-fresh={fresh ? '' : undefined}>
          <BareWords target={target} info={info} look={look} />
        </span>
      ) : (
        children
      )}
      <span className={styles.hidden}>{fill(GITHUB.hiddenTail, { words: look.words.toLowerCase() })}</span>
    </>
  );
  return (
    // A link's click opens the page, so it never also pops the card; the still ref's click is how it opens.
    <HoverCard content={<GithubCard target={target} ask={lookup || whole} href={href} />} clickOpens={href === null}>
      {href === null ? (
        <span className={styles.still} data-github={target.kind} role="button" tabIndex={0} onKeyDown={press}>
          {body}
        </span>
      ) : (
        <a
          className={cn(styles.link, className)}
          data-github={target.kind}
          href={href}
          target="_blank"
          rel="noreferrer"
          onClick={(event) => takeLinkClick(event, href)}
        >
          {body}
        </a>
      )}
    </HoverCard>
  );
}
