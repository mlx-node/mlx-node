// Served in place of the app's highlighted-code.tsx (src/build/portato-swap.ts). The real `HighlightedCode` starts a
// worker session and reads it with `useSyncExternalStore` and no server snapshot, so it cannot render at build time,
// and its worker must stay out of the site's scripts. This one draws the tokens the build made for the demos' code
// blocks (src/build/code-tokens.ts), as the app draws finished lines; any other block throws, since the site has no
// tokens for it.

import styles from '@dashboard/components/arc-x/code-panel/code-panel.module.css';
import type { CodeLang } from '@dashboard/lib/code-lang';
import type { CodeRole } from '@dashboard/lib/code-theme';
import { Fragment, type ReactNode } from 'react';
import { TOKENS } from 'virtual:code-tokens';

/** The class of each role, as in the app. A `variable` run is bare text: it takes the panel's own color. */
const ROLE_CLASS: Record<CodeRole, string | undefined> = {
  variable: undefined,
  comment: styles.roleComment,
  keyword: styles.roleKeyword,
  string: styles.roleString,
  number: styles.roleNumber,
  constant: styles.roleConstant,
  function: styles.roleFunction,
  type: styles.roleType,
  tag: styles.roleTag,
  attribute: styles.roleAttribute,
  property: styles.roleProperty,
  regexp: styles.roleRegexp,
  operator: styles.roleOperator,
  punctuation: styles.rolePunctuation,
  inserted: styles.roleInserted,
  deleted: styles.roleDeleted,
};

function tokens(line: readonly { role: CodeRole; text: string }[]): ReactNode {
  return line.map((token, index) => {
    const name = ROLE_CLASS[token.role];
    return name === undefined ? (
      token.text
    ) : (
      <span key={index} className={name}>
        {token.text}
      </span>
    );
  });
}

export function HighlightedCode({ code, language }: { code: string; language: CodeLang; ownText: boolean }): ReactNode {
  const lines = TOKENS.get(`${language}\n${code}`);
  if (lines === undefined) {
    throw new Error(`portato: a mock draws a ${language} code block, and the site has no build-time tokens for it`);
  }
  // Every line but the last ends in a line feed, in its own block; the last is open, as in the app's finished view.
  return lines.map((line, index) =>
    index === lines.length - 1 ? (
      <Fragment key={index}>{tokens(line)}</Fragment>
    ) : (
      <span key={index} className={styles.line}>
        {tokens(line)}
        {'\n'}
      </span>
    ),
  );
}
