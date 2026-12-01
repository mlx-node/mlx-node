import { memo, useEffect, useMemo, useSyncExternalStore, type ReactNode } from 'react';

import { CodeSession, type CodeLine, type CodeView } from '../../../lib/code-highlight';
import { CODE_LANGUAGES, type CodeLang } from '../../../lib/code-lang';
import type { CodeRole } from '../../../lib/code-theme';
import styles from './code-panel.module.css';

/** The class of each role. A `variable` run is bare text: it takes the panel's own color. */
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

/** One line as text and spans. The text is React text, so markup inside code stays text. */
function tokens(line: CodeLine): ReactNode {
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

/** A finished line, in its own block: a redraw lays out only the lines it changed. */
const Line = memo(function Line({ line }: { line: CodeLine }): ReactNode {
  return (
    <span className={styles.line}>
      {tokens(line)}
      {'\n'}
    </span>
  );
});

/** The open last line. */
const Tail = memo(function Tail({ line }: { line: CodeLine }): ReactNode {
  return tokens(line);
});

/** Finished lines never change, so a chunk that is full is drawn once. */
const Chunk = memo(function Chunk({ lines }: { lines: readonly CodeLine[] }): ReactNode {
  return lines.map((line, index) => <Line key={index} line={line} />);
});

export function CodeLines({ view }: { view: CodeView }): ReactNode {
  return (
    <>
      {view.chunks.map((lines, index) => (
        <Chunk key={index} lines={lines} />
      ))}
      {view.tail === null ? null : <Tail line={view.tail} />}
      {view.rest}
    </>
  );
}

/**
 * The code in syntax colors. It is the plain text until the tokenizer's worker answers, where there is no worker, and
 * past the caps of `lib/code-highlight.ts`; its text content is always exactly `code`. `ownText`: our own code wrote
 * the text, so longer lines are colored.
 */
export function HighlightedCode({
  code,
  language,
  ownText,
}: {
  code: string;
  language: CodeLang;
  ownText: boolean;
}): ReactNode {
  const grammar = CODE_LANGUAGES[language].grammar;
  const session = useMemo(() => new CodeSession(grammar, ownText), [grammar, ownText]);
  useSyncExternalStore(session.subscribe, session.getRevision);
  const view = session.view(code);

  useEffect(() => {
    session.want(code);
  }, [session, code]);

  useEffect(() => () => session.close(), [session]);

  if (view === null) return code;
  return <CodeLines view={view} />;
}
