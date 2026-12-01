import { animate } from 'motion/react';
import { useLayoutEffect, useRef, useState, type CSSProperties, type ReactElement } from 'react';

import { cn } from '../../../lib/cn';
import type { CodeLang } from '../../../lib/code-lang';
import { CopyButton } from '../../arc/copy-button/copy-button';
import { motionX } from '../motion/motion';
import { useStaticMotion } from '../motion/use-static-motion';
import styles from './code-panel.module.css';
import { HighlightedCode } from './highlighted-code';

export interface CodePanelProps {
  code: string;
  /** Names the block for assistive tech and the copy button. */
  label?: string;
  /** Draws the code in this language's syntax colors. Without it the panel is plain text. */
  language?: CodeLang;
  /**
   * Our own code wrote the text (a fixed template around the user's input), not a model: lines up to the longer caps
   * of `lib/code-highlight.ts` are colored. Never set it for model text.
   */
  ownText?: boolean;
  /** Show this many lines, then a "Show n more lines" toggle. */
  maxLines?: number;
  /** Wrap long lines instead of scrolling sideways. */
  wrap?: boolean;
  /**
   * "Show fewer lines" closes at once and scrolls the page so the toggle stays where it was on screen. Without it a
   * long open panel shrinks above the window and leaves the reader far below it.
   */
  keepToggleInPlace?: boolean;
  className?: string;
}

function lineCount(code: string): number {
  let lines = 1;
  for (let i = 0; i < code.length; i += 1) if (code[i] === '\n') lines += 1;
  return code.endsWith('\n') ? lines - 1 : lines;
}

function scrollParent(node: HTMLElement): HTMLElement | null {
  for (let at = node.parentElement; at !== null; at = at.parentElement) {
    const { overflowY } = getComputedStyle(at);
    if (overflowY === 'auto' || overflowY === 'scroll') return at;
  }
  return document.scrollingElement instanceof HTMLElement ? document.scrollingElement : null;
}

/** A mono well with a copy button. Plain text unless `language` is set. */
export function CodePanel({
  code,
  label,
  language,
  ownText = false,
  maxLines,
  wrap = false,
  keepToggleInPlace = false,
  className,
}: CodePanelProps): ReactElement {
  const staticMotion = useStaticMotion();
  const total = lineCount(code);
  const clamps = maxLines !== undefined && maxLines > 0 && total > maxLines;
  const [expanded, setExpanded] = useState(false);
  const clipRef = useRef<HTMLDivElement | null>(null);
  const fromHeight = useRef<number | null>(null);
  const moreRef = useRef<HTMLButtonElement | null>(null);
  const toggleTop = useRef<number | null>(null);

  useLayoutEffect(() => {
    const clip = clipRef.current;
    const from = fromHeight.current;
    fromHeight.current = null;
    const heldTop = toggleTop.current;
    toggleTop.current = null;
    const more = moreRef.current;
    if (heldTop !== null && more !== null) {
      const scroller = scrollParent(more);
      if (scroller !== null) scroller.scrollTop += more.getBoundingClientRect().top - heldTop;
      return;
    }
    if (clip === null || from === null || staticMotion) return;
    const to = clip.getBoundingClientRect().height;
    if (from === to) return;
    clip.style.maxHeight = 'none';
    const controls = animate(clip, { height: [from, to] }, motionX.spring.expand);
    const settle = (): void => {
      clip.style.height = '';
      clip.style.maxHeight = '';
    };
    void Promise.resolve(controls).then(settle);
    return () => {
      controls.stop();
      settle();
    };
  }, [expanded, staticMotion]);

  const toggle = (): void => {
    fromHeight.current = clipRef.current?.getBoundingClientRect().height ?? null;
    toggleTop.current = keepToggleInPlace && expanded ? (moreRef.current?.getBoundingClientRect().top ?? null) : null;
    setExpanded((value) => !value);
  };

  const collapsed = clamps && !expanded;
  const clipStyle = collapsed ? ({ '--lines': maxLines } as CSSProperties) : undefined;
  const hidden = clamps ? total - (maxLines ?? 0) : 0;

  return (
    <figure className={cn(styles.root, className)} aria-label={label} data-language={language}>
      <div ref={clipRef} className={styles.clip} data-collapsed={collapsed ? '' : undefined} style={clipStyle}>
        <pre className={styles.code} data-wrap={wrap ? '' : undefined}>
          <code>
            {language === undefined ? code : <HighlightedCode code={code} language={language} ownText={ownText} />}
          </code>
        </pre>
      </div>
      <CopyButton
        value={code}
        label={label === undefined ? 'Copy' : `Copy ${label}`}
        iconOnly
        variant="plain"
        className={styles.copy}
      />
      {clamps ? (
        <button ref={moreRef} type="button" className={styles.more} aria-expanded={expanded} onClick={toggle}>
          {expanded ? 'Show fewer lines' : `Show ${hidden} more ${hidden === 1 ? 'line' : 'lines'}`}
        </button>
      ) : null}
    </figure>
  );
}
