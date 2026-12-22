// Adapted from the Arc Pro component agent-memory (uiarc.dev). Arc Pro source, not MIT; see components/arc/PROVENANCE.md.
import { BookmarkPlus, CircleAlert, Trash2, Undo2 } from 'lucide-react';
import { AnimatePresence, motion } from 'motion/react';
import { useRef, useState, type ReactElement, type ReactNode } from 'react';

import { cn } from '../../../lib/cn';
import { Button } from '../../arc/button/button';
import { motionTokens } from '../../arc/motion-tokens';
import { Swap } from '../connector-list/connector-list';
import { motionX } from '../motion/motion';
import { useStaticMotion } from '../motion/use-static-motion';
import styles from './memory-notes.module.css';
import { failureText } from './memory-parts';
import { MEMORY } from './memory-words';

export interface MemoryPillProps {
  /** What the note says. */
  text: string;
  /** What happened to it. Default 'add'. */
  op?: 'add' | 'edit' | 'forget';
  /** The change is taken back. */
  undone?: boolean;
  /** It just happened: the pill rises in. */
  fresh?: boolean;
  /** Omit when the change can no longer be taken back. A rejection shows its message in the pill. */
  onUndo?: () => Promise<void>;
  /** Opens the note on the Memory page. */
  onOpen?: () => void;
}

/** A line of the thread: a note was saved from what the person just typed, with Undo beside it. */
export function MemoryPill({
  text,
  op = 'add',
  undone = false,
  fresh = false,
  onUndo,
  onOpen,
}: MemoryPillProps): ReactElement {
  const still = useStaticMotion();
  const root = useRef<HTMLDivElement>(null);
  const [working, setWorking] = useState(false);
  const [error, setError] = useState('');

  const undo = (): void => {
    if (working || onUndo === undefined) return;
    setWorking(true);
    setError('');
    onUndo().then(
      () => {
        setWorking(false);
        // Undo leaves with its focus.
        if (root.current?.contains(document.activeElement) === true) root.current.focus({ preventScroll: true });
      },
      (reason: unknown) => {
        setWorking(false);
        setError(failureText(reason, MEMORY.undoFailed));
      },
    );
  };

  const face = error !== '' ? 'error' : undone ? 'undone' : op;
  const icons: Record<typeof face, ReactNode> = {
    add: <BookmarkPlus size={15} strokeWidth={1.75} aria-hidden="true" />,
    edit: <BookmarkPlus size={15} strokeWidth={1.75} aria-hidden="true" />,
    forget: <Trash2 size={15} strokeWidth={1.75} aria-hidden="true" />,
    undone: <Undo2 size={15} strokeWidth={1.75} aria-hidden="true" />,
    error: <CircleAlert size={15} strokeWidth={1.75} aria-hidden="true" />,
  };
  const title = face === 'error' ? error : face === 'undone' ? MEMORY.undone : MEMORY.pill[op];
  const body = (
    <Swap swapKey={`${face}:${title}`} className={styles.pillFace}>
      {icons[face]}
      <span className={styles.pillTitle}>{title}</span>
      {face === 'error' ? null : <span className={styles.pillNote}>{text}</span>}
    </Swap>
  );

  return (
    <motion.div
      ref={root}
      className={cn(styles.part, styles.pill)}
      role="group"
      aria-label={`${MEMORY.pill[op]}: ${text}`}
      tabIndex={-1}
      data-face={face}
      initial={fresh && !still ? { opacity: 0, y: motionX.reveal.rise } : false}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: motionX.reveal.duration, ease: motionX.reveal.ease }}
    >
      {onOpen === undefined || face === 'undone' || face === 'forget' ? (
        <span className={styles.pillBody}>{body}</span>
      ) : (
        <button type="button" className={styles.pillBody} aria-label={MEMORY.pillOpen(text)} onClick={onOpen}>
          {body}
        </button>
      )}
      <AnimatePresence initial={false}>
        {onUndo === undefined || undone ? null : (
          <motion.span
            key="undo"
            className={styles.pillUndo}
            exit={{ width: 0, opacity: 0 }}
            transition={
              still
                ? { duration: 0 }
                : { width: motionX.spring.expand, opacity: { duration: motionTokens.duration.instant } }
            }
          >
            <Button
              type="button"
              variant="ghost"
              size="sm"
              loading={working}
              aria-label={MEMORY.undoOf(text)}
              onClick={undo}
            >
              {MEMORY.undo}
            </Button>
          </motion.span>
        )}
      </AnimatePresence>
      <span className={styles.srOnly} role="status">
        {error !== '' ? error : undone ? MEMORY.undone : ''}
      </span>
    </motion.div>
  );
}
