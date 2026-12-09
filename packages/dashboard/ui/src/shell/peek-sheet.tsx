import { CircleAlert } from 'lucide-react';
import { AnimatePresence, motion } from 'motion/react';
import { Fragment, type KeyboardEvent, type ReactElement, useEffect, useId, useRef, useState } from 'react';

import { LiveLabel } from '../components/arc-x/live-label/live-label';
import { useStaticMotion } from '../components/arc-x/motion/use-static-motion';
import { SiteMark } from '../components/arc-x/site-mark/site-mark';
import { Button } from '../components/arc/button/button';
import { motionTokens } from '../components/arc/motion-tokens';
import { ShowMeHowButton, SwitchGuideDialog, useShowMeHow } from '../components/onepassword-switch-guide';
import { type SheetModel, sheetTab } from '../lib/peek-signin-view';
import { useArmedFor } from '../pages/chat/web-ask';
import styles from './peek-signin.module.css';

export interface PeekSheetProps {
  /** Null: closed. */
  model: SheetModel | null;
  /** Changes whenever what the person approves changes: Fill and Try again arm again. */
  shown: string;
  /** MAIN's latest snapshot says the fill is running. */
  live: boolean;
  /** The fill failed because the SDK switch in 1Password is off: the error line offers the guide. */
  linkOff?: boolean;
  onPrimary: () => void;
  onCancel: () => void;
}

const exit = { duration: motionTokens.duration.exit, ease: [...motionTokens.ease.standard] } as const;
const fade = { duration: motionTokens.duration.fast, ease: [...motionTokens.ease.enter] } as const;
const instant = { duration: motionTokens.duration.instant } as const;

/**
 * The approval sheet, and the sheet for a page that asks for a passkey. It hangs from the toolbar's bottom edge, which
 * a page cannot draw over, so a real one is easy to tell from a fake one drawn in the page. A scrim covers what is
 * under the toolbar. It takes the focus when it opens and on each new step, on Cancel for a sheet the page opened, and
 * Tab keeps it there; Escape is Cancel.
 */
export function PeekSheet({ model, shown, live, linkOff = false, onPrimary, onCancel }: PeekSheetProps): ReactElement {
  const still = useStaticMotion();
  const armed = useArmedFor(shown);
  const primary = useRef<HTMLButtonElement | null>(null);
  const cancel = useRef<HTMLButtonElement | null>(null);
  const howTo = useRef<HTMLButtonElement | null>(null);
  const howShown = useShowMeHow() && linkOff && model !== null && model.error !== null;
  const [guideOpen, setGuideOpen] = useState(false);
  const titleId = useId();
  const bodyId = useId();
  const step = model === null ? null : `${model.primary ?? ''}\n${model.waiting ?? ''}\n${model.error ?? ''}`;
  const focusCancel = model?.focusCancel === true;

  useEffect(() => {
    if (step === null) return;
    (focusCancel ? cancel.current : (primary.current ?? cancel.current))?.focus({ preventScroll: true });
  }, [step, focusCancel]);

  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>): void => {
    if (event.key === 'Escape') {
      event.preventDefault();
      event.stopPropagation();
      onCancel();
    } else if (event.key === 'Tab') {
      const controls = [howTo.current, cancel.current, primary.current].filter(
        (one): one is HTMLButtonElement => one !== null,
      );
      const next = sheetTab(controls.indexOf(event.target as HTMLButtonElement), controls.length, event.shiftKey);
      if (next === null) return;
      event.preventDefault();
      controls[next]?.focus();
    } else if (event.key === 'Enter' && event.repeat) {
      // A held Return presses nothing: each release of a value needs its own press.
      event.preventDefault();
    }
  };

  return (
    <div className={styles.sheetLayer}>
      <AnimatePresence>
        {model === null ? null : (
          <motion.div
            key="scrim"
            className={styles.scrim}
            aria-hidden="true"
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0, transition: still ? instant : exit }}
            transition={still ? instant : fade}
          />
        )}
        {model === null ? null : (
          <motion.div
            key="sheet"
            role="alertdialog"
            aria-modal="true"
            aria-label={model.label}
            aria-labelledby={model.label === undefined ? titleId : undefined}
            aria-describedby={model.body.length > 0 ? bodyId : undefined}
            className={styles.sheet}
            initial={still ? { opacity: 0 } : { y: '-100%' }}
            animate={still ? { opacity: 1 } : { y: 0 }}
            exit={still ? { opacity: 0, transition: instant } : { y: '-100%', transition: exit }}
            transition={still ? instant : motionTokens.spring.smooth}
            onKeyDown={onKeyDown}
          >
            <h2 id={titleId} className={styles.sheetTitle}>
              {model.title}
            </h2>
            {model.item === null ? null : (
              <div className={styles.well} data-dimmed={model.item.dimmed ? '' : undefined}>
                <SiteMark letter={model.item.letter} size={28} />
                <span className={styles.wellText}>
                  <span className={styles.wellTitle}>{model.item.title}</span>
                  {model.item.line === null ? null : <span className={styles.wellLine}>{model.item.line}</span>}
                </span>
              </div>
            )}
            {model.body.length === 0 ? null : (
              <p id={bodyId} className={styles.sheetBody}>
                {model.body.map((part, index) => (
                  <Fragment key={index}>
                    {typeof part === 'string' ? part : <span className={styles.strong}>{part.strong}</span>}
                  </Fragment>
                ))}
              </p>
            )}
            {model.error === null ? null : (
              <p className={styles.sheetError} role="alert">
                <CircleAlert size={14} strokeWidth={1.75} aria-hidden="true" />
                <span>{model.error}</span>
              </p>
            )}
            {howShown ? (
              <span className={styles.sheetHowTo}>
                <ShowMeHowButton ref={howTo} onPress={() => setGuideOpen(true)} />
              </span>
            ) : null}
            <div className={styles.sheetActions}>
              {/* Mounted from the first step, so "Waiting for 1Password" lands in a region that is already read. */}
              <span className={styles.sheetSlot} role="status">
                {model.waiting !== null ? (
                  <LiveLabel active={live} className={styles.sheetWait}>
                    {model.waiting}
                  </LiveLabel>
                ) : model.note !== null ? (
                  <span className={styles.sheetNote}>{model.note}</span>
                ) : null}
              </span>
              <Button ref={cancel} type="button" variant="secondary" size="sm" onClick={onCancel}>
                {model.cancel}
              </Button>
              {model.primary === null ? null : (
                <Button
                  ref={primary}
                  type="button"
                  variant="primary"
                  size="sm"
                  onClick={(event) => {
                    if (armed(event)) onPrimary();
                  }}
                >
                  {model.primary}
                </Button>
              )}
            </div>
          </motion.div>
        )}
      </AnimatePresence>
      {/* Outside the sheet, whose Tab and Escape handling would also see the dialog's keys through React. */}
      <SwitchGuideDialog
        open={guideOpen && howShown}
        onOpenChange={setGuideOpen}
        retry={model?.primary === null ? undefined : onPrimary}
      />
    </div>
  );
}
