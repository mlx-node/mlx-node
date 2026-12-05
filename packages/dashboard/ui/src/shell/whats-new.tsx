import { ArrowUpRight } from 'lucide-react';
import { useEffect, useRef, useState, type ReactElement, type RefObject } from 'react';

import { ButtonLink } from '../components/arc-x/button-link/button-link';
import { Disclosure } from '../components/arc-x/disclosure/disclosure';
import { FeatureTour, type FeatureTourStep } from '../components/arc-x/feature-tour/feature-tour';
import { Badge, type BadgeTone } from '../components/arc/badge/badge';
import { Button } from '../components/arc/button/button';
import { Dialog, DialogContent } from '../components/arc/dialog/dialog';
import { getJson, mutate } from '../lib/api';
import {
  CHANGE_TYPE_LABEL,
  manualEntries,
  unseenEntries,
  type ChangeType,
  type ChangelogEntry,
  type WhatsNewAnswer,
} from '../lib/changelog';
import { fill } from '../lib/chat-strings';
import { WHATS_NEW } from '../lib/whats-new-strings';
import { useFirstRunChecking } from './first-run-gate';
import { demoFor, posterFor } from './whats-new-demos';
import styles from './whats-new.module.css';

const openers = new Set<() => void>();

/** Opens the window on the running version's notes (the palette command, Settings). */
export function openWhatsNew(): void {
  for (const open of openers) open();
}

const TYPE_TONE: Record<ChangeType, BadgeTone> = { new: 'info', improved: 'success', fixed: 'neutral' };

/** Another layer is up (the palette, a confirmation, a picture viewer): the window waits for it to close. */
function otherLayerOpen(): boolean {
  return document.querySelector('[role="dialog"], [role="alertdialog"]') !== null;
}

/** A field has focus: opening now would move focus out of a draft the user types. */
function typing(): boolean {
  const el = document.activeElement;
  if (!(el instanceof HTMLElement)) return false;
  return el.isContentEditable || el.tagName === 'TEXTAREA' || el.tagName === 'INPUT' || el.tagName === 'SELECT';
}

/** The window is up: shown, and the page has had a moment to settle. */
const SETTLE_MS = 700;

interface Shown {
  current: string;
  entries: ChangelogEntry[];
}

function tourSteps(shown: Shown): FeatureTourStep[] {
  const several = shown.entries.length > 1;
  return shown.entries.flatMap((entry) =>
    entry.highlights.map((highlight, index) => ({
      id: `${entry.version}:${index}`,
      title: highlight.title,
      description: highlight.text,
      meta:
        several && entry.version !== shown.current ? fill(WHATS_NEW.inVersion, { version: entry.version }) : undefined,
      demo: demoFor(highlight.demo),
      posterTime: posterFor(highlight.demo),
    })),
  );
}

function WhatsNewBody({
  shown,
  onDone,
  doneRef,
}: {
  shown: Shown;
  onDone: () => void;
  doneRef: RefObject<HTMLButtonElement | null>;
}): ReactElement {
  const steps = tourSteps(shown);
  const several = shown.entries.length > 1;
  const changes = shown.entries.flatMap((entry) =>
    entry.changes.map((change) => ({ ...change, version: entry.version })),
  );
  const list = (
    <ul className={styles.changes} aria-label={WHATS_NEW.changesLabel}>
      {changes.map((change, index) => (
        <li key={`${change.version}:${index}`} className={styles.change}>
          <Badge tone={TYPE_TONE[change.type]} size="sm" className={styles.tag}>
            {CHANGE_TYPE_LABEL[change.type]}
          </Badge>
          <span className={styles.changeText}>
            {change.text}
            {several && change.version !== shown.current ? (
              <span className={styles.changeVersion}>{change.version}</span>
            ) : null}
          </span>
        </li>
      ))}
    </ul>
  );
  return (
    <div className={styles.body}>
      {steps.length > 0 ? (
        <FeatureTour
          steps={steps}
          dotsLabel={WHATS_NEW.dotsLabel}
          dotLabel={(index, count, title) => fill(WHATS_NEW.dotLabel, { n: index + 1, count, title })}
        />
      ) : null}
      {changes.length === 0 ? null : steps.length === 0 ? (
        list
      ) : (
        <Disclosure
          className={styles.disclosure}
          title={fill(several ? WHATS_NEW.alsoMany : WHATS_NEW.alsoOne, { n: changes.length })}
        >
          {list}
        </Disclosure>
      )}
      <div className={styles.footer}>
        <ButtonLink href={WHATS_NEW.changelogUrl} label={WHATS_NEW.fullChangelogLabel}>
          {WHATS_NEW.fullChangelog}
          <ArrowUpRight size={14} strokeWidth={1.75} aria-hidden="true" />
        </ButtonLink>
        <Button ref={doneRef} variant="primary" onClick={onDone}>
          {WHATS_NEW.done}
        </Button>
      </div>
    </div>
  );
}

/**
 * What's new after an update. Asks the host once whether to open by itself (`GET /api/app/whats-new`), and opens when
 * the window is visible and no other layer is up. Mounted in the app shell, so never over `/welcome`. Closing it (Got
 * it, ×, Esc, a click outside) tells the host the running version is seen.
 */
export function WhatsNew({ paletteOpen }: { paletteOpen: boolean }): ReactElement {
  const firstRunChecking = useFirstRunChecking();
  const [answer, setAnswer] = useState<WhatsNewAnswer | null>(null);
  const [pending, setPending] = useState<Shown | null>(null);
  const [open, setOpen] = useState(false);
  // Kept after close, so the content stays while the dialog animates out.
  const [shown, setShown] = useState<Shown | null>(null);
  const answerRef = useRef<WhatsNewAnswer | null>(null);
  const doneRef = useRef<HTMLButtonElement | null>(null);
  const seenRef = useRef(false);

  useEffect(() => {
    if (firstRunChecking || seenRef.current) return;
    let active = true;
    getJson<WhatsNewAnswer>('/app/whats-new').then(
      (body) => {
        if (!active || seenRef.current) return;
        answerRef.current = body;
        setAnswer(body);
        if (!body.show) return;
        const entries = unseenEntries(body);
        if (entries.length === 0) {
          void mutate('POST', '/app/whats-new/seen').catch(() => undefined);
          return;
        }
        setPending({ current: body.current, entries });
      },
      () => undefined,
    );
    return () => {
      active = false;
    };
  }, [firstRunChecking]);

  useEffect(() => {
    const openNow = (): void => {
      const show = (body: WhatsNewAnswer): void => {
        const entries = manualEntries(body, seenRef.current);
        if (entries.length === 0) return;
        setPending(null);
        setShown({ current: body.current, entries });
        setOpen(true);
      };
      if (answerRef.current !== null) show(answerRef.current);
      else
        void getJson<WhatsNewAnswer>('/app/whats-new').then(
          (body) => {
            answerRef.current = body;
            setAnswer(body);
            show(body);
          },
          () => undefined,
        );
    };
    openers.add(openNow);
    return () => {
      openers.delete(openNow);
    };
  }, []);

  useEffect(() => {
    if (pending === null || open || paletteOpen) return;
    let settled = false;
    const check = (): void => {
      if (!settled || document.visibilityState !== 'visible' || otherLayerOpen() || typing()) return;
      setShown(pending);
      setPending(null);
      setOpen(true);
    };
    const timer = setTimeout(() => {
      settled = true;
      check();
    }, SETTLE_MS);
    const observer = new MutationObserver(check);
    observer.observe(document.body, { childList: true });
    // focusout fires before focus lands on the next element, so look one task later.
    let blurTimer: ReturnType<typeof setTimeout> | undefined;
    const afterBlur = (): void => {
      clearTimeout(blurTimer);
      blurTimer = setTimeout(check, 0);
    };
    document.addEventListener('visibilitychange', check);
    document.addEventListener('focusout', afterBlur);
    return () => {
      clearTimeout(timer);
      clearTimeout(blurTimer);
      observer.disconnect();
      document.removeEventListener('visibilitychange', check);
      document.removeEventListener('focusout', afterBlur);
    };
  }, [pending, open, paletteOpen]);

  const close = (): void => {
    seenRef.current = true;
    setPending(null);
    setOpen(false);
    void mutate('POST', '/app/whats-new/seen').catch(() => undefined);
  };

  const version = shown?.current ?? answer?.current ?? '';
  return (
    <Dialog
      open={open}
      onOpenChange={(next) => {
        if (!next) close();
      }}
    >
      <DialogContent
        title={fill(WHATS_NEW.title, { version })}
        className={styles.dialog}
        aria-describedby={undefined}
        onOpenAutoFocus={(event) => {
          if (doneRef.current === null) return;
          event.preventDefault();
          doneRef.current.focus();
        }}
      >
        {shown !== null ? <WhatsNewBody shown={shown} onDone={close} doneRef={doneRef} /> : null}
      </DialogContent>
    </Dialog>
  );
}
