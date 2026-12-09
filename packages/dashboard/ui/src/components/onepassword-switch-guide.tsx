import { Check } from 'lucide-react';
import { forwardRef, type ReactElement, type ReactNode, useEffect, useState } from 'react';

import { fill } from '../lib/chat-strings';
import { INTEGRATIONS } from '../lib/integrations-strings';
import { type SwitchGuidePhase, switchGuidePhase, useOnePasswordSwitch } from '../lib/onepassword-switch';
import type { OnePasswordSwitch } from '../lib/onepassword-types';
import { peekOpenOnePassword } from '../lib/peek-signin-calls';
import { type HostOs, hostOs } from '../lib/platform';
import { useRemoteSnapshot } from '../lib/remote';
import { CheckMark, type CheckStep, type CheckStepState, CheckSteps } from './arc-x/check-steps/check-steps';
import { Swap } from './arc-x/connector-list/connector-list';
import { KbdKeys } from './arc-x/kbd/kbd';
import { LiveLabel } from './arc-x/live-label/live-label';
import { WaitOrb } from './arc-x/wait-orb/wait-orb';
import { Button } from './arc/button/button';
import { Dialog, DialogContent } from './arc/dialog/dialog';
import styles from './onepassword-switch-guide.module.css';

const G = INTEGRATIONS.onePassword.guide;

/** What each step shows in each phase: open 1Password, open its Developer settings, turn the switch on. */
const STEP_STATES: Record<SwitchGuidePhase, readonly [CheckStepState, CheckStepState, CheckStepState]> = {
  reading: ['todo', 'todo', 'todo'],
  closed: ['current', 'todo', 'todo'],
  waiting: ['done', 'current', 'todo'],
  ready: ['done', 'done', 'done'],
  manual: ['todo', 'todo', 'todo'],
};

function openSub(phase: SwitchGuidePhase): string {
  if (phase === 'closed') return G.openClosed;
  if (phase === 'waiting' || phase === 'ready') return G.openRunning;
  return G.openManual;
}

/** A drawing of 1Password's three Developer switches in Portato's own look; the SDK one is checked when it is on. */
function SwitchPicture({ checked, delay }: { checked: boolean; delay: number }): ReactElement {
  return (
    <span className={styles.picture} aria-hidden="true">
      <span className={styles.pictureCaption}>{G.pictureCaption}</span>
      <span className={styles.option} data-dim="">
        <span className={styles.box} />
        {G.pictureCli}
      </span>
      <span className={styles.option} data-raised="">
        <span className={styles.box}>
          <CheckMark checked={checked} delay={delay} tone="control" />
        </span>
        {G.pictureSdk}
      </span>
      <span className={styles.option} data-dim="">
        <span className={styles.box} />
        {G.pictureMcp}
      </span>
    </span>
  );
}

function StatusLine({ phase, action }: { phase: SwitchGuidePhase; action: string }): ReactElement | null {
  switch (phase) {
    case 'reading':
      return null;
    case 'closed':
      return (
        <span className={styles.statusLine}>
          <span className={styles.dashed} aria-hidden="true" />
          <span>{G.closed}</span>
        </span>
      );
    case 'waiting':
      return (
        <span className={styles.statusLine}>
          <span className={styles.orb}>
            <WaitOrb state="hold" />
          </span>
          <LiveLabel active>{G.waiting}</LiveLabel>
        </span>
      );
    case 'ready':
      return (
        <span className={styles.statusLine} data-ready="">
          <Check className={styles.ok} size={14} strokeWidth={2} aria-hidden="true" />
          <span>{G.ready}</span>
        </span>
      );
    case 'manual':
      return <span className={styles.statusLine}>{fill(G.manual, { action })}</span>;
  }
}

export interface SwitchGuideFinish {
  /** Add account, Try again or Done. */
  label: string;
  onPress: () => void;
}

export interface OnePasswordSwitchGuideProps {
  /** MAIN's read of the switch; undefined until the first answer. */
  read: OnePasswordSwitch | undefined;
  /** The primary once the switch is on, and beside Open 1Password when Portato cannot tell. */
  finish: SwitchGuideFinish;
  /** Buttons before the guide's own: a dialog's Close. */
  before?: ReactNode;
  os?: HostOs;
}

/**
 * How to turn on "Integrate with 1Password SDKs": three steps that check off as MAIN sees 1Password open and the switch
 * turn on, a drawing of where the switch is, and what to press next. The primary keeps its place and focus as its
 * label changes.
 */
export function OnePasswordSwitchGuide({
  read,
  finish,
  before,
  os = hostOs(),
}: OnePasswordSwitchGuideProps): ReactElement {
  const phase = switchGuidePhase(read);
  const [first, second, third] = STEP_STATES[phase];
  const steps: CheckStep[] = [
    { id: 'open', title: G.openTitle, sub: openSub(phase), state: first },
    {
      id: 'settings',
      title: G.settingsTitle,
      sub: (
        <>
          {G.settingsBefore} <KbdKeys keys={G.settingsKeys[os]} label={G.settingsKeysLabel[os]} /> {G.settingsAfter}
        </>
      ),
      state: second,
    },
    {
      id: 'switch',
      title: G.switchTitle,
      sub: G.switchWhere,
      state: third,
      extra: (mark) => <SwitchPicture checked={mark.checked} delay={mark.delay} />,
    },
  ];
  const open = (): void => void peekOpenOnePassword().catch(() => {});
  // One button for Open 1Password and the finish, so the focus stays on it when the switch turns on.
  const main =
    phase === 'ready' || phase === 'manual'
      ? { label: finish.label, variant: 'primary' as const, onPress: finish.onPress }
      : { label: G.open, variant: phase === 'waiting' ? ('secondary' as const) : ('primary' as const), onPress: open };
  return (
    <div className={styles.root}>
      <p className={styles.lead}>{G.lead}</p>
      <CheckSteps label={G.stepsLabel} steps={steps} doneLabel={G.doneStep} />
      <div className={styles.footer}>
        <span className={styles.status} role="status">
          <Swap swapKey={phase}>
            <StatusLine phase={phase} action={finish.label} />
          </Swap>
        </span>
        <span className={styles.buttons}>
          {before}
          {phase === 'manual' ? (
            <Button type="button" variant="secondary" size="sm" className={styles.button} onClick={open}>
              {G.open}
            </Button>
          ) : null}
          {phase === 'reading' ? null : (
            <Button type="button" variant={main.variant} size="sm" className={styles.button} onClick={main.onPress}>
              {main.label}
            </Button>
          )}
        </span>
      </div>
    </div>
  );
}

/** The guide with its own reads of the switch, for a place that shows it on its own. */
export function LiveOnePasswordSwitchGuide(props: Omit<OnePasswordSwitchGuideProps, 'read'>): ReactElement {
  const read = useOnePasswordSwitch(true, true);
  return <OnePasswordSwitchGuide {...props} read={read} />;
}

export interface SwitchGuideDialogProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  /** What the opener does once the switch is on: Try again. Without it the guide ends with Done. */
  retry?: () => void;
}

/** The guide in a dialog, with Close. Try again closes it first. */
export function SwitchGuideDialog({ open, onOpenChange, retry }: SwitchGuideDialogProps): ReactElement {
  const close = (): void => onOpenChange(false);
  const finish: SwitchGuideFinish =
    retry === undefined
      ? { label: G.done, onPress: close }
      : {
          label: INTEGRATIONS.onePassword.tryAgain,
          onPress: () => {
            close();
            retry();
          },
        };
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent title={G.dialogTitle}>
        <LiveOnePasswordSwitchGuide
          finish={finish}
          before={
            <Button type="button" variant="ghost" size="sm" className={styles.button} onClick={close}>
              {G.close}
            </Button>
          }
        />
      </DialogContent>
    </Dialog>
  );
}

/** Whether "Show me how" may show: not while the window controls another Mac, whose switch is over there. */
export function useShowMeHow(): boolean {
  return useRemoteSnapshot()?.isRemoteSession !== true;
}

/** "Show me how": a text button that opens the guide's dialog. */
export const ShowMeHowButton = forwardRef<HTMLButtonElement, { onPress: () => void }>(function ShowMeHowButton(
  { onPress },
  ref,
) {
  return (
    <button ref={ref} type="button" className={styles.howTo} onClick={onPress}>
      {G.showMeHow}
    </button>
  );
});

let openGuide: ((retry: (() => void) | undefined) => void) | null = null;

/**
 * Opens the app's one guide dialog ({@link SwitchGuideHost}): for a toast's action, and for a row inside key handling
 * of its own, which would also see the dialog's keys through React.
 */
export function showSwitchGuide(retry?: () => void): void {
  openGuide?.(retry);
}

/** A toast's "Show me how": the guide's dialog, with Try again running `retry`. */
export function showMeHowAction(retry?: () => void): { label: string; onClick: () => void } {
  return { label: G.showMeHow, onClick: () => showSwitchGuide(retry) };
}

/** The dialog {@link showSwitchGuide} opens; mounted once, outside every page. */
export function SwitchGuideHost(): ReactElement {
  const [guide, setGuide] = useState<{ open: boolean; retry: (() => void) | undefined }>({
    open: false,
    retry: undefined,
  });
  useEffect(() => {
    const open = (retry: (() => void) | undefined): void => setGuide({ open: true, retry });
    openGuide = open;
    return () => {
      if (openGuide === open) openGuide = null;
    };
  }, []);
  return (
    <SwitchGuideDialog
      open={guide.open}
      onOpenChange={(open) => setGuide((was) => ({ ...was, open }))}
      retry={guide.retry}
    />
  );
}

/** "Show me how" and its dialog, for a place with no key handling of its own around it. */
export function ShowMeHow({ retry }: { retry?: () => void }): ReactElement | null {
  const shown = useShowMeHow();
  const [open, setOpen] = useState(false);
  if (!shown) return null;
  return (
    <>
      <ShowMeHowButton onPress={() => setOpen(true)} />
      <SwitchGuideDialog open={open} onOpenChange={setOpen} retry={retry} />
    </>
  );
}
