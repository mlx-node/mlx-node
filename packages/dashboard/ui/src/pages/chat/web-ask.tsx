import { Globe, MailWarning } from 'lucide-react';
import { AnimatePresence, motion } from 'motion/react';
import {
  type KeyboardEvent,
  type MouseEvent,
  type ReactElement,
  type RefObject,
  useEffect,
  useId,
  useLayoutEffect,
  useRef,
  useState,
} from 'react';

import { InteractionCard } from '../../components/arc-x/interaction-card/interaction-card';
import { KeyValue } from '../../components/arc-x/key-value/key-value';
import { MenuItem } from '../../components/arc-x/menu/menu';
import { motionX } from '../../components/arc-x/motion/motion';
import { useStaticMotion } from '../../components/arc-x/motion/use-static-motion';
import { SplitButton } from '../../components/arc-x/split-button/split-button';
import { Button } from '../../components/arc/button/button';
import { fill } from '../../lib/chat-strings';
import type { WebInteraction } from '../../lib/chat-types';
import { GMAIL } from '../../lib/gmail-strings';
import { IMESSAGE } from '../../lib/imessage-strings';
import { providerName } from '../../lib/web-tools';
import styles from './web-ask.module.css';
import { CARD_ARM_MS, Exact, Meta } from './work/permission';

/** The page's answer to a web card. */
export type WebAnswer = { web: 'allow' | 'always' | 'deny' };

const W = GMAIL.webAsk;

function webAskSourceCopy(readSources: WebInteraction['readSources']): {
  reasonSearch: string;
  reasonFetch: string;
  alwaysMenu: string;
  alwaysText: string;
} {
  if (readSources === undefined || readSources.length === 0) return W;
  const hasGmail = readSources.includes('gmail');
  const hasIMessage = readSources.includes('imessage');
  if (hasGmail && hasIMessage) return IMESSAGE.webAsk.both;
  if (hasIMessage) return IMESSAGE.webAsk.imessageOnly;
  return W;
}

/**
 * A press that allows counts only from a trusted user event, once `shown` has been on screen for {@link CARD_ARM_MS}.
 * A new `shown` (other text, the other step) starts the clock again.
 */
export function useArmedFor(shown: string): (event: MouseEvent) => boolean {
  const shownAt = useRef<number | null>(null);
  useLayoutEffect(() => {
    shownAt.current = performance.now();
  }, [shown]);
  return (event) =>
    event.nativeEvent.isTrusted === true &&
    shownAt.current !== null &&
    event.timeStamp - shownAt.current >= CARD_ARM_MS;
}

export function webAskTitle(interaction: Pick<WebInteraction, 'tool' | 'provider' | 'host'>): string {
  const provider = providerName(interaction.provider);
  if (interaction.tool === 'search') return fill(W.titleSearch, { provider });
  return interaction.host === null
    ? fill(W.titleFetchNoHost, { provider })
    : fill(W.titleFetch, { host: interaction.host });
}

/**
 * Chat: a web search or page after the conversation read mail. It shows every value the tool will send, whole, and
 * sends nothing until the person answers: Don't allow, Allow once, or Always allow (a second step in the card).
 */
export function WebAskCard(props: {
  interaction: WebInteraction;
  position: { index: number; count: number };
  composerRef: RefObject<HTMLTextAreaElement | null>;
  onAnswer: (answer: WebAnswer) => Promise<unknown>;
}): ReactElement {
  const { interaction } = props;
  const still = useStaticMotion();
  const [step, setStep] = useState<'ask' | 'always'>('ask');
  const [pressed, setPressed] = useState<WebAnswer['web'] | null>(null);
  const safe = useRef<HTMLButtonElement | null>(null);
  const back = useRef<HTMLButtonElement | null>(null);
  const mainId = useId();
  const shown = JSON.stringify([
    interaction.id,
    interaction.provider,
    interaction.host,
    interaction.main,
    interaction.other,
    interaction.readSources ?? null,
  ]);
  const armed = useArmedFor(`${shown}\n${step}`);
  const sourceCopy = webAskSourceCopy(interaction.readSources);

  useEffect(() => {
    const area = props.composerRef.current;
    if (area !== null && document.activeElement === area && area.value.trim() !== '') return;
    safe.current?.focus({ preventScroll: true });
  }, [interaction.id]);
  const moved = useRef(false);
  useEffect(() => {
    if (step === 'always') {
      moved.current = true;
      back.current?.focus({ preventScroll: true });
    } else if (moved.current) {
      moved.current = false;
      safe.current?.focus({ preventScroll: true });
    }
  }, [step]);

  const send = (web: WebAnswer['web'], event?: MouseEvent): void => {
    if (pressed !== null) return;
    if (web !== 'deny' && (event === undefined || !armed(event))) return;
    setPressed(web);
    props.onAnswer({ web }).catch(() => setPressed(null));
  };

  const search = interaction.tool === 'search';
  const mainLabel = search ? W.query : W.address;
  const swap = still
    ? { duration: 0 }
    : { duration: motionX.swap.in.duration, ease: [...motionX.swap.in.ease] as [number, number, number, number] };
  const leave = still ? { duration: 0 } : { duration: motionX.swap.out.duration };

  const actions =
    step === 'always' ? (
      <>
        <Button
          ref={back}
          type="button"
          variant="secondary"
          size="sm"
          disabled={pressed !== null}
          onClick={() => setStep('ask')}
        >
          {W.back}
        </Button>
        <Button
          type="button"
          variant="primary"
          size="sm"
          loading={pressed === 'always'}
          disabled={pressed !== null && pressed !== 'always'}
          data-web-answer="always"
          onClick={(event) => send('always', event)}
        >
          {W.always}
        </Button>
      </>
    ) : (
      <>
        <Button
          ref={safe}
          type="button"
          variant="secondary"
          size="sm"
          loading={pressed === 'deny'}
          disabled={pressed !== null && pressed !== 'deny'}
          data-web-answer="deny"
          onClick={() => send('deny')}
        >
          {W.deny}
        </Button>
        <SplitButton
          label={W.allowOnce}
          variant="primary"
          loading={pressed === 'allow'}
          disabled={pressed !== null && pressed !== 'allow'}
          data-web-answer="allow"
          moreLabel={W.more}
          menuLabel={W.more}
          onClick={(event) => send('allow', event)}
        >
          <MenuItem label={sourceCopy.alwaysMenu} onSelect={() => setStep('always')} />
        </SplitButton>
      </>
    );

  return (
    <InteractionCard
      askId={interaction.id}
      icon={<Globe size={16} strokeWidth={1.75} />}
      title={webAskTitle(interaction)}
      meta={<Meta folder={null} position={props.position} />}
      describedBy={step === 'ask' ? [mainId] : undefined}
      reason={{
        icon: <MailWarning size={12} strokeWidth={1.75} className={styles.warn} />,
        text: search ? sourceCopy.reasonSearch : sourceCopy.reasonFetch,
      }}
      busy={pressed !== null}
      onKeyDown={
        step === 'always'
          ? (event: KeyboardEvent<HTMLElement>) => {
              if (event.key !== 'Escape' || pressed !== null) return;
              event.preventDefault();
              event.stopPropagation();
              setStep('ask');
            }
          : undefined
      }
      notes={step === 'ask' ? [W.note] : undefined}
      actions={actions}
    >
      <AnimatePresence mode="wait" initial={false}>
        <motion.div
          key={step}
          className={styles.body}
          initial={{ opacity: 0, y: still ? 0 : motionX.swap.rise }}
          animate={{ opacity: 1, y: 0, transition: swap }}
          exit={{ opacity: 0, transition: leave }}
        >
          {step === 'always' ? (
            <p className={styles.always} data-web-always="">
              {sourceCopy.alwaysText}
            </p>
          ) : (
            <>
              {interaction.main !== null ? (
                <div className={search ? styles.query : styles.address}>
                  <Exact text={interaction.main} label={mainLabel} id={mainId} />
                </div>
              ) : null}
              {interaction.other.length > 0 ? (
                <KeyValue
                  layout="rows"
                  ariaLabel={W.arguments}
                  items={interaction.other.map((arg, index) => ({
                    key: `${index}:${arg.name}`,
                    label: arg.name,
                    mono: true,
                    value: <span className={styles.value}>{arg.value}</span>,
                  }))}
                />
              ) : null}
            </>
          )}
        </motion.div>
      </AnimatePresence>
    </InteractionCard>
  );
}
