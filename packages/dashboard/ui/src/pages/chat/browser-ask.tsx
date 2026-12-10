import { Globe, MousePointerClick, ShieldAlert, TextCursorInput } from 'lucide-react';
import { type MouseEvent, type ReactElement, type RefObject, useEffect, useId, useRef, useState } from 'react';

import { InteractionCard } from '../../components/arc-x/interaction-card/interaction-card';
import { KeyValue } from '../../components/arc-x/key-value/key-value';
import { Button } from '../../components/arc/button/button';
import { BROWSER } from '../../lib/browser-strings';
import { fill } from '../../lib/chat-strings';
import type { BrowserInteraction } from '../../lib/chat-types';
import { hostLabel } from '../../lib/web-address';
import { oneLine } from '../../lib/web-tools';
import styles from './browser-ask.module.css';
import { Exact, Meta, useArmed } from './work/permission';

/** The page's answer to a browser card. */
export type BrowserAnswer = { browser: 'allow' | 'deny' };

/** `github.com`, `localhost:5173`: the site a card is about, as its origin names it. */
export function browserAskHost(origin: string): string {
  return oneLine(hostLabel(origin));
}

export function browserAskTitle(interaction: Pick<BrowserInteraction, 'ask' | 'origin'>): string {
  return fill(BROWSER.ask.title[interaction.ask], { host: browserAskHost(interaction.origin) });
}

const ICONS = {
  act: <MousePointerClick size={16} strokeWidth={1.75} />,
  open: <Globe size={16} strokeWidth={1.75} />,
  type: <TextCursorInput size={16} strokeWidth={1.75} />,
} as const;

/**
 * The agent asks to act on a site in its Peek tab: the first click, typing or key on that site in this turn, or, after
 * the conversation read mail, each address it opens and each text it types. It shows the site, the first action and
 * the exact address or text, and nothing happens until the person answers. Allow on a site covers the rest of the turn.
 */
export function BrowserAskCard(props: {
  interaction: BrowserInteraction;
  position: { index: number; count: number };
  composerRef: RefObject<HTMLTextAreaElement | null>;
  onAnswer: (answer: BrowserAnswer) => Promise<unknown>;
}): ReactElement {
  const { interaction } = props;
  const ask = interaction.ask;
  const host = browserAskHost(interaction.origin);
  const [pressed, setPressed] = useState<BrowserAnswer['browser'] | null>(null);
  const safe = useRef<HTMLButtonElement | null>(null);
  const exactId = useId();
  const armed = useArmed();

  useEffect(() => {
    const area = props.composerRef.current;
    if (area !== null && document.activeElement === area && area.value.trim() !== '') return;
    safe.current?.focus({ preventScroll: true });
  }, [interaction.id]);

  const send = (browser: BrowserAnswer['browser'], event?: MouseEvent): void => {
    if (pressed !== null) return;
    if (browser === 'allow' && (event === undefined || event.nativeEvent.isTrusted !== true || !armed(event))) return;
    setPressed(browser);
    props.onAnswer({ browser }).catch(() => setPressed(null));
  };

  const rows = [];
  if (ask !== 'open') {
    // Whole and wrapped: a string value would end in an ellipsis, and the action's end says Enter can send the form.
    const value = (text: string): ReactElement => <span className={styles.value}>{oneLine(text)}</span>;
    rows.push({ key: 'site', label: BROWSER.ask.site, value: value(interaction.origin), mono: true });
    const label = ask === 'act' ? BROWSER.ask.firstAction : BROWSER.ask.action;
    rows.push({ key: 'action', label, value: value(interaction.action) });
  }
  const exact = interaction.exact;
  const exactLabel = ask === 'open' ? BROWSER.ask.address : BROWSER.ask.text;

  return (
    <InteractionCard
      askId={interaction.id}
      icon={ICONS[ask]}
      title={browserAskTitle(interaction)}
      meta={<Meta folder={null} position={props.position} from={interaction.from} />}
      describedBy={exact !== null ? [exactId] : undefined}
      reason={{
        icon: <ShieldAlert size={12} strokeWidth={1.75} className={styles.warn} />,
        text: BROWSER.ask.reason[ask],
      }}
      busy={pressed !== null}
      notes={[BROWSER.ask.note[ask]]}
      actions={
        <>
          <Button
            ref={safe}
            type="button"
            variant="secondary"
            size="sm"
            loading={pressed === 'deny'}
            disabled={pressed !== null && pressed !== 'deny'}
            data-browser-answer="deny"
            onClick={() => send('deny')}
          >
            {BROWSER.ask.deny}
          </Button>
          <Button
            type="button"
            variant="primary"
            size="sm"
            loading={pressed === 'allow'}
            disabled={pressed !== null && pressed !== 'allow'}
            data-browser-answer="allow"
            onClick={(event) => send('allow', event)}
          >
            {ask === 'act' ? fill(BROWSER.ask.allowSite, { host }) : BROWSER.ask.allowOnce}
          </Button>
        </>
      }
    >
      <div className={styles.body}>
        {rows.length > 0 ? <KeyValue layout="rows" ariaLabel={BROWSER.ask.details} items={rows} /> : null}
        {exact !== null ? (
          <div className={ask === 'open' ? styles.address : styles.text}>
            <Exact text={exact} label={exactLabel} id={exactId} />
          </div>
        ) : null}
      </div>
    </InteractionCard>
  );
}
