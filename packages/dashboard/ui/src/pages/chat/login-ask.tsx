import { KeyRound } from 'lucide-react';
import { type MouseEvent, type ReactElement, type RefObject, useEffect, useId, useRef, useState } from 'react';

import { InteractionCard } from '../../components/arc-x/interaction-card/interaction-card';
import { SiteMark } from '../../components/arc-x/site-mark/site-mark';
import { Button } from '../../components/arc/button/button';
import { CHAT, fill } from '../../lib/chat-strings';
import type { LoginInteraction } from '../../lib/chat-types';
import { loginCardModel } from '../../lib/login-tools';
import styles from './login-ask.module.css';
import { useArmedFor } from './web-ask';

export type LoginChoice = 'fill' | 'deny';

/**
 * Chat or Work: an agent asks to sign in with a Password book login. The card names the site, the Peek tab, the
 * agent's reason and the login; Fill once lets MAIN fill that one form, and the agent learns only whether it worked.
 * Both answers count only from a trusted press once the card has been on screen a moment. A window that controls
 * another computer shows where to answer instead: the answer route is refused to it.
 */
export function LoginAskCard(props: {
  interaction: LoginInteraction;
  position: { index: number; count: number };
  composerRef: RefObject<HTMLTextAreaElement | null>;
  /** Set while the window controls another computer: its name, or null when it has none. */
  remoteHost?: string | null;
  onAnswer: (choice: LoginChoice) => Promise<unknown>;
}): ReactElement {
  const { interaction } = props;
  const model = loginCardModel(interaction, props.remoteHost);
  const [pressed, setPressed] = useState<LoginChoice | null>(null);
  const safe = useRef<HTMLButtonElement | null>(null);
  const wellId = useId();
  const armed = useArmedFor(
    JSON.stringify([interaction.id, interaction.site, interaction.title, interaction.username, interaction.vault]),
  );

  useEffect(() => {
    const area = props.composerRef.current;
    if (area !== null && document.activeElement === area && area.value.trim() !== '') return;
    safe.current?.focus({ preventScroll: true });
  }, [interaction.id]);

  const send = (choice: LoginChoice, event: MouseEvent): void => {
    if (pressed !== null || !armed(event)) return;
    setPressed(choice);
    props.onAnswer(choice).catch(() => setPressed(null));
  };

  const meta = (
    <>
      <span>{model.meta}</span>
      {props.position.count > 1 ? (
        <span>{fill(CHAT.permCount, { i: props.position.index, n: props.position.count })}</span>
      ) : null}
    </>
  );

  const actions =
    model.remote !== null ? null : (
      <>
        <Button
          ref={safe}
          type="button"
          variant="secondary"
          size="sm"
          loading={pressed === 'deny'}
          disabled={pressed !== null && pressed !== 'deny'}
          data-login-answer="deny"
          onClick={(event) => send('deny', event)}
        >
          {CHAT.deny}
        </Button>
        <Button
          type="button"
          variant="primary"
          size="sm"
          loading={pressed === 'fill'}
          disabled={pressed !== null && pressed !== 'fill'}
          data-login-answer="fill"
          onClick={(event) => send('fill', event)}
        >
          {CHAT.login.fillOnce}
        </Button>
      </>
    );

  return (
    <InteractionCard
      askId={interaction.id}
      icon={
        <span className={styles.key}>
          <KeyRound size={14} strokeWidth={2} />
        </span>
      }
      title={model.title}
      meta={meta}
      describedBy={[wellId]}
      busy={pressed !== null}
      notes={model.remote !== null ? [model.remote, model.note] : [model.note]}
      actions={actions}
    >
      <div className={styles.body}>
        {model.quote === null ? null : <p className={styles.quote}>{model.quote}</p>}
        {model.crossSite === null ? null : <p className={styles.cross}>{model.crossSite}</p>}
        <div id={wellId} className={styles.well} role="group" aria-label={CHAT.login.login}>
          <SiteMark letter={model.letter} size={28} />
          <span className={styles.wellText}>
            <span className={styles.wellTitle}>{model.itemTitle}</span>
            <span className={styles.wellLine}>{model.itemLine}</span>
          </span>
          {model.parts === '' ? null : <span className={styles.parts}>{model.parts}</span>}
        </div>
      </div>
    </InteractionCard>
  );
}
