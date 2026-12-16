import { ModelLogo } from '@dashboard/components/arc-x/model-badge/model-logos';
import { Activity, ArrowUp, ChevronDown, Ellipsis, Plus, Shield, Square } from 'lucide-react';
import type { ReactNode } from 'react';

import { PortatoScope } from '../PortatoScope';
import styles from './phone.module.css';

/** The time, the signal, the Wi-Fi and the battery, as iOS draws them. */
function StatusBar() {
  return (
    <div className={styles.status}>
      <span className={styles.time}>9:41</span>
      <svg width="78" height="14" viewBox="0 0 78 14" fill="currentColor" aria-hidden="true">
        <rect x="0" y="9" width="3.4" height="5" rx="1" />
        <rect x="5" y="6" width="3.4" height="8" rx="1" />
        <rect x="10" y="3" width="3.4" height="11" rx="1" />
        <rect x="15" y="0" width="3.4" height="14" rx="1" />
        <g fill="none" stroke="currentColor" strokeWidth="2.2" strokeLinecap="round">
          <path d="M26 4.7a11 11 0 0 1 15 0" />
          <path d="M29 8.2a6.5 6.5 0 0 1 9 0" />
        </g>
        <circle cx="33.5" cy="11.8" r="1.8" />
        <rect x="48.5" y="0.5" width="25" height="13" rx="4" fill="none" stroke="currentColor" opacity="0.4" />
        <rect x="50.5" y="2.5" width="21" height="9" rx="2.5" />
        <rect x="75" y="4.8" width="1.6" height="4.4" rx="0.8" opacity="0.5" />
      </svg>
    </div>
  );
}

/**
 * Portato for iPhone, drawn in the page: the device's edge, the status bar and one screen of the app at 402 by 874
 * points. There is no web build of the app, so the screens are drawn here with the app's own sizes
 * (apps/ios/Portato) on the tokens both apps share.
 */
export function Phone({ children }: { children: ReactNode }) {
  return (
    <PortatoScope>
      <div className={styles.device}>
        <div className={styles.screen}>
          {children}
          <StatusBar />
          <span className={styles.island} />
          <span className={styles.home} />
        </div>
      </div>
    </PortatoScope>
  );
}

/** The two lines of the sidebar button. `needs` marks that a conversation waits for the person. */
export function MenuButton({ needs = false }: { needs?: boolean }) {
  return (
    <span className={styles.round}>
      <svg width="20" height="12" viewBox="0 0 20 12" stroke="currentColor" strokeWidth="2" strokeLinecap="round">
        <path d="M1.5 2h17M1.5 10h10.5" />
      </svg>
      {needs ? <span className={styles.needs} /> : null}
    </span>
  );
}

export function SendButton({ busy = false, className = '' }: { busy?: boolean; className?: string }) {
  return (
    <span className={`${styles.send} ${className}`} data-busy={busy ? '' : undefined}>
      {busy ? <Square size={13} fill="currentColor" strokeWidth={0} /> : <ArrowUp size={18} strokeWidth={2} />}
    </span>
  );
}

export interface ThreadScreenProps {
  title: string;
  /** Under the title: the model of a chat, the folder of a Work conversation. */
  detail: string;
  work?: boolean;
  /** The message box: its model, and whether an answer runs. */
  model: string;
  effort: string;
  placeholder: ReactNode;
  busy?: boolean;
  /** The send button of a picture that ends while it plays (screens.module.css). */
  send?: ReactNode;
  /** The thread starts at the top, not at its end. */
  fromTop?: boolean;
  children: ReactNode;
}

/** A conversation: the title bar, the thread and the message box. The thread fades under the two bars. */
export function ThreadScreen({
  title,
  detail,
  work = false,
  model,
  effort,
  placeholder,
  busy = false,
  send,
  fromTop = false,
  children,
}: ThreadScreenProps) {
  return (
    <div className={styles.page}>
      <div className={styles.thread} data-top={fromTop ? '' : undefined}>
        {children}
      </div>
      <div className={styles.bar} data-work={work ? '' : undefined}>
        <MenuButton />
        <span className={styles.titles}>
          <span className={styles.title}>{title}</span>
          <span className={styles.detail}>{detail}</span>
        </span>
        {work ? (
          <span className={styles.pair}>
            <Activity size={21} strokeWidth={1.75} />
            <Ellipsis size={22} strokeWidth={2.5} />
          </span>
        ) : (
          <span className={styles.round}>
            <Ellipsis size={22} strokeWidth={2.5} />
          </span>
        )}
      </div>
      <div className={styles.composer}>
        <span className={styles.placeholder}>{placeholder}</span>
        <span className={styles.tools}>
          <span className={styles.tool}>
            <Plus size={18} strokeWidth={2} />
          </span>
          <span className={styles.pill}>
            <ModelLogo model={model} className={styles.logo} />
            {model} <span className={styles.effort}>{effort}</span>
            <ChevronDown size={13} strokeWidth={2} />
          </span>
          {work ? (
            <span className={styles.tool}>
              <Shield size={15} strokeWidth={2} />
            </span>
          ) : null}
          {send ?? <SendButton busy={busy} />}
        </span>
      </div>
    </div>
  );
}

/** What the person wrote. */
export function Bubble({ children }: { children: ReactNode }) {
  return <p className={styles.bubble}>{children}</p>;
}
