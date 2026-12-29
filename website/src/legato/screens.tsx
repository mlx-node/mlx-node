import { ArrowUp, ChevronDown, ChevronLeft, ChevronsUpDown, Plus } from 'lucide-react';
import type { ReactNode } from 'react';

import { ACTIONS } from './actions';
import { actionsIcon, AnswerButtons, BarTitle, Fix, Keyboard, Rewritten, Suggestions } from './Keyboard';
import { ActionIcon } from './Panel';
import { PIECES, REASONS, SHORT, TEXT, TRANSLATIONS, type Piece } from './sample';
import styles from './screens.module.css';

/** Up to the end of the first sentence. */
const FIRST: Piece[] = [...PIECES.slice(0, 4), ' closed.'];
const TYPED = 'Hi Sam, I have went to the store yesterday but they was closed.';

/** Some app for messages, drawn for the site. The message box stands on what is under it. */
function Messages({ text, selected = false, below }: { text: string; selected?: boolean; below: ReactNode }) {
  return (
    <div className={styles.app}>
      <div className={styles.head}>
        <ChevronLeft size={26} strokeWidth={2} />
        <span className={styles.person}>S</span>
        <b>Sam</b>
      </div>
      <div className={styles.thread}>
        <p className={styles.theirs}>The blankets are in the store on Harbor Street.</p>
        <p className={styles.theirs}>Did you go there already?</p>
      </div>
      <div className={styles.message}>
        <span className={styles.plus}>
          <Plus size={20} strokeWidth={2} />
        </span>
        <span className={styles.box}>
          <span className={selected ? styles.selected : undefined}>{text}</span>
          {selected ? null : <i className={styles.caret} />}
          <span className={styles.send}>
            <ArrowUp size={18} strokeWidth={2.4} />
          </span>
        </span>
      </div>
      {below}
    </div>
  );
}

const room = <div className={styles.room} />;

function TypeScreen() {
  return (
    <>
      <Messages text={TYPED} below={room} />
      <Keyboard count={1} bar={<Fix was="have went" now="went" />} end={actionsIcon} />
    </>
  );
}

function ReviewScreen() {
  return (
    <>
      <Messages text={TYPED} below={room} />
      <Keyboard count={1} bar={<BarTitle title="1 suggestion" />}>
        <Suggestions pieces={FIRST} reason={REASONS[0]} />
      </Keyboard>
    </>
  );
}

function RewriteScreen() {
  return (
    <>
      <Messages text={TEXT} below={room} />
      <Keyboard bar={<BarTitle title="Shorten" detail="Your message" />}>
        <Rewritten>{SHORT}</Rewritten>
      </Keyboard>
    </>
  );
}

const CHINESE = TRANSLATIONS[1];

/** The sheet that Translate opens on selected text (Shared/TextSheet.swift). */
function TranslateScreen() {
  return (
    <>
      <Messages text={TEXT} selected below={<div className={styles.sheetRoom} />} />
      <div className={styles.sheet}>
        <i className={styles.grab} />
        <span className={styles.tabs}>
          {(['translate', 'check', 'improve'] as const).map((action, index) => (
            <span key={action} className={styles.tab} data-on={index === 0 ? '' : undefined}>
              <ActionIcon action={action} size={17} />
              {ACTIONS[action].name}
            </span>
          ))}
        </span>
        <p className={styles.source}>
          <span>{TEXT}</span>
          <ChevronDown size={18} strokeWidth={1.8} />
        </p>
        <p className={styles.into}>
          Into {CHINESE.language}
          <ChevronsUpDown size={15} strokeWidth={1.8} />
        </p>
        <p className={styles.answer} lang={CHINESE.tag}>
          {CHINESE.text}
        </p>
        <div className={styles.sheetEnd}>
          <AnswerButtons />
        </div>
      </div>
    </>
  );
}

export const SCREENS: Record<string, ReactNode> = {
  type: <TypeScreen />,
  review: <ReviewScreen />,
  rewrite: <RewriteScreen />,
  translate: <TranslateScreen />,
};
