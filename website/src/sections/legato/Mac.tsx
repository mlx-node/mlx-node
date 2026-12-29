import { Answer, Language, Languages, MoreModels, Panel, Pill } from '@/legato/Panel';
import { SHORT } from '@/legato/sample';
import { FactTable, type FactColumn } from '@/ui/FactTable';
import { Keys } from '@/ui/Keys';
import { SectionHeader } from '@/ui/SectionHeader';
import type { ReactNode } from 'react';

import l from '../landing.module.css';
import styles from './Mac.module.css';

const COLUMNS: FactColumn[] = [
  { key: 'way', label: 'Way in' },
  { key: 'act', label: 'What you do' },
  { key: 'needs', label: 'What macOS asks for' },
];

const WAYS: Record<string, ReactNode>[] = [
  { way: 'The bar beside your text', act: 'Select text', needs: 'Accessibility, for the apps you pick' },
  {
    way: 'A shortcut',
    act: (
      <>
        Select text, then press <Keys keys={['⌃', '⌥', 'L']} />
      </>
    ),
    needs: 'Accessibility. Without it, copy the text first',
  },
  {
    way: 'Copy twice',
    act: (
      <>
        Press <Keys keys={['⌘', 'C', 'C']} />, after you turn it on
      </>
    ),
    needs: 'Nothing',
  },
  { way: 'The right-click menu', act: 'Services › Open in Legato', needs: 'Nothing' },
  { way: 'The menu bar', act: 'Type, paste or drop a text or a picture', needs: 'Nothing' },
  {
    way: 'Text on the screen',
    act: (
      <>
        Press <Keys keys={['⌃', '⌥', 'O']} /> and draw a frame around it
      </>
    ),
    needs: 'Screen Recording',
  },
];

function Cell({
  title,
  text,
  label,
  className,
  children,
}: {
  title: string;
  text: string;
  label: string;
  className?: string;
  children: ReactNode;
}) {
  return (
    <li className={`${styles.cell} ${className ?? ''}`}>
      <div className={styles.picture} role="img" aria-label={label}>
        <div className={styles.inside} aria-hidden="true">
          {children}
        </div>
      </div>
      <div className={styles.words}>
        <h3 className={l.subheading}>{title}</h3>
        <p>{text}</p>
      </div>
    </li>
  );
}

/** Legato for Mac: what the live demo does not show, then every way in with its permission. */
export default function LegatoMac() {
  return (
    <section id="mac" className={l.section} aria-labelledby="mac-title">
      <div className={l.inner}>
        <SectionHeader
          id="mac-title"
          title="On your Mac, beside the text"
          lead="Legato lives in the menu bar and opens where you write. Its answer goes back into the same place, so there is no window to switch to and nothing to paste."
        />
        <ul className={styles.cells}>
          <Cell
            className={styles.tall}
            title="Compare the answers"
            text="Ask up to three more models with one press, and take the answer you like. Each answer says which model wrote it, and where that model runs."
            label="A Legato panel for Shorten with four answers: from Qwen4-35B-A3B on this Mac, Claude Sonnet 5.6, GPT-6.1 Terra and Gemini Helium."
          >
            <Panel action="shorten" source="Hi Sam, I went to the store yesterday but they were closed." compare>
              <Answer kind="rewrite">{SHORT}</Answer>
              <Answer kind="rewrite" model="Claude Sonnet 5.6, Anthropic" cloud replace>
                Hi Sam, the store was closed. What&apos;s the address? I&apos;ll go again tomorrow.
              </Answer>
              <Answer kind="rewrite" model="GPT-6.1 Terra, OpenAI" cloud replace>
                Hi Sam, the store was closed yesterday. Could you send its address? I&apos;ll try again tomorrow.
              </Answer>
              <Answer kind="rewrite" model="Gemini Helium, Google" cloud replace>
                Hi Sam, no luck at the store yesterday. Can you send the address so I can go back tomorrow?
              </Answer>
              <MoreModels />
            </Panel>
          </Cell>
          <Cell
            title="It waits until you select"
            text="A small bar comes up beside the words. Pick what it offers first, or switch it off for an app."
            label="A line of text with some words selected, and the bar of Legato under it: Translate, Explain, Improve and more."
          >
            <p className={styles.sample}>
              A clause about <span>force majeure</span> ends the contract.
            </p>
            <div className={styles.center}>
              <Pill />
            </div>
          </Cell>
          <Cell
            title="It reads what you cannot select"
            text="Draw a frame around a picture, a video or a menu. Your Mac reads the words itself, so the picture goes to no model."
            label="A Japanese ferry sign in a frame, and a Legato panel with its translation: Ferry terminal. Last boat 18:40."
          >
            <div className={styles.sign} lang="ja">
              <b>フェリーのりば</b>
              <span>最終便 18:40</span>
              <i />
            </div>
            <div className={styles.under}>
              <Panel action="translate" source="フェリーのりば 最終便 18:40" copy>
                <Languages from="Japanese">
                  <Language>English</Language>
                </Languages>
                <Answer>Ferry terminal. Last boat 18:40.</Answer>
              </Panel>
            </div>
          </Cell>
        </ul>
        <FactTable
          caption="Six ways in. Half of them need no permission, and Legato asks for one only when you use what needs it."
          columns={COLUMNS}
          rows={WAYS}
        />
      </div>
    </section>
  );
}
