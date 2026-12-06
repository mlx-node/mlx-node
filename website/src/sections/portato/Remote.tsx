import { JoinedCells, type JoinedCell } from '@/ui/JoinedCells';

import l from '../landing.module.css';
import styles from './portato.module.css';

const CELLS: JoinedCell[] = [
  {
    title: 'Share this Mac',
    text: 'Settings › Remote shares this Mac as Inference only or Full control. It is off until you turn it on.',
  },
  {
    title: 'Pair once',
    text: 'Click Pair beside the Mac under Discovered on LAN, then type the 6-digit PIN and the 8-character code the host shows. A pasted pairing code works too.',
  },
  {
    title: 'Use its engine',
    text: "Chat and Work on your laptop run on the host's engine. Work still edits files on your laptop.",
  },
  {
    title: 'Control it',
    text: "With Full control you use the host's Chat, Work and Control Panel, with its folders.",
  },
];

/** C'3b. Remote pairing in four joined cells; the landing's Remote section has the pictures. */
export default function Remote() {
  return (
    <section id="remote" className={l.section} aria-labelledby="remote-title">
      <div className={l.inner}>
        <header className={l.header}>
          <h2 id="remote-title" className={l.heading}>
            Use it from your other Mac
          </h2>
        </header>
        <div className={styles.block}>
          <JoinedCells cells={CELLS} />
          <p className={styles.prose}>
            <a className={l.link} href="/docs/portato#remote">
              How to pair
            </a>
          </p>
        </div>
      </div>
    </section>
  );
}
