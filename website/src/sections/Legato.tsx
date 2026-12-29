import { ActionLink } from '@/components/arc/blocks/hero-section/hero-content';
import { Draft, Selected } from '@/legato/Desk';
import { LegatoIcon } from '@/legato/Mark';
import { CheckAnswer, Panel } from '@/legato/Panel';
import { TEXT } from '@/legato/sample';
import { SCREENS } from '@/legato/screens';
import { Fit } from '@/portato/Fit';
import { Phone as Device } from '@/portato/phone/Phone';
import { PHONE_WIDTH } from '@/portato/phone/phone-size';
import { JoinedCells, type JoinedCell } from '@/ui/JoinedCells';
import { SectionHeader } from '@/ui/SectionHeader';

import l from './landing.module.css';
import styles from './Legato.module.css';

const CELLS: JoinedCell[] = [
  {
    title: 'On the Mac',
    text: 'Select text in any app. A small bar comes up beside it, and the answer goes back into the same place.',
  },
  {
    title: 'On the iPhone',
    text: 'A keyboard that checks each sentence as you type it. With another keyboard, tap Translate on the text you select.',
  },
];

/** The writing app of the family: the same text on both devices, with the model that Portato has loaded. */
export default function Legato() {
  return (
    <section id="legato" className={l.section} aria-labelledby="legato-title">
      <div className={l.inner}>
        <SectionHeader
          id="legato-title"
          title="Legato fixes what you write"
          inline
          mark={<LegatoIcon size={64} />}
          lead="It corrects, rewrites and translates in the app where you type. The model that Portato has loaded does the work, or you give it a key of your own."
        >
          <div className={styles.action}>
            <ActionLink kind="primary" action={{ label: 'Try Legato', href: '/legato' }} />
          </div>
        </SectionHeader>
        <figure className={styles.figure}>
          <div
            className={styles.stage}
            role="img"
            aria-label="The same message on a Mac and on an iPhone. On the Mac, a panel shows each mistake with its fix and the reason. On the iPhone, the keyboard offers the first fix: went, in place of have went."
          >
            <div className={styles.scene}>
              <div className={styles.desk} aria-hidden="true">
                <Draft>
                  <Selected>{TEXT}</Selected>
                </Draft>
                <div className={styles.panel}>
                  <Panel action="check" source={TEXT}>
                    <CheckAnswer />
                  </Panel>
                </div>
              </div>
              <div className={styles.phone}>
                <Fit min={PHONE_WIDTH} max={PHONE_WIDTH}>
                  <Device>{SCREENS.type}</Device>
                </Fit>
              </div>
            </div>
          </div>
        </figure>
        <JoinedCells cells={CELLS} />
      </div>
    </section>
  );
}
