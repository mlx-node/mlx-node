import { SCREENS } from '@/legato/screens';
import { LEGATO_STEPS } from '@/legato/steps';
import { Fit } from '@/portato/Fit';
import { Phone as Device } from '@/portato/phone/Phone';
import { PHONE_WIDTH } from '@/portato/phone/phone-size';
import { PHONE_ATTRIBUTE, SCREEN_ATTRIBUTE, SCREEN_OFF } from '@/portato/phone/steps';
import { FeatureList, type Feature } from '@/ui/FeatureList';
import { SectionHeader } from '@/ui/SectionHeader';
import { ModelLogo } from '@dashboard/components/arc-x/model-badge/model-logos';
import { Monitor } from 'lucide-react';
import type { ReactNode } from 'react';

import l from '../landing.module.css';
import phone from '../Phone.module.css';
import styles from './IPhone.module.css';

/** What the model on the computer does at that moment. */
const WORK: Record<string, string> = {
  type: 'checks the sentence.',
  review: 'says what is wrong and why.',
  rewrite: 'writes the short version.',
  translate: 'translates it.',
};

const FACTS: Feature[] = [
  {
    term: 'A whole keyboard',
    href: '#privacy',
    detail:
      'The keys, the autocorrect, the spelling and your own words work without a network. For the rest, iOS asks you for Full Access.',
  },
  {
    term: 'It knows where not to look',
    href: '#privacy',
    detail:
      'It does not check a field for an email address, a web address, a search, a number, a user name or a code. For a password, iOS shows its own keyboard.',
  },
  {
    term: 'Also in the share sheet',
    href: '#actions',
    detail: 'An app that shares its text can send it to Legato, with the same actions. It is on the iPad too.',
  },
];

/** Legato for iPhone: its steps (an island the page passes in) beside one phone and the computer that answers. */
export default function LegatoIPhone({ steps }: { steps: ReactNode }) {
  return (
    <section id="iphone" className={l.section} aria-labelledby="iphone-title">
      <div className={l.inner}>
        <SectionHeader
          id="iphone-title"
          title="On your iPhone, above the keys"
          lead="Legato for iPhone is a keyboard and a translation app. It works in Mail, in Messages and in every other app where you type."
        />
        <div className={`${phone.grid} ${styles.grid}`} {...{ [PHONE_ATTRIBUTE]: '' }}>
          <div className={phone.steps}>{steps}</div>
          <figure className={phone.figure}>
            <div
              className={`${phone.stage} ${styles.stage}`}
              role="img"
              aria-label="Legato on an iPhone, and the Mac Studio with the model that answers. Four screens: a fix above the keys, a suggestion with its reason, a shorter message, and a translation into Chinese."
            >
              <div className={phone.device}>
                <Fit min={PHONE_WIDTH} max={PHONE_WIDTH}>
                  <Device>
                    {LEGATO_STEPS.map(({ id }, index) => (
                      <div
                        key={id}
                        className={phone.screen}
                        {...{ [SCREEN_ATTRIBUTE]: id, [SCREEN_OFF]: index === 0 ? undefined : '' }}
                      >
                        {SCREENS[id]}
                      </div>
                    ))}
                  </Device>
                </Fit>
              </div>
              <div className={phone.computer}>
                <p className={phone.name}>
                  <Monitor size={20} strokeWidth={1.75} aria-hidden="true" />
                  Mac Studio
                </p>
                <div className={phone.sides}>
                  {LEGATO_STEPS.map(({ id }, index) => (
                    <div
                      key={id}
                      className={phone.side}
                      {...{ [SCREEN_ATTRIBUTE]: id, [SCREEN_OFF]: index === 0 ? undefined : '' }}
                    >
                      <p className={phone.fact}>
                        <ModelLogo model="Qwen4-35B-A3B" className={phone.factIcon} />
                        <span>
                          <b>Qwen4-35B-A3B</b> {WORK[id]}
                        </span>
                        <span className={phone.factDetail}>Or Claude, OpenAI or Gemini, with your own key.</span>
                      </p>
                    </div>
                  ))}
                </div>
              </div>
            </div>
            <figcaption className={phone.caption}>
              The app&apos;s own screens, drawn here with a made-up conversation.
            </figcaption>
          </figure>
        </div>
        <FeatureList title="Good to know about the keyboard" items={FACTS} />
      </div>
    </section>
  );
}
