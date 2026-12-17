import { ActionLink } from '@/components/arc/blocks/hero-section/hero-content';
import { TESTFLIGHT } from '@/data/links';
import { Fit } from '@/portato/Fit';
import { Phone as Device } from '@/portato/phone/Phone';
import { PHONE_WIDTH } from '@/portato/phone/phone-size';
import { ApproveScreen, ChatScreen, CODE, EngineScreen, HOST, PairScreen, PIN } from '@/portato/phone/screens';
import screens from '@/portato/phone/screens.module.css';
import { PHONE_ATTRIBUTE, PHONE_STEPS, SCREEN_ATTRIBUTE, SCREEN_OFF, type PhoneStep } from '@/portato/phone/steps';
import { FeatureList, type Feature } from '@/ui/FeatureList';
import { SectionHeader } from '@/ui/SectionHeader';
import { ModelLogo } from '@dashboard/components/arc-x/model-badge/model-logos';
import { CircleCheck, CirclePause, Cpu, Monitor } from 'lucide-react';
import type { ReactNode } from 'react';

import l from './landing.module.css';
import styles from './Phone.module.css';

const SCREENS: Record<PhoneStep, ReactNode> = {
  pair: <PairScreen />,
  ask: <ChatScreen />,
  approve: <ApproveScreen />,
  watch: <EngineScreen />,
};

function Fact({ icon, detail, children }: { icon: ReactNode; detail: string; children: ReactNode }) {
  return (
    <p className={styles.fact}>
      {icon}
      <span>{children}</span>
      <span className={styles.factDetail}>{detail}</span>
    </p>
  );
}

/** What the computer does at that moment. */
const COMPUTER: Record<PhoneStep, ReactNode> = {
  pair: (
    <dl className={styles.codes}>
      <div>
        <dt>PIN</dt>
        <dd className={styles.pin}>{`${PIN.slice(0, 3)} ${PIN.slice(3)}`}</dd>
      </div>
      <div>
        <dt>Verification code</dt>
        <dd>{CODE}</dd>
      </div>
    </dl>
  ),
  ask: (
    <Fact icon={<ModelLogo model="Qwen4-35B-A3B" className={styles.factIcon} />} detail="The chat is saved here too.">
      <b>Qwen4-35B-A3B</b> writes the answer here.
    </Fact>
  ),
  approve: (
    <div className={screens.swap}>
      <div className={screens.before}>
        <Fact
          icon={<CirclePause className={styles.factIcon} strokeWidth={1.75} />}
          detail="The files stay on this computer."
        >
          <b>Work in garden-app</b> waits for you.
        </Fact>
      </div>
      <div className={screens.after}>
        <Fact
          icon={<CircleCheck className={styles.factIcon} strokeWidth={1.75} />}
          detail="The files stay on this computer."
        >
          <b>Work in garden-app</b> ran the tests.
        </Fact>
      </div>
    </div>
  ),
  watch: (
    <Fact icon={<Cpu className={styles.factIcon} strokeWidth={1.75} />} detail="Nothing runs on the phone.">
      <b>The engine</b> has three requests.
    </Fact>
  ),
};

const FACTS: Feature[] = [
  {
    term: 'At home, direct',
    href: '/docs/portato#remote-security',
    detail:
      'The phone talks to your computer with no server between them. The connection uses TLS 1.3 with a post-quantum key exchange.',
  },
  {
    term: 'Away, through your own account',
    href: '/docs/portato#remote-cloudflare',
    detail:
      'A small relay in your free Cloudflare account carries the encrypted connection. Cloudflare cannot read what goes through it.',
  },
  {
    term: 'You keep control',
    href: '/docs/portato#iphone',
    detail:
      'A paired phone controls the whole Portato on that computer, so you approve each phone there. Revoke it at any time in Settings › Remote.',
  },
];

/**
 * Portato for iPhone: the steps (an island the page passes in) beside one phone and the computer it is paired with.
 * All four screens are in the server HTML; the first one shows until the island is live.
 */
export default function Phone({ steps }: { steps: ReactNode }) {
  return (
    <section id="iphone" className={l.section} aria-labelledby="iphone-title">
      <div className={l.inner}>
        <SectionHeader
          id="iphone-title"
          title="Your own models, on your iPhone"
          lead="Portato for iPhone connects to the computer that runs your models. Chat, answer the agent and watch the engine from another room or another city. No model runs on the phone."
        />
        <div className={styles.grid} {...{ [PHONE_ATTRIBUTE]: '' }}>
          <div className={styles.steps}>{steps}</div>
          <figure className={styles.figure}>
            <div
              className={styles.stage}
              role="img"
              aria-label="Portato on an iPhone next to the Mac Studio it is paired with. Four screens: the PIN that pairs them, a chat with a local model, a command that waits for approval, and the engine page."
            >
              <div className={styles.device}>
                <Fit min={PHONE_WIDTH} max={PHONE_WIDTH}>
                  <Device>
                    {PHONE_STEPS.map((step, index) => (
                      <div
                        key={step}
                        className={styles.screen}
                        {...{ [SCREEN_ATTRIBUTE]: step, [SCREEN_OFF]: index === 0 ? undefined : '' }}
                      >
                        {SCREENS[step]}
                      </div>
                    ))}
                  </Device>
                </Fit>
              </div>
              <div className={styles.computer}>
                <p className={styles.name}>
                  <Monitor size={20} strokeWidth={1.75} aria-hidden="true" />
                  {HOST}
                </p>
                <div className={styles.sides}>
                  {PHONE_STEPS.map((step, index) => (
                    <div
                      key={step}
                      className={styles.side}
                      {...{ [SCREEN_ATTRIBUTE]: step, [SCREEN_OFF]: index === 0 ? undefined : '' }}
                    >
                      {COMPUTER[step]}
                    </div>
                  ))}
                </div>
              </div>
            </div>
            <figcaption className={styles.caption}>
              The app&apos;s own screens, drawn here with made-up conversations, codes and speeds.
            </figcaption>
          </figure>
          <div className={styles.get}>
            <ActionLink
              className={`${l.iphone} ${styles.action}`}
              kind="secondary"
              action={{ label: 'Get the beta on TestFlight', href: TESTFLIGHT, external: true }}
            />
            <p className={l.note}>
              It needs iOS 26 and Portato on a computer. TestFlight is Apple&apos;s app for betas.
            </p>
          </div>
        </div>
        <FeatureList title="How the phone reaches your computer" items={FACTS} />
      </div>
    </section>
  );
}
