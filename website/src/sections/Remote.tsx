import { Fit } from '@/portato/Fit';
import { PortatoScope } from '@/portato/PortatoScope';
import { FeatureList, type Feature } from '@/ui/FeatureList';
import { REMOTE_PAIR_END, REMOTE_SWITCH_END, RemotePair, RemoteSwitch } from '@dashboard/shell/remote-demo';
import type { ReactNode } from 'react';

import l from './landing.module.css';
import styles from './Remote.module.css';

const PAIRING_FEATURES: Feature[] = [
  {
    term: 'Found on your network',
    href: '/docs/portato#remote',
    detail:
      'Sharing is off until you turn it on in Settings › Remote. Then the computer shows up on your laptop. You can also pair by address, for example over Tailscale.',
  },
  {
    term: 'A PIN that works once',
    href: '/docs/portato#remote-security',
    detail:
      'You approve each request on the bigger computer. Its PIN lasts 2 minutes, works only for the device that asked, and locks after 5 wrong tries. You can revoke a device at any time.',
  },
  {
    term: 'Its engine or its whole app',
    href: '/docs/portato#remote',
    detail:
      "With Engine only, Work still edits files on your laptop while the bigger computer runs the model. With Full control you use that computer's Portato and its folders.",
  },
];

/**
 * The stage's smallest good width: the demo's 420 px and 12 px of stage on each side. Below it the stage is scaled as
 * a whole (Fit), so no word of the demo is ever cut.
 */
const STAGE_MIN = 444;

/**
 * One demo on its stage, drawn by the app's own component at its last frame. The slot is where the page's island
 * (portato/RemotePlay.tsx) draws the same demo live, from its first frame, once the section scrolls into view.
 */
function DemoFigure({
  name,
  label,
  caption,
  children,
}: {
  name: string;
  label: string;
  caption: string;
  children: ReactNode;
}) {
  return (
    <figure className={styles.figure}>
      <div className={styles.frame} role="img" aria-label={label}>
        <Fit min={STAGE_MIN}>
          <PortatoScope>
            <div className={styles.stage}>
              <div className={styles.slot} data-remote-demo={name}>
                {children}
              </div>
            </div>
          </PortatoScope>
        </Fit>
      </div>
      <figcaption className={styles.caption}>{caption}</figcaption>
    </figure>
  );
}

/** C3b. Remote pairing: a laptop uses a bigger computer's engine, or controls its whole Portato. */
export default function Remote() {
  return (
    <section id="remote" className={l.section} aria-labelledby="remote-title">
      <div className={l.inner}>
        <div className={styles.grid}>
          <div className={styles.copy}>
            <h2 id="remote-title" className={l.heading}>
              Use your bigger computer from your laptop
            </h2>
            <p className={l.lead}>
              Turn on sharing on the computer with the most memory: a Mac, a DGX Spark or an RTX Spark. Chat and Work on
              your laptop then run on its engine, or you control its whole Portato.
            </p>
            <p className={l.muted}>
              Both must be on the same network, reachable by address, or connected through your own Cloudflare account.
            </p>
            <p className={styles.more}>
              <a className={l.link} href="/docs/portato#remote">
                How to pair
              </a>
            </p>
          </div>
          <div className={styles.pictures} data-remote-play="">
            <DemoFigure
              name="pair"
              label="Portato on two Macs. The MacBook Air asks the Mac Studio to pair. The Mac Studio approves and shows a PIN and a verification code. The MacBook Air types both and pairs, and the Mac Studio lists it as a paired device."
              caption="The laptop asks, and the Mac Studio approves and shows a PIN."
            >
              <RemotePair time={REMOTE_PAIR_END} />
            </DemoFigure>
            <DemoFigure
              name="switch"
              label="Portato's title bar on the MacBook Air. Its host switcher is set to the Mac Studio's engine, and a prompt sent from the laptop is answered by the model on the Mac Studio."
              caption="The title bar switches Chat to the Mac Studio's engine."
            >
              <RemoteSwitch time={REMOTE_SWITCH_END} />
            </DemoFigure>
            <p className={styles.note}>This is Portato&apos;s own interface with made-up names and addresses.</p>
          </div>
        </div>
        <div className={styles.features}>
          <FeatureList title="How pairing works" items={PAIRING_FEATURES} />
        </div>
      </div>
    </section>
  );
}
