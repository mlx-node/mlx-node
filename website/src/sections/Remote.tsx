import { Fit } from '@/portato/Fit';
import { PortatoScope } from '@/portato/PortatoScope';
import { FeatureList, type Feature } from '@/ui/FeatureList';
import { REMOTE_PAIR_END, REMOTE_SWITCH_END, RemotePair, RemoteSwitch } from '@dashboard/shell/remote-demo';
import type { ReactNode } from 'react';

import l from './landing.module.css';
import styles from './Remote.module.css';

const PAIRING_FEATURES: Feature[] = [
  {
    term: 'Off until you turn it on',
    href: '/docs/portato#remote',
    detail:
      'Other Macs can connect only after you turn on sharing in Settings › Remote, as Inference only or Full control.',
  },
  {
    term: 'Found on your network',
    href: '/docs/portato#remote',
    detail:
      'Macs that share show up through Bonjour. Click Pair, then approve on the other Mac. You can also pair by address, for example over Tailscale, or with a pairing code.',
  },
  {
    term: 'A PIN that works once',
    href: '/docs/portato#remote-security',
    detail:
      'You approve each request on the bigger Mac. Its PIN lasts 2 minutes, works only for the Mac that asked, and locks after 5 wrong tries. Pairing sends a proof of the PIN, not the PIN, and you can revoke a paired Mac at any time.',
  },
  {
    term: 'Post-quantum TLS',
    href: '/docs/portato#remote-security',
    detail:
      "Every connection uses TLS 1.3 with the X25519MLKEM768 key exchange. Your laptop pins the host's certificate when you pair, and you type the host's verification code, so you know you paired the right Mac.",
  },
  {
    term: 'Its engine or its whole app',
    href: '/docs/portato#remote',
    detail:
      "With Inference only, Work still edits files on your laptop while the bigger Mac runs the model. With Full control you use the bigger Mac's Portato and its folders.",
  },
  {
    term: 'Its numbers, live',
    href: '/docs/portato#remote',
    detail: "The Engine and Overview pages show the other Mac's speed, turns and history while you use its engine.",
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

/** C3b. Remote pairing: a laptop uses a bigger Mac's engine, or controls its whole Portato. */
export default function Remote() {
  return (
    <section id="remote" className={l.section} aria-labelledby="remote-title">
      <div className={l.inner}>
        <div className={styles.grid}>
          <div className={styles.copy}>
            <h2 id="remote-title" className={l.heading}>
              Use your bigger Mac from your laptop
            </h2>
            <p className={l.lead}>
              Turn on sharing on the Mac with the most memory. Your laptop asks to pair, you approve on the bigger Mac,
              then type the PIN it shows. Chat and Work on the laptop run on the bigger Mac&apos;s engine, or you
              control its whole Portato.
            </p>
            <p className={l.muted}>Both Macs must be on the same network, or reachable by address.</p>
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
