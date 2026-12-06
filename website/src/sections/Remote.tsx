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
      'Macs that share show up through Bonjour. You can also pair with a pairing code, or by address and PIN, for example over Tailscale.',
  },
  {
    term: 'A PIN that works once',
    href: '/docs/portato#remote-security',
    detail:
      'The PIN lasts 2 minutes and locks after 5 wrong tries. Pairing sends a proof of it, not the PIN, and you can revoke a paired Mac at any time.',
  },
  {
    term: 'Post-quantum TLS',
    href: '/docs/portato#remote-security',
    detail:
      "Every connection uses TLS 1.3 with the X25519MLKEM768 key exchange. Your laptop pins the host's certificate when you pair, and a code on both screens shows you paired the right Mac.",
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
              Turn on sharing on the Mac with the most memory, then pair your laptop with the 6-digit PIN it shows. Chat
              and Work on the laptop run on the bigger Mac&apos;s engine, or you control its whole Portato.
            </p>
            <p className={l.muted}>
              Needs Portato 0.0.31 or newer on both Macs, on the same network or reachable by address.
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
              label="Portato on two Macs. The Mac Studio shares and shows a pairing PIN and a code; the MacBook Air types the PIN, sees the same code and pairs. The Mac Studio then lists the MacBook Air as a paired device."
              caption="The laptop types the PIN the Mac Studio shows."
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
