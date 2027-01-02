import { ActionLink } from '@/components/arc/blocks/hero-section/hero-content';
import { LEGATO_DOWNLOAD, LEGATO_TESTFLIGHT, LEGATO_WIN_DOWNLOAD } from '@/data/links';
import { LegatoIcon } from '@/legato/Mark';
import { SectionHeader } from '@/ui/SectionHeader';
import type { ReactNode } from 'react';

import l from '../landing.module.css';
import styles from './Get.module.css';

function Card({ icon, title, text, children }: { icon: ReactNode; title: string; text: string; children: ReactNode }) {
  return (
    <li className={styles.card}>
      {icon}
      <h3 className={l.subheading}>{title}</h3>
      <p className={styles.text}>{text}</p>
      <div className={styles.action}>{children}</div>
    </li>
  );
}

/** Legato for each device, and the app that keeps the model. */
export default function LegatoGet() {
  return (
    <section id="get" className={l.section} aria-labelledby="get-title">
      <div className={l.inner}>
        <SectionHeader
          id="get-title"
          title="Get Legato"
          lead="Start with one device. Each has its own settings and its own list of actions."
        />
        <ul className={styles.cards}>
          <Card
            icon={<LegatoIcon size={56} />}
            title="Legato for Mac"
            text="It needs macOS 26 or newer. New versions install when you quit the app, and you can switch that off."
          >
            <ActionLink kind="primary" action={{ label: 'Download for Mac', href: LEGATO_DOWNLOAD }} />
          </Card>
          <Card
            icon={<LegatoIcon size={56} />}
            title="Legato for Windows"
            text="It needs Windows 11 on x64 or ARM64. The signed installer brings the full runtime with it."
          >
            <ActionLink kind="primary" action={{ label: 'Download for Windows', href: LEGATO_WIN_DOWNLOAD }} />
          </Card>
          <Card
            icon={<LegatoIcon size={56} />}
            title="Legato for iPhone and iPad"
            text="It needs iOS 26 or iPadOS 26. It comes as a beta on TestFlight, which is Apple's app for betas."
          >
            {LEGATO_TESTFLIGHT === null ? (
              <p className={styles.soon}>The public beta is not open yet.</p>
            ) : (
              <ActionLink
                kind="secondary"
                className={l.iphone}
                action={{ label: 'Get the beta', href: LEGATO_TESTFLIGHT, external: true }}
              />
            )}
          </Card>
          <Card
            icon={<img src="/portato-icon.png" width={56} height={56} alt="" loading="lazy" />}
            title="Portato, for the model"
            text="It downloads a model, keeps it in memory and answers Legato on all your devices. It also has Chat and Work."
          >
            <ActionLink kind="secondary" action={{ label: 'See Portato', href: '/' }} />
          </Card>
        </ul>
      </div>
    </section>
  );
}
