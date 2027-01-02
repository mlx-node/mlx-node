import { HeroContent } from '@/components/arc/blocks/hero-section/hero-content';
import { LEGATO_DOWNLOAD } from '@/data/links';
import type { ReactNode } from 'react';

import styles from './Hero.module.css';

/** A slur from "wrote" to "meant": under the line, or at the right of the two lines where the title has two. */
function Title() {
  return (
    <span className={styles.title}>
      <span className={styles.line}>From what you </span>
      <span className={styles.phrase}>
        <span className={styles.first}>wrote </span>
        <span className={styles.line}>to what you meant</span>
        <svg className={styles.under} viewBox="0 0 100 20" preserveAspectRatio="none" aria-hidden="true">
          <path d="M0.3 1Q50 34 99.7 1Q50 25 0.3 1Z" />
        </svg>
      </span>
      <svg className={styles.side} viewBox="0 0 20 100" preserveAspectRatio="none" aria-hidden="true">
        <path d="M1 0.3Q34 50 1 99.7Q24 50 1 0.3Z" />
      </svg>
    </span>
  );
}

/** The first screen of /legato: Arc's centered hero with the live demo under the copy. */
export default function LegatoHero({ demo }: { demo: ReactNode }) {
  return (
    <HeroContent
      layout="centered"
      animateIn={false}
      className={`site-hero ${styles.hero}`}
      announcement={null}
      title={<Title />}
      description="Legato fixes, rewrites and translates text in the app you already write in. It works with the model on your own computer, or with your own key for Claude, OpenAI or Gemini."
      primaryAction={{ label: 'Download for Mac', href: LEGATO_DOWNLOAD }}
      secondaryAction={{ label: 'See it on iPhone', href: '#iphone' }}
      meta={['macOS 26 or newer', 'Windows 11', 'iOS 26 or newer', 'No account', 'Free and open source']}
      media={
        <figure className={styles.demo}>
          {demo}
          <figcaption className={styles.caption}>
            Pick an action, or press Replace. The answers here are examples, and no model runs on this page.
          </figcaption>
        </figure>
      }
    />
  );
}
