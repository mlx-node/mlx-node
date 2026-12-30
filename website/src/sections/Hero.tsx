import { HeroContent } from '@/components/arc/blocks/hero-section/hero-content';
import { DOWNLOAD, TESTFLIGHT } from '@/data/links';
import { Score } from '@/score/Score';
import { direct, storeAction } from '@/ui/StoreAction';
import type { ReactNode } from 'react';

import styles from './Hero.module.css';
import l from './landing.module.css';

/**
 * C2. Arc hero-section in content mode, centered, with a score under the copy: one loaded model, and every way to use
 * it in a day (src/score). The page never says what the picture shows. `play` is the island that plays the score.
 * animateIn is off, so the server HTML is the final state.
 */
export default function Hero({ play }: { play: ReactNode }) {
  return (
    <HeroContent
      layout="centered"
      animateIn={false}
      className={`site-hero ${styles.hero}`}
      announcement={null}
      title="Run local models on your own device"
      description="Portato keeps AI models in the memory of your own Mac, DGX Spark or RTX Spark. Chat with them, hand them coding work, let them fix what you write, or call them from your own code."
      // Same tab and the same arrow as the closing card's Download for Mac (Arc cta-section opens no new tab).
      primaryAction={{ label: 'Download for Mac', href: DOWNLOAD, className: direct }}
      secondaryAction={storeAction}
      tertiaryAction={{ label: 'Get the iPhone beta', href: TESTFLIGHT, external: true, className: l.iphone }}
      meta={[
        'macOS 26.2 or newer on Apple Silicon',
        <a className={l.link} href="#download">
          Previews for Windows ARM64, Linux arm64 and iPhone
        </a>,
        'Free and open source',
      ]}
      media={
        <div className={styles.score}>
          <Score control={play} />
        </div>
      }
    />
  );
}
