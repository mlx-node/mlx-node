import { HeroContent } from '@/components/arc/blocks/hero-section/hero-content';
import { RELEASE } from '@/data/links';
import { run } from '@/data/portato-run';
import { ChatPane } from '@/portato/ChatPane';
import { ChatWindow } from '@/portato/ChatWindow';
import { MockFigure } from '@/portato/MockFigure';

import styles from './Hero.module.css';

/**
 * C2. Arc hero-section in content mode, centered, with Portato's Chat window under the copy: the app's own components
 * drawn at build time with a recorded reply (src/portato). Static HTML, no island: animateIn is off, so the server
 * HTML is the final state, and the picture needs no script. Below 840 px of figure width the window gives way to the
 * chat pane.
 */
export default function Hero() {
  return (
    <HeroContent
      layout="centered"
      animateIn={false}
      className="site-hero"
      announcement={null}
      title="Run local models on your Mac"
      description="Portato is a menu bar app for chat and coding work with models that run on your own machine. It is built on mlx-node, an open source engine you can also use from the terminal, over HTTP or from TypeScript."
      // Same tab and the same arrow as the closing card's Download for Mac (Arc cta-section opens no new tab).
      primaryAction={{ label: 'Download for Mac', href: RELEASE }}
      secondaryAction={{ label: 'See all builds', href: '/portato#download' }}
      meta={[
        'macOS 26.2 or newer on Apple Silicon',
        'Preview builds for Windows ARM64 and Linux arm64',
        'Free and open source',
      ]}
      media={
        <div className={styles.shot}>
          <MockFigure
            max={1120}
            label="Portato's Chat window. Someone asks for a TypeScript debounce function. The model answers with highlighted code, an example and a short explanation."
            caption={
              <>
                This is Portato's own interface, showing a reply recorded from{' '}
                <span className={styles.name}>{run.model.name}</span> on an{' '}
                <span className={styles.name}>{run.machine.short}</span>. The speed is from that one reply, not a
                benchmark.
              </>
            }
            wide={<ChatWindow conversation="typescript" height={800} />}
            narrow={<ChatPane conversation="typescript" />}
          />
        </div>
      }
    />
  );
}
