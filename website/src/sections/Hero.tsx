import { HeroContent } from '@/components/arc/blocks/hero-section/hero-content';
import { DOWNLOAD } from '@/data/links';
import { run } from '@/data/portato-run';
import { ChatPane } from '@/portato/ChatPane';
import { ChatWindow } from '@/portato/ChatWindow';
import { MockFigure } from '@/portato/MockFigure';

import styles from './Hero.module.css';

/**
 * The Chat window's height. The PDF thread needs 937 px in Chromium; at 970 the stats line sits about 60 px above the
 * message box, as in the capture, so the window never scrolls and leaves no empty band.
 */
const WINDOW_HEIGHT = 970;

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
      primaryAction={{ label: 'Download for Mac', href: DOWNLOAD }}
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
            label="Portato's Chat window. Someone attaches a PDF of their card statement and asks for their spending by category. The model answers with a table of each category's total and share of the month, and a short note."
            caption={
              <>
                This is Portato's own interface, showing a reply recorded from{' '}
                <span className={styles.name}>{run.model.name}</span> on an{' '}
                <span className={styles.name}>{run.machine.short}</span>. The card statement is made up. The speed is
                from that one reply, not a benchmark.
              </>
            }
            wide={<ChatWindow conversation="pdf" height={WINDOW_HEIGHT} />}
            narrow={<ChatPane conversation="pdf" />}
          />
        </div>
      }
    />
  );
}
