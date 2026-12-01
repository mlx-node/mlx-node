import { HeroContent } from '@/components/arc/blocks/hero-section/hero-content';
import { RELEASE } from '@/data/links';
import { ChatPane } from '@/portato/ChatPane';
import { ChatWindow } from '@/portato/ChatWindow';
import { MockFigure } from '@/portato/MockFigure';

import styles from './portato.module.css';

/**
 * The Python pane's smallest good width: its widest code row (51 characters) holds on one line down to 448 px in
 * Chromium, Firefox and WebKit, so 8 px are spare. The landing pane needs 528 for a 61-character TypeScript row.
 */
const PANE_MIN = 456;

/**
 * C'1. Arc hero-section in content mode, centered, animateIn off so the server HTML is the final state. The picture is
 * Portato's Chat window drawn with the app's own components (src/portato), with the recorded Python reply; below
 * 840 px of figure width it gives way to the chat pane. Static HTML, no script.
 */
export default function Hero() {
  return (
    <HeroContent
      layout="centered"
      animateIn={false}
      className="site-hero"
      announcement={null}
      title="Portato, local models in your menu bar"
      description="Chat with a model on your own machine, or let an agent work in a folder you choose. Portato bundles the mlx-node engine, the mlx command and the agent, so you do not need Node.js."
      // Same tab and the same arrow as the closing card's Download for Mac (Arc cta-section opens no new tab).
      primaryAction={{ label: 'Download for Mac', href: RELEASE }}
      secondaryAction={{ label: 'See all builds', href: '#download' }}
      meta={['macOS 26.2 or newer on Apple Silicon', 'Signed and notarized', 'Updates itself']}
      media={
        <div className={styles.heroShot}>
          <MockFigure
            max={1120}
            label="Portato's Chat window. Someone asks for a Python function that merges overlapping intervals. The model answers with highlighted code and a short explanation."
            caption="Portato's own interface, showing a recorded reply. The speed is from that one reply, not a benchmark."
            wide={<ChatWindow conversation="python" height={800} />}
            narrow={<ChatPane conversation="python" />}
            paneMin={PANE_MIN}
          />
        </div>
      }
    />
  );
}
