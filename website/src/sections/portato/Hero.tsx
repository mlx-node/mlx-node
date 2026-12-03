import { HeroContent } from '@/components/arc/blocks/hero-section/hero-content';
import { DOWNLOAD } from '@/data/links';
import { ChatPane } from '@/portato/ChatPane';
import { ChatWindow } from '@/portato/ChatWindow';
import { MockFigure } from '@/portato/MockFigure';

import styles from './portato.module.css';

/**
 * The Chat window's height. The letter thread needs a window of 824 px in Chromium; at 860 the stats line sits about
 * 60 px above the message box, as in the capture, so the window never scrolls and leaves no empty band.
 */
const WINDOW_HEIGHT = 860;

/** The pane's smallest good width: no part of it spills or scrolls sideways down to 380 px in Chromium. */
const PANE_MIN = 400;

/**
 * C'1. Arc hero-section in content mode, centered, animateIn off so the server HTML is the final state. The picture is
 * Portato's Chat window drawn with the app's own components (src/portato), with the recorded reply to a photo of a
 * letter; below 840 px of figure width it gives way to the chat pane. Static HTML; the picture island (LivePictures)
 * makes the photo tile live, as in the app.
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
      primaryAction={{ label: 'Download for Mac', href: DOWNLOAD }}
      secondaryAction={{ label: 'See all builds', href: '#download' }}
      meta={['macOS 26.2 or newer on Apple Silicon', 'Signed and notarized', 'Updates itself']}
      media={
        <div className={styles.heroShot}>
          <MockFigure
            max={1120}
            label="Portato's Chat window. Someone attaches a phone photo of a letter in Japanese from their city office and asks what it is and what they need to do by when. The model answers in English that it is a reminder for unpaid residence tax, with a small table of the amount, the deadline and the places to pay."
            caption="Portato's own interface, showing a recorded reply. The letter in the photo is made up. The speed is from that one reply, not a benchmark."
            wide={<ChatWindow conversation="letter" height={WINDOW_HEIGHT} />}
            narrow={<ChatPane conversation="letter" />}
            paneMin={PANE_MIN}
          />
        </div>
      }
    />
  );
}
