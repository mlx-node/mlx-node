import { HeroContent } from '@/components/arc/blocks/hero-section/hero-content';
import { DOWNLOAD } from '@/data/links';
import { chatModel, run } from '@/data/portato-run';
import { ChatWindow } from '@/portato/ChatWindow';
import { ModesFigure } from '@/portato/ModesFigure';
import { ChatPhone, WorkPhone } from '@/portato/phone/HeroPhones';
import { WorkWindow } from '@/portato/WorkWindow';
import type { ReactNode } from 'react';

import styles from './Hero.module.css';

/**
 * One window height for both modes, as the app keeps one window. The Work thread (turn 6 of the recorded session,
 * whole) needs 1,007 px in Chromium (Firefox and WebKit not measured) and the PDF thread 937, so neither scrolls.
 */
const WINDOW_HEIGHT = 1024;

/**
 * C2. Arc hero-section in content mode, centered, with one conversation on two devices under the copy: Portato's
 * window, the app's own components drawn at build time with recorded sessions (src/portato), and the phone app beside
 * it (src/portato/phone). `modes` is the island that switches both with the window's own Chat and Work control.
 * animateIn is off, so the server HTML is the final state (Chat).
 */
export default function Hero({ modes }: { modes: ReactNode }) {
  return (
    <HeroContent
      layout="centered"
      animateIn={false}
      className="site-hero"
      announcement={null}
      title="Run local models on your own device"
      description="Portato is a desktop app for chat and coding work, with an iPhone app that uses it from your pocket. Models run in the memory of your own Mac, DGX Spark or RTX Spark. One download has it all, so you need no Node.js and no terminal."
      // Same tab and the same arrow as the closing card's Download for Mac (Arc cta-section opens no new tab).
      primaryAction={{ label: 'Download for Mac', href: DOWNLOAD }}
      secondaryAction={{ label: 'See all builds', href: '#download' }}
      meta={[
        'macOS 26.2 or newer on Apple Silicon',
        'Previews for Windows ARM64, Linux arm64 and iPhone',
        'Free and open source',
      ]}
      media={
        <div className={styles.shot}>
          <ModesFigure
            max={1280}
            control={modes}
            views={{
              chat: {
                label:
                  "The same chat in Portato's window and on an iPhone. Someone attaches a PDF of their card statement and asks for their spending by category. The model answers with a table of each category's total and share of the month, and a short note.",
                caption: (
                  <>
                    <span className={styles.both}>The same chat on the computer and on the phone. </span>
                    The reply was recorded from <span className={styles.name}>{chatModel.name}</span> on an{' '}
                    <span className={styles.name}>{run.machine.short}</span>. The card statement is made up. The speed
                    is from that one reply, not a benchmark.
                  </>
                ),
                desktop: <ChatWindow height={WINDOW_HEIGHT} rail />,
                phone: <ChatPhone />,
              },
              work: {
                label:
                  "The same Work conversation in Portato's window and on an iPhone, in Bypass mode, in the woff-build repository. The agent shows its change to the Yarn settings as a diff, commits and pushes it to pull request 91, waits for the CI run and reports what it found and did.",
                caption: (
                  <>
                    <span className={styles.both}>The same work on the computer and on the phone. </span>
                    The agent fixes the CI of a pull request in Bypass mode. This is a recorded session. Speeds and
                    times are scaled to the current engine (PR #456); the steps and tokens are as recorded.
                  </>
                ),
                desktop: <WorkWindow height={WINDOW_HEIGHT} rail />,
                phone: <WorkPhone />,
              },
            }}
          />
        </div>
      }
    />
  );
}
