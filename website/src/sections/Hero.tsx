import { HeroContent } from '@/components/arc/blocks/hero-section/hero-content';
import { DOWNLOAD, TESTFLIGHT } from '@/data/links';
import { chatModel, run } from '@/data/portato-run';
import { Approve } from '@/portato/Approve';
import { ChatWindow } from '@/portato/ChatWindow';
import { ModesFigure } from '@/portato/ModesFigure';
import { ChatPhone, WorkPhone } from '@/portato/phone/HeroPhones';
import { WorkWindow } from '@/portato/WorkWindow';
import { direct, storeAction } from '@/ui/StoreAction';
import type { ReactNode } from 'react';

import styles from './Hero.module.css';
import l from './landing.module.css';

/**
 * One window height for both modes, as the app keeps one window. The Work thread (the last turn of the recorded
 * session, whole) needs 979 px in Chromium (Firefox and WebKit not measured) and the PDF thread 937, so neither scrolls.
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
                  "The same Work conversation in Portato's window and on an iPhone, in the woff-build repository. Someone asks the agent to merge the pull request and clean up the local branch. Both devices show the merge command and ask to run it. After Allow once, the agent merges, deletes the branches and reports what it did.",
                caption: (
                  <>
                    <span className={styles.both}>The same work on the computer and on the phone. </span>
                    In Ask mode, a command waits until you allow it. The steps are from a recorded session that ran in
                    Bypass mode, and the request is drawn from its merge command. Speeds and times are scaled to the
                    current engine (PR #456).
                  </>
                ),
                desktop: (
                  <Approve
                    waiting={<WorkWindow height={WINDOW_HEIGHT} rail state="waiting" />}
                    done={<WorkWindow height={WINDOW_HEIGHT} rail state="done" />}
                  />
                ),
                phone: <Approve waiting={<WorkPhone state="waiting" />} done={<WorkPhone state="done" />} />,
              },
            }}
          />
        </div>
      }
    />
  );
}
