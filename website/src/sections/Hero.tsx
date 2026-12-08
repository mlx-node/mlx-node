import { HeroContent } from '@/components/arc/blocks/hero-section/hero-content';
import { DOWNLOAD } from '@/data/links';
import { run } from '@/data/portato-run';
import { ChatPane } from '@/portato/ChatPane';
import { ChatWindow } from '@/portato/ChatWindow';
import { ModesFigure } from '@/portato/ModesFigure';
import { WorkPane } from '@/portato/WorkPane';
import { WorkWindow } from '@/portato/WorkWindow';
import type { ReactNode } from 'react';

import styles from './Hero.module.css';

/**
 * One window height for both modes, as the app keeps one window. The Work thread (turn 6 of the recorded session,
 * whole) needs 1,007 px in Chromium (Firefox and WebKit not measured) and the PDF thread 937, so neither scrolls.
 */
const WINDOW_HEIGHT = 1024;

/**
 * The Work pane's smallest good width. Every row (the Ran rows' commands take an ellipsis) holds on one line down to
 * 360 px in Chromium (Firefox and WebKit not measured); at 456 the text reads at the Chat pane's size.
 */
const WORK_PANE_MIN = 456;

/**
 * C2. Arc hero-section in content mode, centered, with Portato's window under the copy: the Chat and the Work window,
 * the app's own components drawn at build time with recorded sessions (src/portato), and `modes`, the island that
 * switches them with the window's own Chat and Work control. animateIn is off, so the server HTML is the final state
 * (Chat). Below 840 px of figure width each window gives way to its pane.
 */
export default function Hero({ modes }: { modes: ReactNode }) {
  return (
    <HeroContent
      layout="centered"
      animateIn={false}
      className="site-hero"
      announcement={null}
      title="Run local models on your own device"
      description="Portato is a menu bar app for chat and coding work. Models run in the unified memory of an Apple Silicon Mac, an NVIDIA DGX Spark or an NVIDIA RTX Spark. The engine, the mlx command and a coding agent come in one download, so you need no Node.js and no terminal."
      // Same tab and the same arrow as the closing card's Download for Mac (Arc cta-section opens no new tab).
      primaryAction={{ label: 'Download for Mac', href: DOWNLOAD }}
      secondaryAction={{ label: 'See all builds', href: '#download' }}
      meta={[
        'macOS 26.2 or newer on Apple Silicon',
        'Preview builds for Windows ARM64 and Linux arm64',
        'Free and open source',
      ]}
      media={
        <div className={styles.shot}>
          <ModesFigure
            max={1120}
            control={modes}
            views={{
              chat: {
                label:
                  "Portato's Chat window. Someone attaches a PDF of their card statement and asks for their spending by category. The model answers with a table of each category's total and share of the month, and a short note.",
                caption: (
                  <>
                    This is Portato's own interface, showing a reply recorded from{' '}
                    <span className={styles.name}>{run.model.name}</span> on an{' '}
                    <span className={styles.name}>{run.machine.short}</span>. The card statement is made up. The speed
                    is from that one reply, not a benchmark.
                  </>
                ),
                wide: <ChatWindow conversation="pdf" height={WINDOW_HEIGHT} />,
                narrow: <ChatPane conversation="pdf" />,
              },
              work: {
                label:
                  "Portato's Work window in Bypass mode, in the woff-build repository. The agent shows its change to the Yarn settings as a diff, commits and pushes it to pull request 91, waits for the CI run and reports what it found and did.",
                caption:
                  "Work mode in Bypass, fixing the CI of a dependency upgrade pull request. Portato's own interface, showing a recorded session. Speeds and times are scaled to the current engine (PR #456); the steps and tokens are as recorded.",
                wide: <WorkWindow height={WINDOW_HEIGHT} />,
                narrow: <WorkPane />,
                paneMin: WORK_PANE_MIN,
              },
            }}
          />
        </div>
      }
    />
  );
}
