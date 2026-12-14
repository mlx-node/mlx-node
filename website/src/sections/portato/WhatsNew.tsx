import tour from '@dashboard/components/arc-x/feature-tour/feature-tour.module.css';
import type { ReactNode } from 'react';

import { PortatoScope } from '../../portato/PortatoScope';
import { demoFrame, highlightOf, MORE_DEMOS, posterTime } from '../../portato/whats-new';
import l from '../landing.module.css';
import styles from './WhatsNew.module.css';

/**
 * The still for a page without JavaScript: the dev server demo's poster frame, on the tour's own stage. The first
 * demo (peek-links) always holds parts at opacity 0 (its link bar and the folded labels of the link actions), and a
 * picture on the site may not (check-site).
 */
const STILL_DEMO = 'peek-dev-server';

function StillStage() {
  return (
    <div className={styles.scale}>
      <PortatoScope>
        <div className={tour.stage} aria-hidden="true">
          <div className={tour.demoLayer}>{demoFrame(STILL_DEMO, posterTime(STILL_DEMO))}</div>
        </div>
      </PortatoScope>
    </div>
  );
}

/**
 * `#more`: what Chat and Work reach past the model, told by the app's own What's new tour (the `tour` island,
 * WhatsNewTour.tsx). Without JavaScript: one demo's poster frame and the highlights as a list.
 */
export default function WhatsNew({ tour: island }: { tour: ReactNode }) {
  return (
    <section id="more" className={l.section} aria-labelledby="more-title">
      <div className={l.inner}>
        <div className={styles.grid}>
          <div className={styles.copy}>
            <h2 id="more-title" className={l.heading}>
              Browse pages, sign in, search the web, read mail
            </h2>
            <p className={l.lead}>
              Chat and Work can browse pages in Peek while you watch, sign in with 1Password, search the web and read
              Gmail. This is Portato&apos;s own What&apos;s new window<span data-js-only="">, playing its demos</span>{' '}
              with example data.
            </p>
            <p className={styles.more}>
              <a className={l.link} href="/changelog">
                See what changed in each release
              </a>
            </p>
          </div>
          <div className={styles.side}>
            {island}
            <div data-nojs-only="">
              <StillStage />
              <ul className={styles.list}>
                {MORE_DEMOS.map((key) => {
                  const highlight = highlightOf(key);
                  return (
                    <li key={key} className={styles.item}>
                      <span className={styles.title}>{highlight.title}</span>
                      <span className={styles.text}>{highlight.text}</span>
                    </li>
                  );
                })}
              </ul>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
