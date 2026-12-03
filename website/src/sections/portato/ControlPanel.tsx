import { TermList, type Term } from '@/ui/TermList';

import l from '../landing.module.css';
import { PanelTour } from './PanelTour';
import styles from './portato.module.css';

const PAGES: Term[] = [
  {
    term: 'Overview',
    detail: 'Engine status, token activity over the last year, the last 24 hours and the latest turns.',
  },
  {
    term: 'Engine',
    detail:
      'Live output rate, memory, turns in flight, loaded models and the KV block pool, with history up to 7 days.',
  },
  {
    term: 'Metrics',
    detail: 'Six tabs: summary, speed, usage, speculation, failures and turns, by time range and model.',
  },
  {
    term: 'Sessions',
    detail: "Your mlx agent sessions and the app's own conversations, with search, filters and a per-turn view.",
  },
  {
    term: 'Models',
    detail:
      'Local models and their disk use, a recommended catalog, and a way to reuse model files you already have on disk.',
  },
  {
    term: 'Cache',
    detail: 'Prefix caches on disk for each model: size, last use, and a button to delete an idle one.',
  },
];

/** C'3. The Control Panel's pages, then the Control Panel itself on example data: seven views of the app's pages. */
export default function ControlPanel() {
  return (
    <section id="control-panel" className={l.section} aria-labelledby="control-panel-title">
      <div className={l.inner}>
        <header className={l.header}>
          <h2 id="control-panel-title" className={l.heading}>
            See what the engine is doing
          </h2>
          <p className={l.lead}>The Control Panel is Portato&apos;s window. These are its pages.</p>
        </header>
        <div className={styles.stack}>
          <TermList items={PAGES} />
          <div className={styles.block}>
            <h3 className={l.subheading} data-js-only="">
              Try it here, on example data
            </h3>
            <p className={l.lead} data-js-only="">
              This is the app&apos;s own interface, running in your browser. Use its sidebar, tabs and charts as you
              would in the app. The numbers are example data, made from speeds measured on an Apple M5 Max with 128 GB.
              The engine&apos;s activity is a replay, and the session is a recorded one. Nothing here installs, deletes
              or changes anything.
            </p>
            <PanelTour />
            <p className={l.note} data-nojs-only="">
              With JavaScript on, the Control Panel itself runs here on example data. With it off, the list above says
              what each page shows.
            </p>
          </div>
        </div>
      </div>
    </section>
  );
}
