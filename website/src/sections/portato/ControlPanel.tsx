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

/** C'3. The Control Panel's pages, then seven views of them drawn with the app's components. */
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
            <h3 className={l.subheading}>Seven views, drawn in your browser</h3>
            <p className={l.lead}>
              These are the app&apos;s own components, drawn in your browser. The numbers are example data, made from
              speeds measured on an Apple M5 Max with 128 GB. The session is a recorded one.
            </p>
            <PanelTour />
            <p className={l.note} data-nojs-only="">
              These pictures are drawn by a script. With JavaScript off, the list above says what each page shows.
            </p>
          </div>
        </div>
      </div>
    </section>
  );
}
