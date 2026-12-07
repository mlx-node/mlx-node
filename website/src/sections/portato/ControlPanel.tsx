import { IslandIds } from '@/ui/IslandIds';
import { SectionHeader } from '@/ui/SectionHeader';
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

/**
 * The Control Panel itself on example data: seven views of the app's pages. Without JavaScript the list of its six
 * pages stands in for it.
 */
export default function ControlPanel() {
  return (
    <IslandIds name="control-panel">
      <section id="control-panel" className={l.section} aria-labelledby="control-panel-title">
        <div className={l.inner}>
          <SectionHeader
            id="control-panel-title"
            title="See what the engine is doing"
            lead={
              <>
                The Control Panel is Portato&apos;s window.{' '}
                <span data-js-only="">
                  This is its own interface, running in your browser on example data, made from speeds measured on an
                  Apple M5 Max with 128 GB. The engine&apos;s activity is a replay, and the session is a recorded one.
                  Nothing here installs, deletes or changes anything.
                </span>
              </>
            }
          />
          <PanelTour />
          <div data-nojs-only="">
            <div className={styles.block}>
              <TermList items={PAGES} />
              <p className={l.note}>
                With JavaScript on, the Control Panel itself runs here on example data. With it off, the list above says
                what each page shows.
              </p>
            </div>
          </div>
        </div>
      </section>
    </IslandIds>
  );
}
