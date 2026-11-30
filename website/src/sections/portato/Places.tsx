import { TermList, type Term } from '@/ui/TermList';

import l from '../landing.module.css';

const PLACES: Term[] = [
  {
    term: 'Models',
    detail: (
      <>
        <code>~/.mlx-node/models</code>, shared with the CLI. <code>MLX_MODELS_DIR</code> changes it.
      </>
    ),
  },
  {
    term: 'The mlx command',
    detail: (
      <>
        <code>~/.mlx-node/bin/mlx</code>, created at launch.
      </>
    ),
  },
  {
    term: 'Sessions',
    detail: (
      <>
        Read from <code>~/.mlx-agent</code> and <code>~/.mlx-node/chat/chat-agent</code>.
      </>
    ),
  },
  {
    term: 'Traces, metrics and the cache',
    detail: (
      <>
        Under <code>~/.mlx-node</code>.
      </>
    ),
  },
];

/** C'8. The folders the app reads and writes. */
export default function Places() {
  return (
    <section className={l.section} aria-labelledby="places-title">
      <div className={l.inner}>
        <header className={l.header}>
          <h2 id="places-title" className={l.heading}>
            Where things live
          </h2>
        </header>
        <TermList items={PLACES} />
      </div>
    </section>
  );
}
