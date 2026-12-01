import { JoinedCells, type JoinedCell } from '@/ui/JoinedCells';

import l from '../landing.module.css';

const CELLS: JoinedCell[] = [
  { title: 'The engine', text: 'The same native engine as the npm packages, with its native kernels.' },
  { title: 'A local server', text: 'It listens on 127.0.0.1 on a port picked at start and needs a token.' },
  {
    title: 'The mlx command',
    text: (
      <>
        At launch the app creates <span className={l.nowrap}>~/.mlx-node/bin/mlx</span>. It does not overwrite another
        command and does not edit your shell files.
      </>
    ),
  },
  {
    title: 'The agent',
    text: 'The coding agent behind Chat and Work. It updates on its own schedule from the menu.',
  },
];

/** C'4. What the one download holds, as four joined cells: two by two when wide, one column on phones. */
export default function InTheBox() {
  return (
    <section className={l.section} aria-labelledby="in-the-box-title">
      <div className={l.inner}>
        <header className={l.header}>
          <h2 id="in-the-box-title" className={l.heading}>
            One download, the whole stack
          </h2>
        </header>
        <JoinedCells cells={CELLS} />
      </div>
    </section>
  );
}
