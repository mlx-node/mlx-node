import { Badge } from '@/components/arc/badge/badge';
import { ActionLink } from '@/components/arc/blocks/hero-section/hero-content';
import { LEGATO_DOWNLOAD, LEGATO_WIN_DOWNLOAD, RELEASE, TESTFLIGHT } from '@/data/links';
import { portatoBuilds, statusLabel, type SupportStatus } from '@/data/models';
import { LegatoIcon } from '@/legato/Mark';
import { FactTable, type FactColumn } from '@/ui/FactTable';
import { JoinedCells, type JoinedCell } from '@/ui/JoinedCells';
import { SectionHeader } from '@/ui/SectionHeader';
import { direct, storeAction } from '@/ui/StoreAction';
import { TermList, type Term } from '@/ui/TermList';
import { SquareTerminal } from 'lucide-react';
import type { ReactNode } from 'react';

import l from '../landing.module.css';
import styles from './portato.module.css';

const COLUMNS: FactColumn[] = [
  { key: 'system', label: 'System' },
  { key: 'file', label: 'Install from', nowrap: true },
  { key: 'status', label: 'Status' },
  { key: 'notes', label: 'Notes' },
];

/** The other parts of the hero's score, each with its own way to get it. */
const FAMILY: { name: string; text: string; href: string; link: string; icon: ReactNode }[] = [
  {
    name: 'Portato for iPhone',
    text: 'Chat, Work and the engine from your pocket. A beta for iOS 26.',
    href: TESTFLIGHT,
    link: 'Get the iPhone app',
    icon: <img src="/portato-icon.png" width={44} height={44} alt="" loading="lazy" />,
  },
  {
    name: 'Legato for Mac',
    text: 'Fixes and translates what you write in other apps. macOS 26 or newer.',
    href: LEGATO_DOWNLOAD,
    link: 'Download Legato',
    icon: <LegatoIcon size={44} />,
  },
  {
    name: 'Legato for Windows',
    text: 'Fixes and translates what you write in other apps. Windows 11 (x64 and ARM64).',
    href: LEGATO_WIN_DOWNLOAD,
    link: 'Download Legato for Windows',
    icon: <LegatoIcon size={44} />,
  },
  {
    name: 'Legato for iPhone',
    text: 'A keyboard with the same help. The public beta is not open yet.',
    href: '/legato#iphone',
    link: 'See Legato for iPhone',
    icon: <LegatoIcon size={44} />,
  },
  {
    name: 'The mlx command',
    text: 'Models, coding agents and a server in your terminal. One npm install.',
    href: '/docs',
    link: 'Read the quickstart',
    icon: (
      <span className={styles.tile}>
        <SquareTerminal size={22} strokeWidth={1.75} aria-hidden="true" />
      </span>
    ),
  },
];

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

/** "Preview" is a neutral outlined badge: status colors are kept for real status. */
const badge = (status: SupportStatus) => (
  <Badge tone="neutral" outline={status === 'preview'}>
    {statusLabel[status]}
  </Badge>
);

/**
 * The builds, then what the one download holds and how other tools use its engine. Every download link is the latest
 * release page or the Microsoft Store, never a file: file names carry a version (O14). The table names the kind of file
 * only. `command` is the island the page passes in: the Claude Code command with its Copy button. `in-the-box`,
 * `menu-bar-title` and `places-title` are ids that links from elsewhere use.
 */
export default function Download({ command }: { command: ReactNode }) {
  return (
    <section id="download" className={l.section} aria-labelledby="download-title">
      <div className={l.inner}>
        <SectionHeader
          id="download-title"
          title="Download Portato"
          inline
          mark={<img className={styles.icon} src="/portato-icon.png" width={64} height={64} alt="" decoding="async" />}
          lead="Builds are on GitHub Releases, and the Windows build is also in the Microsoft Store. The Mac build is the main one. The Windows and Linux builds are previews for two NVIDIA machines."
        >
          <div className={styles.actions}>
            <ActionLink
              className={direct}
              kind="primary"
              action={{ label: 'Open the latest release', href: RELEASE, external: true }}
            />
            <ActionLink kind="secondary" action={storeAction} />
          </div>
        </SectionHeader>
        <div className={styles.stack}>
          <div className={styles.block}>
            <FactTable
              caption="Portato builds"
              columns={COLUMNS}
              rows={portatoBuilds.map((row) => ({ ...row, status: badge(row.status) }))}
            />
            <p className={l.note}>
              Install steps for each system are in the Portato guide.{' '}
              <a className={l.link} href="/docs/portato#install">
                Read the Portato guide
              </a>
            </p>
          </div>
          <div className={styles.block}>
            <h3 className={l.subheading}>For your other devices and tools</h3>
            <ul className={styles.family}>
              {FAMILY.map((item) => (
                <li key={item.name}>
                  {item.icon}
                  <span className={styles.member}>
                    <b>{item.name}</b>
                    <span>{item.text}</span>
                  </span>
                  <a className={l.link} href={item.href}>
                    {item.link}
                  </a>
                </li>
              ))}
            </ul>
          </div>
          <div id="in-the-box" className={styles.block}>
            <h3 id="in-the-box-title" className={l.subheading}>
              One download, the whole stack
            </h3>
            <JoinedCells cells={CELLS} row />
          </div>
          <div className={styles.pair}>
            <div className={styles.block}>
              <h3 id="menu-bar-title" className={l.subheading}>
                Use the engine in other tools
              </h3>
              <p className={styles.prose}>
                Claude Code and Codex can run on the same engine. In the menu of Portato&apos;s status icon, pick Copy
                Claude Code Command or Copy Codex Command, then paste it in a terminal.
              </p>
              {command}
              <p className={l.note}>
                The app fills in the port and the token. They change each time the engine starts.
              </p>
            </div>
            <div className={styles.block}>
              <h3 id="places-title" className={l.subheading}>
                Where things live
              </h3>
              <TermList items={PLACES} />
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
