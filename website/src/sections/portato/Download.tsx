import { Badge } from '@/components/arc/badge/badge';
import { ActionLink } from '@/components/arc/blocks/hero-section/hero-content';
import { RELEASE } from '@/data/links';
import { portatoBuilds, statusLabel, type SupportStatus } from '@/data/models';
import { FactTable, type FactColumn } from '@/ui/FactTable';
import { SectionHeader } from '@/ui/SectionHeader';

import l from '../landing.module.css';
import styles from './portato.module.css';

const COLUMNS: FactColumn[] = [
  { key: 'system', label: 'System' },
  { key: 'file', label: 'File on the release page', nowrap: true },
  { key: 'status', label: 'Status' },
  { key: 'notes', label: 'Notes' },
];

/** "Preview" is a neutral outlined badge: status colors are kept for real status. */
const badge = (status: SupportStatus) => (
  <Badge tone="neutral" outline={status === 'preview'}>
    {statusLabel[status]}
  </Badge>
);

/**
 * Every download link is the latest release page, never a file: file names carry a version (O14). The table names the
 * kind of file only.
 */
export default function Download() {
  return (
    <section id="download" className={l.section} aria-labelledby="download-title">
      <div className={l.inner}>
        <SectionHeader
          id="download-title"
          title="Download Portato"
          inline
          mark={<img className={styles.icon} src="/portato-icon.png" width={64} height={64} alt="" decoding="async" />}
          lead="Builds are on GitHub Releases. The Mac build is the main one. The Windows and Linux builds are previews for two NVIDIA machines. Pick the file for your system on the release page."
        >
          <ActionLink
            className={styles.action}
            kind="primary"
            action={{ label: 'Open the latest release', href: RELEASE, external: true }}
          />
        </SectionHeader>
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
      </div>
    </section>
  );
}
