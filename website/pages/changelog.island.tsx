import { RELEASES } from '../src/data/links';
import { highlightStills } from '../src/portato/highlight-stills';
import Changelog from '../src/sections/Changelog' with { island: 'load' };
import styles from '../src/sections/Changelog.module.css';
import SiteBottom from '../src/sections/SiteBottom' with { island: 'idle' };
import SiteTop from '../src/sections/SiteTop' with { island: 'load' };

/**
 * The changelog: every released version, newest first, from the app's own changelog data. The list is an island for its
 * filters and the month bar; its server HTML holds every release and every change, and each change list is a details
 * element, so the page reads the same without a script. Highlight demos come to the island as HTML made here.
 */
export default function ChangelogPage() {
  return (
    <>
      <SiteTop current="product" />
      <main id="content" className={styles.page}>
        <div className={styles.column}>
          <header className={styles.header}>
            <h1 className={styles.heading}>Changelog</h1>
            <p className={styles.lead}>
              What changed in Portato and mlx-node, release by release. The app and the packages share one version
              number. Every build is on the{' '}
              <a className={styles.link} href={RELEASES}>
                releases page
              </a>
              .
            </p>
          </header>
          <Changelog stills={highlightStills()} />
        </div>
      </main>
      <SiteBottom variant="columns" />
    </>
  );
}
