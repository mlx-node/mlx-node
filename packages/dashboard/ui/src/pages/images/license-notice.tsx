import { ArrowUpRight, Scale } from 'lucide-react';
import type { ReactElement } from 'react';

import { ButtonLink } from '../../components/arc-x/button-link/button-link';
import { Badge } from '../../components/arc/badge/badge';
import { fill } from '../../lib/chat-strings';
import type { ImageModelLicense } from '../../lib/images/families';
import { IMAGES } from '../../lib/images/strings';
import { kept, useKept } from '../system-one/kept-state';
import styles from './license-notice.module.css';

const W = IMAGES.license;
const LICENSE_SEEN_KEY = 'portato.images.licenseSeen';

function readSeenLicenses(): readonly string[] {
  try {
    const raw = typeof localStorage === 'undefined' ? null : localStorage.getItem(LICENSE_SEEN_KEY);
    if (raw === null) return [];
    const parsed: unknown = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed.filter((item): item is string => typeof item === 'string') : [];
  } catch {
    return [];
  }
}

const seenLicensesCell = kept<readonly string[]>(readSeenLicenses());

/** Whether this client has already acknowledged the notice for `url`. */
export function useImageLicenseSeen(url: string | null): boolean {
  const [seen] = useKept(seenLicensesCell);
  return url === null || seen.includes(url);
}

/** Remember that this client saw the notice for `url` (via Setup download, dismiss, or first run). */
export function markImageLicenseSeen(url: string): void {
  const current = seenLicensesCell.get();
  if (current.includes(url)) return;
  const next = [...current, url];
  seenLicensesCell.set(next);
  try {
    if (typeof localStorage !== 'undefined') localStorage.setItem(LICENSE_SEEN_KEY, JSON.stringify(next));
  } catch {
    // Ignore storage quota or private-mode restrictions; in-memory state stays updated.
  }
}

export interface LicenseNoticeProps {
  license: ImageModelLicense;
  /** `panel`: standalone card in Setup; `compact`: inset notice inside a model card or active download. */
  variant?: 'panel' | 'compact';
}

/** Calm, high-contrast license notice for models with non-commercial terms (e.g. Qwen-Image-2.1). */
export function LicenseNotice({ license, variant = 'panel' }: LicenseNoticeProps): ReactElement {
  const compact = variant === 'compact';
  const readLink = (
    <ButtonLink
      href={license.url}
      variant="ghost"
      size="sm"
      className={compact ? styles.compactLink : styles.panelLink}
      label={fill(W.readLabel, { title: license.title })}
    >
      {W.read}
      <ArrowUpRight size={14} strokeWidth={1.75} aria-hidden="true" />
    </ButtonLink>
  );

  return (
    <aside className={styles.root} data-variant={variant} aria-label={W.region}>
      <span className={styles.icon} aria-hidden="true">
        <Scale size={compact ? 14 : 15} strokeWidth={1.75} />
      </span>
      <div className={styles.body}>
        <div className={styles.head}>
          <span className={styles.title}>{license.title}</span>
          <Badge tone="warning" size="sm" outline pill>
            {license.tag}
          </Badge>
          {compact ? null : readLink}
        </div>
        <p className={styles.summary}>{license.summary}</p>
        {compact ? (
          <div className={styles.compactActions}>{readLink}</div>
        ) : (
          <p className={styles.footnote}>{license.footnote}</p>
        )}
      </div>
    </aside>
  );
}
