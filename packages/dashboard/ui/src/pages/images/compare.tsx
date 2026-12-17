import { ChevronsLeftRight } from 'lucide-react';
import { useState, type CSSProperties, type ReactElement } from 'react';

import { useImageFile } from '../../lib/images/files';
import { IMAGES } from '../../lib/images/strings';
import styles from './compare.module.css';

const W = IMAGES.view;

/** The picture before over the picture after, cut at a divider. The range input on top takes the drag and the keys. */
export function Compare({ beforeId }: { beforeId: string }): ReactElement {
  const [cut, setCut] = useState(50);
  const thumb = useImageFile(beforeId, 'thumb').url;
  const full = useImageFile(beforeId, 'full').url;
  const before = full ?? thumb;
  return (
    <div className={styles.root} style={{ '--cut': `${cut}%` } as CSSProperties}>
      {before === null ? null : <img className={styles.before} src={before} alt={W.beforeAlt} draggable={false} />}
      <span className={styles.line} aria-hidden="true" />
      <span className={styles.handle} aria-hidden="true">
        <ChevronsLeftRight size={16} strokeWidth={1.75} />
      </span>
      <span className={styles.label} data-side="before" aria-hidden="true">
        {W.before}
      </span>
      <span className={styles.label} data-side="after" aria-hidden="true">
        {W.after}
      </span>
      <input
        type="range"
        className={styles.range}
        min={0}
        max={100}
        value={cut}
        aria-label={W.divider}
        aria-valuetext={`${cut}%`}
        onChange={(event) => setCut(Number(event.target.value))}
      />
    </div>
  );
}
