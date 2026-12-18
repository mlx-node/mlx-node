import { Boxes } from 'lucide-react';
import type { ReactElement, ReactNode } from 'react';

import { Button } from '../../components/arc/button/button';
import { fill } from '../../lib/chat-strings';
import { storeText } from '../../lib/gmail-view';
import { IMAGES } from '../../lib/images/strings';
import { StarterArt } from './art';
import { choicesCell, composerRequestCell, NEW_DRAFT, patchDraft } from './draft';
import styles from './empty.module.css';

const W = IMAGES.empty;

/** The page before the first picture: the box in the middle and four prompts to start from. */
export function Empty({
  downloading,
  onModels,
  composer,
}: {
  downloading: number | null;
  onModels: () => void;
  composer: ReactNode;
}): ReactElement {
  return (
    <div className={styles.root}>
      <div className={styles.corner}>
        <Button type="button" variant="ghost" size="md" onClick={onModels}>
          <Boxes size={16} strokeWidth={1.75} aria-hidden="true" />
          {downloading === null ? IMAGES.models : fill(IMAGES.modelsDownloading, { percent: downloading })}
        </Button>
      </div>
      <div className={styles.head}>
        <h1 className={styles.title}>{W.title}</h1>
        <p className={styles.text}>{storeText(W.text)}</p>
      </div>
      <div className={styles.composer}>{composer}</div>
      <ul className={styles.starters} aria-label={W.starters}>
        {IMAGES.starters.map((starter) => (
          <li key={starter.id} className={styles.starter}>
            <button
              type="button"
              className={styles.tile}
              title={starter.prompt}
              onClick={() => {
                patchDraft(NEW_DRAFT, { text: starter.prompt });
                choicesCell.set((prev) => ({ ...prev, shape: 'square' }));
                composerRequestCell.set('focus');
              }}
            >
              <span className={styles.art}>
                <StarterArt id={starter.id} />
              </span>
              <span className={styles.label}>{starter.label}</span>
            </button>
          </li>
        ))}
      </ul>
    </div>
  );
}
