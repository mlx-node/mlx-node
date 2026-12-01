import { LightboxGallery } from '@/components/arc/lightbox-gallery/lightbox-gallery';
import arc from '@/components/arc/lightbox-gallery/lightbox-gallery.module.css';
import { galleryImages } from '@/data/gallery';
import type { Theme } from '@/data/shots';
import { type CSSProperties, useEffect } from 'react';

import styles from './Gallery.module.css';

const THEMES: Theme[] = ['light', 'dark'];
const LABEL = 'Portato screenshots';
const MIN_COLUMN = 480;
const GAP = 12;

/**
 * In the viewer, Next is disabled on the last photo and Previous on the first. A click there leaves focus on a button
 * that has just been disabled, so the browser drops it to <body>, outside the dialog, and Escape and the arrow keys
 * stop working. When a focused side button turns disabled, focus moves to the other one, or to Close.
 */
function useViewerFocus() {
  useEffect(() => {
    const observer = new MutationObserver((records) => {
      for (const record of records) {
        const button = record.target;
        if (!(button instanceof HTMLButtonElement) || !button.disabled || !button.dataset.side) continue;
        const dialog = button.closest<HTMLElement>('[role="dialog"]');
        if (!dialog) continue;
        const active = document.activeElement;
        if (active && active !== document.body && active !== button) continue;
        const other = dialog.querySelector<HTMLButtonElement>('button[data-side]:not([disabled])');
        const close = dialog.querySelector<HTMLButtonElement>('button[aria-label="Close viewer"]');
        (other ?? close)?.focus({ preventScroll: true });
        return;
      }
    });
    observer.observe(document.body, { subtree: true, attributes: true, attributeFilter: ['disabled'] });
    return () => observer.disconnect();
  }, []);
}

function ThemeGallery({ theme }: { theme: Theme }) {
  const images = galleryImages(theme);
  // Each photo shows its name on the picture (Gallery.module.css). The names come from the same data as the viewer's
  // captions, one custom property per photo; the button's own label stays what a screen reader reads.
  const names = Object.fromEntries(
    images.map((image, index) => [`--tile-name-${index + 1}`, JSON.stringify(image.title ?? '')]),
  ) as CSSProperties;
  // Rows in reading order (the captures share one size): the photos sit in the page in the order they are seen and
  // numbered, so Tab and a screen reader meet them 1, 2, 3, 4. Two columns, one on a phone; with an even count no
  // picture sits alone on a row.
  // The viewer needs a script, so the gallery is in a script-only box. Its <noscript> twin draws the same grid with
  // Arc's classes, each picture a link to its full-size file, so no control on the page is dead.
  return (
    <div data-shot={theme} className={styles.root} style={names}>
      <div data-js-only="">
        <LightboxGallery images={images} minColumnWidth={MIN_COLUMN} gap={GAP} rows label={LABEL} />
      </div>
      <noscript>
        <div className={arc.root} role="region" aria-label={LABEL}>
          <div
            className={arc.rows}
            style={{ gap: GAP, '--gallery-min': `${MIN_COLUMN}px`, '--gallery-gap': `${GAP}px` } as CSSProperties}
          >
            {images.map((image, index) => (
              <a
                key={image.src}
                href={image.src}
                className={arc.thumb}
                style={{ aspectRatio: `${image.width} / ${image.height}` }}
                aria-label={`Open ${image.title ?? image.alt}, photo ${index + 1} of ${images.length}`}
              >
                <img
                  src={image.src}
                  alt=""
                  width={image.width}
                  height={image.height}
                  loading="lazy"
                  decoding="async"
                  className={arc.thumbImage}
                />
              </a>
            ))}
          </div>
        </div>
      </noscript>
    </div>
  );
}

/**
 * Arc lightbox-gallery, once per theme. The [data-shot] rules in style.css show the one that matches the theme, so the
 * hidden one is out of the tab order and nothing in React tracks the theme.
 */
export function Gallery() {
  useViewerFocus();
  return (
    <>
      {THEMES.map((theme) => (
        <ThemeGallery key={theme} theme={theme} />
      ))}
    </>
  );
}
