import { type CSSProperties, type ReactElement, type ReactNode, useEffect, useRef, useState } from 'react';

import { cn } from '../../lib/cn';
import { formatBytes } from '../../lib/format';
import type { MediaAttachment } from '../../lib/system-one';
import styles from './system-one.module.css';
import { PDF_PREVIEW_PAGES, usePdfPages } from './use-pdf-pages';

/** A4, for a page that is not drawn yet. */
const PAGE_ASPECT = 210 / 297;

interface SheetFrameProps {
  scanning: boolean;
  /** Order in the stack: each sheet's band starts a little after the one above it. */
  index: number;
  className?: string;
  style?: CSSProperties;
  children: ReactNode;
}

/**
 * One sheet the model reads. While it reads, a band sweeps the sheet at an even speed: the sweep time follows the
 * sheet's height, so a long page does not rush past.
 */
export function SheetFrame({ scanning, index, className, style, children }: SheetFrameProps): ReactElement {
  const ref = useRef<HTMLDivElement | null>(null);
  const [sweepMs, setSweepMs] = useState(1600);

  useEffect(() => {
    const node = ref.current;
    if (!scanning || node === null) return;
    const observer = new ResizeObserver((entries) => {
      const height = entries[0]?.contentRect.height ?? 0;
      setSweepMs(Math.round(Math.min(4800, Math.max(1200, height * 2.6))));
    });
    observer.observe(node);
    return () => observer.disconnect();
  }, [scanning]);

  return (
    <div
      ref={ref}
      className={cn(styles.sheetFrame, className)}
      style={{ ...style, '--sweep': `${String(sweepMs)}ms`, '--i': index } as CSSProperties}
    >
      {children}
      {scanning ? <span className={styles.sheetScan} aria-hidden="true" /> : null}
    </div>
  );
}

function SheetCaption({ name, meta }: { name: string; meta: string }): ReactElement {
  return (
    <figcaption className={styles.sheetCaption}>
      <span className={styles.sheetName} title={name}>
        {name}
      </span>
      <span className={styles.sheetMeta}>{meta}</span>
    </figcaption>
  );
}

function ImageSheet({
  item,
  index,
  scanning,
}: {
  item: MediaAttachment;
  index: number;
  scanning: boolean;
}): ReactElement {
  const [size, setSize] = useState<{ width: number; height: number } | null>(null);
  const quarter = item.rotation === 90 || item.rotation === 270;
  const aspect = size === null ? 4 / 3 : quarter ? size.height / size.width : size.width / size.height;
  const shownWidth = size === null ? null : quarter ? size.height : size.width;

  return (
    <figure className={styles.mediaSheet}>
      <SheetCaption name={item.name} meta={formatBytes(item.sizeBytes)} />
      <SheetFrame
        scanning={scanning}
        index={index}
        className={styles.pictureFrame}
        style={
          {
            '--aspect': aspect,
            '--turn': `${String(item.rotation)}deg`,
            '--natural-w': shownWidth === null ? undefined : `${String(shownWidth)}px`,
          } as CSSProperties
        }
      >
        <img
          src={item.dataUrl}
          alt={item.name}
          className={styles.sheetPicture}
          data-quarter={quarter ? '' : undefined}
          onLoad={(event) =>
            setSize({ width: event.currentTarget.naturalWidth, height: event.currentTarget.naturalHeight })
          }
        />
      </SheetFrame>
    </figure>
  );
}

function PdfSheets({
  item,
  index,
  scanning,
}: {
  item: MediaAttachment;
  index: number;
  scanning: boolean;
}): ReactElement {
  const preview = usePdfPages(item.base64);
  const pagesMeta =
    preview.total > 0 ? `${String(preview.total)} ${preview.total === 1 ? 'page' : 'pages'} · ` : 'PDF · ';
  const waiting =
    preview.status === 'loading'
      ? Math.max(0, Math.min(preview.total || 1, PDF_PREVIEW_PAGES) - preview.pages.length)
      : 0;
  const more = preview.total - Math.min(preview.total, PDF_PREVIEW_PAGES);

  return (
    <figure className={styles.mediaSheet}>
      <SheetCaption name={item.name} meta={`${pagesMeta}${formatBytes(item.sizeBytes)}`} />
      {preview.status === 'failed' ? (
        <p className={styles.sheetNote}>This PDF has no preview here.</p>
      ) : (
        <div className={styles.pageStack}>
          {preview.pages.map((page, n) => (
            <SheetFrame
              key={page.url}
              scanning={scanning}
              index={index + n}
              className={styles.pictureFrame}
              style={{ '--aspect': page.width / page.height } as CSSProperties}
            >
              <img src={page.url} alt={`${item.name}, page ${String(n + 1)}`} className={styles.sheetPicture} />
            </SheetFrame>
          ))}
          {Array.from({ length: waiting }, (_, n) => (
            <SheetFrame
              key={`wait-${String(n)}`}
              scanning={scanning}
              index={index + preview.pages.length + n}
              className={cn(styles.pictureFrame, styles.pageWaiting)}
              style={{ '--aspect': PAGE_ASPECT } as CSSProperties}
            >
              {null}
            </SheetFrame>
          ))}
          {more > 0 && preview.status === 'ready' ? (
            <p className={styles.sheetNote}>{`${String(more)} more ${more === 1 ? 'page' : 'pages'} not shown`}</p>
          ) : null}
        </div>
      )}
    </figure>
  );
}

/** The images and PDFs of a run as sheets, in the order the request sends them. */
export function MediaSheets({
  media,
  firstIndex,
  scanning,
}: {
  media: readonly MediaAttachment[];
  firstIndex: number;
  scanning: boolean;
}): ReactElement {
  let index = firstIndex;
  return (
    <>
      {media.map((item) => {
        const at = index;
        index += item.kind === 'pdf' ? PDF_PREVIEW_PAGES : 1;
        return item.kind === 'pdf' ? (
          <PdfSheets key={item.id} item={item} index={at} scanning={scanning} />
        ) : (
          <ImageSheet key={item.id} item={item} index={at} scanning={scanning} />
        );
      })}
    </>
  );
}
