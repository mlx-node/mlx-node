import { ImageOff } from 'lucide-react';
import { useLayoutEffect, useRef, type CSSProperties, type ReactElement } from 'react';

import { CHAT, fill } from '../../../lib/chat-strings';
import { canCopyImages } from '../../../lib/copy-image';
import { formatBytesParts } from '../../../lib/format';
import { CopyAction, type CopyState } from '../copy-action/copy-action';
import type { PromptPictureLoad } from '../picture-strip/picture-strip';
import styles from './image-card.module.css';

/** Keeps a number and its unit on one line. */
const NBSP = String.fromCharCode(0xa0);

/** `PNG` for `image/png`; '' for a type with no subtype. */
export function typeLabel(mediaType: string | undefined): string {
  if (mediaType === undefined) return '';
  const slash = mediaType.indexOf('/');
  return slash === -1 ? '' : mediaType.slice(slash + 1).toUpperCase();
}

/** `59.4 KB`, joined by a no-break space. */
export function sizeText(bytes: number): string {
  const { value, unit } = formatBytesParts(bytes);
  return unit === '' ? value : `${value}${NBSP}${unit}`;
}

/** The sentence for a picture that cannot be shown; undefined while it loads or once it is read. */
export function missingNote(load: PromptPictureLoad): string | undefined {
  const a = CHAT.attach;
  if (load.state === 'gone') return a.imageGone;
  if (load.state === 'no-key') return a.imageNotHere;
  if (load.state === 'too-big') return a.imageTooBig;
  if (load.state === 'not-shown') return a.imageNotShown;
  return undefined;
}

/** `PNG · 976 × 606 · 59.4 KB`; the pixels are left out until known. */
export function metaText(type: string, size: string, load: PromptPictureLoad): string {
  if (load.state === 'ready' && load.width !== null && load.height !== null) {
    return fill(CHAT.attach.imageMeta, { type, width: load.width, height: load.height, size });
  }
  return type === '' ? size : `${type} · ${size}`;
}

/** Read, decodable here, and this window can put pictures on the clipboard. */
export function canCopy(load: PromptPictureLoad): boolean {
  return load.state === 'ready' && load.thumb !== null && canCopyImages();
}

/** A picture that fades in once decoded; a cached one shows at once. */
export function FadeImage({ url, width, height }: { url: string; width?: number; height?: number }): ReactElement {
  const image = useRef<HTMLImageElement>(null);
  useLayoutEffect(() => {
    const node = image.current;
    if (node !== null && !node.complete) node.dataset.loading = '';
  }, [url]);
  return (
    <img
      ref={image}
      src={url}
      alt=""
      width={width}
      height={height}
      draggable={false}
      decoding="async"
      onLoad={(event) => {
        delete event.currentTarget.dataset.loading;
      }}
    />
  );
}

export interface ImageCardProps {
  /** `PNG`, from the message. */
  type: string;
  /** The message's size of the picture, from {@link sizeText}. */
  size: string;
  load: PromptPictureLoad;
  copy: CopyState;
  /** The copy key, shown on Copy while the picture's tile has keyboard focus; null shows none. */
  keys: string | null;
  onCopy: () => void;
}

type Stage = 'loading' | 'ready' | 'missing';

/**
 * A sent picture in Arc's hover card, laid out as the GitHub card: type, pixels and size with Copy, then the whole
 * picture fitted by CSS. Only the pixels and the notes reach the trigger's description.
 */
export function ImageCard({ type, size, load, copy, keys, onCopy }: ImageCardProps): ReactElement {
  const a = CHAT.attach;
  const ready = load.state === 'ready' ? load : null;
  const width = ready?.width ?? null;
  const height = ready?.height ?? null;
  const stage: Stage =
    ready === null
      ? load.state === 'loading'
        ? 'loading'
        : 'missing'
      : width !== null && height !== null
        ? 'ready'
        : ready.thumb === null
          ? 'missing'
          : 'loading';
  const note = stage !== 'missing' ? undefined : ready !== null ? a.imageNotShown : missingNote(load);
  const copyable = canCopy(load);
  const meta = metaText(type, size, load);
  const spoken =
    width !== null && height !== null
      ? fill(a.imageSizeSpoken, { width, height })
      : stage === 'loading'
        ? a.imageLoadingSpoken
        : '';
  return (
    <div className={styles.card} data-image-card={stage}>
      <div className={styles.top}>
        <p className={styles.meta}>
          <span aria-hidden="true">{meta}</span>
          {spoken === '' ? null : <span className={styles.srOnly}>{spoken}</span>}
        </p>
        {stage === 'missing' ? null : <CopyAction state={copy} enabled={copyable} keys={keys} onCopy={onCopy} />}
      </div>
      <div className={styles.stage} data-state={stage} aria-busy={stage === 'loading' ? true : undefined}>
        {stage === 'ready' && ready !== null ? (
          <span
            className={styles.picture}
            data-alpha={ready.alpha ? '' : undefined}
            style={{ '--w': width, '--h': height } as CSSProperties}
          >
            <FadeImage url={ready.url} />
          </span>
        ) : stage === 'missing' ? (
          <p className={styles.missing}>
            <ImageOff size={20} strokeWidth={1.75} aria-hidden="true" />
            <span>{note}</span>
          </p>
        ) : null}
      </div>
      {ready !== null && stage !== 'missing' && !copyable ? <p className={styles.note}>{a.copyOff}</p> : null}
    </div>
  );
}
