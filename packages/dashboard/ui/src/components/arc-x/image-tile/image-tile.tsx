import { Image as ImageIcon, ImageOff } from 'lucide-react';
import { useContext, useEffect, useLayoutEffect, useRef, useState, type KeyboardEvent, type ReactElement } from 'react';

import { CHAT, fill } from '../../../lib/chat-strings';
import { copyImage, copyKeyShortcut, isCopyKey, isMac, menuCopyWanted, noteKeyCopy } from '../../../lib/copy-image';
import { isWideImage } from '../../../lib/image-thumb';
import { OpenInImages } from '../../../lib/images/open-in-images';
import { HoverCard } from '../../arc/hover-card/hover-card';
import { useCopyRun } from '../copy-action/copy-action';
import {
  type PictureStore,
  type PromptPictureLoad,
  type PromptPictureWant,
  usePictureStore,
} from '../picture-strip/picture-strip';
import { PictureViewer, type ViewerPicture } from '../picture-viewer/picture-viewer';
import { canCopy, FadeImage, ImageCard, metaText, missingNote, sizeText, typeLabel } from './image-card';
import styles from './image-tile.module.css';

/** One picture of a sent message: its route key (none: nothing can read it back), its type and its size. */
export interface SentImage {
  id: string;
  /** `<picturesRef>.<block>`. */
  pictureKey?: string;
  mediaType?: string;
  bytes: number;
  /** The time of the message that sent it. */
  stamp?: number;
}

/** How far outside its scroll view a strip starts reading its pictures: one view's height each way. */
const NEAR = '100% 0px';

function loadOf(store: PictureStore | null, image: SentImage): PromptPictureLoad {
  if (store === null || image.pictureKey === undefined) return { state: 'no-key' };
  return store.promptPicture(image.pictureKey, image.bytes, image.stamp ?? 0) ?? { state: 'loading' };
}

/** The tile's name: "Open image 2 of 3, PNG, 59.4 KB". */
function openName(image: SentImage, n: number, total: number): string {
  const a = CHAT.attach;
  const type = typeLabel(image.mediaType);
  const size = sizeText(image.bytes);
  return total > 1 ? fill(a.imageOpenOf, { n, total, type, size }) : fill(a.imageOpen, { type, size });
}

/** The nearest scrolling ancestor: the strip is near the view when it is near this box, not the window. */
function scrollRoot(node: Element): Element | null {
  for (let at = node.parentElement; at !== null; at = at.parentElement) {
    const overflow = getComputedStyle(at).overflowY;
    if (overflow === 'auto' || overflow === 'scroll') return at;
  }
  return null;
}

export interface ImageTilesProps {
  images: readonly SentImage[];
  /** The class of each list item around a tile. */
  itemClassName?: string;
}

/**
 * The pictures of one sent message as 48 px tiles, one list item each, read once the strip comes within a view of
 * the scroll box. A tile opens the viewer on the message's pictures. Needs a {@link PictureScope} to read them.
 */
export function ImageTiles({ images, itemClassName }: ImageTilesProps): ReactElement {
  const a = CHAT.attach;
  const store = usePictureStore();
  const [viewer, setViewer] = useState({ open: false, index: 0 });
  const tiles = useRef(new Map<number, HTMLButtonElement>()).current;
  const openInImages = useContext(OpenInImages);
  const total = images.length;
  const loads = images.map((image) => loadOf(store, image));
  const wanted: PromptPictureWant[] = images.flatMap((image) =>
    image.pictureKey === undefined ? [] : [{ key: image.pictureKey, bytes: image.bytes, stamp: image.stamp ?? 0 }],
  );
  const asked = wanted.map((want) => `${want.key}:${want.bytes}:${want.stamp}`).join(' ');
  const latest = useRef(wanted);
  useLayoutEffect(() => {
    latest.current = wanted;
  });
  const request = (): void => store?.ensurePromptPictures(latest.current);

  useEffect(() => {
    if (store === null || asked === '') return;
    const ask = (): void => store.ensurePromptPictures(latest.current);
    const nodes = [...tiles.values()];
    if (typeof IntersectionObserver === 'undefined' || nodes.length === 0) {
      ask();
      return;
    }
    const observer = new IntersectionObserver(
      (records) => {
        if (!records.some((record) => record.isIntersecting)) return;
        observer.disconnect();
        ask();
      },
      { root: scrollRoot(nodes[0]!), rootMargin: NEAR },
    );
    for (const node of nodes) observer.observe(node);
    return () => observer.disconnect();
  }, [store, asked, tiles]);

  const viewed: ViewerPicture[] = images.map((image, i) => {
    const load = loads[i]!;
    return {
      key: i,
      url: load.state === 'ready' ? load.url : null,
      state: load.state === 'no-key' ? 'gone' : load.state,
      alt: total > 1 ? fill(a.imageAltOf, { n: i + 1, total }) : a.imageAlt,
      title: metaText(typeLabel(image.mediaType), sizeText(image.bytes), load),
      open: openName(image, i + 1, total),
      note: missingNote(load),
      copyable: canCopy(load),
    };
  });

  return (
    <>
      {images.map((image, i) => (
        <div key={image.id} role="listitem" className={itemClassName}>
          <ImageTile
            image={image}
            index={i}
            total={total}
            load={loads[i]!}
            tiles={tiles}
            onOpen={() => {
              request();
              setViewer({ open: true, index: i });
            }}
          />
        </div>
      ))}
      <PictureViewer
        open={viewer.open}
        pictures={viewed}
        index={viewer.index}
        onIndex={(index) => setViewer({ open: true, index })}
        onClose={() => setViewer((shown) => ({ ...shown, open: false }))}
        returnFocus={(index) => tiles.get(index) ?? null}
        onCopy={(index) => {
          const load = loads[index];
          return load?.state === 'ready' ? copyImage(load.blob) : Promise.reject(new Error('The image is not read'));
        }}
        onOpenInImages={
          openInImages === null
            ? undefined
            : (index) => {
                const load = loads[index];
                if (load?.state === 'ready') openInImages(load.blob, viewed[index]?.alt ?? '');
              }
        }
      />
    </>
  );
}

interface ImageTileProps {
  image: SentImage;
  index: number;
  total: number;
  load: PromptPictureLoad;
  /** The message's tiles by index: where the viewer gives focus back, and what the strip watches. */
  tiles: Map<number, HTMLButtonElement>;
  onOpen: () => void;
}

/**
 * A sent picture: hover or keyboard focus opens its card, a click, Enter or Space the viewer, and ⌘C (Ctrl+C off
 * macOS) on the focused tile copies the whole picture. Feedback shows on the card's Copy when the card is open, else
 * in the tile's corner; a polite status says it either way.
 */
function ImageTile({ image, index, total, load, tiles, onOpen }: ImageTileProps): ReactElement {
  const a = CHAT.attach;
  const button = useRef<HTMLButtonElement>(null);
  const [focused, setFocused] = useState(false);
  const [said, setSaid] = useState('');
  const copyable = canCopy(load);
  const copy = useCopyRun<'card' | 'badge'>(`${image.pictureKey ?? ''}:${image.bytes}:${String(copyable)}`);

  useLayoutEffect(() => {
    const node = button.current;
    if (node === null) return;
    tiles.set(index, node);
    return () => {
      if (tiles.get(index) === node) tiles.delete(index);
    };
  }, [tiles, index]);

  const say = (text: string): void => {
    setSaid('');
    requestAnimationFrame(() => setSaid(text));
  };
  const startCopy = (): void => {
    if (load.state !== 'ready') {
      say(load.state === 'loading' ? a.copyStillLoading : (missingNote(load) ?? a.copyOff));
      return;
    }
    if (!copyable) {
      say(a.copyOff);
      return;
    }
    const at = button.current?.dataset.hoverCard === 'open' ? 'card' : 'badge';
    const blob = load.blob;
    copy.start(
      at,
      () => copyImage(blob),
      (ok) => say(ok ? a.copiedSpoken : a.copyFailedSpoken),
    );
  };
  const latestCopy = useRef(startCopy);
  useLayoutEffect(() => {
    latestCopy.current = startCopy;
  });
  // The Edit menu's Copy, when it takes the key before the page: it must never empty the clipboard first.
  useEffect(() => {
    if (!focused) return;
    const onDocumentCopy = (): void => {
      if (document.activeElement === button.current && menuCopyWanted()) latestCopy.current();
    };
    document.addEventListener('copy', onDocumentCopy);
    return () => document.removeEventListener('copy', onDocumentCopy);
  }, [focused]);

  const onKeyDown = (event: KeyboardEvent<HTMLButtonElement>): void => {
    if (!isCopyKey(event)) return;
    event.preventDefault();
    noteKeyCopy();
    startCopy();
  };

  const ready = load.state === 'ready' ? load : null;
  const thumb = typeof ready?.thumb === 'string' ? ready.thumb : null;
  const missing = ready === null ? load.state !== 'loading' : ready.thumb === null;
  const wide = ready?.width != null && ready.height != null && isWideImage(ready.width, ready.height);
  const keys = focused && copyable ? (isMac() ? a.copyKeysMac : a.copyKeysOther) : null;
  const badge = copy.at === 'badge' && (copy.state === 'copied' || copy.state === 'failed');

  return (
    <>
      <HoverCard
        clickOpens={false}
        content={
          <ImageCard
            type={typeLabel(image.mediaType)}
            size={sizeText(image.bytes)}
            load={load}
            copy={copy.at === 'card' ? copy.state : 'idle'}
            keys={keys}
            onCopy={startCopy}
          />
        }
      >
        <button
          ref={button}
          type="button"
          className={styles.tile}
          data-wide={wide ? '' : undefined}
          data-state={thumb !== null ? 'ready' : missing ? 'missing' : 'loading'}
          aria-label={openName(image, index + 1, total)}
          aria-keyshortcuts={copyKeyShortcut()}
          onClick={onOpen}
          onKeyDown={onKeyDown}
          onFocus={() => setFocused(true)}
          onBlur={() => setFocused(false)}
        >
          {thumb !== null ? (
            <FadeImage url={thumb} width={wide ? 96 : 48} height={48} />
          ) : (
            <span className={styles.placeholder} aria-hidden="true">
              {missing ? <ImageOff size={16} strokeWidth={1.75} /> : <ImageIcon size={16} strokeWidth={1.75} />}
            </span>
          )}
          <span
            className={styles.badge}
            data-show={badge ? '' : undefined}
            data-tone={copy.last === 'failed' ? 'error' : 'ok'}
            aria-hidden="true"
          >
            <svg
              width={12}
              height={12}
              viewBox="0 0 24 24"
              fill="none"
              stroke="currentColor"
              strokeWidth={2.25}
              strokeLinecap="round"
              strokeLinejoin="round"
            >
              <path d={copy.last === 'failed' ? 'M12 6v7M12 18h.01' : 'M4 12l5 5L20 6'} />
            </svg>
          </span>
        </button>
      </HoverCard>
      <span className={styles.srOnly} role="status" aria-live="polite">
        {said}
      </span>
    </>
  );
}
