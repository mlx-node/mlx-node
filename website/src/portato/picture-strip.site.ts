// Served in place of the app's picture-strip.tsx (src/build/portato-swap.ts); everything but `usePictureStore` is the
// app's module as it is. The app's sent-picture tiles (image-tile.tsx) read each picture through that store from the
// running app's session route. Here the store serves the site's own copies of the one picture the recorded runs sent,
// the made-up letter photo of the /portato hero: the 96 px tile the app makes of it (as the app's rule cuts it), shown
// at once, and the whole picture as WebP, read on the first pointer or focus on a tile (LivePictures) for the hover
// card, the viewer and Copy, never at page load. A picture with no site copy throws, so a build never ships an empty
// tile.
import type { PictureStore, PromptPictureLoad } from '@dashboard/components/arc-x/picture-strip/picture-strip';
import { useSyncExternalStore } from 'react';

export * from '@dashboard/components/arc-x/picture-strip/picture-strip';

interface SitePicture {
  /** The tile picture: the app's thumbnail of the sent picture. */
  thumb: string;
  /** The whole picture, at the sent picture's pixels. */
  url: string;
  width: number;
  height: number;
}

/** By the sent picture's size in bytes, the one figure of it the recorded chip keeps (1341 x 1788 JPEG). */
const PICTURES: Readonly<Record<number, SitePicture>> = {
  384_577: { thumb: '/letter-tile.webp', url: '/letter.webp', width: 1341, height: 1788 },
};

function pictureOf(bytes: number): SitePicture {
  const picture = PICTURES[bytes];
  if (picture === undefined) throw new Error(`portato: no site copy of a sent picture of ${bytes} bytes`);
  return picture;
}

/** Stands for the bytes until they are read: a copy started in that moment fails, as an unreadable one would. */
const NOT_READ = typeof Blob === 'undefined' ? (null as unknown as Blob) : new Blob([], { type: 'image/webp' });

class SitePictures {
  version = 0;
  private readonly listeners = new Set<() => void>();
  private readonly loads = new Map<number, PromptPictureLoad>();
  private readonly reading = new Set<number>();

  readonly subscribe = (listener: () => void): (() => void) => {
    this.listeners.add(listener);
    return () => {
      this.listeners.delete(listener);
    };
  };

  /** The tile's read state at once: ready, with the site's tile picture. */
  promptPicture(_key: string, bytes: number): PromptPictureLoad {
    const known = this.loads.get(bytes);
    if (known !== undefined) return known;
    const picture = pictureOf(bytes);
    const load: PromptPictureLoad = { state: 'ready', ...picture, blob: NOT_READ, alpha: false };
    this.loads.set(bytes, load);
    return load;
  }

  /** The app asks once a strip nears the view; every site picture is ready from the start. */
  ensurePromptPictures(): void {}

  /** Reads the whole picture's bytes for Copy, once. */
  read(bytes: number): void {
    if (this.reading.has(bytes)) return;
    this.reading.add(bytes);
    const picture = pictureOf(bytes);
    void fetch(picture.url)
      .then((response) => (response.ok ? response.blob() : Promise.reject(new Error(String(response.status)))))
      .then((blob) => {
        // The card and the viewer then draw these bytes, as the app draws its blob URLs, with no second download.
        this.loads.set(bytes, { state: 'ready', ...picture, url: URL.createObjectURL(blob), blob, alpha: false });
        this.version += 1;
        for (const listener of this.listeners) listener();
      })
      .catch(() => this.reading.delete(bytes));
  }
}

export const sitePictures = new SitePictures();

const version = (): number => sitePictures.version;

/** The site's store, in and out of a PictureScope. */
export function usePictureStore(): PictureStore | null {
  useSyncExternalStore(sitePictures.subscribe, version, version);
  return sitePictures as unknown as PictureStore;
}
