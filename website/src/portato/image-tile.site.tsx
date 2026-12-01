// Served in place of the app's image-tile.tsx (src/build/portato-swap.ts). It draws the app's own `ImageTiles`
// (imported from the real file), which read their pictures from the site's copies (picture-strip.site.ts), after a
// <template> marker that keeps the props they were drawn with; the tiles stay the list's own children, as the app's
// styles need. In the server HTML the tiles sit in an inert picture like the rest of the mock: with JavaScript off a
// tile is a picture, not a control. The pages' picture island (LivePictures) draws the same tiles live in their place.
import {
  ImageTiles as AppImageTiles,
  type ImageTilesProps,
  type SentImage,
} from '@dashboard/components/arc-x/image-tile/image-tile';
import type { ReactElement } from 'react';

export type { ImageTilesProps, SentImage };
/** The app's own tiles. Only this file reaches the real module; every other import of it gets this one. */
export { AppImageTiles };

/** The marker's attribute: the tiles' props as JSON. */
export const TILES_ATTRIBUTE = 'data-portato-tiles';

export function ImageTiles({ images, itemClassName }: ImageTilesProps): ReactElement {
  // A recorded chip keeps no `picturesRef` (scripts/record-portato-run.ts); the site's store finds a picture by bytes.
  const keyed = images.map((image) =>
    image.pictureKey === undefined ? { ...image, pictureKey: `${image.bytes}` } : image,
  );
  const props: ImageTilesProps = { images: keyed, itemClassName };
  return (
    <>
      <template {...{ [TILES_ATTRIBUTE]: JSON.stringify(props) }} />
      <AppImageTiles {...props} />
    </>
  );
}
