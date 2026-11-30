import type { LightboxImage } from '@/components/arc/lightbox-gallery/lightbox-gallery';

import { shotFile, shots, type ShotName, type Theme } from './shots';

interface GalleryEntry {
  name: ShotName;
  /** Names the thumbnail button ("Open <title>, ...") and heads the caption in the viewer. */
  title: string;
  /** No numbers: a speed in a picture is from one session. */
  alt: string;
  caption: string;
}

/**
 * The Control Panel pictures of /portato (C'3), in reading order. Four, so the two-column grid has no picture alone on
 * a row. The Chat and Work windows are not here: the page draws them with the app's own components.
 */
const ENTRIES: GalleryEntry[] = [
  {
    name: 'metrics-speed',
    title: 'Metrics, Speed',
    alt: 'The Speed tab of the Metrics page: first token time, prefill and decode speed, and charts of how the turns spread',
    caption: 'Numbers from one hour of use on one machine, not a benchmark.',
  },
  {
    name: 'metrics-speculation',
    title: 'Metrics, Speculation',
    alt: 'The Speculation tab of the Metrics page: tokens per cycle, drafts accepted per cycle and acceptance by draft position',
    caption: 'From the same turns, all of them with speculative decoding.',
  },
  {
    name: 'models',
    title: 'Models',
    alt: 'The Models page: local models with their disk use, and the recommended catalog',
    caption: "The cards show the catalog's own sizes; the table shows what is on disk.",
  },
  {
    name: 'engine',
    title: 'Engine',
    alt: 'The Engine page while a reply is being written: output rate, memory and the turn in flight',
    caption: 'Captured during a turn.',
  },
];

/** The gallery's images for one theme, full size: the viewer zooms them, and the grid shows them scaled down. */
export function galleryImages(theme: Theme): LightboxImage[] {
  return ENTRIES.map(({ name, title, alt, caption }) => ({
    src: shotFile(name, theme),
    width: shots[name].width,
    height: shots[name].height,
    alt,
    title,
    caption,
  }));
}
