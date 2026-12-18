/** Pictures as the page shows them: families, days, rows of one height, and the words for times and models. */

import { fill } from '../chat-strings';
import { formatClock } from '../format';
import { IMAGES } from './strings';
import type { ImageRecord } from './types';

export interface ImageFamily {
  id: string;
  /** Oldest first. The first one may be a picture the user gave. */
  versions: ImageRecord[];
  newest: ImageRecord;
}

const byTime = (a: ImageRecord, b: ImageRecord): number => a.createdAt - b.createdAt;

/** Newest first. A family with nothing but given pictures is left out: the user did not make it here. */
export function familiesOf(images: readonly ImageRecord[]): ImageFamily[] {
  const groups = new Map<string, ImageRecord[]>();
  for (const record of images) {
    const group = groups.get(record.familyId);
    if (group === undefined) groups.set(record.familyId, [record]);
    else group.push(record);
  }
  const families: ImageFamily[] = [];
  for (const [id, records] of groups) {
    if (records.every((record) => record.kind === 'import')) continue;
    const versions = records.sort(byTime);
    families.push({ id, versions, newest: versions[versions.length - 1]! });
  }
  return families.sort((a, b) => byTime(b.newest, a.newest));
}

export function familyVersions(images: readonly ImageRecord[], familyId: string): ImageRecord[] {
  return images.filter((record) => record.familyId === familyId).sort(byTime);
}

const DAY = new Intl.DateTimeFormat('en-US', { weekday: 'long', month: 'long', day: 'numeric' });
const DAY_OF_YEAR = new Intl.DateTimeFormat('en-US', { month: 'long', day: 'numeric', year: 'numeric' });

function dayStart(ms: number): number {
  const date = new Date(ms);
  return new Date(date.getFullYear(), date.getMonth(), date.getDate()).getTime();
}

function yesterdayStart(now: number): number {
  const date = new Date(now);
  return new Date(date.getFullYear(), date.getMonth(), date.getDate() - 1).getTime();
}

/** `Today`, `Yesterday`, `Friday, December 11`, and with the year for another year. */
export function dayLabel(ms: number, now: number): string {
  const day = dayStart(ms);
  if (day >= dayStart(now)) return IMAGES.days.today;
  if (day === yesterdayStart(now)) return IMAGES.days.yesterday;
  return new Date(ms).getFullYear() === new Date(now).getFullYear() ? DAY.format(ms) : DAY_OF_YEAR.format(ms);
}

/** `21:40` today, else the day too. */
export function madeAt(ms: number, now: number): string {
  const label = dayLabel(ms, now);
  return label === IMAGES.days.today ? formatClock(ms) : `${label}, ${formatClock(ms)}`;
}

/** `5.7 s`, `27 s`, `4 min 37 s`. */
export function tookText(ms: number): string {
  const seconds = ms / 1000;
  if (seconds < 10) return `${seconds.toFixed(1)} s`;
  const whole = Math.round(seconds);
  if (whole < 60) return `${whole} s`;
  const rest = whole % 60;
  return rest === 0 ? `${Math.floor(whole / 60)} min` : `${Math.floor(whole / 60)} min ${rest} s`;
}

/** `About 6 s`, `About 2 min`. */
export function aboutText(ms: number | null): string {
  if (ms === null) return '';
  const seconds = Math.max(1, Math.round(ms / 1000));
  const words = IMAGES.composer;
  return seconds < 60
    ? fill(words.seconds, { n: seconds })
    : fill(words.minutes, { n: Math.max(1, Math.round(seconds / 60)) });
}

/** `Qwen-Image-2.1` as a person reads it. */
export function modelTitle(name: string): string {
  return name.split('-').join(' ');
}

export interface ImageModelLicense {
  /** Short badge label (`Non-commercial`). */
  tag: string;
  /** Human-readable agreement title (`Qwen Research License`). */
  title: string;
  /** Plain-English summary of allowed and restricted use. */
  summary: string;
  /** Acceptance and attribution footnote for the full setup card. */
  footnote: string;
  /** Official license URL on Hugging Face. */
  url: string;
}

const QWEN_IMAGE_21_LICENSE_URL = 'https://huggingface.co/Qwen/Qwen-Image-2.1/blob/main/LICENSE';

/**
 * License notice for `name`, or null when no special notice applies.
 * Mirrors `ImageModelLicense` in `apps/ios/PortatoKit/Sources/PortatoKit/Model/Images.swift` — change both together.
 */
export function imageModelLicense(name: string): ImageModelLicense | null {
  if (name !== 'Qwen-Image-2.1') return null;
  return {
    tag: IMAGES.license.nonCommercial,
    title: IMAGES.license.qwenTitle,
    summary: IMAGES.license.qwenSummary,
    footnote: fill(IMAGES.license.qwenFootnote, { model: modelTitle(name) }),
    url: QWEN_IMAGE_21_LICENSE_URL,
  };
}

const MIN_RATIO = 0.5;
const MAX_RATIO = 2.4;

/** The width of a tile for one unit of height. Very long pictures are cut so a row keeps its height. */
export function tileRatio(width: number, height: number): number {
  if (width <= 0 || height <= 0) return 1;
  return Math.min(MAX_RATIO, Math.max(MIN_RATIO, width / height));
}

export interface TileRow<T> {
  height: number;
  tiles: { item: T; width: number }[];
}

const ROW_MIN = 150;
const ROW_MIN_WIDE = 230;

/**
 * Rows that fill `width` at one height each, at least about 150 px and more in a wide window. A last row too short to
 * fill the width keeps a usual height and leaves the rest empty.
 */
export function justifiedRows<T extends { ratio: number }>(
  items: readonly T[],
  width: number,
  gap: number,
): TileRow<T>[] {
  if (width <= 0) return [];
  const min = Math.min(ROW_MIN_WIDE, Math.max(ROW_MIN, width / 6.6));
  const most = Math.min(min * 1.6, Math.max(min, width / 4.3));
  const rows: TileRow<T>[] = [];
  let line: T[] = [];
  let sum = 0;
  const close = (last: boolean): void => {
    const full = (width - gap * (line.length - 1)) / sum;
    const height = last ? Math.min(full, Math.max(most, min)) : full;
    rows.push({ height, tiles: line.map((item) => ({ item, width: item.ratio * height })) });
    line = [];
    sum = 0;
  };
  for (const item of items) {
    if (line.length > 0) {
      const joined = (width - gap * line.length) / (sum + item.ratio);
      const alone = (width - gap * (line.length - 1)) / sum;
      // A little low is better than one picture over the whole width.
      const squeeze = alone > most * 1.4 && joined > min * 0.7;
      if (joined < min && !squeeze) close(false);
    }
    line.push(item);
    sum += item.ratio;
  }
  if (line.length > 0) close(true);
  return rows;
}
