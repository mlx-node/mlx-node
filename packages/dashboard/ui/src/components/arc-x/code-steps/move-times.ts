import { motionX } from '../motion/motion';

/** Which step shows. `picked`: the person's own choice. `follows`: the block was seen while its answer streamed. */
export function shownStep(
  steps: readonly { readonly id: string; readonly partial: boolean }[],
  picked: string | null,
  follows: boolean,
): string | null {
  const ready = steps.filter((step) => !step.partial);
  if (picked !== null && ready.some((step) => step.id === picked)) return picked;
  return (follows ? ready.at(-1) : ready[0])?.id ?? steps[0]?.id ?? null;
}

let segmenter: Intl.Segmenter | undefined;

export function isAscii(word: string): boolean {
  for (let i = 0; i < word.length; i += 1) if (word.charCodeAt(i) >= 0x80) return false;
  return true;
}

/** Where each whole character of a word ends, in UTF-16 units: a family emoji or an accent is never cut in two. */
export function characterEnds(word: string): number[] {
  if (isAscii(word)) return Array.from(word, (_, i) => i + 1);
  segmenter ??= new Intl.Segmenter('en', { granularity: 'grapheme' });
  return Array.from(segmenter.segment(word), (part) => part.index + part.segment.length);
}

export interface MoveShape {
  /** A word goes to another place, or the block gets another height. */
  glides: boolean;
  /** Words go away. */
  leaves: boolean;
  /** The characters of each new word, in reading order. */
  typed: readonly number[];
  /** For each band of changed lines, its first new word in `typed`, or -1. */
  bands: readonly number[];
}

/** Seconds from the start of the move. */
export interface MoveTimes {
  typeStart: number;
  typeEnd: number;
  /** Of one character. */
  each: number;
  words: readonly number[];
  bands: readonly number[];
  end: number;
}

export function moveTimes({ glides, leaves, typed, bands }: MoveShape): MoveTimes {
  const { glide, leave, type, band, caretOut } = motionX.codeSteps;
  const total = typed.reduce((sum, count) => sum + count, 0);
  const typeStart = glides || leaves ? type.after : 0;
  const length = total === 0 ? 0 : Math.min(type.most, Math.max(type.least, total * type.each));
  const each = total === 0 ? 0 : length / total;
  let before = 0;
  const words = typed.map((count) => {
    const at = typeStart + before * each;
    before += count;
    return at;
  });
  const bandStarts = bands.map((word) => words[word] ?? (glides ? typeStart : 0));
  const end = Math.max(
    glides ? glide.duration : 0,
    leaves ? leave.duration : 0,
    total > 0 ? typeStart + length + caretOut : 0,
    ...bandStarts.map((at) => at + band),
  );
  return { typeStart, typeEnd: typeStart + length, each, words, bands: bandStarts, end };
}

/** How many characters of a new word stand at `time`: the first one at its start, all of them at its end. */
export function typedCount(time: number, start: number, each: number, characters: number): number {
  if (time < start) return 0;
  return Math.min(characters, Math.floor((time - start) / each + 1e-6) + 1);
}
