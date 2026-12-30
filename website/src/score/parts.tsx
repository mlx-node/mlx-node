import { Explain, Translate } from '@/legato/icons';
import { LegatoIcon } from '@/legato/Mark';
import { ModelLogo } from '@dashboard/components/arc-x/model-badge/model-logos';
import { Check, Camera, FileText, FlaskConical, GitMerge, Image as Picture, PenLine, Braces } from 'lucide-react';
import type { ReactNode } from 'react';

/** Where something stands on its staff, in percent of the staff's width: the start and the length. */
export type Span = readonly [at: number, length: number];

/** One place for each layout (Score.module.css). Something with no place in a layout is left out there. */
export interface Places {
  wide: Span;
  middle?: Span;
  narrow?: Span;
}

export interface Note {
  id: string;
  text: ReactNode;
  /** The HTTP method before the text. Narrow staves have no room for it. */
  verb?: string;
  icon?: ReactNode;
  tone: 'amber' | 'sky' | 'violet' | 'teal' | 'plain' | 'wrong' | 'right';
  code?: boolean;
  places: Places;
}

/** A slur joins two notes: under its own staff, or down to the next one. */
export interface Slur {
  down?: boolean;
  places: Places;
}

export interface Part {
  name: string;
  where: string;
  href: string;
  icon: ReactNode;
  notes: Note[];
  slurs?: Slur[];
}

/** The models that take turns in the score, each with the mark of its maker. */
export const MODELS = ['Qwen4-35B-A3B', 'Muse-Glimmer-30B', 'NemoChonk-Nano', 'Inkling-2-Mini', 'Hy4-flash'];

const ICON = 32;
const portato = <img src="/portato-icon.png" width={ICON} height={ICON} alt="" />;
const legato = <LegatoIcon size={ICON} />;
const glyph = { size: 15, strokeWidth: 1.75, 'aria-hidden': true } as const;

/** The spending by category, as small as a note. */
const bars = (
  <svg width="30" height="17" viewBox="0 0 30 17" fill="currentColor" aria-hidden="true">
    <rect x="0" y="0" width="6" height="17" rx="1.5" />
    <rect x="8" y="6" width="6" height="11" rx="1.5" />
    <rect x="16" y="9" width="6" height="8" rx="1.5" />
    <rect x="24" y="12" width="6" height="5" rx="1.5" />
  </svg>
);

/** What the agent changed, in the colors of the app's diffs. */
const diff = (
  <>
    <span style={{ color: 'var(--success)' }}>+18</span> <span style={{ color: 'var(--danger)' }}>−4</span>
  </>
);

/**
 * One day on one computer: each part is a way to use the same loaded model, and its name opens its page. The devices have
 * no brand: Portato also runs on DGX Spark and RTX Spark. Only `/v1/systemone` asks another model, a decision model of
 * Cloudflare (CLEF, Clairic), so that note has Cloudflare's mark.
 *
 * The coding agent is Work in Portato, the way we recommend, so its notes are plain requests and never a command for a
 * terminal. It stands over the phone, because the phone allows what the agent asks: that answer has the agent's tone.
 */
export const PARTS: Part[] = [
  {
    name: 'Portato',
    where: 'on your computer',
    href: '#chat-work',
    icon: portato,
    notes: [
      {
        id: 'statement',
        text: 'Where did the money go?',
        icon: <FileText {...glyph} />,
        tone: 'amber',
        places: { wide: [2, 25], middle: [2, 38], narrow: [2, 66] },
      },
      { id: 'bars', text: bars, tone: 'amber', places: { wide: [31.5, 6.5], middle: [42, 10], narrow: [75, 18] } },
      {
        id: 'letter',
        text: 'What does this letter say?',
        icon: <Picture {...glyph} />,
        tone: 'amber',
        places: { wide: [56, 26], middle: [60, 36] },
      },
    ],
  },
  {
    name: 'Coding agent',
    where: 'in Portato',
    href: '#work',
    icon: portato,
    notes: [
      {
        id: 'flaky',
        text: 'Fix the flaky test',
        icon: <FlaskConical {...glyph} />,
        tone: 'teal',
        places: { wide: [4, 21], middle: [2, 28], narrow: [2, 54] },
      },
      {
        id: 'flaky-diff',
        text: diff,
        code: true,
        tone: 'teal',
        places: { wide: [29, 9], middle: [33.5, 11.5], narrow: [66, 24] },
      },
      {
        id: 'merge',
        text: 'Merge the pull request',
        icon: <GitMerge {...glyph} />,
        tone: 'teal',
        places: { wide: [41.5, 23], middle: [48.5, 32] },
      },
      {
        id: 'docs',
        text: 'Write the docs',
        icon: <PenLine {...glyph} />,
        tone: 'teal',
        places: { wide: [76, 19] },
      },
    ],
    slurs: [
      { places: { wide: [14.5, 19], middle: [16, 23.25], narrow: [29, 49] } },
      { down: true, places: { wide: [53, 12.2], middle: [64.5, 9.1] } },
    ],
  },
  {
    name: 'Portato',
    where: 'on your phone',
    href: '#iphone',
    icon: portato,
    notes: [
      {
        id: 'allow',
        text: 'Allow once',
        icon: <Check {...glyph} />,
        tone: 'teal',
        places: { wide: [65.6, 14], middle: [74, 21.5], narrow: [52, 41] },
      },
      {
        id: 'cook',
        text: 'What can I cook?',
        icon: <Camera {...glyph} />,
        tone: 'amber',
        places: { wide: [12, 19], middle: [12, 30] },
      },
    ],
  },
  {
    name: 'Legato',
    where: 'on your computer',
    href: '/legato#mac',
    icon: legato,
    notes: [
      {
        id: 'coat',
        text: 'Bring a warm coat',
        icon: <Translate size={15} />,
        tone: 'sky',
        places: { wide: [6, 20], middle: [4, 31], narrow: [2, 52] },
      },
      {
        id: 'coat-ja',
        text: '暖かいコートを',
        tone: 'sky',
        places: { wide: [30, 14.5], middle: [39, 22], narrow: [56.5, 37] },
      },
      {
        id: 'explain',
        text: 'Explain “force majeure”',
        icon: <Explain size={15} />,
        tone: 'violet',
        places: { wide: [72, 24], middle: [64, 34] },
      },
    ],
    slurs: [{ places: { wide: [16, 21.5], middle: [19.5, 30.5], narrow: [27, 48] } }],
  },
  {
    name: 'Legato',
    where: 'on your phone',
    href: '/legato#iphone',
    icon: legato,
    notes: [
      {
        id: 'have-went',
        text: 'have went',
        tone: 'wrong',
        places: { wide: [21, 11], middle: [14, 18], narrow: [16, 30] },
      },
      { id: 'went', text: 'went', tone: 'right', places: { wide: [34.5, 8], middle: [36, 13], narrow: [53, 19] } },
      { id: 'tomorow', text: 'tomorow', tone: 'wrong', places: { wide: [55, 11], middle: [56, 17] } },
      { id: 'tomorrow', text: 'tomorrow', tone: 'right', places: { wide: [68.5, 11.5], middle: [77, 18] } },
    ],
    slurs: [
      { places: { wide: [26.5, 12], middle: [23, 19.5], narrow: [31, 31.5] } },
      { places: { wide: [60.5, 13.5], middle: [64.5, 21.5] } },
    ],
  },
  {
    name: 'Your own code',
    where: 'over HTTP',
    href: '/docs/server',
    icon: <Braces size={18} strokeWidth={1.75} aria-hidden="true" />,
    notes: [
      {
        id: 'messages',
        verb: 'POST',
        text: '/v1/messages',
        code: true,
        tone: 'plain',
        places: { wide: [2, 20], middle: [2, 26], narrow: [4, 36] },
      },
      {
        id: 'systemone',
        verb: 'POST',
        text: '/v1/systemone',
        icon: <ModelLogo model="clef-flash" className="size-[18px]" />,
        code: true,
        tone: 'plain',
        places: { wide: [25, 24], middle: [31, 31], narrow: [46, 46] },
      },
      {
        id: 'responses',
        verb: 'POST',
        text: '/v1/responses',
        code: true,
        tone: 'plain',
        places: { wide: [52, 21], middle: [66, 29] },
      },
      {
        id: 'messages-2',
        verb: 'POST',
        text: '/v1/messages',
        code: true,
        tone: 'plain',
        places: { wide: [77, 20] },
      },
    ],
  },
];

/** The bar lines: the hour, and its place in percent. The day starts at 8:00 and ends at 18:00. */
export const HOURS = [8, 10, 12, 14, 16].map((hour) => ({ label: `${hour}:00`, at: (hour - 8) * 10 }));
