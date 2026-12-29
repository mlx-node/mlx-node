import {
  AudioLines,
  BookA,
  BriefcaseBusiness,
  Languages,
  Lightbulb,
  ListChecks,
  Minimize2,
  Plus,
  Smile,
  TextAlignStart,
  TextSearch,
  WandSparkles,
  Zap,
  type LucideIcon,
} from 'lucide-react';

/** The color of an action, as in the app (Shared/ActionTile.swift). */
export type Tone = 'success' | 'info' | 'violet' | 'warning' | 'plain';

export interface LegatoAction {
  name: string;
  icon: LucideIcon;
  tone: Tone;
}

export const ACTIONS = {
  improve: { name: 'Improve', icon: WandSparkles, tone: 'success' },
  check: { name: 'Check', icon: TextSearch, tone: 'success' },
  translate: { name: 'Translate', icon: Languages, tone: 'info' },
  explain: { name: 'Explain', icon: Lightbulb, tone: 'violet' },
  shorten: { name: 'Shorten', icon: Minimize2, tone: 'warning' },
  sounds: { name: 'How it sounds', icon: AudioLines, tone: 'plain' },
  define: { name: 'Define', icon: BookA, tone: 'violet' },
  friendly: { name: 'Friendly', icon: Smile, tone: 'plain' },
  professional: { name: 'Professional', icon: BriefcaseBusiness, tone: 'plain' },
  confident: { name: 'Confident', icon: Zap, tone: 'plain' },
  simplify: { name: 'Simplify', icon: TextAlignStart, tone: 'plain' },
  notes: { name: 'Write from notes', icon: ListChecks, tone: 'plain' },
  own: { name: 'Your own', icon: Plus, tone: 'plain' },
} satisfies Record<string, LegatoAction>;

export type ActionId = keyof typeof ACTIONS;
