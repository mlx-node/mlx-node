import {
  Check,
  Confident,
  Define,
  Explain,
  Friendly,
  Improve,
  Notes,
  Professional,
  Shorten,
  Simplify,
  Sounds,
  Translate,
  type Icon,
} from './icons';

/** The color of an action, as in the app (Shared/ActionTile.swift). */
export type Tone = 'success' | 'info' | 'violet' | 'warning' | 'plain';

export interface LegatoAction {
  name: string;
  icon: Icon;
  tone: Tone;
}

export const ACTIONS = {
  improve: { name: 'Improve', icon: Improve, tone: 'success' },
  check: { name: 'Check', icon: Check, tone: 'success' },
  translate: { name: 'Translate', icon: Translate, tone: 'info' },
  explain: { name: 'Explain', icon: Explain, tone: 'violet' },
  shorten: { name: 'Shorten', icon: Shorten, tone: 'warning' },
  sounds: { name: 'How it sounds', icon: Sounds, tone: 'plain' },
  define: { name: 'Define', icon: Define, tone: 'violet' },
  friendly: { name: 'Friendly', icon: Friendly, tone: 'plain' },
  professional: { name: 'Professional', icon: Professional, tone: 'plain' },
  confident: { name: 'Confident', icon: Confident, tone: 'plain' },
  simplify: { name: 'Simplify', icon: Simplify, tone: 'plain' },
  notes: { name: 'Write from notes', icon: Notes, tone: 'plain' },
} satisfies Record<string, LegatoAction>;

export type ActionId = keyof typeof ACTIONS;
