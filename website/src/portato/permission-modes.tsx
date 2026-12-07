import { CHAT, fill } from '@dashboard/lib/chat-strings';
import type { PermissionMode } from '@dashboard/lib/chat-types';
import { Shield, ShieldCheck, ShieldOff } from 'lucide-react';
import type { ReactElement } from 'react';

// The app's mode words, shields and tones (pages/chat/work/permission-mode.tsx, pages/settings/coding.tsx). Those
// modules bring the app's API client and toasts with them, so the few lines the site needs are repeated here.

export const MODES: readonly PermissionMode[] = ['ask', 'auto', 'bypass'];

export const MODE_ICONS: Record<PermissionMode, ReactElement> = {
  ask: <Shield size={14} strokeWidth={1.75} />,
  auto: <ShieldCheck size={14} strokeWidth={1.75} />,
  bypass: <ShieldOff size={14} strokeWidth={1.75} />,
};

export const MODE_TONES: Record<PermissionMode, 'neutral' | 'active' | 'danger'> = {
  ask: 'neutral',
  auto: 'active',
  bypass: 'danger',
};

/** The temp folder Auto covers beside the Work folder on a Mac. */
const TEMP = '/tmp';

/** `modeNote(mode, null, '/tmp')` of the app: the note of a mode with no folder picked yet. */
export function modeNote(mode: PermissionMode): string {
  const p = CHAT.permission;
  if (mode === 'auto') return fill(p.notes.autoTemp, { folder: p.theFolder, temp: TEMP });
  return fill(p.notes[mode], { folder: p.theFolder });
}

export const modeName = (mode: PermissionMode): string => CHAT.permission.modes[mode];

export const PERMISSION_LABEL = CHAT.permission.name;

/** The marker of the examples' box and of each mode's example (ModeExamples.tsx); the mode picker island shows one. */
export const EXAMPLES_ATTRIBUTE = 'data-mode-examples';
export const EXAMPLE_ATTRIBUTE = 'data-mode-example';
