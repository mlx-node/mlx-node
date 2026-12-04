/**
 * The "About this session" block: what the app knows when a session starts, placed near the start of the Chat prompt
 * and at the start of Work's rules. A fact the app does not have is left out, never guessed. Never the engine url or token.
 */

import { arch, cpus, release, totalmem } from 'node:os';

import { MODEL_NOTE_MARKER } from '../attachment-rule.js';

export const ABOUT_HEADING = '## About this session';
export const MODEL_SWITCH_HEADING = '## Model switched';

export interface MachineFacts {
  platform: NodeJS.Platform;
  /** `os.release()`: the kernel on macOS and Linux, the build on Windows. */
  release: string;
  arch: string;
  chip: string | null;
  memoryBytes: number | null;
}

/** The served model's entry of the endpoint file: never its token, never its url. */
export interface ModelFacts {
  format: 'gguf' | 'mlx';
  variant: string;
  path: string;
}

export interface AboutInput {
  /** The app version, as the Control Panel reports it. */
  appVersion: string;
  mode: 'chat' | 'work';
  machine: MachineFacts;
  modelId: string;
  model: ModelFacts | null;
  contextTokens: number | null;
  home: string;
}

export function machineFacts(): MachineFacts {
  let chip: string | null = null;
  try {
    chip = cpus()[0]?.model.trim() || null;
  } catch {
    chip = null;
  }
  const memory = totalmem();
  return {
    platform: process.platform,
    release: release(),
    arch: arch(),
    chip,
    memoryBytes: Number.isFinite(memory) && memory > 0 ? memory : null,
  };
}

/** One line of plain text: control characters (a newline in a folder name) become spaces. */
function oneLine(text: string): string {
  let out = '';
  for (const ch of text) out += ch.charCodeAt(0) < 0x20 || ch.charCodeAt(0) === 0x7f ? ' ' : ch;
  return out.trim();
}

function isSeparator(ch: string | undefined): boolean {
  return ch === '/' || ch === '\\';
}

/** `path` with the home folder written as `~`; any other path as it is. */
export function homeShort(path: string, home: string): string {
  if (home === '' || home === '/' || home === '\\') return path;
  const base = isSeparator(home[home.length - 1]) ? home.slice(0, -1) : home;
  const drive = base[1] === ':';
  const fold = (s: string): string => (drive ? s.toLowerCase() : s);
  if (path.length < base.length || fold(path.slice(0, base.length)) !== fold(base)) return path;
  if (path.length === base.length) return '~';
  const next = path[base.length];
  if (!isSeparator(next)) return path;
  return `~${path.slice(base.length)}`;
}

function osName(machine: MachineFacts): string {
  const rel = oneLine(machine.release);
  switch (machine.platform) {
    case 'darwin':
      return rel === '' ? 'macOS' : `macOS (Darwin ${rel})`;
    case 'linux':
      return rel === '' ? 'Linux' : `Linux ${rel}`;
    case 'win32':
      return rel === '' ? 'Windows' : `Windows ${rel}`;
    default:
      return rel === '' ? machine.platform : `${machine.platform} ${rel}`;
  }
}

function memoryText(bytes: number | null): string | null {
  if (bytes === null) return null;
  const gb = Math.round(bytes / 1024 ** 3);
  return gb > 0 ? `${gb} GB memory` : null;
}

/** The block: a heading line, a blank line, then one line per known fact. */
export function aboutSession(input: AboutInput): string {
  const version = oneLine(input.appVersion);
  const app = version === '' || version === '0.0.0' ? 'Portato' : `Portato ${version}`;
  const lines = [`- You are the built-in agent of ${app}.`, `- Mode: ${input.mode === 'chat' ? 'Chat' : 'Work'}.`];
  const machine = [osName(input.machine), oneLine(input.machine.arch)];
  const chip = input.machine.chip === null ? '' : oneLine(input.machine.chip);
  if (chip !== '') machine.push(chip);
  const memory = memoryText(input.machine.memoryBytes);
  if (memory !== null) machine.push(memory);
  lines.push(`- Computer: ${machine.filter((part) => part !== '').join(', ')}.`);
  lines.push(
    `- Model at the start of this conversation: ${oneLine(input.modelId)}. If the user switches models later, a "Model switched" note names the active model.`,
  );
  lines.push(...modelLines(input));
  return `${ABOUT_HEADING}\n\n${lines.join('\n')}`;
}

export interface ModelNoteInput {
  modelId: string;
  model: ModelFacts | null;
  contextTokens: number | null;
  home: string;
}

/** The served model's format, weights and context window, one line each; a fact the app does not have is left out. */
function modelLines(input: ModelNoteInput): string[] {
  const lines: string[] = [];
  if (input.model !== null) {
    const variant = oneLine(input.model.variant);
    const format = input.model.format === 'gguf' ? 'GGUF' : 'MLX';
    lines.push(variant === '' ? `- Model format: ${format}.` : `- Model format: ${format}. Variant: ${variant}.`);
    const where = oneLine(homeShort(input.model.path, input.home));
    if (where !== '') lines.push(`- ${input.model.format === 'gguf' ? 'Weights file' : 'Weights folder'}: ${where}`);
  }
  if (input.contextTokens !== null && Number.isSafeInteger(input.contextTokens) && input.contextTokens > 0) {
    lines.push(`- Context window: ${input.contextTokens} tokens.`);
  }
  return lines;
}

/** The note a prompt carries when the model answering is not the one the model was last told of. */
export function modelSwitchNote(input: ModelNoteInput): string {
  const lines = [
    `- You are now ${oneLine(input.modelId)}. You are still the built-in agent of Portato.`,
    ...modelLines(input),
    '- These facts replace what you were told before about the model of this conversation.',
  ];
  return `${MODEL_NOTE_MARKER}\n${MODEL_SWITCH_HEADING}\n\n${lines.join('\n')}`;
}
