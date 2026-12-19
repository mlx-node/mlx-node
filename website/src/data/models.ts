/** Model and platform tables of the landing page (C7) and the Portato builds (C'7). */

import type { MarkId } from '@/components/lobe-icons/marks';

/** "Supported" is a neutral badge, "Preview" a neutral outlined one: status colors are for real status only. */
export type SupportStatus = 'supported' | 'preview';

export interface FirstModel {
  model: string;
  download: string;
  offeredOn: string;
  notes: string;
}

/** The chat models the first-run picker offers. Sizes from packages/agent/src/catalog.ts. */
export const firstModels: FirstModel[] = [
  {
    model: 'Qwen4-35B-A3B',
    download: '46.9 to 51.9 GB',
    offeredOn: '32 GiB of RAM or more. On Windows and Linux, also an NVIDIA GPU with 32 GiB or more',
    notes: 'The default. The 51.9 GB build needs 64 GiB of RAM. A 0.79 GB draft model comes with it',
  },
  {
    model: 'Inkling-2-Mini',
    download: '17.7 to 20.2 GB',
    offeredOn: 'Every supported machine',
    notes: 'The default where Qwen4-35B-A3B is not offered. A 1.0 GB draft model comes with it',
  },
  {
    model: 'Qwen3.8-27B',
    download: '17.5 to 18.6 GB',
    offeredOn: 'Every supported machine',
    notes: 'A 3.85 GB draft model comes with it',
  },
  {
    model: 'Qwen3.8-Flash-Next',
    download: '112.2 GB',
    offeredOn: '96 GiB of RAM or more',
    notes: 'Experts are read from the SSD',
  },
  {
    model: 'Hy4-flash',
    download: '169.4 GB (macOS build)',
    offeredOn: '96 GiB of RAM or more',
    notes: 'Experts are read from the SSD. A 6.24 GB draft model comes with it on macOS',
  },
];

/** The makers of the chat model families. */
export type MakerId =
  | 'qwen'
  | 'google'
  | 'meta'
  | 'liquid'
  | 'ifm'
  | 'nvidia'
  | 'deepseek'
  | 'thinkingmachines'
  | 'tencent';

/**
 * A maker shows its mark (a file of src/components/lobe-icons/marks.ts, the mark of the name shown) or, with no mark in
 * that set, its initials as text.
 */
export type Maker = { id: MakerId; name: string; mark: MarkId } | { id: MakerId; name: string; letters: string };

/** In the order of the landing page's orbit: the first three are its inner ring. */
export const makers: Maker[] = [
  { id: 'qwen', name: 'Qwen', mark: 'qwen' },
  { id: 'google', name: 'Google', mark: 'google' },
  { id: 'meta', name: 'Meta', mark: 'meta' },
  { id: 'liquid', name: 'Liquid AI', mark: 'liquid' },
  { id: 'ifm', name: 'IFM', letters: 'IFM' },
  { id: 'nvidia', name: 'NVIDIA', mark: 'nvidia' },
  { id: 'deepseek', name: 'DeepSeek', mark: 'deepseek' },
  { id: 'thinkingmachines', name: 'Thinking Machines Lab', letters: 'TML' },
  { id: 'tencent', name: 'Tencent', mark: 'tencent' },
];

export interface FamilyRow {
  id: string;
  model: string;
  maker: MakerId;
}

/** The chat model families, in the order shown. Their names equal the Model column of /docs/models. */
export const families: FamilyRow[] = [
  { id: 'qwen3', model: 'Qwen3', maker: 'qwen' },
  { id: 'qwen35', model: 'Qwen3.5, 3.6, 3.8 dense', maker: 'qwen' },
  { id: 'qwen35moe', model: 'Qwen3.5, 3.6 MoE', maker: 'qwen' },
  { id: 'flashnext', model: 'Qwen3.8-Flash-Next', maker: 'qwen' },
  { id: 'qwen4', model: 'Qwen4-35B-A3B', maker: 'qwen' },
  { id: 'gemma4', model: 'Gemma 4', maker: 'google' },
  { id: 'muse', model: 'Muse-Glimmer 30B', maker: 'meta' },
  { id: 'lfm2', model: 'LFM2, LFM2.5', maker: 'liquid' },
  { id: 'lfm2moe', model: 'LFM2.5-8B-A1B', maker: 'liquid' },
  { id: 'nemotron', model: 'Nemotron 3.5 Lightning', maker: 'nvidia' },
  { id: 'k2', model: 'K2-Horizon', maker: 'ifm' },
  { id: 'inkling2', model: 'Inkling-2-Mini', maker: 'thinkingmachines' },
  { id: 'deepseek', model: 'DeepSeek V4.1 Flash', maker: 'deepseek' },
  { id: 'hy4', model: 'Hy4-flash', maker: 'tencent' },
];

const WORDS = [
  'zero',
  'one',
  'two',
  'three',
  'four',
  'five',
  'six',
  'seven',
  'eight',
  'nine',
  'ten',
  'eleven',
  'twelve',
  'thirteen',
  'fourteen',
  'fifteen',
  'sixteen',
  'seventeen',
  'eighteen',
  'nineteen',
  'twenty',
];

/** A count as a lower-case word up to twenty, digits above. */
export const countWord = (n: number): string => WORDS[n] ?? String(n);

export interface PlatformRow {
  platform: string;
  backend: string;
  status: SupportStatus;
  what: string;
}

export const platforms: PlatformRow[] = [
  {
    platform: 'macOS 26.2 or newer on Apple Silicon',
    backend: 'Metal',
    status: 'supported',
    what: 'Inference, training, images and audio. npm binary and the Portato app',
  },
  {
    platform: 'Linux arm64 (glibc) on NVIDIA DGX Spark',
    backend: 'CUDA 13',
    status: 'preview',
    what: 'Inference only. npm binary and a Portato preview build',
  },
  {
    platform: 'Windows ARM64 on NVIDIA RTX Spark',
    backend: 'CUDA 13.4',
    status: 'preview',
    what: 'Inference only. npm binary and a Portato preview build',
  },
];

export interface BuildRow {
  system: string;
  file: string;
  status: SupportStatus;
  notes: string;
}

/** The kinds of file on the release page. Never a file name: names carry a version (O14). */
export const portatoBuilds: BuildRow[] = [
  {
    system: 'macOS 26.2 or newer on Apple Silicon',
    file: 'Disk image (.dmg)',
    status: 'supported',
    notes: 'Signed and notarized. Checks for updates at launch and every 6 hours',
  },
  {
    system: 'Windows 11 on ARM64 with an NVIDIA RTX Spark GPU',
    file: 'Microsoft Store, or setup program (.exe)',
    status: 'preview',
    notes:
      'Inference only. Brings its own CUDA libraries. The Microsoft Store keeps its copy up to date. The setup program has no update: run the new one',
  },
  {
    system: 'Linux arm64 on NVIDIA DGX Spark',
    file: 'Debian package (.deb)',
    status: 'preview',
    notes:
      'Inference only. Uses the CUDA 13 and cuDNN 9 libraries of the system. It tells you when a new version is out, and you install it yourself',
  },
];

export const statusLabel: Record<SupportStatus, string> = { supported: 'Supported', preview: 'Preview' };
