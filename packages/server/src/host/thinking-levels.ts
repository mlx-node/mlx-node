/**
 * The thinking levels of a server with `thinkingLevels` (the desktop engine and the server `mlx agent` starts): each
 * chat family's row in `@mlx-node/lm` family-data. `/v1/models` lists them as `reasoningEfforts`, and a Messages
 * request's `extra_body.reasoning_effort` maps through them. The default level sets nothing, so a request that names
 * it runs as one that names none.
 */

import type { ChatConfig } from '@mlx-node/core';
import { familyTraitsFor, THINKING_LEVELS, type ThinkingLevel } from '@mlx-node/lm/family-data';

/** One entry of a `/v1/models` row's `reasoningEfforts`, in the shape the agent reads (`ReasoningEffortOption`). */
export interface ReasoningEffortRow {
  value: ThinkingLevel;
  label: string;
  default?: true;
}

export interface FamilyLevels {
  /** Least thinking first. */
  levels: ThinkingLevel[];
  default: ThinkingLevel;
}

/** What a level sets on a Messages request; empty for the default level. */
export type LevelSetting = Pick<ChatConfig, 'reasoningEffort' | 'thinkingTokenBudget'>;

/** Minimal shape of a checkpoint's advertised `reasoning_efforts` entry (`ReasoningEffortOption`). */
export interface CheckpointEffortOption {
  readonly value: string;
  readonly default?: boolean;
}

const LABELS: Record<ThinkingLevel, string> = { none: 'Off', low: 'Low', medium: 'Medium', high: 'High', max: 'Max' };

function isLevel(value: string): value is ThinkingLevel {
  return (THINKING_LEVELS as readonly string[]).includes(value);
}

/**
 * True when `checkpointEfforts` advertises Muse-Glimmer 1.5's native 4-level
 * reasoning-effort protocol (`low` / `medium` / `high` / `xhigh` default, no
 * `none`), distinguishing it from Muse-Glimmer 1.0's always-on budget mode.
 */
function isMuseGlimmer15Efforts(family: string, checkpointEfforts?: readonly CheckpointEffortOption[]): boolean {
  return (
    family === 'muse_glimmer' &&
    checkpointEfforts !== undefined &&
    checkpointEfforts.some((option) => option.value === 'xhigh')
  );
}

/**
 * The family's levels; `null` when it offers none or is not a chat family.
 *
 * When `checkpointEfforts` is supplied for a family hosting checkpoints with distinct native effort
 * sets (`qwen4_exp`: Flash-Next 5-level with `medium` vs Qwen4-35B-A3B 4-level without `medium`;
 * `muse_glimmer`: 1.0 always-on budget vs 1.5 native 4-level without `none`), levels match that
 * checkpoint's protocol while keeping every advertised value within {@link THINKING_LEVELS}.
 */
export function levelsFor(family: string, checkpointEfforts?: readonly CheckpointEffortOption[]): FamilyLevels | null {
  if (isMuseGlimmer15Efforts(family, checkpointEfforts)) {
    return { levels: ['low', 'medium', 'high', 'max'], default: 'max' };
  }
  const row = familyTraitsFor(family)?.thinkingLevels;
  if (row === undefined) return null;
  let levels = THINKING_LEVELS.filter((level) => row[level] !== undefined);
  if (levels.length === 0) return null;
  const defaults = levels.filter((level) => row[level] === 'default');
  if (defaults.length !== 1) throw new Error(`Thinking levels of "${family}" need exactly one default level.`);
  if (
    family === 'qwen4_exp' &&
    checkpointEfforts !== undefined &&
    checkpointEfforts.length > 0 &&
    !checkpointEfforts.some((option) => option.value === 'medium')
  ) {
    levels = levels.filter((value) => value !== 'medium');
  }
  return { levels, default: defaults[0]! };
}

/**
 * The `reasoningEfforts` of a `/v1/models` row of the family; `undefined` when it offers no levels.
 */
export function reasoningEffortsFor(
  family: string,
  checkpointEfforts?: readonly CheckpointEffortOption[],
): ReasoningEffortRow[] | undefined {
  const levels = levelsFor(family, checkpointEfforts);
  if (levels === null) return undefined;
  return levels.levels.map((value) => ({
    value,
    label: LABELS[value],
    ...(value === levels.default ? { default: true as const } : {}),
  }));
}

/** What `effort` sets on a Messages request of the family; `null` when the family does not list it. */
export function thinkingFor(
  family: string,
  effort: string,
  checkpointEfforts?: readonly CheckpointEffortOption[],
): LevelSetting | null {
  if (isMuseGlimmer15Efforts(family, checkpointEfforts)) {
    if (!isLevel(effort) || effort === 'none') return null;
    if (effort === 'max') return {};
    return { reasoningEffort: effort };
  }
  if (!isLevel(effort)) return null;
  const row = familyTraitsFor(family)?.thinkingLevels;
  const level = row?.[effort];
  if (level === undefined) return null;
  if (level === 'default') return {};
  return {
    ...(level.reasoningEffort !== undefined ? { reasoningEffort: level.reasoningEffort } : {}),
    ...(level.thinkingTokenBudget !== undefined ? { thinkingTokenBudget: level.thinkingTokenBudget } : {}),
  };
}

/**
 * Strip a checkpoint's native default `reasoningEffort` (e.g. `xhigh` on Muse-Glimmer 1.5) from a
 * post-thinking config copy before crash-quarantine fingerprinting when `thinkingLevels` is active.
 *
 * Applied only AFTER `applyAnthropicThinking` and `applyServerThinking` so explicit native efforts
 * keep their exact dispatch semantics (including under `thinking.type: 'disabled'`), and only on a
 * shallow copy so the dispatched config is never mutated.
 */
export function canonicalizeDefaultEffortForFingerprint(
  config: ChatConfig,
  family: string | undefined,
  checkpointEfforts?: readonly CheckpointEffortOption[],
): ChatConfig {
  if (
    family !== undefined &&
    config.reasoningEffort !== undefined &&
    levelsFor(family, checkpointEfforts) !== null &&
    checkpointEfforts?.some((option) => option.default === true && option.value === config.reasoningEffort) === true
  ) {
    const { reasoningEffort: _, ...rest } = config;
    return rest;
  }
  return config;
}
