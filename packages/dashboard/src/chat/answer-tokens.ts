/**
 * The Max output tokens setting: the most tokens one reply of a Chat or Work agent may use, thinking not counted.
 * No Node imports: the page imports this file as it is.
 */

import { AGENT_HOST_THINKING } from '@mlx-node/server/host/agent-thinking';

export const ANSWER_TOKENS_MIN = 1_024;
export const ANSWER_TOKENS_MAX = 131_072;
export const ANSWER_TOKENS_STEP = 1_024;
export const ANSWER_TOKENS_DEFAULT = 65_536;

/** The engine closes a thought here, so this comes on top of the answer. */
export const ANSWER_THINKING_TOKENS = AGENT_HOST_THINKING.tokenBudget;

export function isAnswerTokens(value: unknown): value is number {
  return (
    typeof value === 'number' && Number.isInteger(value) && value >= ANSWER_TOKENS_MIN && value <= ANSWER_TOKENS_MAX
  );
}

/** The output cap of an agent's requests: the thought ends at its own budget, so the answer keeps its full room. */
export function maxCompletionTokens(answerTokens: number): number {
  return answerTokens + ANSWER_THINKING_TOKENS;
}
