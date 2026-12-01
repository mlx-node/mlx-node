/**
 * `GET /api/metrics/context-calls?model=&from=&to=`: the ok engine calls of one model in a time window, oldest
 * first, as the Context panel's count of a conversation's newest turn needs them. Numbers and ids only.
 */

import type { PromptKinds, TraceCall } from '../../chat/context-sources.js';
import type { ApiRequest, WorkerApiContext } from '../context.js';
import { queryInt, toInt } from '../context.js';
import { ApiError } from '../errors.js';

const MODEL_MAX = 256;
const ROWS_MAX = 2_000;
/** A turn's window: longer ones are not a turn the panel asks about. */
const WINDOW_MAX_MS = 7 * 24 * 60 * 60 * 1000;

const CALLS_SQL = `SELECT trace_id, ts, prompt_tokens, output_tokens, reasoning_tokens, tool_count, client_session,
  client_call, client_turn, prompt_system, prompt_tools, prompt_user, prompt_thinking, prompt_text, prompt_tool_calls,
  prompt_tool_results, prompt_images
FROM traces
WHERE model_key = ? AND ts >= ? AND ts <= ? AND outcome = 'ok'
  AND prompt_tokens IS NOT NULL AND output_tokens IS NOT NULL
ORDER BY ts
LIMIT ${String(ROWS_MAX)}`;

export interface ContextCallsResponse {
  calls: TraceCall[];
}

function textOrNull(value: unknown): string | null {
  return typeof value === 'string' ? value : null;
}

function intOrNull(value: unknown): number | null {
  return value === null || value === undefined ? null : toInt(value);
}

/** Ingest keeps the eight together or none of them. */
function promptKinds(row: Record<string, unknown>): PromptKinds | null {
  const values = [
    row.prompt_system,
    row.prompt_tools,
    row.prompt_user,
    row.prompt_thinking,
    row.prompt_text,
    row.prompt_tool_calls,
    row.prompt_tool_results,
    row.prompt_images,
  ].map(intOrNull);
  const [system, tools, user, thinking, text, toolCalls, toolResults, images] = values;
  if (values.some((value) => value === null)) return null;
  return {
    system: system!,
    tools: tools!,
    user: user!,
    thinking: thinking!,
    text: text!,
    toolCalls: toolCalls!,
    toolResults: toolResults!,
    images: images!,
  };
}

export function handleContextCalls(ctx: WorkerApiContext, req: ApiRequest): ContextCallsResponse {
  const model = req.query.get('model') ?? '';
  const from = queryInt(req.query, 'from');
  const to = queryInt(req.query, 'to');
  if (model === '' || model.length > MODEL_MAX) throw ApiError.badRequest('model must be a model id');
  if (from === null || to === null || !Number.isSafeInteger(from) || !Number.isSafeInteger(to)) {
    throw ApiError.badRequest('from and to must be whole milliseconds');
  }
  if (to < from || to - from > WINDOW_MAX_MS) throw ApiError.badRequest('the window is not a turn');
  const calls: TraceCall[] = [];
  for (const row of ctx.dash.sqlite.prepare(CALLS_SQL).all(model, from, to)) {
    calls.push({
      traceId: String(row.trace_id),
      ts: toInt(row.ts),
      promptTokens: toInt(row.prompt_tokens),
      outputTokens: toInt(row.output_tokens),
      reasoningTokens: intOrNull(row.reasoning_tokens),
      promptParts: promptKinds(row),
      toolCount: intOrNull(row.tool_count),
      clientSession: textOrNull(row.client_session),
      clientCall: textOrNull(row.client_call),
      clientTurn: intOrNull(row.client_turn),
    });
  }
  return { calls };
}
