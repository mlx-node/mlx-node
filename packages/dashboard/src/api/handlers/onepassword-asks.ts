/**
 * The person's answer to an agent's sign-in card: Fill once or Deny. It lives under `/api/onepassword/`, which a paired
 * peer never reaches, so only a window on this device can let an agent fill a login.
 */

import { guarded } from '../../chat/route-errors.js';
import { idParam } from '../../chat/route-input.js';
import type { ApiRequest, MainApiContext } from '../context.js';
import { requireBody } from '../context.js';
import { ApiError } from '../errors.js';

/** `{choice: 'fill' | 'deny'}` and nothing else. */
export function loginAnswerInput(body: unknown): 'fill' | 'deny' {
  if (typeof body !== 'object' || body === null || Array.isArray(body)) {
    throw ApiError.badRequest('The body must be an object.');
  }
  const record = body as Record<string, unknown>;
  const keys = Object.keys(record);
  if (keys.length !== 1 || keys[0] !== 'choice' || (record.choice !== 'fill' && record.choice !== 'deny')) {
    throw ApiError.badRequest('Answer fill or deny.');
  }
  return record.choice;
}

/** `POST /api/onepassword/asks/:conversationId/:interactionId`. */
export function handleLoginAnswer(ctx: MainApiContext, req: ApiRequest): Promise<unknown> {
  return guarded('chat', async () => {
    const chat = ctx.chat;
    if (chat === undefined) throw new ApiError('E_UNAVAILABLE', 'The agent could not be reached.');
    const conversationId = idParam(req.params.conversationId);
    const interactionId = idParam(req.params.interactionId);
    await chat.answerLogin(conversationId, interactionId, loginAnswerInput(requireBody(req)));
    return {};
  });
}
