/**
 * The Gmail routes. Bodies are checked against their exact field lists, and every handler runs under the error text
 * law: Keychain, `fetch` and `fs` errors can quote a token or a path, so none of their text reaches a reply. No reply
 * carries a token; Send is the only way mail leaves, and only the user's button calls it.
 */

import type { GmailService } from '../../chat/gmail-account/service.js';
import { guarded } from '../../chat/route-errors.js';
import {
  gmailAccountInput,
  gmailConnectInput,
  gmailDisconnectInput,
  gmailConversationParam,
  gmailDraftParams,
  gmailSendInput,
  gmailSwitchesInput,
  noBody,
} from '../../chat/route-input.js';
import type { ApiRequest, MainApiContext } from '../context.js';
import { requireBody } from '../context.js';
import { ApiError } from '../errors.js';

function service(ctx: MainApiContext): GmailService {
  if (ctx.gmail === undefined)
    throw new ApiError('E_UNAVAILABLE', 'Gmail is not available in this build.', 'gmail-unavailable');
  return ctx.gmail;
}

export function handleGmailState(ctx: MainApiContext, req: ApiRequest): Promise<unknown> {
  return guarded('gmail', () => {
    noBody(req.body);
    return service(ctx).read();
  });
}

export function handleGmailConnect(ctx: MainApiContext, req: ApiRequest): Promise<unknown> {
  return guarded('gmail', () => service(ctx).connect('connect', gmailConnectInput(requireBody(req)).account ?? null));
}

export function handleGmailAllowSend(ctx: MainApiContext, req: ApiRequest): Promise<unknown> {
  return guarded('gmail', () => service(ctx).connect('allow-send', gmailAccountInput(requireBody(req)).account));
}

export function handleGmailConnectOpen(ctx: MainApiContext, req: ApiRequest): Promise<unknown> {
  return guarded('gmail', () => {
    noBody(req.body);
    return service(ctx).reopen();
  });
}

export function handleGmailConnectCancel(ctx: MainApiContext, req: ApiRequest): Promise<unknown> {
  return guarded('gmail', () => {
    noBody(req.body);
    return service(ctx).cancel();
  });
}

export function handleGmailSwitches(ctx: MainApiContext, req: ApiRequest): Promise<unknown> {
  return guarded('gmail', () => service(ctx).setSwitches(gmailSwitchesInput(requireBody(req))));
}

export function handleGmailDisconnect(ctx: MainApiContext, req: ApiRequest): Promise<unknown> {
  return guarded('gmail', () => service(ctx).disconnect(gmailDisconnectInput(requireBody(req)).account ?? null));
}

export function handleGmailDrafts(ctx: MainApiContext, req: ApiRequest): Promise<unknown> {
  return guarded('gmail', () => {
    const id = gmailConversationParam(req.params.id);
    noBody(req.body);
    return service(ctx).draftsOf(id);
  });
}

export function handleGmailDraftSend(ctx: MainApiContext, req: ApiRequest): Promise<unknown> {
  return guarded('gmail', () => {
    const { id, call } = gmailDraftParams(req.params.id, req.params.call);
    return service(ctx).send(id, call, gmailSendInput(requireBody(req)));
  });
}

export function handleGmailDraftDiscard(ctx: MainApiContext, req: ApiRequest): Promise<unknown> {
  return guarded('gmail', () => {
    const { id, call } = gmailDraftParams(req.params.id, req.params.call);
    noBody(req.body);
    return service(ctx).discard(id, call);
  });
}

export function handleGmailDraftNotSent(ctx: MainApiContext, req: ApiRequest): Promise<unknown> {
  return guarded('gmail', () => {
    const { id, call } = gmailDraftParams(req.params.id, req.params.call);
    noBody(req.body);
    return service(ctx).markNotSent(id, call);
  });
}
