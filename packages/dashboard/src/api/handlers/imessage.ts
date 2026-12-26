/**
 * The iMessage routes. Bodies and queries are checked against their exact field lists, and every handler runs under
 * the error text law: SQLite, `osascript`, and `fs` errors can quote paths or message text, so none of their text
 * reaches a reply. Send is the only way an outbound iMessage leaves, and only the user's button calls it.
 */

import type { IMessageService } from '../../chat/imessage-account/service.js';
import { guarded } from '../../chat/route-errors.js';
import {
  imessageChatsQuery,
  imessageConversationParam,
  imessageDraftParams,
  imessagePermissionOpenInput,
  imessagePermissionPromptInput,
  imessageRemoteControlInput,
  imessageSendInput,
  imessageSwitchesInput,
  noBody,
} from '../../chat/route-input.js';
import type { ApiRequest, MainApiContext } from '../context.js';
import { requireBody } from '../context.js';
import { ApiError } from '../errors.js';

function service(ctx: MainApiContext): IMessageService {
  if (ctx.imessage === undefined) {
    throw new ApiError('E_UNAVAILABLE', 'iMessage is not available in this build.', 'imessage-unavailable');
  }
  return ctx.imessage;
}

export function handleIMessageState(ctx: MainApiContext, req: ApiRequest): Promise<unknown> {
  return guarded('imessage', () => {
    noBody(req.body);
    return service(ctx).read();
  });
}

export function handleIMessagePermissionOpen(ctx: MainApiContext, req: ApiRequest): Promise<unknown> {
  return guarded('imessage', () => service(ctx).openPermissionPane(imessagePermissionOpenInput(requireBody(req)).pane));
}

export function handleIMessagePermissionPrompt(ctx: MainApiContext, req: ApiRequest): Promise<unknown> {
  return guarded('imessage', () =>
    service(ctx).promptPermission(imessagePermissionPromptInput(requireBody(req)).permission),
  );
}

export function handleIMessageSync(ctx: MainApiContext, req: ApiRequest): Promise<unknown> {
  return guarded('imessage', () => {
    noBody(req.body);
    return service(ctx).syncNow();
  });
}

export function handleIMessageSwitches(ctx: MainApiContext, req: ApiRequest): Promise<unknown> {
  return guarded('imessage', () => service(ctx).setSwitches(imessageSwitchesInput(requireBody(req))));
}

export function handleIMessageRemoteControl(ctx: MainApiContext, req: ApiRequest): Promise<unknown> {
  return guarded('imessage', () => service(ctx).setRemoteControl(imessageRemoteControlInput(requireBody(req))));
}

export function handleIMessageChats(ctx: MainApiContext, req: ApiRequest): Promise<unknown> {
  return guarded('imessage', async () => {
    noBody(req.body);
    const opts = imessageChatsQuery(req.query);
    const svc = service(ctx);
    const fda = await svc.checkFullDiskAccess();
    if (fda !== 'granted') {
      throw new ApiError('E_FORBIDDEN', 'Full Disk Access is required to list iMessage chats.', 'needs-permissions');
    }
    return { chats: svc.listChats(opts) };
  });
}

export function handleIMessageDrafts(ctx: MainApiContext, req: ApiRequest): Promise<unknown> {
  return guarded('imessage', () => {
    const id = imessageConversationParam(req.params.id);
    noBody(req.body);
    return service(ctx).draftsOf(id);
  });
}

export function handleIMessageDraftSend(ctx: MainApiContext, req: ApiRequest): Promise<unknown> {
  return guarded('imessage', () => {
    const { id, call } = imessageDraftParams(req.params.id, req.params.call);
    return service(ctx).send(id, call, imessageSendInput(requireBody(req)));
  });
}

export function handleIMessageDraftDiscard(ctx: MainApiContext, req: ApiRequest): Promise<unknown> {
  return guarded('imessage', () => {
    const { id, call } = imessageDraftParams(req.params.id, req.params.call);
    noBody(req.body);
    return service(ctx).discard(id, call);
  });
}

export function handleIMessageDraftNotSent(ctx: MainApiContext, req: ApiRequest): Promise<unknown> {
  return guarded('imessage', () => {
    const { id, call } = imessageDraftParams(req.params.id, req.params.call);
    noBody(req.body);
    return service(ctx).markNotSent(id, call);
  });
}
