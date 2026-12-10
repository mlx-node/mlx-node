/**
 * The 1Password routes: the state (where the app is, the accounts, the last Connect), Check again, the accounts
 * 1Password CLI lists, the SDK switch, Connect, Cancel and Remove. Only Connect reaches 1Password, through the helper
 * MAIN starts.
 * No reply carries a secret or an item value; an SDK message is shown only as the reason a Connect failed.
 */

import { noBody } from '../../chat/route-input.js';
import { accountParam, connectInput, type OnePasswordService } from '../../onepassword/service.js';
import type { ApiRequest, MainApiContext } from '../context.js';
import { requireBody } from '../context.js';
import { ApiError } from '../errors.js';

function service(ctx: MainApiContext): OnePasswordService {
  if (ctx.onePassword === undefined) throw new ApiError('E_UNAVAILABLE', '1Password is not available in this build.');
  return ctx.onePassword;
}

export function handleOnePasswordState(ctx: MainApiContext, req: ApiRequest): unknown {
  const onePassword = service(ctx);
  noBody(req.body);
  return onePassword.state();
}

export function handleOnePasswordCheck(ctx: MainApiContext, req: ApiRequest): unknown {
  const onePassword = service(ctx);
  noBody(requireBody(req));
  return onePassword.check();
}

export function handleOnePasswordCliAccounts(ctx: MainApiContext, req: ApiRequest): unknown {
  const onePassword = service(ctx);
  noBody(req.body);
  return onePassword.cliAccounts();
}

export function handleOnePasswordSwitch(ctx: MainApiContext, req: ApiRequest): unknown {
  const onePassword = service(ctx);
  noBody(req.body);
  return onePassword.readSwitch();
}

export function handleOnePasswordConnect(ctx: MainApiContext, req: ApiRequest): unknown {
  const onePassword = service(ctx);
  return onePassword.connect(connectInput(requireBody(req)));
}

export function handleOnePasswordCancel(ctx: MainApiContext, req: ApiRequest): unknown {
  const onePassword = service(ctx);
  noBody(requireBody(req));
  return onePassword.cancel();
}

export function handleOnePasswordRemove(ctx: MainApiContext, req: ApiRequest): unknown {
  const onePassword = service(ctx);
  noBody(req.body);
  return onePassword.remove(accountParam(req.params.id));
}
