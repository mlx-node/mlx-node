/** Settings > Data > Copy debug report, on the transport thread (`src/debug-report.ts`). */

import { noBody } from '../../chat/route-input.js';
import { debugReportModel, type DebugReportResponse } from '../../debug-report.js';
import type { ApiRequest, MainApiContext } from '../context.js';
import { ApiError } from '../errors.js';

/** `GET /api/app/debug-report?model=<the page's selected model>`: `{text}`. */
export async function handleDebugReport(ctx: MainApiContext, req: ApiRequest): Promise<DebugReportResponse> {
  noBody(req.body);
  if (ctx.debugReport === undefined) throw ApiError.unavailable('The debug report is not available.');
  try {
    return await ctx.debugReport(debugReportModel(req.query));
  } catch {
    // An unknown throw would answer its own message, which can name a path.
    throw ApiError.internal('The debug report could not be made.');
  }
}
