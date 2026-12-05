/** A keyless, browserless page read. The caller authorizes the exact URL before this adapter runs. */

import { decodeHtmlEntities, htmlText, readableText } from '../html-text.js';
import { type AdapterContext, FETCH_TIMEOUT_MS } from '../http.js';
import { pageText } from '../normalize.js';
import { formatErrorText } from '../result-text.js';
import { fetchAllowed } from '../url-policy.js';

export { decodeHtmlEntities, htmlText, readableText };

export async function directFetch(url: string, ctx: AdapterContext, offset = 0): Promise<string> {
  if (!fetchAllowed(url)) return formatErrorText('blocked', 'direct');
  let target: URL;
  try {
    target = new URL(url);
  } catch {
    return formatErrorText('bad-request', 'direct');
  }
  if (ctx.directRequest === undefined) return formatErrorText('provider-error', 'direct');
  const reply = await ctx.directRequest({ url: target, timeoutMs: FETCH_TIMEOUT_MS });
  if (reply.kind === 'failed') return formatErrorText(reply.code, 'direct');
  if (reply.status >= 300 && reply.status < 400) return formatErrorText('provider-error', 'direct');
  if (reply.status < 200 || reply.status >= 300) {
    return formatErrorText(reply.status === 404 ? 'no-content' : 'provider-error', 'direct');
  }
  const text = readableText(reply.text, reply.contentType, url);
  if (text === null) return formatErrorText('no-content', 'direct');
  return pageText('direct', url, text.title, text.text, ctx.keys, offset);
}
