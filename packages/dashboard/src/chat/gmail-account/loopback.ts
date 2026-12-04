/**
 * The one-time loopback listener of a sign-in: bound to 127.0.0.1 only, on a port the system picks. It answers
 * `GET /callback` with this sign-in's `state` (after the caller has finished the sign-in, so the page tells the truth)
 * and 404 to anything else. The pages are self-contained: no script, no outside resource.
 */

import { createServer, type IncomingMessage, type Server, type ServerResponse } from 'node:http';

import { parseCallback, type CallbackQuery } from './oauth.js';

export type CallbackAnswer = 'connected' | 'send-allowed' | 'failed';

export interface Loopback {
  port: number;
  redirectUri: string;
  close(): void;
}

const PAGE_STYLE =
  'body{margin:0;font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif;background:#fff;color:#111;display:flex;min-height:100vh;align-items:center;justify-content:center}' +
  '@media (prefers-color-scheme:dark){body{background:#141414;color:#eee}}' +
  'main{max-width:420px;padding:32px;text-align:center}h1{font-size:20px;font-weight:500;margin:0 0 8px}p{margin:0;opacity:.7}';

function page(title: string, line: string): string {
  return `<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>${title}</title><style>${PAGE_STYLE}</style></head><body><main><h1>${title}</h1><p>${line}</p></main></body></html>`;
}

export const CALLBACK_PAGES: Readonly<Record<CallbackAnswer, string>> = {
  connected: page('Gmail is connected to Portato', 'You can close this tab.'),
  'send-allowed': page('Portato can send your drafts now', 'You can close this tab.'),
  failed: page('Gmail was not connected', 'Nothing changed. Go back to Portato to try again. You can close this tab.'),
};

function answer(res: ServerResponse, status: number, body: string): void {
  res.writeHead(status, {
    'Content-Type': 'text/html; charset=utf-8',
    'Cache-Control': 'no-store',
    'Content-Security-Policy': "default-src 'none'; style-src 'unsafe-inline'",
    'Referrer-Policy': 'no-referrer',
    Connection: 'close',
  });
  res.end(body);
}

/**
 * Starts the listener. `onAnswer` runs once, for the first request that carries this sign-in's `state`; the page it
 * resolves to is the reply, and the listener closes after it. Every other request gets 404 and changes nothing.
 * `close` (a cancel, a timeout) drops any open connection too.
 */
export function startLoopback(
  state: string,
  onAnswer: (query: Exclude<CallbackQuery, { kind: 'other' }>) => Promise<CallbackAnswer>,
): Promise<Loopback> {
  let taken = false;
  const server: Server = createServer((req: IncomingMessage, res: ServerResponse) => {
    const query = req.method === 'GET' ? parseCallback(req.url ?? '', state) : ({ kind: 'other' } as const);
    if (query.kind === 'other' || taken) {
      res.writeHead(404, { 'Content-Type': 'text/plain; charset=utf-8', Connection: 'close' });
      res.end('Not found');
      return;
    }
    taken = true;
    // The listener ends itself once this one page is out.
    res.on('finish', () => {
      server.close();
      server.closeIdleConnections();
    });
    void onAnswer(query).then(
      (result) => answer(res, 200, CALLBACK_PAGES[result]),
      () => answer(res, 200, CALLBACK_PAGES.failed),
    );
  });
  server.keepAliveTimeout = 1000;
  return new Promise((resolve, reject) => {
    server.once('error', reject);
    server.listen({ host: '127.0.0.1', port: 0, exclusive: true }, () => {
      server.removeListener('error', reject);
      server.on('error', () => {});
      const address = server.address();
      if (address === null || typeof address === 'string') {
        server.close();
        reject(new Error('no port'));
        return;
      }
      resolve({
        port: address.port,
        redirectUri: `http://127.0.0.1:${address.port}/callback`,
        close: () => {
          server.close();
          server.closeAllConnections();
        },
      });
    });
  });
}
