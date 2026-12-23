/** A local web server that stands in for every public host name, for the looks of the monitors. */

import { createServer } from 'node:http';
import type { AddressInfo } from 'node:net';

import { httpDirectText } from '../../src/chat/web/http.js';
import type { DirectRequest } from '../../src/personal/monitor/site-reader.js';

export interface SiteAnswer {
  status?: number;
  type?: string;
  headers?: Record<string, string>;
  body?: string | Buffer;
  delayMs?: number;
}

export interface SiteRequest {
  host: string;
  path: string;
  headers: Record<string, string | string[] | undefined>;
}

export interface FakeSite {
  /** `http://<host>:<port><path>`. */
  url(path: string, host?: string): string;
  /** What a path answers from now on, on every host. */
  set(path: string, answer: SiteAnswer | string): void;
  requests: SiteRequest[];
  /** The most requests that were open at one time. */
  mostOpen(): number;
  request: DirectRequest;
  close(): Promise<void>;
}

export async function startSite(): Promise<FakeSite> {
  const answers = new Map<string, SiteAnswer>();
  const requests: SiteRequest[] = [];
  let open = 0;
  let most = 0;
  const server = createServer((message, response) => {
    const path = message.url ?? '/';
    requests.push({ host: (message.headers.host ?? '').split(':')[0]!, path, headers: message.headers });
    most = Math.max(most, ++open);
    const answer = answers.get(path) ?? { status: 404, body: 'none' };
    setTimeout(() => {
      open--;
      const etag = answer.headers?.ETag;
      if (etag !== undefined && message.headers['if-none-match'] === etag) {
        response.writeHead(304);
        response.end();
        return;
      }
      response.writeHead(answer.status ?? 200, { 'Content-Type': answer.type ?? 'text/html', ...answer.headers });
      response.end(answer.body ?? '');
    }, answer.delayMs ?? 0);
  });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  const { port } = server.address() as AddressInfo;
  return {
    url: (path, host = 'shop.example.com') => `http://${host}:${port}${path}`,
    set: (path, answer) => void answers.set(path, typeof answer === 'string' ? { body: answer } : answer),
    requests,
    mostOpen: () => most,
    request: (input) =>
      httpDirectText({
        ...input,
        lookup: () => Promise.resolve([{ address: '93.184.216.34', family: 4 }]),
        dialAddress: '127.0.0.1',
      }),
    close: () =>
      new Promise((resolve) => {
        server.closeAllConnections();
        server.close(() => resolve());
      }),
  };
}
