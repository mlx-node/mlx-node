/**
 * Fake provider APIs on 127.0.0.1: each records every request (method, path, query, headers, body) and answers with
 * a scripted status, JSON or raw body, an optional delay, or a dropped socket. Unit tests and the dev harness point
 * the adapters and the key checks here; nothing reaches a real provider.
 */

import { createServer, type IncomingMessage, type Server } from 'node:http';
import type { AddressInfo } from 'node:net';

export interface FakeRequest {
  method: string;
  path: string;
  query: Array<[string, string]>;
  headers: Record<string, string>;
  body: string;
}

export interface FakeAnswer {
  status?: number;
  json?: unknown;
  /** A raw body, sent instead of `json`. */
  body?: string | Buffer;
  delayMs?: number;
  headers?: Record<string, string>;
  /** Close the socket with no answer. */
  drop?: boolean;
}

export type FakeScript = (request: FakeRequest) => FakeAnswer;

export interface FakeProvider {
  baseUrl: string;
  requests: FakeRequest[];
  close(): Promise<void>;
}

function headersOf(message: IncomingMessage): Record<string, string> {
  const out: Record<string, string> = {};
  for (const [name, value] of Object.entries(message.headers)) {
    if (typeof value === 'string') out[name] = value;
    else if (Array.isArray(value)) out[name] = value.join(', ');
  }
  return out;
}

export async function startFakeProvider(script: FakeScript | FakeAnswer): Promise<FakeProvider> {
  const requests: FakeRequest[] = [];
  const answerOf = typeof script === 'function' ? script : (): FakeAnswer => script;
  const server: Server = createServer((message, response) => {
    const chunks: Buffer[] = [];
    message.on('data', (chunk: Buffer) => chunks.push(chunk));
    message.on('end', () => {
      const url = new URL(message.url ?? '/', 'http://127.0.0.1');
      const request: FakeRequest = {
        method: message.method ?? 'GET',
        path: url.pathname,
        query: [...url.searchParams.entries()],
        headers: headersOf(message),
        body: Buffer.concat(chunks).toString('utf8'),
      };
      requests.push(request);
      const answer = answerOf(request);
      const send = (): void => {
        if (answer.drop === true) {
          message.socket.destroy();
          return;
        }
        const body = answer.body ?? JSON.stringify(answer.json ?? {});
        response.writeHead(answer.status ?? 200, { 'Content-Type': 'application/json', ...answer.headers });
        response.end(body);
      };
      if (answer.delayMs === undefined) send();
      else setTimeout(send, answer.delayMs);
    });
  });
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  const { port } = server.address() as AddressInfo;
  return {
    baseUrl: `http://127.0.0.1:${port}`,
    requests,
    close: () =>
      new Promise<void>((resolve) => {
        server.closeAllConnections();
        server.close(() => resolve());
      }),
  };
}

/** The key a request carried, from whichever auth header its provider uses. */
export function keyOf(request: FakeRequest): string {
  const bearer = request.headers.authorization ?? '';
  if (bearer.startsWith('Bearer ')) return bearer.slice('Bearer '.length);
  return request.headers['x-api-key'] ?? request.headers['x-subscription-token'] ?? '';
}

export const DUCKDUCKGO_HTML = `<!doctype html><html><body><form id="search_form" action="/html/" method="post"><input name="q"></form><div class="results"><div class="result results_links"><h2 class="result__title"><a class="result__link" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fml-explore.github.io%2Fmlx%2F&amp;rut=ignored">MLX &amp; Node</a></h2><a class="result__snippet" href="https://ml-explore.github.io/mlx/">Fast arrays &#8212; &#x2014; &quot;local&quot;.</a></div></div></body></html>`;

/** A successful provider check; DuckDuckGo answers with its real HTML result form rather than JSON. */
export const CHECK_OK: Readonly<Record<'duckduckgo' | 'exa' | 'deepseek' | 'brave' | 'firecrawl', unknown>> = {
  duckduckgo: DUCKDUCKGO_HTML,
  exa: { object: 'team', id: 'team-1', name: 'Team' },
  deepseek: { is_available: true, balance_infos: [{ currency: 'USD', total_balance: '12.50' }] },
  brave: { web: { results: [] } },
  firecrawl: {
    success: true,
    data: { remainingCredits: 742, planCredits: 1000, billingPeriodEnd: '2026-12-01T00:00:00Z' },
  },
};

export interface HarnessProviders {
  baseUrls: Record<'duckduckgo' | 'exa' | 'deepseek' | 'brave' | 'firecrawl', string>;
  close(): Promise<void>;
}

/**
 * The dev harness's providers: a key that starts with `bad` is rejected, one that starts with `nocredit` has no
 * credit, one that starts with `slow` answers after 12 s (the check gives up: "not checked"), any other is valid.
 */
export async function startHarnessProviders(): Promise<HarnessProviders> {
  const ids = ['exa', 'deepseek', 'brave', 'firecrawl'] as const;
  const servers = await Promise.all(
    ids.map((id) =>
      startFakeProvider((request) => {
        const key = keyOf(request);
        if (key.startsWith('bad')) return { status: 401, json: { error: 'unauthorized' } };
        if (key.startsWith('nocredit')) return { status: 402, json: { error: 'no credit' } };
        if (key.startsWith('slow')) return { delayMs: 12_000, json: CHECK_OK[id] };
        return { json: CHECK_OK[id] };
      }),
    ),
  );
  const duckduckgo = await startFakeProvider({
    body: CHECK_OK.duckduckgo as string,
    headers: { 'Content-Type': 'text/html; charset=utf-8' },
  });
  servers.push(duckduckgo);
  const baseUrls = {
    duckduckgo: duckduckgo.baseUrl,
    exa: servers[0]!.baseUrl,
    deepseek: servers[1]!.baseUrl,
    brave: servers[2]!.baseUrl,
    firecrawl: servers[3]!.baseUrl,
  };
  return {
    baseUrls,
    close: async () => {
      await Promise.all(servers.map((s) => s.close()));
    },
  };
}
