import { Agent as HttpAgent, request as httpRequest } from 'node:http';
import { Readable } from 'node:stream';

// No idle timeout (fetch drops idle sockets after at most 4 s): a connection the server leaves open after
// its terminal response outlives the default close grace, so `close()` reports `forced`.
const keepAliveAgent = new HttpAgent({ keepAlive: true });

/** `fetch` over {@link keepAliveAgent}. */
export async function keepAliveFetch(url: string, init: RequestInit): Promise<Response> {
  const request = new Request(url, init);
  const body = Buffer.from(await request.arrayBuffer());
  return new Promise((resolve, reject) => {
    const req = httpRequest(
      url,
      { method: request.method, headers: Object.fromEntries(request.headers), agent: keepAliveAgent },
      (res) => {
        const headers = new Headers();
        for (const [name, value] of Object.entries(res.headers))
          if (value !== undefined) headers.set(name, String(value));
        resolve(new Response(Readable.toWeb(res) as ReadableStream<Uint8Array>, { status: res.statusCode, headers }));
      },
    );
    req.on('error', reject);
    req.end(body);
  });
}
