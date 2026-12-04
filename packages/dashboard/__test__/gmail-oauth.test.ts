/**
 * Gmail's sign-in pieces: PKCE and state, the consent page address, the callback a browser brings back (state, path,
 * Google's error codes), the granted scopes (the read-only case), the client of this build, and the one-time loopback
 * listener on 127.0.0.1.
 */

import { describe, expect, it } from 'vite-plus/test';

import { CALLBACK_PAGES, startLoopback } from '../src/chat/gmail-account/loopback.js';
import {
  AUTH_ENDPOINT,
  authUrl,
  challengeOf,
  errorOutcome,
  grants,
  newPkce,
  parseCallback,
  parseScopes,
  readGoogleClient,
  SCOPE_READ,
  SCOPE_SEND,
} from '../src/chat/gmail-account/oauth.js';

describe('PKCE and state', () => {
  it('derives the S256 challenge of RFC 7636 appendix B', () => {
    expect(challengeOf('dBjftJeZ4CVP-mB92K27uhbUJU1p1r_wW1gFWFOEjXk')).toBe(
      'E9Melhoa2OwvFrEMTJguCHaoeK1t8URWbuGJSstw-cM',
    );
  });

  it('makes a fresh 43-character verifier and state each time', () => {
    const a = newPkce();
    const b = newPkce();
    expect(a.verifier).toHaveLength(43);
    expect(a.state).toHaveLength(22);
    expect(a.challenge).toBe(challengeOf(a.verifier));
    expect(a.verifier).not.toBe(b.verifier);
    expect(a.state).not.toBe(b.state);
  });
});

describe('the consent page address', () => {
  const pkce = { verifier: 'v'.repeat(43), challenge: 'challenge', state: 'state123' };

  it('asks read and send in one trip, offline, with consent and granted scopes', () => {
    const url = new URL(
      authUrl({
        clientId: 'id.apps.googleusercontent.com',
        redirectUri: 'http://127.0.0.1:5000/callback',
        pkce,
        purpose: 'connect',
      }),
    );
    expect(`${url.origin}${url.pathname}`).toBe(AUTH_ENDPOINT);
    const p = url.searchParams;
    expect(p.get('scope')).toBe(`${SCOPE_READ} ${SCOPE_SEND}`);
    expect(p.get('redirect_uri')).toBe('http://127.0.0.1:5000/callback');
    expect(p.get('code_challenge')).toBe('challenge');
    expect(p.get('code_challenge_method')).toBe('S256');
    expect(p.get('state')).toBe('state123');
    expect(p.get('access_type')).toBe('offline');
    // An Add lets the person pick another Google account; consent keeps a refresh token coming.
    expect(p.get('prompt')).toBe('consent select_account');
    expect(p.get('include_granted_scopes')).toBe('true');
    expect(p.get('response_type')).toBe('code');
    expect(p.has('login_hint')).toBe(false);
  });

  it('asks both scopes again for Allow sending (no incremental auth for desktop apps), with the account as hint', () => {
    const url = new URL(
      authUrl({
        clientId: 'id',
        redirectUri: 'http://127.0.0.1:1/callback',
        pkce,
        purpose: 'allow-send',
        loginHint: 'dana@example.com',
      }),
    );
    expect(url.searchParams.get('scope')).toBe(`${SCOPE_READ} ${SCOPE_SEND}`);
    expect(url.searchParams.get('login_hint')).toBe('dana@example.com');
    expect(url.searchParams.get('prompt')).toBe('consent');
  });
});

describe('the callback', () => {
  it('takes the code only with the exact state on /callback', () => {
    expect(parseCallback('/callback?code=4%2Fabc&state=s1', 's1')).toEqual({ kind: 'code', code: '4/abc' });
    expect(parseCallback('/callback?code=abc&state=s2', 's1')).toEqual({ kind: 'other' });
    expect(parseCallback('/callback?code=abc', 's1')).toEqual({ kind: 'other' });
    expect(parseCallback('/other?code=abc&state=s1', 's1')).toEqual({ kind: 'other' });
    expect(parseCallback('/callback?code=abc&state=s1&state=s1', 's1')).toEqual({ kind: 'other' });
    expect(parseCallback('/callback?state=s1', 's1')).toEqual({ kind: 'error', outcome: 'failed' });
    expect(parseCallback('/callback?code=a&code=b&state=s1', 's1')).toEqual({ kind: 'error', outcome: 'failed' });
  });

  it('maps Google error codes', () => {
    expect(parseCallback('/callback?error=access_denied&state=s', 's')).toEqual({ kind: 'error', outcome: 'refused' });
    expect(errorOutcome('admin_policy_enforced')).toBe('blocked');
    expect(errorOutcome('org_internal')).toBe('blocked');
    expect(errorOutcome('invalid_scope')).toBe('failed');
  });
});

describe('granted scopes', () => {
  it('reads read only when send was unchecked', () => {
    const scopes = parseScopes(`${SCOPE_READ}  openid ${SCOPE_READ}`);
    expect(scopes).toEqual([SCOPE_READ, 'openid']);
    expect(grants(scopes)).toEqual({ canRead: true, canSend: false });
    expect(grants(parseScopes(`${SCOPE_SEND} ${SCOPE_READ}`))).toEqual({ canRead: true, canSend: true });
    expect(grants(parseScopes(''))).toEqual({ canRead: false, canSend: false });
  });
});

describe('the client of this build', () => {
  it('needs both values, without spaces', () => {
    expect(readGoogleClient({})).toBeNull();
    expect(readGoogleClient({ PORTATO_GOOGLE_CLIENT_ID: 'a' })).toBeNull();
    expect(readGoogleClient({ PORTATO_GOOGLE_CLIENT_ID: 'a b', PORTATO_GOOGLE_CLIENT_SECRET: 's' })).toBeNull();
    expect(readGoogleClient({ PORTATO_GOOGLE_CLIENT_ID: ' id ', PORTATO_GOOGLE_CLIENT_SECRET: 's' })).toEqual({
      id: 'id',
      secret: 's',
    });
  });
});

describe('the loopback listener', () => {
  it('answers 404 to anything but its own callback, then one page, then closes', async () => {
    const seen: unknown[] = [];
    const loop = await startLoopback('st8', async (query) => {
      seen.push(query);
      return 'connected';
    });
    expect(loop.redirectUri).toBe(`http://127.0.0.1:${loop.port}/callback`);
    const base = `http://127.0.0.1:${loop.port}`;
    expect((await fetch(`${base}/favicon.ico`)).status).toBe(404);
    expect((await fetch(`${base}/callback?code=x&state=wrong`)).status).toBe(404);
    expect(seen).toEqual([]);
    const ok = await fetch(`${base}/callback?code=c0de&state=st8`);
    expect(ok.status).toBe(200);
    expect(ok.headers.get('content-security-policy')).toContain("default-src 'none'");
    expect(await ok.text()).toBe(CALLBACK_PAGES.connected);
    expect(CALLBACK_PAGES.connected).toContain('Gmail is connected to Portato');
    expect(CALLBACK_PAGES.connected).toContain('You can close this tab.');
    expect(CALLBACK_PAGES.connected).not.toContain('<script');
    expect(seen).toEqual([{ kind: 'code', code: 'c0de' }]);
    await expect(fetch(`${base}/callback?code=again&state=st8`)).rejects.toThrow();
  });

  it('shows the error page when the sign-in fails', async () => {
    const loop = await startLoopback('s', async () => 'failed');
    const res = await fetch(`http://127.0.0.1:${loop.port}/callback?error=access_denied&state=s`);
    expect(await res.text()).toBe(CALLBACK_PAGES.failed);
    loop.close();
  });
});
