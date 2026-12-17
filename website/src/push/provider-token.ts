/** The ES256 token that proves to APNs who sends (a JWT signed with the `.p8` key). */

import { base64url } from './address';

export interface ApnsSigner {
  /** The text of the `.p8` file: a PKCS#8 key as PEM. */
  p8: string;
  keyId: string;
  teamId: string;
}

/** Apple takes a token for an hour, and no new one within 20 minutes. */
const TOKEN_LIFE_MS = 45 * 60 * 1000;

const PEM_BEGIN = '-----BEGIN PRIVATE KEY-----';
const PEM_END = '-----END PRIVATE KEY-----';

function derOf(p8: string): Uint8Array<ArrayBuffer> {
  // A secret that was set from one line can hold its line ends as `\` and `n`.
  const text = p8.replaceAll('\\n', '\n');
  const from = text.indexOf(PEM_BEGIN);
  const to = text.indexOf(PEM_END);
  return Uint8Array.fromBase64(from < 0 || to < from ? text : text.slice(from + PEM_BEGIN.length, to));
}

async function sign({ p8, keyId, teamId }: ApnsSigner, now: number): Promise<string> {
  const algorithm = { name: 'ECDSA', namedCurve: 'P-256' };
  const key = await crypto.subtle.importKey('pkcs8', derOf(p8), algorithm, false, ['sign']);
  const encoder = new TextEncoder();
  const part = (value: object) => base64url(encoder.encode(JSON.stringify(value)));
  const head = part({ alg: 'ES256', kid: keyId });
  const claims = part({ iss: teamId, iat: Math.floor(now / 1000) });
  const input = `${head}.${claims}`;
  const signature = await crypto.subtle.sign({ name: 'ECDSA', hash: 'SHA-256' }, key, encoder.encode(input));
  return `${input}.${base64url(new Uint8Array(signature))}`;
}

/** Keeps the token of each key, so that one isolate signs once in 45 minutes. */
export class ProviderTokens {
  readonly #kept = new Map<string, { text: string; signedAt: number }>();

  /** Rejects when the key text is not a P-256 key in PKCS#8. */
  async get(signer: ApnsSigner, now: number): Promise<string> {
    const kept = this.#kept.get(signer.keyId);
    if (kept !== undefined && now - kept.signedAt < TOKEN_LIFE_MS) return kept.text;
    const text = await sign(signer, now);
    this.#kept.set(signer.keyId, { text, signedAt: now });
    return text;
  }

  /** APNs refused `text`. Another call can have replaced it by now, and the new one stays. */
  drop(signer: ApnsSigner, text: string): void {
    if (this.#kept.get(signer.keyId)?.text === text) this.#kept.delete(signer.keyId);
  }
}
