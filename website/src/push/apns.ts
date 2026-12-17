/** One push to APNs: what it says, how it goes, and what the answer means. */

import type { PushAddress, PushEnvironment } from './address';
import type { SendBody } from './body';
import type { ApnsSigner, ProviderTokens } from './provider-token';

export const APNS_TIMEOUT_MS = 8000;

const TOPIC = 'ai.mlxnode.ios';

const HOSTS: Record<PushEnvironment, string> = {
  production: 'https://api.push.apple.com',
  sandbox: 'https://api.sandbox.push.apple.com',
};

interface Look {
  body: string;
  level: 'time-sensitive' | 'active' | 'passive';
  sound: boolean;
  hours: number;
}

const REQUEST: Look = { body: 'Your computer needs you.', level: 'time-sensitive', sound: true, hours: 12 };
const END: Look = { body: 'Your computer has something for you.', level: 'active', sound: false, hours: 24 };
const CLEAR: Look = { body: 'This no longer waits for you.', level: 'passive', sound: false, hours: 1 };

function lookOf({ op, urgent }: SendBody): Look {
  if (op === 'clear') return CLEAR;
  return urgent ? REQUEST : END;
}

export function apnsPayload(push: SendBody): string {
  const look = lookOf(push);
  return JSON.stringify({
    aps: {
      alert: { title: 'Portato', body: look.body },
      'interruption-level': look.level,
      'mutable-content': 1,
      ...(look.sound ? { sound: 'default' } : {}),
      ...(push.op === 'clear' ? { 'content-available': 1 } : {}),
    },
    p: push.sealed,
  });
}

export function apnsHeaders(push: SendBody, providerToken: string, now: number): Record<string, string> {
  return {
    authorization: `bearer ${providerToken}`,
    'apns-topic': TOPIC,
    'apns-push-type': 'alert',
    'apns-priority': '10',
    'apns-expiration': String(Math.floor(now / 1000) + lookOf(push).hours * 3600),
    'apns-collapse-id': push.tag,
    'content-type': 'application/json',
  };
}

export type ApnsResult = 'sent' | 'gone' | 'too_many' | 'failed' | 'bad_key';

/** The phone's token is no longer good for this app. */
const GONE: readonly string[] = ['Unregistered', 'BadDeviceToken', 'DeviceTokenNotForTopic', 'ExpiredToken'];
const STALE: readonly string[] = ['ExpiredProviderToken', 'InvalidProviderToken'];

async function reasonOf(response: Response): Promise<string> {
  try {
    const { reason } = (await response.json()) as { reason?: unknown };
    return typeof reason === 'string' ? reason : '';
  } catch {
    return '';
  }
}

function resultOf(status: number, reason: string): ApnsResult {
  if (status === 410 || GONE.includes(reason)) return 'gone';
  if (reason === 'TooManyRequests') return 'too_many';
  console.error(`push: APNs answered ${status} ${reason.slice(0, 40)}`);
  return 'failed';
}

export interface ApnsDeps {
  fetch(url: string, init: RequestInit): Promise<Response>;
  now(): number;
  tokens: ProviderTokens;
}

export async function sendToApns(
  deps: ApnsDeps,
  signer: ApnsSigner,
  { token, environment }: PushAddress,
  push: SendBody,
): Promise<ApnsResult> {
  const body = apnsPayload(push);
  const signal = AbortSignal.timeout(APNS_TIMEOUT_MS);
  for (let again = true; ; again = false) {
    const now = deps.now();
    let providerToken: string;
    try {
      providerToken = await deps.tokens.get(signer, now);
    } catch {
      return 'bad_key';
    }
    let response: Response;
    try {
      response = await deps.fetch(`${HOSTS[environment]}/3/device/${token}`, {
        method: 'POST',
        headers: apnsHeaders(push, providerToken, now),
        body,
        signal,
        // Not 'error': a Worker's fetch rejects it.
        redirect: 'manual',
      });
    } catch (error) {
      // Only the name: the message can hold the URL, and the URL holds the phone's token.
      console.error(`push: no answer from APNs (${error instanceof Error ? error.name : 'unknown'})`);
      return 'failed';
    }
    if (response.status === 200) return 'sent';
    const reason = await reasonOf(response);
    if (!again || response.status !== 403 || !STALE.includes(reason)) return resultOf(response.status, reason);
    deps.tokens.drop(signer, providerToken);
  }
}
