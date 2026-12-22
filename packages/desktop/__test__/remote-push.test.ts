import { createDecipheriv, randomBytes } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';

import type { Notice } from '@mlx-node/dashboard';
import { describe, expect, it } from 'vite-plus/test';

import {
  createPushSender,
  parsePushRegistration,
  PUSH_CALL_LIMIT_MS,
  PUSH_ENDPOINT,
  PUSH_QUIT_LIMIT_MS,
  PUSH_RETRY_MS,
  type DevicePush,
  type OwnedPushSender,
} from '../src/remote/push.js';

interface PushVector {
  key: string;
  nonce: string;
  hostId: string;
  words: {
    id: string;
    subject: string;
    kind: Notice['kind'];
    mode: Notice['mode'];
    needsPerson: boolean;
    title: string;
    body: string;
    host: string;
    at: number;
  };
  plainBytes: number;
  sealed: string;
  tag: string;
}

const VECTOR = JSON.parse(
  readFileSync(join(import.meta.dirname, '../../../fixtures/push/vector.json'), 'utf8'),
) as PushVector;

const HOST_ID = VECTOR.hostId;
const PHONE = 'phone-1';
const TABLET = 'tablet-1';

function newRegistration(deviceId: string): DevicePush {
  return {
    deviceId,
    address: `p1.${randomBytes(120).toString('base64url')}`,
    key: randomBytes(32).toString('base64url'),
    needsPerson: true,
    finished: true,
    tells: 'words',
  };
}

function notice(id: string, over: Partial<Notice> = {}): Notice {
  return {
    id,
    subject: `conversation of ${id}`,
    kind: 'permission',
    needsPerson: true,
    mode: 'work',
    title: 'Fix the menu',
    body: 'Wants to run a command.',
    at: 1_797_480_000_000,
    tookMs: null,
    fromPeer: false,
    ...over,
  };
}

const ended = (id: string, over: Partial<Notice> = {}): Notice =>
  notice(id, { kind: 'done', needsPerson: false, body: 'Finished.', tookMs: 30_000, ...over });

/** A reminder of Personal. */
const told = (id: string, over: Partial<Notice> = {}): Notice =>
  notice(id, {
    subject: `tell:${id}`,
    kind: 'tell',
    mode: null,
    title: 'Reminder',
    body: 'Call the dentist',
    fixed: 'A reminder is due',
    ...over,
  });

interface Sent {
  url: string;
  init: RequestInit;
  body: { v: number; address: string; op: string; urgent: boolean; tag: string; sealed: string };
  answer: (status: number) => Promise<void>;
  fail: () => Promise<void>;
}

/** Runs what is ready: every step of the sender but its waits is a microtask. */
const settle = (): Promise<void> => new Promise((resolve) => setImmediate(resolve));

function openSealed(push: DevicePush, sealed: string): { words: Record<string, unknown>; bytes: number } {
  const raw = Buffer.from(sealed, 'base64url');
  const opener = createDecipheriv('aes-256-gcm', Buffer.from(push.key, 'base64url'), raw.subarray(0, 12));
  opener.setAAD(Buffer.from(`portato-push-1:${HOST_ID}`));
  opener.setAuthTag(raw.subarray(-16));
  const plain = Buffer.concat([opener.update(raw.subarray(12, -16)), opener.final()]);
  return { words: JSON.parse(plain.toString('utf8')) as Record<string, unknown>, bytes: plain.length };
}

function harness(opts: { registrations?: DevicePush[]; hostName?: string; nonce?: () => Buffer } = {}) {
  const registrations = opts.registrations ?? [newRegistration(PHONE), newRegistration(TABLET)];
  const sent: Sent[] = [];
  const reports: string[] = [];
  const cleared: Array<{ deviceId: string; address: string }> = [];
  const timers: Array<{ at: number; fn: () => void }> = [];
  let clock = 0;
  let sharing = true;
  const sender: OwnedPushSender = createPushSender({
    listDevicePushes: () => registrations,
    clearDevicePush: async (deviceId, address) => {
      cleared.push({ deviceId, address });
      const at = registrations.findIndex((entry) => entry.deviceId === deviceId && entry.address === address);
      if (at !== -1) registrations.splice(at, 1);
    },
    isSharing: () => sharing,
    hostId: () => HOST_ID,
    hostName: () => opts.hostName ?? 'Studio',
    fetch: ((url: string, init: RequestInit) =>
      new Promise<Response>((resolve, reject) => {
        init.signal?.addEventListener('abort', () => reject(new Error('aborted')));
        sent.push({
          url,
          init,
          body: JSON.parse(init.body as string) as Sent['body'],
          answer: (status) => {
            resolve(new Response('{"ok":true}', { status }));
            return settle();
          },
          fail: () => {
            reject(new TypeError('fetch failed'));
            return settle();
          },
        });
      })) as typeof fetch,
    delay: (fn, ms) => {
      const timer = { at: clock + ms, fn };
      timers.push(timer);
      return () => {
        const at = timers.indexOf(timer);
        if (at !== -1) timers.splice(at, 1);
      };
    },
    report: (line) => reports.push(line),
    ...(opts.nonce !== undefined ? { nonce: opts.nonce } : {}),
  });
  return {
    sender,
    registrations,
    sent,
    reports,
    cleared,
    timers,
    setSharing: (next: boolean) => {
      sharing = next;
    },
    advance: async (ms: number): Promise<void> => {
      const end = clock + ms;
      for (;;) {
        const next = timers.filter((timer) => timer.at <= end).sort((a, b) => a.at - b.at)[0];
        if (next === undefined) break;
        clock = next.at;
        timers.splice(timers.indexOf(next), 1);
        next.fn();
        await settle();
      }
      clock = end;
    },
    /** What each push says to its phone, in the order they left. */
    told: () =>
      sent.map(({ body }) => {
        const push = registrations.find((entry) => entry.address === body.address);
        if (push === undefined) return `${body.op} to an ended address`;
        const { words } = openSealed(push, body.sealed);
        return `${push.deviceId} ${String(words.op)} ${String(words.id)}`;
      }),
  };
}

describe('the words of a push', () => {
  it('seals the example of the fixture byte for byte and sends exactly the fields of the service', async () => {
    const { id, subject, kind, mode, needsPerson, title, body, host, at } = VECTOR.words;
    const phone = { ...newRegistration(PHONE), key: VECTOR.key };
    const h = harness({
      registrations: [phone],
      hostName: host,
      nonce: () => Buffer.from(VECTOR.nonce, 'base64url'),
    });
    h.sender.send(PHONE, notice(id, { subject, kind, mode, needsPerson, title, body, at }));

    expect(h.sent).toHaveLength(1);
    expect(h.sent[0]!.url).toBe(PUSH_ENDPOINT);
    expect(h.sent[0]!.init).toMatchObject({ method: 'POST', headers: { 'content-type': 'application/json' } });
    expect(h.sent[0]!.body).toEqual({
      v: 1,
      address: phone.address,
      op: 'show',
      urgent: true,
      tag: VECTOR.tag,
      sealed: VECTOR.sealed,
    });
    expect(openSealed(phone, VECTOR.sealed)).toEqual({ words: VECTOR.words, bytes: VECTOR.plainBytes });
  });

  it('never uses a nonce twice, a further try included', async () => {
    const h = harness();
    h.sender.send(PHONE, notice('a'));
    await h.sent[0]!.answer(503);
    await h.advance(2_000);
    h.sender.send(TABLET, notice('a'));
    expect(new Set(h.sent.map(({ body }) => body.sealed.slice(0, 16))).size).toBe(3);
  });

  it('tells an end as not urgent, and a clear with the five fields it has', async () => {
    const h = harness();
    h.sender.send(PHONE, ended('end'));
    expect(h.sent[0]!.body.urgent).toBe(false);
    await h.sent[0]!.answer(200);
    h.sender.send(PHONE, notice('ask', { subject: 'S' }));
    await h.sent[1]!.answer(200);
    h.sender.withdraw(PHONE, { id: 'ask', subject: 'S' });
    expect(h.sent[2]!.body).toMatchObject({ op: 'clear', urgent: false, tag: h.sent[1]!.body.tag });
    expect(openSealed(h.registrations[0]!, h.sent[2]!.body.sealed)).toEqual({
      words: { v: 1, op: 'clear', id: 'ask', subject: 'S', host: 'Studio' },
      bytes: 1024,
    });
  });

  it('cuts a title that does not fit between two characters, and keeps every other word', async () => {
    const h = harness();
    const [phone] = h.registrations;
    // One more byte in the body moves the cut through each place of the four-byte character.
    for (const extra of ['', 'x', 'xx', 'xxx', 'xxxx']) {
      const body = `Wants to run a command.${extra}`;
      h.sender.send(PHONE, notice(`long${extra}`, { title: '🍰'.repeat(600), body }));
      const call = h.sent.at(-1)!;
      const { words, bytes } = openSealed(phone!, call.body.sealed);
      expect(bytes).toBe(2048);
      expect(words).toMatchObject({ body, host: 'Studio', subject: `conversation of long${extra}` });
      const title = words.title as string;
      expect(title.isWellFormed()).toBe(true);
      expect(title).toBe('🍰'.repeat(title.length / 2));
      // The next one would not fit.
      const full = Buffer.byteLength(JSON.stringify(words));
      expect(full).toBeLessThanOrEqual(2048);
      expect(full + 4).toBeGreaterThan(2048);
      await call.answer(200);
    }
  });

  it('counts a title as JSON writes it, and drops a push whose other words do not fit', async () => {
    const h = harness();
    h.sender.send(PHONE, notice('quotes', { title: '"\n'.repeat(700) }));
    expect(openSealed(h.registrations[0]!, h.sent[0]!.body.sealed).bytes).toBe(2048);
    await h.sent[0]!.answer(200);
    h.sender.send(PHONE, notice('body', { body: 'b'.repeat(3000) }));
    await settle();
    expect(h.sent).toHaveLength(1);
    expect(h.reports).toEqual(['The words of a push are too long.']);
  });
});

describe('the order and the tries', () => {
  it('sends the pushes of one phone one after the other, and holds no other phone back', async () => {
    const h = harness();
    h.sender.send(PHONE, notice('a'));
    h.sender.send(PHONE, ended('b'));
    h.sender.send(PHONE, notice('c'));
    h.sender.send(TABLET, notice('a'));
    expect(h.told()).toEqual(['phone-1 show a', 'tablet-1 show a']);
    await h.sent[0]!.answer(503);
    expect(h.sent).toHaveLength(2);
    await h.advance(2_000);
    await h.sent[2]!.answer(200);
    await h.sent[3]!.answer(200);
    expect(h.told().slice(2)).toEqual(['phone-1 show a', 'phone-1 show b', 'phone-1 show c']);
  });

  it('tries again after 2 s and after 10 s more, for 502, 503 and no answer, and then goes on', async () => {
    expect(PUSH_RETRY_MS).toEqual([2_000, 10_000]);
    const outcomes: Array<(call: Sent) => Promise<void>> = [
      (call) => call.answer(502),
      (call) => call.answer(503),
      (call) => call.fail(),
    ];
    for (const outcome of outcomes) {
      const h = harness();
      h.sender.send(PHONE, notice('a'));
      h.sender.send(PHONE, notice('b'));
      await outcome(h.sent[0]!);
      await h.advance(1_999);
      expect(h.sent).toHaveLength(1);
      await h.advance(1);
      expect(h.sent).toHaveLength(2);
      await outcome(h.sent[1]!);
      await h.advance(9_999);
      expect(h.sent).toHaveLength(2);
      await h.advance(1);
      expect(h.told()).toEqual(['phone-1 show a', 'phone-1 show a', 'phone-1 show a']);
      expect(h.reports).toEqual([]);
      await outcome(h.sent[2]!);
      expect(h.reports).toHaveLength(1);
      expect(h.told().at(-1)).toBe('phone-1 show b');
      await h.sent[3]!.answer(200);
      await h.advance(60_000);
      expect(h.sent).toHaveLength(4);
      expect(h.timers).toEqual([]);
    }
  });

  it('drops a push that the service refuses, and one that it sends elsewhere', async () => {
    for (const status of [400, 429, 404, 307]) {
      const h = harness();
      h.sender.send(PHONE, notice('a'));
      expect(h.sent[0]!.init.redirect).toBe('manual');
      await h.sent[0]!.answer(status);
      await h.advance(60_000);
      expect(h.sent).toHaveLength(1);
      expect(h.registrations).toHaveLength(2);
      expect(h.reports).toEqual([`The push service answered ${String(status)}.`]);
    }
  });

  it('gives a call that gets no answer 10 s, and an answered call leaves no timer', async () => {
    expect(PUSH_CALL_LIMIT_MS).toBe(10_000);
    const h = harness();
    h.sender.send(PHONE, notice('a'));
    await h.advance(9_999);
    expect(h.sent[0]!.init.signal?.aborted).toBe(false);
    await h.advance(1);
    expect(h.sent[0]!.init.signal?.aborted).toBe(true);
    await h.advance(2_000);
    expect(h.sent).toHaveLength(2);
    await h.sent[1]!.answer(200);
    expect(h.timers).toEqual([]);
  });

  it('does not send the same notice to the same phone twice', async () => {
    const h = harness();
    const ask = notice('a');
    h.sender.send(PHONE, ask);
    h.sender.send(PHONE, ask);
    await h.sent[0]!.answer(200);
    h.sender.send(PHONE, { ...ask });
    h.sender.send(TABLET, ask);
    expect(h.told()).toEqual(['phone-1 show a', 'tablet-1 show a']);
    h.sender.withdraw(PHONE, ask);
    await h.sent[2]!.answer(200);
    h.sender.send(PHONE, ask);
    expect(h.sent).toHaveLength(3);
  });
});

describe('a phone that ended', () => {
  it('ends the registration on 410 and drops what waits for that phone only', async () => {
    const h = harness();
    const { address } = h.registrations[0]!;
    h.sender.send(PHONE, notice('a'));
    h.sender.send(PHONE, notice('b'));
    h.sender.send(TABLET, notice('a'));
    await h.sent[0]!.answer(410);
    await h.sent[1]!.answer(200);
    await h.advance(60_000);
    expect(h.cleared).toEqual([{ deviceId: PHONE, address }]);
    expect(h.sent).toHaveLength(2);
    expect(h.sender.targets()).toEqual([{ deviceId: TABLET, needsPerson: true, finished: true, tells: 'words' }]);
    h.sender.send(PHONE, notice('c'));
    expect(h.sent).toHaveLength(2);
  });

  it('names the address the service refused, not the newer one the phone sent meanwhile', async () => {
    const h = harness();
    const { address } = h.registrations[0]!;
    h.sender.send(PHONE, notice('a'));
    h.sender.send(PHONE, notice('b'));
    h.registrations[0] = newRegistration(PHONE);
    await h.sent[0]!.answer(410);
    expect(h.cleared).toEqual([{ deviceId: PHONE, address }]);
    expect(h.sent[1]!.body.address).toBe(h.registrations[0].address);
  });

  it('sends nothing more to a phone revoked while a push waits for its turn or for its next try', async () => {
    const h = harness();
    h.sender.send(PHONE, notice('a'));
    h.sender.send(PHONE, notice('b'));
    await h.sent[0]!.answer(503);
    h.registrations.splice(0, 1);
    await h.advance(60_000);
    expect(h.sent).toHaveLength(1);
    h.sender.withdraw(PHONE, notice('a'));
    await settle();
    expect(h.sent).toHaveLength(1);
  });

  it('keeps the phone of an app from before Personal apart from one with the messages off', () => {
    const { tells: _tells, ...old } = newRegistration(PHONE);
    const h = harness({ registrations: [old, { ...newRegistration(TABLET), tells: 'off' }] });
    expect(h.sender.targets().map(({ tells }) => tells)).toEqual([undefined, 'off']);
  });

  it('has no phone while sharing is off, and drops what waited', async () => {
    const h = harness({ registrations: [{ ...newRegistration(PHONE), finished: false, tells: 'off' }] });
    expect(h.sender.targets()).toEqual([{ deviceId: PHONE, needsPerson: true, finished: false, tells: 'off' }]);
    h.sender.send(PHONE, notice('a'));
    h.sender.send(PHONE, notice('b'));
    h.setSharing(false);
    expect(h.sender.targets()).toEqual([]);
    await h.sent[0]!.answer(200);
    h.sender.send(PHONE, notice('c'));
    h.sender.withdraw(PHONE, notice('a'));
    await h.advance(60_000);
    expect(h.sent).toHaveLength(1);
  });

  it('takes each try to the registration of that moment', async () => {
    const h = harness();
    h.sender.send(PHONE, notice('a'));
    await h.sent[0]!.answer(503);
    h.registrations[0] = newRegistration(PHONE);
    await h.advance(2_000);
    expect(h.told()).toEqual(['show to an ended address', 'phone-1 show a']);
  });

  it('sends no notice whose switch went off while it waited, and still takes back what left', async () => {
    const h = harness();
    h.sender.send(PHONE, notice('a'));
    h.sender.send(PHONE, notice('b'));
    h.sender.send(PHONE, ended('c'));
    h.registrations[0] = { ...h.registrations[0]!, needsPerson: false };
    await h.sent[0]!.answer(200);
    expect(h.told()).toEqual(['phone-1 show a', 'phone-1 show c']);
    h.registrations[0] = { ...h.registrations[0]!, finished: false };
    await h.sent[1]!.answer(503);
    h.sender.withdraw(PHONE, notice('a'));
    await h.advance(2_000);
    expect(h.told()).toEqual(['phone-1 show a', 'phone-1 show c', 'phone-1 clear a']);
  });
});

describe('a message of Personal', () => {
  const wordsOf = (h: ReturnType<typeof harness>, at: number) =>
    openSealed(h.registrations[0]!, h.sent[at]!.body.sealed).words;

  it('goes sealed with its words, and with fixed ones to a phone that asked for those', async () => {
    const h = harness();
    h.sender.send(PHONE, told('m1'));
    expect(wordsOf(h, 0)).toEqual({
      v: 1,
      op: 'show',
      id: 'm1',
      subject: 'tell:m1',
      kind: 'tell',
      mode: null,
      needsPerson: true,
      title: 'Reminder',
      body: 'Call the dentist',
      host: 'Studio',
      at: 1_797_480_000_000,
    });
    expect(h.sent[0]!.body.urgent).toBe(true);
    await h.sent[0]!.answer(200);

    h.registrations[0] = { ...h.registrations[0]!, tells: 'fixed' };
    h.sender.send(PHONE, told('m2', { title: 'Lab results', needsPerson: false, fixed: 'Something for you' }));
    expect(wordsOf(h, 1)).toMatchObject({ title: 'Personal', body: 'Something for you', kind: 'tell' });
    expect(h.sent[1]!.body.urgent).toBe(false);
    await h.sent[1]!.answer(200);

    // The setting is for the words of Personal alone.
    h.sender.send(PHONE, notice('ask'));
    expect(wordsOf(h, 2)).toMatchObject({ title: 'Fix the menu', body: 'Wants to run a command.' });
  });

  it('asks its own switch at each try, and none of the other two', async () => {
    const h = harness();
    h.registrations[0] = { ...h.registrations[0]!, needsPerson: false, finished: false };
    h.sender.send(PHONE, told('m1'));
    await h.sent[0]!.answer(503);
    h.registrations[0] = { ...h.registrations[0]!, needsPerson: true, finished: true, tells: 'off' };
    await h.advance(2_000);
    expect(h.sent).toHaveLength(1);
  });

  it('is taken back once it is over, also when it needs nobody', async () => {
    const h = harness();
    h.sender.send(PHONE, told('m1', { needsPerson: false }));
    await h.sent[0]!.answer(200);
    h.sender.withdraw(PHONE, { id: 'm1', subject: 'tell:m1' });
    expect(h.told()).toEqual(['phone-1 show m1', 'phone-1 clear m1']);
  });
});

describe('a notice that is over', () => {
  it('does not send a notice withdrawn or replaced before it left', async () => {
    const h = harness();
    h.sender.send(PHONE, notice('first'));
    h.sender.send(PHONE, notice('gone', { subject: 'S' }));
    h.sender.withdraw(PHONE, { id: 'gone', subject: 'S' });
    h.sender.send(PHONE, notice('old', { subject: 'T' }));
    h.sender.send(PHONE, notice('new', { subject: 'T' }));
    await h.sent[0]!.answer(200);
    await h.sent[1]!.answer(200);
    expect(h.told()).toEqual(['phone-1 show first', 'phone-1 show new']);
  });

  it('takes back a request that left, and never an end', async () => {
    const h = harness();
    h.sender.send(PHONE, notice('ask', { subject: 'S' }));
    await h.sent[0]!.answer(200);
    h.sender.withdraw(PHONE, { id: 'ask', subject: 'S' });
    await h.sent[1]!.answer(200);
    h.sender.withdraw(PHONE, { id: 'ask', subject: 'S' });
    await settle();
    h.sender.send(PHONE, ended('end', { subject: 'S' }));
    await h.sent[2]!.answer(200);
    h.sender.withdraw(PHONE, { id: 'end', subject: 'S' });
    h.sender.withdraw(PHONE, { id: 'never sent', subject: 'U' });
    await settle();
    expect(h.told()).toEqual(['phone-1 show ask', 'phone-1 clear ask', 'phone-1 show end']);
  });

  it('takes back a request that is on its way once it arrived, and after no other push', async () => {
    const h = harness();
    h.sender.send(PHONE, notice('ask', { subject: 'S' }));
    h.sender.withdraw(PHONE, { id: 'ask', subject: 'S' });
    expect(h.sent).toHaveLength(1);
    await h.sent[0]!.answer(200);
    expect(h.told()).toEqual(['phone-1 show ask', 'phone-1 clear ask']);
  });

  it('stops the tries of a withdrawn request, and takes it back only when it may have arrived', async () => {
    const cases: Array<{ first: (call: Sent) => Promise<void>; after: string[] }> = [
      { first: (call) => call.answer(503), after: [] },
      { first: (call) => call.answer(502), after: ['phone-1 clear ask'] },
      { first: (call) => call.fail(), after: ['phone-1 clear ask'] },
    ];
    for (const { first, after } of cases) {
      for (const when of ['on its way', 'between two tries'] as const) {
        const h = harness();
        h.sender.send(PHONE, notice('ask', { subject: 'S' }));
        if (when === 'between two tries') await first(h.sent[0]!);
        h.sender.withdraw(PHONE, { id: 'ask', subject: 'S' });
        if (when === 'on its way') await first(h.sent[0]!);
        await settle();
        expect([when, h.told().slice(1)]).toEqual([when, after]);
        expect(h.reports).toEqual([]);
      }
    }
  });

  it('tries a clear again like any push', async () => {
    const h = harness();
    h.sender.send(PHONE, notice('ask', { subject: 'S' }));
    await h.sent[0]!.answer(200);
    h.sender.withdraw(PHONE, { id: 'ask', subject: 'S' });
    await h.sent[1]!.fail();
    await h.advance(2_000);
    await h.sent[2]!.answer(200);
    expect(h.told().slice(1)).toEqual(['phone-1 clear ask', 'phone-1 clear ask']);
  });

  it('leaves the later notice of a subject when the earlier one is withdrawn', async () => {
    const h = harness();
    h.sender.send(PHONE, notice('old', { subject: 'S' }));
    await h.sent[0]!.answer(200);
    h.sender.send(PHONE, notice('new', { subject: 'S' }));
    h.sender.withdraw(PHONE, { id: 'old', subject: 'S' });
    await h.sent[1]!.answer(200);
    h.sender.withdraw(PHONE, { id: 'old', subject: 'S' });
    await settle();
    expect(h.told()).toEqual(['phone-1 show old', 'phone-1 show new']);
  });

  it('takes the earlier request off the phone when the later notice never left', async () => {
    const h = harness();
    h.sender.send(PHONE, notice('old', { subject: 'S' }));
    await h.sent[0]!.answer(200);
    h.sender.send(PHONE, notice('other'));
    h.sender.send(PHONE, ended('new', { subject: 'S' }));
    h.sender.withdraw(PHONE, { id: 'new', subject: 'S' });
    await h.sent[1]!.answer(200);
    expect(h.told()).toEqual(['phone-1 show old', 'phone-1 show other', 'phone-1 clear old']);
  });

  it('sends no clear to a phone that has a new key: it could not find the old notification', async () => {
    const h = harness();
    h.sender.send(PHONE, notice('ask', { subject: 'S' }));
    await h.sent[0]!.answer(200);
    h.registrations[0] = newRegistration(PHONE);
    h.sender.withdraw(PHONE, { id: 'ask', subject: 'S' });
    await settle();
    expect(h.sent).toHaveLength(1);
  });
});

describe('the end of the sender', () => {
  it('drops what waits and every further try, and takes nothing new', async () => {
    const h = harness();
    h.sender.send(PHONE, notice('a'));
    h.sender.send(PHONE, notice('b'));
    h.sender.send(TABLET, notice('a'));
    await h.sent[1]!.answer(503);
    const over = h.sender.dispose();
    h.sender.send(PHONE, notice('c'));
    h.sender.withdraw(PHONE, notice('a'));
    expect(h.sender.targets()).toEqual([]);
    await h.sent[0]!.answer(200);
    await over;
    await h.advance(60_000);
    expect(h.sent).toHaveLength(2);
    expect(h.timers).toEqual([]);
  });

  it('still takes back the requests that ended with the app, also when the host stops sharing then', async () => {
    const h = harness();
    for (const [at, id] of ['a', 'b', 'c'].entries()) {
      h.sender.send(PHONE, notice(id));
      if (id !== 'c') await h.sent[at]!.answer(200);
    }
    // The last one is still on its way.
    for (const id of ['a', 'b', 'c']) h.sender.withdraw(PHONE, notice(id));
    const over = h.sender.dispose();
    h.setSharing(false);
    for (const at of [2, 3, 4, 5]) await h.sent[at]!.answer(at === 3 ? 503 : 200);
    await over;
    const tagOf = (at: number): string => h.sent[at]!.body.tag;
    expect(h.sent.slice(3).map(({ body }) => [body.op, body.tag])).toEqual([
      ['clear', tagOf(0)],
      ['clear', tagOf(1)],
      ['clear', tagOf(2)],
    ]);
    expect(h.timers).toEqual([]);
  });

  it('does not wait longer than its limit', async () => {
    const h = harness();
    for (const [at, id] of ['a', 'b'].entries()) {
      h.sender.send(PHONE, notice(id));
      await h.sent[at]!.answer(200);
    }
    for (const id of ['a', 'b']) h.sender.withdraw(PHONE, notice(id));
    let isOver = false;
    const over = h.sender.dispose().then(() => (isOver = true));
    await h.advance(PUSH_QUIT_LIMIT_MS - 1);
    expect(isOver).toBe(false);
    await h.advance(1);
    await over;
    expect(h.sent[2]!.init.signal?.aborted).toBe(true);
    expect(h.sent).toHaveLength(3);
    expect(h.timers).toEqual([]);
  });

  it('puts no address, key or word of a notice in a report', async () => {
    const h = harness();
    const { address, key } = h.registrations[0]!;
    h.sender.send(PHONE, notice('a', { title: 'Secret title' }));
    await h.sent[0]!.answer(429);
    h.sender.send(PHONE, notice('b', { title: 'Secret title', body: 'b'.repeat(3000) }));
    h.sender.send(PHONE, notice('c', { title: 'Secret title' }));
    await settle();
    for (const wait of [...PUSH_RETRY_MS, 0]) {
      await h.sent.at(-1)!.fail();
      await h.advance(wait);
    }
    expect(h.reports).toHaveLength(3);
    for (const line of h.reports) {
      for (const secret of [address, key, 'Secret', 'bbb']) expect(line).not.toContain(secret);
    }
  });
});

describe('parsePushRegistration', () => {
  it('takes the five fields of an app from before Personal, and keeps that apart from off', () => {
    const { deviceId: _left, tells: _tells, ...registration } = newRegistration(PHONE);
    expect(parsePushRegistration({ v: 1, ...registration })).toStrictEqual(registration);
  });

  it('takes exactly the six fields, with an address of the service and a key of 32 bytes', () => {
    const { deviceId: _left, ...registration } = newRegistration(PHONE);
    const good = { v: 1, ...registration };
    for (const tells of ['words', 'fixed', 'off'] as const) {
      expect(parsePushRegistration({ ...good, tells })).toEqual({ ...registration, tells });
    }
    const longest = `p1.${'A'.repeat(1024)}`;
    expect(parsePushRegistration({ ...good, address: longest })?.address).toBe(longest);
    const { finished: _finished, ...short } = good;
    const bad: unknown[] = [
      null,
      [good],
      'p1.',
      short,
      { ...good, extra: 1 },
      { ...good, v: 2 },
      { ...good, needsPerson: 1 },
      { ...good, finished: 'true' },
      { ...good, tells: true },
      { ...good, tells: 'all' },
      { ...good, tells: null },
      { ...good, address: 'p1.' },
      { ...good, address: 'p2.abc' },
      { ...good, address: 'p1.ab+c' },
      { ...good, address: 'p1.ab.c' },
      { ...good, address: 'p1.abc=' },
      { ...good, address: `${longest}A` },
      { ...good, address: 7 },
      { ...good, key: good.key.slice(1) },
      { ...good, key: `${good.key}A` },
      { ...good, key: `${good.key.slice(1)}=` },
      { ...good, key: randomBytes(32).toString('hex') },
    ];
    for (const value of bad) expect(parsePushRegistration(value), JSON.stringify(value)).toBeNull();
  });
});
