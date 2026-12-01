/**
 * The pictures of messages sent in this app run, kept by the host: one limit across chats, ended turns read back from
 * disk oldest first (a running turn's never), dropped on rewind and close. Then the same through the Chat service on
 * the fake agent, the disk read back included.
 */

import { describe, expect, it } from 'vite-plus/test';

import type { TranscriptEntry } from '../src/agent-sessions/types.js';
import { type AttachmentInput, sentViews } from '../src/chat/attachment-rule.js';
import { LivePictures } from '../src/chat/live-pictures.js';
import type { ChatService } from '../src/chat/service.js';
import type { ConversationEvent } from '../src/chat/types.js';
import { applyConversationEvent, type ConversationState } from '../ui/src/lib/chat-store.js';
import { endpointModel, fakeService, until } from './helpers/chat-fake.js';

const png = (data: string): AttachmentInput => ({ kind: 'image', mediaType: 'image/png', data });

/** A disk lookup the test answers by hand. */
function lookups() {
  const asked: string[] = [];
  const answers = new Map<string, (ref: string | null) => void>();
  const diskRef = (_conversation: string, ref: string): Promise<string | null> => {
    asked.push(ref);
    return new Promise((resolve) => answers.set(ref, resolve));
  };
  const settle = async (ref: string, disk: string | null): Promise<void> => {
    answers.get(ref)!(disk);
    await Promise.resolve();
    await Promise.resolve();
  };
  return { asked, diskRef, settle };
}

describe('LivePictures', () => {
  it('a message with pictures gets a live ref; each picture is read by its block, only in its own conversation', () => {
    const live = new LivePictures(async () => null);
    expect(live.add('c1', 't1', [{ kind: 'file', name: 'a.md', text: 'a' }])).toBeNull();
    const ref = live.add('c1', 't1', [
      { kind: 'pdf', name: 'x.pdf', images: ['cGFnZQ=='] },
      png('QUFB'),
      { kind: 'image', mediaType: 'image/jpeg', data: 'QkJC' },
    ])!;
    expect(ref.startsWith('live:')).toBe(true);
    expect(live.get('c1', ref, 0)).toEqual({ mediaType: 'image/png', data: 'QUFB' });
    expect(live.get('c1', ref, 1)).toEqual({ mediaType: 'image/jpeg', data: 'QkJC' });
    expect(live.get('c1', ref, 2)).toBeNull();
    expect(live.get('c2', ref, 0)).toBeNull();
    expect(live.held()).toBe(8);
  });

  // Mutation: move the newest ended turn first, or a running one → red.
  it('past the limit the oldest ended turn moves to disk; a running turn never does', async () => {
    const { asked, diskRef, settle } = lookups();
    const live = new LivePictures(diskRef, 8);
    const s1 = live.add('c1', 't1', [png('AAAA')])!;
    const s2 = live.add('c2', 't2', [png('BBBB')])!;
    live.ended('c1', 't1');
    live.ended('c2', 't2');
    expect(asked).toEqual([]);
    const s3 = live.add('c1', 't3', [png('CCCC')])!;
    expect(asked).toEqual([s1]);
    expect(live.held()).toBe(8);
    // Its bytes answer until the disk ref is known.
    expect(live.get('c1', s1, 0)).toEqual({ mediaType: 'image/png', data: 'AAAA' });
    await settle(s1, 'p0');
    expect(live.get('c1', s1, 0)).toEqual({ disk: 'p0' });
    expect(live.get('c1', s1, 3)).toEqual({ disk: 'p0' });

    const s4 = live.add('c2', 't4', [png('DDDD')])!;
    expect(asked).toEqual([s1, s2]);
    live.add('c1', 't5', [png('EEEE')]);
    expect(asked).toEqual([s1, s2]);
    expect(live.held()).toBe(12);
    live.ended('c1', 't3');
    expect(asked).toEqual([s1, s2, s3]);
    expect(live.held()).toBe(8);
    expect(live.get('c2', s4, 0)).toEqual({ mediaType: 'image/png', data: 'DDDD' });
  });

  it('a message the disk has no sure pair for is dropped once it moves', async () => {
    const { diskRef, settle } = lookups();
    const live = new LivePictures(diskRef, 4);
    const s1 = live.add('c1', 't1', [png('AAAA')])!;
    live.ended('c1', 't1');
    live.add('c1', 't2', [png('BBBB')]);
    await settle(s1, null);
    expect(live.get('c1', s1, 0)).toBeNull();
    const failing = new LivePictures(async () => {
      throw new Error('read failed');
    }, 4);
    const f1 = failing.add('c1', 't1', [png('AAAA')])!;
    failing.ended('c1', 't1');
    failing.add('c1', 't2', [png('BBBB')]);
    await until(() => failing.get('c1', f1, 0) === null, 1_000);
  });

  // Mutation: keep drops another conversation's pictures → red.
  it('keep drops the conversation’s refs no view shows; with none, all of it; clear drops everything', () => {
    const live = new LivePictures(async () => null);
    const a = live.add('c1', 't1', [png('AAAA')])!;
    const b = live.add('c1', 't2', [png('BBBB')])!;
    const c = live.add('c2', 't3', [png('CCCC')])!;
    live.keep('c1', new Set([a]));
    expect([live.get('c1', a, 0), live.get('c1', b, 0), live.get('c2', c, 0)].map((x) => x !== null)).toEqual([
      true,
      false,
      true,
    ]);
    expect(live.held()).toBe(8);
    live.keep('c1');
    expect(live.get('c1', a, 0)).toBeNull();
    expect(live.held()).toBe(4);
    live.clear();
    expect(live.get('c2', c, 0)).toBeNull();
    expect(live.held()).toBe(0);
  });
});

const SEES = { ...endpointModel('qwen3.5-4b', '/models/qwen3.5-4b'), images: true };
const A = Buffer.from('picture A sent first').toString('base64');
const B = Buffer.from('picture B sent second, longer').toString('base64');
const C = Buffer.from('picture C sent third').toString('base64');

type User = Extract<TranscriptEntry, { kind: 'user' }>;

function watch(service: ChatService, id: string) {
  let state: ConversationState | null = null;
  const off = service.watchConversation(id, (event: ConversationEvent) => {
    const next = applyConversationEvent(state, event);
    if (next !== 'resync') state = next;
  });
  const users = (): User[] => (state?.entries ?? []).filter((e): e is User => e.kind === 'user');
  const idle = (sent: number) =>
    until(() => {
      const s = state;
      return s !== null && users().length === sent && s.entries.at(-1)?.kind !== 'user' && s.turn === null;
    }, 8_000);
  const tsAt = (at: number): number => state!.entries[at]!.ts;
  const at = (text: string): number => state!.entries.findIndex((e) => e.kind === 'user' && e.text === text);
  return { users, idle, tsAt, at, off, state: () => state! };
}

describe('the Chat service keeps the pictures it sent', () => {
  // Mutation: push the views without the ref, or number blocks in attachment order → red.
  it('a sent message carries a live ref and numbered views; rewind and delete drop its pictures', async () => {
    const fake = fakeService('chat-basic', { endpointModels: [SEES] });
    try {
      const svc = fake.service;
      const first: AttachmentInput[] = [{ kind: 'file', name: 'n.md', text: 'n\n' }, png(A)];
      const { conversation } = await svc.create({ mode: 'chat', text: 'one', attachments: first });
      const id = conversation.id;
      const w = watch(svc, id);
      await w.idle(1);
      const one = w.users()[0]!;
      expect(one.attachments).toEqual(sentViews(first));
      expect(one.picturesRef?.startsWith('live:')).toBe(true);
      expect(svc.livePicture(id, one.picturesRef!, 0)).toEqual({ mediaType: 'image/png', data: A });
      expect(svc.livePicture('another', one.picturesRef!, 0)).toBeNull();

      await svc.prompt(id, 'two', [png(B), png(C)]);
      await w.idle(2);
      const two = w.users()[1]!;
      expect(svc.livePicture(id, two.picturesRef!, 1)).toEqual({ mediaType: 'image/png', data: C });

      const at = w.at('two');
      const plan = await svc.rewindPlan(id, at, w.tsAt(at));
      await svc.rewind(id, { token: plan.token, mode: 'conversation' });
      await until(() => w.state().rewindEnd !== null && w.users().length === 1, 8_000);
      expect(svc.livePicture(id, two.picturesRef!, 0)).toBeNull();
      expect(svc.livePicture(id, one.picturesRef!, 0)).toEqual({ mediaType: 'image/png', data: A });

      w.off();
      await svc.delete(id);
      expect(svc.livePicture(id, one.picturesRef!, 0)).toBeNull();
    } finally {
      await fake.close();
    }
  }, 30_000);

  // Mutation: drop an ended message past the limit instead of mapping it to its stored prompt → red.
  it('past the limit an ended message is read back from disk by its prompt index, the same picture', async () => {
    const fake = fakeService('chat-basic', {
      endpointModels: [SEES],
      mutate: (scenario) => void (scenario.storePictures = true),
      maxLivePicturesBase64: A.length + B.length - 1,
    });
    try {
      const svc = fake.service;
      const { conversation } = await svc.create({ mode: 'chat', text: 'hello' });
      const id = conversation.id;
      const w = watch(svc, id);
      await w.idle(1);
      await svc.prompt(id, 'first picture', [png(A)]);
      await w.idle(2);
      const ref = w.users()[1]!.picturesRef!;
      expect(svc.livePicture(id, ref, 0)).toEqual({ mediaType: 'image/png', data: A });
      await svc.prompt(id, 'second picture', [png(B)]);
      await until(() => svc.livePicture(id, ref, 0) !== null && 'disk' in svc.livePicture(id, ref, 0)!, 8_000);
      expect(svc.livePicture(id, ref, 0)).toEqual({ disk: 'p1' });
      await w.idle(3);
      expect(fake.reader.promptPictures(id, [{ prompt: 1, block: 0 }])).toEqual({
        ok: true,
        pictures: [{ ok: true, mediaType: 'image/png', data: A }],
      });
      const second = w.users()[2]!.picturesRef!;
      expect(svc.livePicture(id, second, 0)).toEqual({ mediaType: 'image/png', data: B });
      w.off();
    } finally {
      await fake.close();
    }
  }, 30_000);
});
