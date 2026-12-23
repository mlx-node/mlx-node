import { describe, expect, test, vi } from 'vite-plus/test';

import { momentAt } from '../src/personal/zone-time.js';
import { personalParts, type Parts } from './helpers/personal-fakes.js';
import { DAY, HOUR, MINUTE, newJob, newNote, START } from './helpers/personal-store.js';

const at = (text: string): number => momentAt(text.slice(0, 10), text.slice(11), 'Europe/Berlin');

/** The trims of the day, by their moment. */
async function keeping(settings = {}): Promise<{ parts: Parts; trims: number[]; at: (moment: number) => void }> {
  const parts = await personalParts(settings);
  const trims: number[] = [];
  vi.spyOn(parts.store, 'trim').mockImplementation((now, { saidDays }) => {
    trims.push(now);
    return { sessions: [`${saidDays}`] };
  });
  return {
    parts,
    trims,
    at: (moment) => {
      parts.clock.now = moment;
      parts.keeper.step();
    },
  };
}

test('once a day, on the day of the user, what is past its time goes, with its sessions', async () => {
  const { parts, trims, at: step } = await keeping({ learn: false });
  step(START);
  step(at('2026-12-22T23:59'));
  expect(trims).toEqual([START]);
  expect(parts.ended).toBe(1);
  step(at('2026-12-23T00:04'));
  step(at('2026-12-23T00:09'));
  expect(trims).toEqual([START, at('2026-12-23T00:04')]);
  expect(parts.ended).toBe(2);
  // With Learn off, what the user said is kept for a month.
  expect(parts.removed).toEqual(['30', '30']);
});

describe('what the user deleted', () => {
  test('is gone a day later, whether or not a day has begun', async () => {
    const parts = await personalParts();
    const drop = (moment: number): void => {
      parts.clock.now = moment;
      parts.keeper.step();
    };
    drop(START);
    const { note } = parts.store.addNote(newNote('My PIN is 4711.'), 'person');
    parts.store.forgetNote(note.id, 'person');
    const kept = (): string => JSON.stringify(parts.store.noteChanges({ limit: 9 }));
    drop(START + DAY - MINUTE);
    expect(kept()).toContain('4711');
    drop(START + DAY + MINUTE);
    expect(kept()).not.toContain('4711');
  });

  test('right after days away can be taken back for a day', async () => {
    const parts = await personalParts();
    parts.keeper.step();
    parts.clock.now += 3 * DAY;
    const { note } = parts.store.addNote(newNote('Lena likes figs.'), 'person');
    const change = parts.store.forgetNote(note.id, 'person')!;
    const job = parts.store.addJob(newJob());
    parts.store.deleteJob(job.id);
    await parts.after(MINUTE);
    parts.keeper.step();
    expect(parts.store.undoChange(change.id)).toMatchObject({ text: 'Lena likes figs.' });
    expect(parts.store.restoreJob(job.id)?.id).toBe(job.id);
  });
});

describe('a time far ahead of the last one', () => {
  test('deletes nothing until it has held for an hour', async () => {
    const { parts, trims, at: step } = await keeping();
    step(START);
    const ahead = START + 400 * DAY;
    const drop = vi.spyOn(parts.store, 'dropDeleted');
    step(ahead);
    step(ahead + 30 * MINUTE);
    expect(trims).toEqual([START]);
    // What was due before it is sure.
    expect(drop.mock.calls).toEqual([[START]]);
    step(ahead + HOUR);
    expect(trims).toEqual([START, ahead + HOUR]);
  });

  test('that is put right again never deleted anything', async () => {
    const { trims, at: step } = await keeping();
    step(START);
    step(START + 400 * DAY);
    step(START + 5 * MINUTE);
    step(START + 2 * HOUR);
    expect(trims).toEqual([START]);
    step(START + DAY);
    expect(trims).toEqual([START, START + DAY]);
  });
});

test('an error of the store stops nothing: the next step tries again', async () => {
  const { parts, trims, at: step } = await keeping();
  vi.spyOn(parts.store, 'dropDeleted').mockImplementationOnce(() => {
    throw new Error('disk');
  });
  step(START);
  expect(parts.faults).toEqual(['keeper']);
  step(START + 5 * MINUTE);
  expect(trims).toEqual([START + 5 * MINUTE]);
});
