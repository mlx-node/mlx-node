/** The iPhone demo replays the engine's recordings as conversation events: `scripts/dev/ui-fixtures.ts` writes them. */

import { readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';

import { describe, expect, it } from 'vite-plus/test';

import {
  type FixtureEvent,
  IOS_DIR,
  fixtureEvents,
  fixtureFile,
  fixtureNames,
  printJson,
  readFixture,
} from '../scripts/dev/ui-fixtures.js';

describe('genui fixtures of the iPhone demo', () => {
  it('keeps one copy per engine recording', () => {
    expect(fixtureNames()).toEqual([
      'ui-broken.json',
      'ui-budget.json',
      'ui-edits.json',
      'ui-genui.json',
      'ui-parts.json',
      'ui-tokyo.json',
      'ui-travel.json',
      'ui-widgets.json',
    ]);
    expect(readdirSync(IOS_DIR).sort()).toEqual(fixtureNames());
  });

  for (const file of fixtureNames()) {
    it(`${file} is the recording, byte for byte (run oxnode packages/dashboard/scripts/dev/ui-fixtures.ts)`, () => {
      expect(readFileSync(join(IOS_DIR, file), 'utf8')).toBe(fixtureFile(readFixture(file)));
    });
  }

  it('numbers the events from the first sync and ends with a sync at the last seq', () => {
    for (const file of fixtureNames()) {
      const events = fixtureEvents(readFixture(file));
      expect(events[0]?.type).toBe('sync');
      expect(events.at(-1)?.type).toBe('sync');
      events.slice(0, -1).forEach((event, index) => expect(event.seq).toBe(index));
      expect(events.at(-1)?.seq).toBe(events.length - 2);
    }
  });

  it('replays the text of every answer to the entries of the last sync', () => {
    for (const file of fixtureNames()) {
      const events = fixtureEvents(readFixture(file));
      const first = events[0] as Extract<FixtureEvent, { type: 'sync' }>;
      const last = events.at(-1) as Extract<FixtureEvent, { type: 'sync' }>;
      const entries = first.entries.map((entry) => ({ ...entry }));
      for (const event of events.slice(1, -1)) {
        if (event.type !== 'ops') throw new Error('only ops events between the two syncs');
        for (const op of event.ops) {
          if (op.op === 'push') entries.push({ ...op.entry });
          else if (op.op === 'set') entries[op.index] = { ...op.entry };
          else {
            const entry = entries[op.index];
            if (entry === undefined) throw new Error(`text for a missing entry ${op.index}`);
            entry.text += op.append;
          }
        }
        expect(event.ops.length + (event.ui?.length ?? 0)).toBeGreaterThan(0);
      }
      expect(entries).toEqual(last.entries);
      expect(last.ui).toEqual(readFixture(file).snapshot);
    }
  });

  it('sends a ui-only event for a call that changed no text', () => {
    const events = fixtureEvents(readFixture('ui-tokyo.json'));
    const only = events.filter((event) => event.type === 'ops' && event.ops.length === 0);
    expect(only.length).toBeGreaterThan(0);
    for (const event of only) expect(event.type === 'ops' && (event.ui?.length ?? 0) > 0).toBe(true);
  });

  it('prints JSON as the formatter leaves it', () => {
    expect(printJson({ a: [1, 2], b: { c: 1 }, e: {}, f: [] })).toBe(
      '{ "a": [1, 2], "b": { "c": 1 }, "e": {}, "f": [] }\n',
    );
    expect(
      printJson({
        objs: [
          { x: 1, y: 2 },
          { x: 3, y: 4 },
        ],
        one: [{ x: 1, y: 2 }],
      }),
    ).toBe('{\n  "objs": [\n    { "x": 1, "y": 2 },\n    { "x": 3, "y": 4 }\n  ],\n  "one": [{ "x": 1, "y": 2 }]\n}\n');
    const numbers = Array.from({ length: 17 }, (_, index) => 100000 * ((index % 9) + 1));
    expect(printJson({ nums: numbers })).toBe(
      '{\n  "nums": [\n' +
        '    100000, 200000, 300000, 400000, 500000, 600000, 700000, 800000, 900000, 100000, 200000, 300000, 400000, 500000,\n' +
        '    600000, 700000, 800000\n  ]\n}\n',
    );
    const words = ['a'.repeat(30), 'b'.repeat(30), 'c'.repeat(30), 'd'.repeat(30)];
    expect(printJson({ strs: words })).toBe(
      `{\n  "strs": [\n${words.map((word) => `    "${word}"`).join(',\n')}\n  ]\n}\n`,
    );
  });
});
