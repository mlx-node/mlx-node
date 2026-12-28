import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import {
  readCacheDiskSetting,
  readStandbySetting,
  readStandbySettingSync,
  writeCacheDiskSetting,
  writeStandbySetting,
} from '@mlx-node/server/host/inference-settings';
import { afterEach, beforeEach, describe, expect, it } from 'vite-plus/test';

import { createStandby, type StandbyDeps } from '../../../packages/server/src/host/standby.js';

function setup(change: Partial<StandbyDeps> = {}) {
  const memory = { model: null as string | null, displaced: false };
  const loads: string[] = [];
  const applied: boolean[] = [];
  const lines: string[] = [];
  /** A load waits for this before it asks if it is still wanted. */
  const turn = { now: Promise.resolve() };
  const standby = createStandby({
    on: true,
    apply: (on) => applied.push(on),
    resident: () => memory.model,
    isDisplaced: () => memory.displaced,
    startModel: async () => 'start',
    load: async (name, isWanted) => {
      await turn.now;
      if (!isWanted()) return;
      loads.push(name);
      memory.model = name;
      memory.displaced = false;
      standby.loaded(name);
    },
    log: (line) => lines.push(line),
    ...change,
  });
  const settle = (): Promise<void> => new Promise((resolve) => setImmediate(resolve));
  return { standby, memory, loads, applied, lines, turn, settle };
}

describe('Standby', () => {
  it('loads the start model when the app is ready, and nothing when it is off', async () => {
    const on = setup();
    expect(on.applied).toEqual([true]);
    await on.settle();
    expect(on.loads).toEqual([]);
    on.standby.wake();
    await on.settle();
    expect(on.loads).toEqual(['start']);

    const off = setup({ on: false });
    off.standby.wake();
    off.standby.idle();
    await off.settle();
    expect([off.applied, off.loads]).toEqual([[], []]);
  });

  it('a switch to on loads the model that was used last, also after its idle release', async () => {
    const { standby, memory, loads, applied, settle } = setup({ on: false });
    standby.loaded('used');
    standby.unloaded();
    standby.set(true);
    await settle();
    expect(loads).toEqual(['used']);
    memory.model = null;
    standby.set(false);
    standby.idle();
    await settle();
    expect(loads).toEqual(['used']);
    expect(applied).toEqual([true, false]);
  });

  it('brings the chat model back when a model for images had its place', async () => {
    const { standby, memory, loads, settle } = setup();
    standby.loaded('used');
    memory.displaced = true;
    standby.wake();
    await settle();
    expect(loads).toEqual([]);
    standby.idle();
    await settle();
    standby.idle();
    await settle();
    expect(loads).toEqual(['used']);
  });

  it('a model that somebody took out stays out until a request loads it', async () => {
    const { standby, memory, loads, settle } = setup();
    standby.loaded('used');
    standby.unloaded();
    standby.idle();
    await settle();
    expect(loads).toEqual([]);
    standby.loaded('other');
    memory.displaced = true;
    standby.idle();
    await settle();
    expect(loads).toEqual(['other']);
  });

  it('the idle clock loads nothing in a process that had no model: its load may be what crashes the engine', async () => {
    const { standby, loads, settle } = setup();
    standby.idle();
    await settle();
    expect(loads).toEqual([]);
  });

  it('a load that waited does not push out the model that a request loaded, and not after Standby went off', async () => {
    for (const change of ['request', 'off', 'unload'] as const) {
      const { standby, memory, loads, turn, settle } = setup();
      let go = (): void => {};
      turn.now = new Promise((resolve) => (go = resolve));
      standby.wake();
      await settle();
      if (change === 'request') {
        memory.model = 'other';
        standby.loaded('other');
      } else if (change === 'off') standby.set(false);
      else standby.unloaded();
      go();
      await settle();
      expect(loads, change).toEqual([]);
    }
  });

  it('a request that loads a model while the start model is looked up wins', async () => {
    let found = (_name: string): void => {};
    const { standby, memory, loads, settle } = setup({
      startModel: () => new Promise((resolve) => (found = resolve)),
    });
    standby.wake();
    memory.model = 'other';
    standby.loaded('other');
    found('start');
    await settle();
    expect(loads).toEqual([]);
  });

  it('loads after the idle time when a model for images was there first', async () => {
    const { standby, memory, loads, settle } = setup({ on: false });
    memory.displaced = true;
    standby.set(true);
    await settle();
    expect(loads).toEqual([]);
    standby.idle();
    await settle();
    expect(loads).toEqual(['start']);
  });

  it('the start of the app does not undo an Unload', async () => {
    const { standby, loads, settle } = setup();
    standby.unloaded();
    standby.wake();
    await settle();
    expect(loads).toEqual([]);
  });

  it('a load that fails is one line, and the next one is tried', async () => {
    const { standby, lines, settle } = setup({ load: () => Promise.reject(new Error('no memory')) });
    standby.wake();
    await settle();
    standby.wake();
    await settle();
    expect(lines).toEqual(Array(2).fill('Standby could not load the model: no memory'));
  });
});

describe('the saved setting', () => {
  let dir = '';
  beforeEach(() => {
    dir = mkdtempSync(join(tmpdir(), 'standby-'));
  });
  afterEach(() => rmSync(dir, { recursive: true, force: true }));

  it('is off without a file, and neither setting takes the other away', async () => {
    const path = join(dir, 'desktop', 'inference-settings.json');
    expect(readStandbySettingSync(path)).toBe(false);
    await Promise.all([writeCacheDiskSetting(path, '100g'), writeStandbySetting(path, true)]);
    expect(await readStandbySetting(path)).toBe(true);
    expect(await readCacheDiskSetting(path)).toEqual({ cacheDisk: '100G', problem: null });
    await writeCacheDiskSetting(path, 'auto');
    expect(JSON.parse(readFileSync(path, 'utf8'))).toEqual({ version: 1, cacheDisk: 'auto', standby: true });
  });

  it('is read from a file whose cache limit is not valid', () => {
    const path = join(dir, 'inference-settings.json');
    writeFileSync(path, JSON.stringify({ version: 1, cacheDisk: 'much', standby: true }));
    expect(readStandbySettingSync(path)).toBe(true);
  });
});
