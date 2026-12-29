/**
 * What Personal hears of the sign-in of `gh`: a check that could not ask GitHub is no sign-out. No real `gh` runs, and no
 * request leaves the process.
 */

import { mkdtempSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { expect, it, onTestFinished } from 'vite-plus/test';

import { GithubAccountService } from '../src/chat/github-account/service.js';
import type { ChatMode } from '../src/chat/types.js';
import { GithubService } from '../src/github/service.js';
import { exit, fakeGh, signedIn, signedOut } from './helpers/fake-gh.js';

const MINUTE = 60_000;

/** What `gh auth status` says while the computer has no network. */
const offline = exit(
  JSON.stringify({ hosts: { 'github.com': [{ state: 'error', active: true, host: 'github.com', login: 'octocat' }] } }),
  '',
  1,
);

function rig(isOn = true) {
  const dir = mkdtempSync(join(tmpdir(), 'gs-'));
  writeFileSync(join(dir, 'github.json'), JSON.stringify({ version: 1, useInPersonal: isOn }));
  const world = { auth: offline };
  const gh = fakeGh({ auth: () => world.auth });
  const account = new GithubAccountService({
    github: new GithubService(gh.deps),
    paths: { settings: join(dir, 'github.json'), brokerDir: join(dir, 's') },
    now: gh.deps.now,
  });
  const moved: Array<readonly ChatMode[]> = [];
  account.attach({
    servedChanged: (modes) => moved.push(modes),
    stateChanged: () => {},
    privateRead: () => true,
    textRead: () => true,
  });
  onTestFinished(async () => {
    await account.close();
    rmSync(dir, { recursive: true, force: true });
  });
  return { gh, account, world, moved };
}

it('does not know the sign-in before a check, and after one that failed, until one is sure', async () => {
  const { gh, account, world, moved } = rig();
  expect(account.gap()).toBe('unknown');
  await account.fresh();
  expect([account.serves('personal'), account.gap()]).toEqual([false, 'unknown']);

  world.auth = signedIn();
  gh.advance(2 * MINUTE);
  await account.fresh();
  expect([account.serves('personal'), moved]).toEqual([true, [['personal']]]);

  // Sure of it now, and a loss of the network later changes nothing.
  world.auth = signedOut();
  await account.recheck();
  expect([account.serves('personal'), account.gap()]).toEqual([false, 'no-access']);
  world.auth = offline;
  await account.recheck();
  expect(account.gap()).toBe('no-access');
});

it('is off while the switch is, whatever the sign-in is', async () => {
  const { account } = rig(false);
  await account.fresh();
  expect(account.gap()).toBe('off');
});
