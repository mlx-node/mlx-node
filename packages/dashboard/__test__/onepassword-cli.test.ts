/**
 * The accounts 1Password CLI lists (`src/onepassword/cli.ts`): the parse keeps only the sign-in address and account
 * UUID, the env is built from nothing, and `op` is found on the `PATH` or at the installers' paths. No `op` runs.
 */

import { describe, expect, it } from 'vite-plus/test';

import { ACCOUNT_LIST_ARGS, findOp, MAC_OP_PATHS, opEnv, parseAccountList } from '../src/onepassword/cli.js';

/** The shape `op account list --format json` prints, with made-up values. */
const LISTED = JSON.stringify([
  {
    url: 'my.1password.com',
    email: 'someone@example.invalid',
    user_uuid: 'USERUUIDAAAAAAAAAAAAAAAAAA',
    account_uuid: 'ACCOUNTUUIDAAAAAAAAAAAAAAA',
  },
  {
    url: 'team.1password.eu',
    email: 'someone@example.invalid',
    user_uuid: 'USERUUIDBBBBBBBBBBBBBBBBBB',
    account_uuid: 'ACCOUNTUUIDBBBBBBBBBBBBBBB',
  },
]);

describe('parseAccountList', () => {
  it('keeps the address and account UUID and drops the email and user UUID', () => {
    const accounts = parseAccountList(LISTED);
    expect(accounts).toEqual([
      { url: 'my.1password.com', accountUuid: 'ACCOUNTUUIDAAAAAAAAAAAAAAA' },
      { url: 'team.1password.eu', accountUuid: 'ACCOUNTUUIDBBBBBBBBBBBBBBB' },
    ]);
    expect(JSON.stringify(accounts)).not.toContain('@');
    expect(JSON.stringify(accounts)).not.toContain('USERUUID');
  });

  it('skips bad entries and repeats, and reads non-lists as null', () => {
    expect(
      parseAccountList(
        JSON.stringify([
          { url: 'https://x.com', account_uuid: 'A1' },
          { url: 'x.com', account_uuid: 'has space' },
          { url: 'x.com', account_uuid: 'A1' },
          { url: 'y.com', account_uuid: 'A1' },
          null,
        ]),
      ),
    ).toEqual([{ url: 'x.com', accountUuid: 'A1' }]);
    expect(parseAccountList('[]')).toEqual([]);
    expect(parseAccountList('')).toBeNull();
    expect(parseAccountList('{"url":"x.com"}')).toBeNull();
  });
});

describe('opEnv', () => {
  it('passes only a few names, so no token variable reaches op', () => {
    const env = opEnv(
      {
        HOME: '/Users/me',
        PATH: '/usr/bin',
        USER: 'me',
        TMPDIR: '/tmp/x',
        OP_SERVICE_ACCOUNT_TOKEN: 'never',
        OP_CONNECT_TOKEN: 'never',
        OP_CONNECT_HOST: 'never',
        NODE_OPTIONS: '--require x',
      },
      '/Users/fallback',
      '/opt/homebrew/bin:/usr/bin',
      'darwin',
    );
    expect(env).toEqual({
      HOME: '/Users/me',
      PATH: '/opt/homebrew/bin:/usr/bin',
      LC_ALL: 'C',
      NO_COLOR: '1',
      USER: 'me',
      TMPDIR: '/tmp/x',
    });
  });

  it('falls back to the given home', () => {
    expect(opEnv({}, '/Users/fallback', null, 'linux').HOME).toBe('/Users/fallback');
  });

  it('asks for the list in JSON', () => {
    expect(ACCOUNT_LIST_ARGS).toEqual(['account', 'list', '--format', 'json']);
  });
});

describe('findOp', () => {
  const finder = (found: Record<string, string>) => {
    const asked: Array<string | undefined> = [];
    return {
      asked,
      find: (name: string, path: string | undefined) => {
        asked.push(path);
        return Promise.resolve(name === 'op' && path !== undefined ? (found[path] ?? null) : null);
      },
    };
  };

  it('takes the PATH first', async () => {
    const f = finder({ '/usr/bin:/bin': '/usr/bin/op' });
    expect(await findOp('/usr/bin:/bin', 'darwin', f.find)).toBe('/usr/bin/op');
    expect(f.asked).toEqual(['/usr/bin:/bin']);
  });

  it('then the Mac installer paths, in order', async () => {
    expect(MAC_OP_PATHS).toEqual(['/opt/homebrew/bin/op', '/usr/local/bin/op']);
    const f = finder({ '/usr/local/bin': '/usr/local/bin/op' });
    expect(await findOp('/usr/bin', 'darwin', f.find)).toBe('/usr/local/bin/op');
    expect(f.asked).toEqual(['/usr/bin', '/opt/homebrew/bin', '/usr/local/bin']);
  });

  it('looks nowhere else off the Mac', async () => {
    const f = finder({ '/usr/local/bin': '/usr/local/bin/op' });
    expect(await findOp('/usr/bin', 'linux', f.find)).toBeNull();
    expect(f.asked).toEqual(['/usr/bin']);
  });
});
