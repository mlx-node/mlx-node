/**
 * The seam of `mlx_logins` in one process, spawning nothing: the server's real `LoginsTools.call` asks through the real
 * broker client over a real Unix socket in a temp folder, the real `LoginBroker` checks the key, and the real
 * `AgentLogins` answers from the real `PasswordBookService` on a temp file. The book's logins are added the way the
 * page adds them, through a fake helper that answers the P01 `items`, `vaults` and `describe` reply shapes. What comes
 * back is the text the model reads.
 */

import { mkdtempSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { afterEach, describe, expect, it } from 'vite-plus/test';

import { readLoginsConfig, LoginsTools } from '../src/chat/logins/tools.js';
import { AgentLogins } from '../src/onepassword/agent-logins.js';
import { PasswordBookService } from '../src/onepassword/book-service.js';
import type {
  OnePasswordHelperItem,
  OnePasswordHelperItemInfo,
  OnePasswordHelperRequest,
} from '../src/onepassword/types.js';

const dirs: string[] = [];
const closers: Array<() => Promise<void>> = [];
afterEach(async () => {
  for (const close of closers.splice(0)) await close();
  for (const dir of dirs.splice(0)) rmSync(dir, { recursive: true, force: true });
});

const ACCOUNT = 'my.1password.com';
const WEBSITES: OnePasswordHelperItem['websites'] = [{ url: 'https://console.example.com', autofill: 'anywhere' }];

/** What a helper that read the account answers, in the P01 shapes. */
function helper(request: OnePasswordHelperRequest): unknown {
  switch (request.op) {
    case 'items':
      return {
        kind: 'items',
        items: [
          {
            vaultId: 'vault-1',
            vault: 'Personal',
            itemId: 'item-cloud',
            title: 'Example Cloud',
            category: 'login',
            websites: WEBSITES,
            username: null,
          },
          {
            vaultId: 'vault-1',
            vault: 'Personal',
            itemId: 'item-other',
            title: 'Other',
            category: 'login',
            websites: [{ url: 'https://other.example.org', autofill: 'anywhere' }],
            username: null,
          },
        ],
      };
    case 'vaults':
      return { kind: 'vaults', vaults: [{ id: 'vault-1', title: 'Personal', personal: true }] };
    case 'describe': {
      const cloud = request.itemId === 'item-cloud';
      const item: OnePasswordHelperItemInfo = {
        vaultId: 'vault-1',
        itemId: request.itemId,
        title: cloud ? 'Example Cloud' : 'Other',
        category: 'login',
        websites: cloud ? WEBSITES : [{ url: 'https://other.example.org', autofill: 'anywhere' }],
        username: cloud ? 'alex@example.com' : 'sam@example.org',
        methods: { password: true, otp: true },
        fields: [],
      };
      return { kind: 'item', item };
    }
    default:
      return { kind: 'code', code: 'failed' };
  }
}

async function seam(): Promise<{ tools: LoginsTools; logins: AgentLogins; book: PasswordBookService; key: string }> {
  const root = mkdtempSync(join(tmpdir(), 'mlxls-'));
  dirs.push(root);
  const book = new PasswordBookService({
    storePath: join(root, 'chat', 'password-book.json'),
    control: (request) => Promise.resolve(structuredClone(helper(request))),
    accounts: () => Promise.resolve([{ id: ACCOUNT, label: ACCOUNT }]),
  });
  const listed = await book.candidates('logins');
  const picks = listed.accounts[0]!.items.map(({ vaultId, itemId }) => ({ vaultId, itemId }));
  await book.add({ account: ACCOUNT, picks });
  await book.settings({ agents: true });
  const logins = new AgentLogins({ book, brokerDir: join(root, 'chat', 'logins') });
  closers.push(() => logins.close());
  await logins.fresh();
  const key = logins.issueKey('chat');
  if (key === null) throw new Error('no key');
  // As the agent starts the server: the endpoint and key in its env, read by the server's own reader.
  const config = readLoginsConfig({ MLX_LOGINS_ENDPOINT: logins.endpoint, MLX_LOGINS_KEY: key });
  return { tools: new LoginsTools(config), logins, book, key };
}

describe('mlx_logins to the Password book', () => {
  it('lists the login for a site as the board shows it: book id, title and username only', async () => {
    const { tools, book } = await seam();
    const text = await tools.call('list_logins', { site: 'console.example.com' });
    const cloud = (await book.state()).logins.find((login) => login.title === 'Example Cloud')!;
    expect(cloud.id.startsWith('pb_')).toBe(true);
    expect(text).toBe(`[{"id":"${cloud.id}","title":"Example Cloud","username":"alex@example.com"}]`);
    for (const hidden of ['vault-1', 'item-cloud', ACCOUNT, 'Personal', 'https://']) expect(text).not.toContain(hidden);
  });

  it('lists nothing for plain http or another site, and a fill with no Peek or card answers unavailable', async () => {
    const { tools, book } = await seam();
    expect(await tools.call('list_logins', { site: 'http://console.example.com' })).toBe('[]');
    expect(await tools.call('list_logins', { site: 'eu.example.net' })).toBe('[]');
    const id = (await book.state()).logins[0]!.id;
    expect(await tools.call('fill_login', { id, reason: 'Open the console' })).toBe(
      '{"ok":false,"reason":"unavailable"}',
    );
  });

  it('answers agents_off once the switch is off, and unavailable once the key is revoked', async () => {
    const { tools, logins, book, key } = await seam();
    await book.settings({ agents: false });
    expect(await tools.call('list_logins', { site: 'console.example.com' })).toBe('{"ok":false,"reason":"agents_off"}');
    await book.settings({ agents: true });
    logins.revokeKey(key);
    expect(await tools.call('list_logins', { site: 'console.example.com' })).toBe(
      '{"ok":false,"reason":"unavailable"}',
    );
  });
});
