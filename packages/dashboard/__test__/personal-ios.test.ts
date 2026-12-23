import { readFileSync } from 'node:fs';
import { join } from 'node:path';

import { expect, it } from 'vite-plus/test';

/** The page and PortatoKit place the cards of the thread with their own code, so each tests the same cases. */
it('gives the iPhone app and the page the same cases', () => {
  const root = join(import.meta.dirname, '../../..');
  const name = 'fixtures/personal-thread-merge.json';
  const ours = readFileSync(join(import.meta.dirname, name), 'utf8');
  const theirs = readFileSync(
    join(root, 'apps/ios/PortatoKit/Tests/PortatoKitTests/Fixtures/personal-thread-merge.json'),
    'utf8',
  );
  expect(ours === theirs).toBe(true);
});
