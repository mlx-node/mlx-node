/**
 * Gmail's Google client in a packaged app: read from the build's env, written to the bundle, read back by MAIN, and
 * handed to the Control Panel as the two variables. Nothing set: nothing bundled.
 */

import { describe, expect, it } from 'vite-plus/test';

import {
  googleClientEnv,
  googleClientFileText,
  googleClientFromEnv,
  parseGoogleClientFile,
} from '../src/google-client.js';
import { buildControlPanelEnv } from '../src/main/child-env.js';

describe('the bundled Google client', () => {
  it('needs both build variables', () => {
    expect(googleClientFromEnv({})).toBeNull();
    expect(googleClientFromEnv({ PORTATO_GOOGLE_CLIENT_ID: 'id' })).toBeNull();
    expect(googleClientFromEnv({ PORTATO_GOOGLE_CLIENT_ID: 'id', PORTATO_GOOGLE_CLIENT_SECRET: '' })).toBeNull();
    expect(googleClientFromEnv({ PORTATO_GOOGLE_CLIENT_ID: 'id', PORTATO_GOOGLE_CLIENT_SECRET: 'se cret' })).toBeNull();
  });

  it('round-trips through the file and reaches the panel env', () => {
    const values = googleClientFromEnv({ PORTATO_GOOGLE_CLIENT_ID: ' id ', PORTATO_GOOGLE_CLIENT_SECRET: 'secret' })!;
    expect(values).toEqual({ clientId: 'id', clientSecret: 'secret' });
    expect(parseGoogleClientFile(googleClientFileText(values))).toEqual(values);
    expect(parseGoogleClientFile('{"clientId":"id"}')).toBeNull();
    expect(parseGoogleClientFile('{"clientId":"id","clientSecret":"s","x":1}')).toBeNull();
    expect(parseGoogleClientFile('not json')).toBeNull();
    const env = buildControlPanelEnv({
      baseEnv: { PATH: '/bin', PORTATO_GOOGLE_CLIENT_ID: 'old' },
      modelsDir: null,
      googleClient: googleClientEnv(values),
    });
    expect(env.PORTATO_GOOGLE_CLIENT_ID).toBe('id');
    expect(env.PORTATO_GOOGLE_CLIENT_SECRET).toBe('secret');
    expect(
      buildControlPanelEnv({ baseEnv: { PATH: '/bin' }, modelsDir: null }).PORTATO_GOOGLE_CLIENT_ID,
    ).toBeUndefined();
  });
});
