/**
 * MAIN's read of the 1Password SDK switch (`src/main/onepassword-switch.ts`): the launchctl parser on made-up text in
 * the shape `launchctl print gui/<uid>` prints, and the probe around it. No launchctl runs.
 */

import { describe, expect, it } from 'vite-plus/test';

import {
  createSwitchProbe,
  LAUNCHCTL,
  readLaunchctl,
  SDK_ENDPOINT,
  SWITCH_UNKNOWN,
  type SwitchProbeDeps,
} from '../src/main/onepassword-switch.js';
import { readHelperRequest, readRelayRequest, relayReply } from '../src/onepassword/protocol.js';

const APP = 'application.com.1password.1password.12345678.87654321';

interface Shape {
  services?: string[];
  endpoints?: string[];
  /** Drops the closing brace of the domain. */
  unclosed?: boolean;
}

function launchctl(shape: Shape = {}): string {
  const services = shape.services ?? [`\t\t       0      -     \tcom.example.idle`, `\t\t     911      -     \t${APP}`];
  const endpoints = shape.endpoints ?? [`\t\t     0x1d4a1     U   A   ${SDK_ENDPOINT}`];
  return [
    'gui/501 = {',
    '\ttype = gui',
    '\thandle = 501',
    '\tactive count = 42',
    '',
    '\tenvironment = {',
    '\t\tSSH_AUTH_SOCK => /private/tmp/com.example.launchd/Listeners',
    '\t}',
    '',
    '\tservices = {',
    ...services,
    '\t}',
    '',
    '\tunmanaged processes = {',
    '\t\tcom.example.unmanaged = {',
    '\t\t\tpid = 7',
    '\t\t}',
    '\t}',
    '',
    '\tendpoints = {',
    '\t\t     0x7a03     M   A   com.example.endpoint',
    '\t}',
    '',
    '\texternally-hosted endpoints = {',
    '\t\t     0x3e01     M   D   com.example.hosted',
    '\t\t     0x2b11     U   A   com.example.other (App Sandbox)',
    ...endpoints,
    '\t}',
    '',
    '\tdisabled services = {',
    '\t\t"com.example.off" => disabled',
    '\t}',
    ...(shape.unclosed === true ? [] : ['}']),
    '',
  ].join('\n');
}

describe('readLaunchctl', () => {
  it('reads on when the SDK endpoint is listed active', () => {
    expect(readLaunchctl(launchctl())).toEqual({ app: 'running', sdk: 'on' });
  });

  it('reads on from the endpoint alone, wherever the app row is', () => {
    expect(readLaunchctl(launchctl({ services: [] }))).toEqual({ app: 'running', sdk: 'on' });
  });

  it('reads off when the app runs and no SDK endpoint is listed', () => {
    expect(readLaunchctl(launchctl({ endpoints: [] }))).toEqual({ app: 'running', sdk: 'off' });
  });

  it('reads closed, switch unknown, when no app runs and no endpoint is listed', () => {
    for (const services of [
      [],
      [`\t\t       0      -     \t${APP}`],
      [`\t\t       -      -     \t${APP}`],
      [`\t\t     911      -     \tapplication.com.1password.1password.12345678`],
      [`\t\t     911      -     \tapplication.com.1password.1password.1234x678.87654321`],
      [`\t\t     911      -     \tapplication.com.1password.1password-beta.1.2`],
      [`\t\t     911      -     \tcom.1password.1password-launcher`],
    ]) {
      expect(readLaunchctl(launchctl({ services, endpoints: [] }))).toEqual({ app: 'closed', sdk: 'unknown' });
    }
  });

  it('reads a running app with any status in its row', () => {
    for (const status of ['-', '(pe)', '0', '(jt)']) {
      const services = [`\t\t     911      ${status}     \t${APP}`];
      expect(readLaunchctl(launchctl({ services, endpoints: [] }))).toEqual({ app: 'running', sdk: 'off' });
    }
  });

  it('reads the switch unknown when the endpoint is listed but not active', () => {
    for (const state of ['D', 'I', '-']) {
      const endpoints = [`\t\t     0x1d4a1     U   ${state}   ${SDK_ENDPOINT}`];
      expect(readLaunchctl(launchctl({ endpoints }))).toEqual({ app: 'running', sdk: 'unknown' });
      expect(readLaunchctl(launchctl({ services: [], endpoints }))).toEqual({ app: 'closed', sdk: 'unknown' });
    }
  });

  it('takes the endpoint only from the externally-hosted section, by its exact name', () => {
    const elsewhere = launchctl({ endpoints: [] }).replace(
      'com.example.endpoint',
      `${SDK_ENDPOINT}\n\t\t     0x1d4a1     U   A   ${SDK_ENDPOINT}_OLD`,
    );
    expect(readLaunchctl(elsewhere)).toEqual({ app: 'running', sdk: 'off' });
    const endpoints = [`\t\t     0x1d4a1     U   A   ${SDK_ENDPOINT.toLowerCase()}`, `\t\tU   A   ${SDK_ENDPOINT}`];
    expect(readLaunchctl(launchctl({ endpoints }))).toEqual({ app: 'running', sdk: 'off' });
  });

  it('reads garbage, an empty answer, a missing section or an unbalanced one as unknown', () => {
    const whole = launchctl();
    for (const text of [
      '',
      'Bad request.\nCould not find domain for',
      'gui/501 = {\n}\n',
      whole.replace('\tservices = {', '\tservice list = {'),
      whole.replace('\texternally-hosted endpoints = {', '\thosted = {'),
      launchctl({ unclosed: true }),
      `${whole}}\n`,
      'x'.repeat(100_000),
    ]) {
      expect(readLaunchctl(text)).toEqual(SWITCH_UNKNOWN);
    }
  });

  it('reads CRLF lines and spaces in place of tabs the same', () => {
    expect(readLaunchctl(launchctl().replaceAll('\t', '    ').replaceAll('\n', '\r\n'))).toEqual({
      app: 'running',
      sdk: 'on',
    });
    expect(readLaunchctl(launchctl({ endpoints: [] }).replaceAll('\n', '\r\n'))).toEqual({
      app: 'running',
      sdk: 'off',
    });
  });
});

describe('createSwitchProbe', () => {
  function deps(overrides: Partial<SwitchProbeDeps> = {}) {
    const ran: Array<{ file: string; args: readonly string[] }> = [];
    const base: SwitchProbeDeps = {
      platform: 'darwin',
      uid: () => 501,
      run: (file, args) => {
        ran.push({ file, args });
        return Promise.resolve(launchctl({ endpoints: [] }));
      },
      ...overrides,
    };
    return { deps: base, ran };
  }

  it("runs launchctl print on the person's own GUI domain and answers its read", async () => {
    const d = deps();
    expect(await createSwitchProbe(d.deps)()).toEqual({ app: 'running', sdk: 'off' });
    expect(d.ran).toEqual([{ file: LAUNCHCTL, args: ['print', 'gui/501'] }]);
  });

  it('answers unknown and runs nothing off macOS or with no uid', async () => {
    for (const platform of ['linux', 'win32'] as const) {
      const d = deps({ platform });
      expect(await createSwitchProbe(d.deps)()).toEqual(SWITCH_UNKNOWN);
      expect(d.ran).toEqual([]);
    }
    const d = deps({ uid: undefined });
    expect(await createSwitchProbe(d.deps)()).toEqual(SWITCH_UNKNOWN);
    expect(d.ran).toEqual([]);
  });

  it('answers unknown when launchctl fails or the uid cannot be read, and never rejects', async () => {
    const failing = deps({ run: () => Promise.reject(new Error('timed out')) });
    expect(await createSwitchProbe(failing.deps)()).toEqual(SWITCH_UNKNOWN);
    const throwing = deps({
      uid: () => {
        throw new Error('no uid');
      },
    });
    expect(await createSwitchProbe(throwing.deps)()).toEqual(SWITCH_UNKNOWN);
    expect(throwing.ran).toEqual([]);
    for (const uid of [-1, 1.5, Number.NaN]) {
      const odd = deps({ uid: () => uid });
      expect(await createSwitchProbe(odd.deps)()).toEqual(SWITCH_UNKNOWN);
      expect(odd.ran).toEqual([]);
    }
  });

  it('shares one run between reads that come while it runs, and runs again after', async () => {
    let finish: (text: string) => void = () => {};
    let runs = 0;
    const probe = createSwitchProbe({
      platform: 'darwin',
      uid: () => 501,
      run: () => {
        runs += 1;
        return new Promise((resolve) => {
          finish = resolve;
        });
      },
    });
    const first = probe();
    const second = probe();
    expect(runs).toBe(1);
    finish(launchctl());
    expect(await first).toEqual({ app: 'running', sdk: 'on' });
    expect(await second).toEqual({ app: 'running', sdk: 'on' });
    const third = probe();
    expect(runs).toBe(2);
    finish(launchctl({ endpoints: [] }));
    expect(await third).toEqual({ app: 'running', sdk: 'off' });
  });
});

describe('the switch op on the relay', () => {
  it('reads switch with no other key, and refuses one that names an account or anything else', () => {
    expect(readRelayRequest({ op: 'switch' })).toEqual({ op: 'switch' });
    expect(readHelperRequest({ op: 'switch' })).toEqual({ op: 'switch' });
    for (const bad of [{ op: 'switch', account: 'Personal' }, { op: 'switch', extra: 1 }, { op: 'switches' }]) {
      expect(readRelayRequest(bad)).toBeNull();
      expect(readHelperRequest(bad)).toBeNull();
    }
  });

  it('passes only a switch read or stopped back to the Control Panel', () => {
    const read = { kind: 'switch', app: 'running', sdk: 'on' };
    const stopped = { kind: 'stopped', message: 'gone' };
    expect(relayReply('switch', read)).toBe(read);
    expect(relayReply('switch', stopped)).toBe(stopped);
    for (const other of [{ kind: 'ok' }, { kind: 'status', okAt: 1 }, { kind: 'key-secret', value: 'S3CRET' }]) {
      expect(relayReply('switch', other)).toEqual({ kind: 'code', code: 'failed' });
    }
    expect(relayReply('status', read)).toEqual({ kind: 'code', code: 'failed' });
  });
});
