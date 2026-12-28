/**
 * Dev host: the REAL remote gateway in front of the dashboard's fixture runtime and its scripted agent, so a client app
 * can pair and work without a real Portato. Dev only.
 *
 *   vp run dev:remote-host [--port <n>] [--scope control|inference] [--auto-approve] [--pin] [--relay] [--relay-only]
 *                          [--push] [--push-simulator <udid or booted>] [--push-service <url>] [--name <text>]
 *                          [--home <dir>] [--fresh]
 *
 * `--auto-approve` approves each pair request and prints `PIN 123456  VERIFICATION ABCD-1234`. `--pin` opens pairing at
 * the start and prints the same line and the whole pairing code. `--relay` runs a fake relay on 127.0.0.1 (port + 1)
 * and gives it to paired devices. `--relay-only` also takes away the direct way: no Bonjour, and the gateway listens on
 * a free loopback port that no device is told. `--push` runs a fake push service on 127.0.0.1 (port + 2), sends it each
 * notice for each phone that registered, and prints what Apple would see; `--push-simulator` also hands each push to the
 * iPhone app in that Simulator, without the collapse id, which simctl cannot carry. `--push-service` sends to a real push
 * service instead, for a real iPhone. The home keeps the host's identity, paired devices and conversations, so a
 * restarted host is the same host; `--fresh` makes a new one.
 *
 * Type while it runs: `y` or `n` (a pair request), `pin`, `control`, `inference` or `off` (what the host shares),
 * `devices` (the paired devices, and the apps on them), `forget` (every paired device, with its apps), `forget apps` (only
 * the apps), `drop` (every relay connection), `push` (the registrations), `push gone` (the next push is refused for
 * good).
 *
 * HOME is a folder of the dev home, so nothing here reads or writes `~/.mlx-node` or `~/.mlx-agent`. Secrets are plain
 * files there, never the Keychain. The scripted agent knows the prompt words that
 * `packages/dashboard/scripts/dev-dashboard.ts` lists, such as "run", "write", "question" and "plan". The Images page is
 * played too: `MLX_DEV_IMAGES` picks its start (`packages/dashboard/scripts/dev/fake-images.ts`).
 */

import { execFile } from 'node:child_process';
import { randomBytes, randomUUID } from 'node:crypto';
import { createSocket } from 'node:dgram';
import { existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { mkdir, rename } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { basename, join, resolve } from 'node:path';
import { createInterface } from 'node:readline';

import type { NoticeEvent } from '@mlx-node/dashboard';

import type { FakePush } from '../__test__/fixtures/push-service.js';

const HEARTBEAT_MS = 2_000;
const ENGINE_START_MS = 2_000;
/** Marks a home that this script made, and so may delete. */
const MARKER = '.portato-dev-host';

type Scope = 'control' | 'inference';

interface Args {
  port: number;
  scope: Scope;
  autoApprove: boolean;
  pin: boolean;
  relay: boolean;
  relayOnly: boolean;
  push: boolean;
  simulator: string | null;
  pushUrl: string | null;
  name: string;
  home: string;
  fresh: boolean;
}

function parseArgs(argv: readonly string[]): Args {
  const args: Args = {
    port: 18443,
    scope: 'control',
    autoApprove: false,
    pin: false,
    relay: false,
    relayOnly: false,
    push: false,
    simulator: null,
    pushUrl: null,
    name: 'Dev host',
    home: join(tmpdir(), 'portato-dev-host'),
    fresh: false,
  };
  for (let i = 0; i < argv.length; i += 1) {
    const arg = argv[i];
    const value = (): string => {
      i += 1;
      const next = argv[i];
      if (next === undefined) throw new Error(`${String(arg)} needs a value`);
      return next;
    };
    switch (arg) {
      case '--port': {
        const port = Number(value());
        if (!Number.isInteger(port) || port < 1 || port > 65_533) throw new Error('--port is not a port');
        args.port = port;
        break;
      }
      case '--scope': {
        const scope = value();
        if (scope !== 'control' && scope !== 'inference') throw new Error('--scope is control or inference');
        args.scope = scope;
        break;
      }
      case '--auto-approve':
        args.autoApprove = true;
        break;
      case '--pin':
        args.pin = true;
        break;
      case '--relay':
        args.relay = true;
        break;
      case '--relay-only':
        args.relay = true;
        args.relayOnly = true;
        break;
      case '--push':
        args.push = true;
        break;
      case '--push-simulator':
        args.push = true;
        args.simulator = value();
        break;
      case '--push-service':
        args.pushUrl = value();
        break;
      case '--name':
        args.name = value();
        break;
      case '--home':
        args.home = resolve(value());
        break;
      case '--fresh':
        args.fresh = true;
        break;
      default:
        throw new Error(`Unknown argument ${String(arg)}`);
    }
  }
  return args;
}

/** Opens the dev home, and makes it this process's HOME before any module of the app can read the real one. */
function openHome(args: Args): void {
  const marker = join(args.home, MARKER);
  if (existsSync(args.home) && !existsSync(marker)) {
    throw new Error(`${args.home} exists and is not the home of a dev host; pick another --home`);
  }
  if (args.fresh) rmSync(args.home, { recursive: true, force: true });
  const user = join(args.home, 'user');
  for (const folder of ['Documents', 'projects/website', 'projects/portato']) {
    mkdirSync(join(user, folder), { recursive: true });
  }
  writeFileSync(marker, 'Portato dev host\n');
  process.env.HOME = user;
}

/** The relay keys, kept so a restarted host is at the same relay. */
function relayKeys(home: string): { hostKey: string; accessKey: string } {
  const path = join(home, 'relay-keys.json');
  if (existsSync(path)) return JSON.parse(readFileSync(path, 'utf8')) as { hostKey: string; accessKey: string };
  const key = (): string => randomBytes(32).toString('base64url');
  const keys = { hostKey: key(), accessKey: key() };
  writeFileSync(path, JSON.stringify(keys), { mode: 0o600 });
  return keys;
}

/** The error code of a multicast send, or null. `MdnsAdvertiser` hides it, and then no device finds this host. */
function multicastError(address: string): Promise<string | null> {
  return new Promise((done) => {
    const socket = createSocket('udp4');
    const finish = (error: Error | null): void => {
      socket.close();
      done(error === null ? null : ((error as NodeJS.ErrnoException).code ?? error.message));
    };
    socket.once('error', finish);
    socket.bind(0, () => {
      socket.setMulticastInterface(address);
      // Port 9 drops what it gets.
      socket.send('portato', 9, '224.0.0.251', (error) => finish(error));
    });
  });
}

/** Shows a push in the iPhone app of a Simulator; its answer is null, or why not. */
function pushToSimulator(device: string, payload: unknown): Promise<string | null> {
  return new Promise((done) => {
    const child = execFile('xcrun', ['simctl', 'push', device, 'ai.mlxnode.ios', '-'], (error) => {
      done(error === null ? null : error.message.trim());
    });
    child.stdin?.on('error', () => {});
    child.stdin?.end(JSON.stringify(payload));
  });
}

/** The dashboard's dev runtime, as `packages/dashboard/scripts/dev-dashboard.ts` sets it up, without its page. */
async function startFixtureRuntime(home: string, noticeControl: (event: NoticeEvent) => void) {
  const fixture = await import('../../dashboard/scripts/dev-fixture.js');
  const { harnessChatOptions, harnessTempRoot } = await import('../../dashboard/scripts/dev/harness-plugin.js');
  const { HARNESS_LOAD_MS, startHarnessEngine } = await import('../../dashboard/__test__/helpers/fake-engine.js');
  const { startHarnessProviders } = await import('../../dashboard/__test__/helpers/fake-providers.js');
  const { createDashboardRuntime } = await import('../../dashboard/src/runtime.js');

  fixture.assertFixtureHome(home);
  const paths = fixture.fixturePaths(home);
  const live: import('../../dashboard/scripts/dev-fixture.js').LiveProcess = {
    pid: process.pid,
    startedAt: Date.now() - 6 * 3_600_000,
  };
  if (fixture.fixtureExists(home)) {
    fixture.assertFixtureTree(home);
    fixture.refreshRuntime(home, live);
  } else {
    live.startedAt = fixture.writeFixtureHome(home).live.startedAt;
  }

  let engineState: 'running' | 'starting' | 'stopped' = 'running';
  let starting: NodeJS.Timeout | null = null;
  const liveFile = join(paths.runtimeDir, `live-${process.pid}.json`);
  const beat = (): void => {
    if (engineState === 'running') fixture.writeLiveFile(home, live);
  };
  const setEngine = (state: typeof engineState): void => {
    engineState = state;
    const file = JSON.parse(readFileSync(paths.supervisorPath, 'utf8')) as Record<string, unknown>;
    const pid = state === 'stopped' ? null : process.pid;
    writeFileSync(paths.supervisorPath, JSON.stringify({ ...file, writtenAt: Date.now(), state, pid }));
    if (state === 'running') beat();
    else rmSync(liveFile, { force: true });
  };
  const heartbeat = setInterval(beat, HEARTBEAT_MS);

  const providers = await startHarnessProviders();
  const engine = await startHarnessEngine({
    loadMs: HARNESS_LOAD_MS,
    unloadBusy: false,
    onState: (state) => {
      live.loading = state.loading === null ? [] : [{ ...state.loading, phase: 'weights', stepsDone: 0, steps: 0 }];
      live.chatModels = state.resident === null ? [] : [state.resident];
      beat();
    },
  });
  mkdirSync(join(home, 'work'), { recursive: true });
  const runtime = createDashboardRuntime({
    ...paths,
    codingAgents: { home, env: {} },
    prepareDelegation: async () => fixture.FIXTURE_COMMAND,
    chat: { ...harnessChatOptions(home, providers.baseUrls, engine.url), tempRoots: harnessTempRoot(home) },
    genui: () => import('@mlx-node/genui'),
    systemOneHistoryPath: join(home, 'desktop', 'systemone-history.json'),
    whatsNew: { path: join(home, 'desktop', 'whats-new.json'), earlierData: false },
    imagesDir: join(home, 'images'),
    noticeControl,
    exportDir: join(home, 'Downloads'),
    moveToTrash: async (path) => {
      const into = join(home, '.dev-trash', randomUUID());
      await mkdir(into, { recursive: true });
      await rename(path, join(into, basename(path)));
    },
    engineControl: (action) => {
      if (starting !== null) clearTimeout(starting);
      starting = null;
      if (action === 'stop') {
        setEngine('stopped');
      } else if (engineState === 'stopped') {
        setEngine('starting');
        live.startedAt = Date.now();
        starting = setTimeout(() => setEngine('running'), ENGINE_START_MS);
      }
    },
  });
  return {
    runtime,
    isEngineRunning: () => engineState === 'running',
    engineState: () => engineState,
    async close(): Promise<void> {
      clearInterval(heartbeat);
      if (starting !== null) clearTimeout(starting);
      await runtime.close();
      await providers.close();
      await engine.close();
      rmSync(liveFile, { force: true });
    },
  };
}

async function main(): Promise<void> {
  const args = parseArgs(process.argv.slice(2));
  openHome(args);

  const { withFakeImages } = await import('../../dashboard/scripts/dev/fake-images.js');
  const { defaultUnavailableRemoteState } = await import('../../dashboard/src/remote/feed.js');
  const { createRemoteScopedRuntime } = await import('../../dashboard/src/remote/scope.js');
  const { serveRuntimeOverPort } = await import('../../dashboard/src/rpc/host.js');
  const { createRemoteGateway } = await import('../src/remote/gateway.js');
  const { manageRuntimeCall } = await import('../src/remote/manage.js');
  const { createPairedRpcPorts } = await import('../src/remote/manager.js');
  const { listLocalLanAddresses, MdnsAdvertiser } = await import('../src/remote/mdns.js');
  const { loadOrCreateHostIdentity, normalizeFingerprint } = await import('../src/remote/pq-tls.js');
  const { createPushSender } = await import('../src/remote/push.js');
  const { wantsPush } = await import('../src/remote/push-types.js');
  const { createRelayHostConnector } = await import('../src/remote/relay/host-connector.js');
  const { createPlainSecretBox, openRemoteStore } = await import('../src/remote/store.js');

  const say = (line: string): void => void process.stdout.write(`${line}\n`);
  let onNotice = (_event: NoticeEvent): void => {};
  const fixture = await startFixtureRuntime(join(args.home, 'fixture'), (event) => onNotice(event));
  const { runtime } = fixture;
  const played = withFakeImages({ ...runtime, call: (call, signal) => runtime.callPeer(call, signal) });
  const identity = await loadOrCreateHostIdentity(join(args.home, 'remote'), args.name);
  // It says that it has a keychain: without one, the store keeps no push registration.
  const secretBox = { ...createPlainSecretBox(), isAvailable: () => true, isOsBacked: () => true };
  const store = await openRemoteStore({ dir: join(args.home, 'remote'), secretBox });

  let mode: Scope | 'off' = args.scope;
  const keys = args.relay ? relayKeys(args.home) : null;
  const fakeRelay =
    keys === null
      ? null
      : await (await import('../__test__/fixtures/relay-harness.js')).startFakeRelay(keys, args.port + 1);
  const relay = keys === null || fakeRelay === null ? null : { url: fakeRelay.url, accessKey: keys.accessKey };

  const gateway = createRemoteGateway({
    identity,
    store,
    getMode: () => mode,
    getHostName: () => args.name,
    port: args.relayOnly ? 0 : args.port,
    ...(args.relayOnly ? { host: '127.0.0.1' } : {}),
    getInferenceTarget: () => null,
    getEngineState: () => (fixture.engineState() === 'starting' ? 'starting' : 'stopped'),
    callRuntime: async (request, stillAllowed) =>
      stillAllowed()
        ? { kind: 'answered', response: await runtime.call(manageRuntimeCall(request)) }
        : { kind: 'not-sent' },
    openControlPort: async () => {
      const [near, far] = createPairedRpcPorts();
      serveRuntimeOverPort(createRemoteScopedRuntime({ ...played, callPeer: played.call }), far);
      return near;
    },
    getEngineLive: async () => {
      const answer = await runtime.call({ method: 'GET', path: '/api/runtime/live' });
      return answer.ok ? answer.body : null;
    },
    getEngineSeries: async ({ from, to, bucketMs }) => {
      const query = new URLSearchParams({ from: String(from), to: String(to), bucketMs: String(bucketMs) });
      const answer = await runtime.call({ method: 'GET', path: `/api/runtime/series?${query.toString()}` });
      return answer.ok ? answer.body : null;
    },
    getRelay: () => relay,
    getDeviceKind: () => 'mac',
  });
  const { port } = await gateway.start();

  const lan = listLocalLanAddresses();
  const pairing = (scope: Scope) => ({
    scope,
    hostId: identity.hostId,
    hostName: args.name,
    addresses: args.relayOnly ? [] : ['127.0.0.1', ...lan.ipv4, ...lan.ipv6],
    port,
    certFingerprint256: identity.certFingerprint256,
    shortCode: identity.shortCode,
    relay,
  });
  const capabilities = (): Scope[] =>
    mode === 'off' ? [] : mode === 'control' ? ['inference', 'control'] : ['inference'];

  const mdns = args.relayOnly
    ? null
    : new MdnsAdvertiser({
        hostId: identity.hostId,
        instanceName: args.name,
        port,
        certFpPrefix: normalizeFingerprint(identity.certFingerprint256).slice(0, 16),
        capabilities: capabilities(),
        hardware: 'Mac',
        pairingOpen: false,
      });
  await mdns?.start();
  const multicastFailure = mdns === null || lan.ipv4[0] === undefined ? null : await multicastError(lan.ipv4[0]);

  const connector =
    keys === null || fakeRelay === null
      ? null
      : createRelayHostConnector({
          url: fakeRelay.url,
          hostKey: keys.hostKey,
          allowInsecure: true,
          acceptConnection: (stream, meta) => gateway.acceptConnection(stream, meta),
          onStatus: (status) => say(`relay: ${status}`),
        });
  connector?.start();

  const showPush = async ({ op, urgent, title, body, payload }: FakePush): Promise<void> => {
    say(`push ${op}${urgent ? ', urgent' : ''}: ${title}, "${body}"`);
    const failure = args.simulator === null ? null : await pushToSimulator(args.simulator, payload);
    if (failure !== null) say(`push: the Simulator did not take it: ${failure}`);
  };
  const pushService = args.push
    ? await (
        await import('../__test__/fixtures/push-service.js')
      ).startFakePushService(args.port + 2, (push) => void showPush(push))
    : null;
  const pushUrl = args.pushUrl ?? pushService?.url ?? null;
  const sender =
    pushUrl === null
      ? null
      : createPushSender({
          listDevicePushes: () => store.listDevicePushes(),
          clearDevicePush: (deviceId, address) => store.clearDevicePush(deviceId, address),
          isSharing: () => mode !== 'off',
          hostId: () => identity.hostId,
          hostName: () => args.name,
          fetch,
          delay: (fn, ms) => {
            const timer = setTimeout(fn, ms);
            return () => clearTimeout(timer);
          },
          report: (line) => say(`push: ${line}`),
          endpoint: `${pushUrl}/push/send`,
        });
  if (sender !== null) {
    let onPhones: readonly string[] = [];
    onNotice = (event) => {
      if (event.op === 'viewers') {
        onPhones = event.viewers.peer;
      } else if (event.op === 'withdraw') {
        for (const { deviceId } of sender.targets()) sender.withdraw(deviceId, event);
      } else if (!onPhones.includes(event.notice.subject)) {
        for (const target of sender.targets()) {
          if (wantsPush(target, event.notice)) sender.send(target.deviceId, event.notice);
        }
      }
    };
    // No MAIN tells the runtime about its phones here, and without one it denies an open request after a minute.
    const state = defaultUnavailableRemoteState();
    setInterval(() => {
      const devices = store.listDevices().map((device) => ({ ...device, lastSeenAt: null }));
      runtime.setRemoteState({ ...state, host: { ...state.host, mode, devices } });
    }, 500).unref();
  }

  const showCodes = (pin: string): void => say(`PIN ${pin}  VERIFICATION ${identity.shortCode}`);
  const openPin = (): void => {
    if (mode === 'off') return say('the host shares nothing');
    const session = store.startPairing(pairing(mode));
    showCodes(session.pin);
    say(session.pairingCode);
    mdns?.update({ pairingOpen: true });
  };
  const answerRequest = (id: string, approve: boolean): void => {
    if (!approve || mode === 'off') {
      store.denyPairRequest(id);
      return say('denied');
    }
    const result = store.approvePairRequest(id, pairing(store.isMobilePairRequest(id) ? 'control' : mode));
    if (result.ok) showCodes(result.session.pin);
    else say(`not approved: ${result.error}`);
  };
  const known = new Map<string, string>();
  store.subscribePairRequests(() => {
    for (const request of store.listPairRequests()) {
      if (known.get(request.id) === request.status) continue;
      known.set(request.id, request.status);
      say(`pair request from ${request.deviceName}: ${request.status}`);
      // After this notification, so the store is done with the change that it tells of.
      if (request.status === 'pending' && args.autoApprove) setImmediate(() => answerRequest(request.id, true));
    }
  });

  say(`dev host "${args.name}" shares ${mode} on port ${port}${relay === null ? '' : `, relay ${relay.url}`}`);
  say(`home ${args.home}`);
  if (pushUrl !== null) say(`push service ${pushUrl}`);
  say(`pid ${process.pid}, stop with Ctrl-C or kill`);
  say(`host id ${identity.hostId}`);
  if (multicastFailure !== null) {
    say(
      `Bonjour does not work (${multicastFailure}): nearby devices cannot find this host. On a Mac, allow the app that ` +
        'runs this script in System Settings > Privacy & Security > Local Network, or connect by address.',
    );
  }
  if (args.pin) openPin();
  say('ready');

  const commands = createInterface({ input: process.stdin });
  commands.on('line', (line) => {
    const command = line.trim();
    switch (command) {
      case 'y':
      case 'n': {
        const waiting = store.listPairRequests().find((request) => request.status === 'pending');
        if (waiting === undefined) say('no pair request waits');
        else answerRequest(waiting.id, command === 'y');
        break;
      }
      case 'pin':
        openPin();
        break;
      case 'control':
      case 'inference':
      case 'off':
        mode = command;
        if (mode !== 'control') gateway.disconnectControlSessions();
        mdns?.update({ capabilities: capabilities() });
        say(`shares ${mode}`);
        break;
      case 'devices': {
        const records = store.listDevices();
        const devices = records.filter((record) => record.on === undefined);
        for (const device of devices) {
          say(`device ${device.name}: ${device.scope}${device.mobile === true ? ', mobile' : ''}`);
          for (const app of records.filter((record) => record.on === device.id)) {
            say(`  app ${String(app.app)} on ${device.name}: ${app.scope}`);
          }
        }
        say(`paired devices: ${String(devices.length)}`);
        break;
      }
      case 'forget':
      case 'forget apps': {
        const appsOnly = command === 'forget apps';
        void Promise.all(
          store
            .listDevices()
            .filter((record) => (record.on !== undefined) === appsOnly)
            .map(async (record) => {
              const endedIds = store.idsEndedWith(record.id);
              await store.revokeDevice(record.id);
              for (const id of endedIds) gateway.disconnectDevice(id);
            }),
        ).then(() => say(appsOnly ? 'forgot every app' : 'forgot every device'));
        break;
      }
      case 'drop':
        fakeRelay?.dropAll();
        say('dropped the relay connections');
        break;
      case 'push': {
        const registered = store.listDevicePushes();
        for (const { deviceId, needsPerson, finished, tells } of registered) {
          const name = store.listDevices().find((device) => device.id === deviceId)?.name ?? deviceId;
          const switches = `needs you ${needsPerson ? 'on' : 'off'}, finished ${finished ? 'on' : 'off'}`;
          say(`push to ${name}: ${switches}, Personal ${tells}`);
        }
        say(`phones with pushes: ${String(registered.length)}`);
        break;
      }
      case 'push gone':
        pushService?.goneNext();
        say(pushService === null ? 'no push service runs; start with --push' : 'the next push is refused for good');
        break;
      case '':
        break;
      default:
        say('y, n, pin, control, inference, off, devices, forget, forget apps, drop, push, push gone');
    }
  });

  let stopping = false;
  const stop = async (): Promise<void> => {
    if (stopping) return;
    stopping = true;
    commands.close();
    connector?.stop();
    await sender?.dispose();
    await pushService?.close();
    await mdns?.stop().catch(() => {});
    await gateway.stop();
    await fakeRelay?.close();
    await fixture.close();
    process.exit(0);
  };
  process.on('SIGINT', () => void stop());
  process.on('SIGTERM', () => void stop());
  // A killed `oxnode` does not pass its signal on, and this process would keep the port.
  const parent = process.ppid;
  setInterval(() => {
    if (process.ppid !== parent) void stop();
  }, 500).unref();
}

main().catch((err: unknown) => {
  process.stderr.write(`dev host failed: ${err instanceof Error ? (err.stack ?? err.message) : String(err)}\n`);
  process.exit(1);
});
