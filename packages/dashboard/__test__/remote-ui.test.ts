/**
 * @vitest-environment happy-dom
 */

import { act, createElement, Fragment, type ReactElement } from 'react';
import { MemoryRouter, Route, Routes, useLocation } from 'react-router-dom';
import { afterEach, describe, expect, it } from 'vite-plus/test';

import { DEFAULT_CLOUDFLARE_STATE, type CloudflareState } from '../src/remote/types.js';
import type { ApiCall } from '../src/runtime.js';
import { ToastStack } from '../ui/src/components/arc/toast-stack/toast-stack.js';
import { RemoteFolderDialog } from '../ui/src/components/remote-folder-dialog.js';
import { addFolderDraft } from '../ui/src/lib/attach-folder.js';
import type { DraftAttachment } from '../ui/src/lib/chat-attachments.js';
import { CHAT } from '../ui/src/lib/chat-strings.js';
import { ENGINE } from '../ui/src/lib/engine-strings.js';
import { seriesStarts } from '../ui/src/lib/engine-view.js';
import { useLiveHistory } from '../ui/src/lib/live-history.js';
import { useDataVersion, useRuntimeLive } from '../ui/src/lib/live.js';
import { FOLDER_PICKED_MESSAGE, PICK_FOLDER_MESSAGE, pickFolder } from '../ui/src/lib/pick-folder.js';
import {
  cloudflareRowView,
  connectRemoteHost,
  DEFAULT_REMOTE_PORT,
  formatLocalClock,
  isCloudflareAddress,
  isRemoteControlSession,
  PQ_TLS_GROUP,
  relayHostName,
  savedHostPathLine,
  triggerRemoteDiscover,
  useRemoteState,
  type OutgoingPairRequest,
  type RemoteFsListResponse,
  type RemoteState,
} from '../ui/src/lib/remote.js';
import { toast } from '../ui/src/lib/toast.js';
import Chat from '../ui/src/pages/chat.js';
import {
  chooseFolder,
  chosenFolder,
  forgetPlace,
  getDraftHostScope,
  NEW_PLACE,
  placeEpoch,
  placeForgetEpochInScope,
  readAttachments,
  readAttachmentsInScope,
  readDraft,
  readDraftInScope,
  readFailed,
  readFailedInScope,
  setDraftHostScope,
  writeAttachments,
  writeAttachmentsInScope,
  writeDraft,
  writeFailedInScope,
} from '../ui/src/pages/chat/drafts.js';
import Engine from '../ui/src/pages/engine.js';
import Overview from '../ui/src/pages/overview.js';
import Settings from '../ui/src/pages/settings.js';
import { AppShell } from '../ui/src/shell/app-shell.js';
import { ConnectionBanner } from '../ui/src/shell/connection-banner.js';
import { footerLine } from '../ui/src/shell/status-footer.js';
import type { ShellStatus } from '../ui/src/shell/use-shell-status.js';
import {
  cacheResponse,
  live,
  liveModel,
  process as liveProcess,
  runtimeSeries,
  summary,
  timeseries,
  turnRow,
  turnsPage,
} from './helpers/observability-fixtures.js';
import {
  byLabel,
  byRole,
  deferred,
  READY_CHAT_HOST,
  renderPage,
  sequence,
  STUB_FAILURE,
  stubApi,
  stubError,
  waitFor,
  type ChatSync,
  type RenderedPage,
  type StubbedApi,
} from './render.js';

function makeRemoteState(overrides: Partial<RemoteState> = {}): RemoteState {
  return {
    available: true,
    isRemoteSession: false,
    deviceKind: 'mac',
    host: {
      mode: 'off',
      running: false,
      port: DEFAULT_REMOTE_PORT,
      boundPort: null,
      hostName: 'MacBook Air',
      advertiseMdns: true,
      hostId: 'host-air-1',
      addresses: ['192.168.1.25'],
      certFingerprint256: 'AA:BB:CC:DD',
      shortCode: 'AIR1-9988',
      pqGroup: PQ_TLS_GROUP,
      identityAlgorithm: 'ML-DSA-65',
      activePairing: null,
      pairRequests: [],
      devices: [],
      activeConnections: 0,
      error: null,
    },
    active: {
      mode: 'local',
      status: 'disconnected',
      hostId: null,
      hostName: null,
      hostAddress: null,
      pqGroup: null,
      error: null,
      localProxyUrl: null,
    },
    discovered: [],
    savedHosts: [],
    discovering: true,
    outgoingPair: null,
    cloudflare: { ...DEFAULT_CLOUDFLARE_STATE },
    ...overrides,
  };
}

/** Types a code into a CodeField the way a paste into its first cell does. */
function typeCode(root: HTMLElement, label: 'PIN' | 'Verification code', value: string): void {
  const first = byLabel(root, label === 'PIN' ? 'PIN, digit 1 of 6' : 'Verification code, character 1 of 8');
  expect(first).not.toBeNull();
  setInputValue(first as HTMLInputElement, value);
}

function codeCellValues(root: HTMLElement, label: string): string {
  const group = byRole(root, 'group', label);
  return [...(group?.querySelectorAll<HTMLInputElement>('input') ?? [])].map((input) => input.value).join('');
}

function setInputValue(input: HTMLInputElement, value: string): void {
  act(() => {
    Reflect.set(HTMLInputElement.prototype, 'value', value, input);
    input.dispatchEvent(new Event('input', { bubbles: true }));
    input.dispatchEvent(new Event('change', { bubbles: true }));
  });
}

let page: RenderedPage | undefined;
let api: StubbedApi | undefined;

afterEach(async () => {
  page?.unmount();
  page = undefined;
  const closed = api?.closed;
  api?.();
  api = undefined;
  await closed;
  await new Promise((resolve) => setImmediate(resolve));
  for (const scope of ['local', 'remote:studio-1', 'remote:studio-2', 'remote:host-studio-1']) {
    setDraftHostScope(scope);
    forgetPlace(NEW_PLACE);
    forgetPlace('conv-busy-1');
    chooseFolder(null);
  }
  setDraftHostScope('local');
  toast.dismiss();
  document.body.innerHTML = '';
});

describe('Settings -> Remote tab', () => {
  const discoveredStudio = {
    hostId: 'host-studio-1',
    name: 'Mac Studio M4 Ultra',
    addresses: ['192.168.1.42'],
    port: 8443,
    certFpPrefix: 'aabbccdd',
    capabilities: ['inference', 'control'] as ('inference' | 'control')[],
    deviceKind: 'mac' as const,
    pairingOpen: false,
    lastSeenAt: Date.now(),
  };

  function outgoing(
    status: OutgoingPairRequest['status'],
    extra: Partial<OutgoingPairRequest> = {},
  ): OutgoingPairRequest {
    return {
      id: 'out-1',
      hostId: 'host-studio-1',
      hostName: 'Mac Studio M4 Ultra',
      address: '192.168.1.42:8443',
      status,
      pinExpiresAt: null,
      error: null,
      savedHostId: null,
      ...extra,
    };
  }

  it('puts a wrong PIN and a verification code mismatch on their own fields and never shows the host code', async () => {
    const approved = makeRemoteState({
      discovered: [discoveredStudio],
      outgoingPair: outgoing('approved', { pinExpiresAt: Date.now() + 115_000 }),
    });
    const calls: ApiCall[] = [];
    const routes: Record<string, unknown> = {
      '/remote/state': makeRemoteState({ discovered: [discoveredStudio] }),
      'POST /remote/pair/request': outgoing('approved'),
      'POST /remote/pair': sequence(
        stubError('E_FORBIDDEN', 'Invalid pairing PIN.'),
        stubError('E_FORBIDDEN', 'Remote host verification code (DEAD-BEEF) does not match expected code (A1B2-C3D4).'),
      ),
      'POST /remote/pair/request/clear': makeRemoteState({ discovered: [discoveredStudio] }),
      'POST /remote/pair/request/cancel': makeRemoteState({ discovered: [discoveredStudio] }),
    };
    api = stubApi(routes, {
      onCall: (call) => {
        calls.push(call);
        if (call.method === 'POST' && call.path === '/api/remote/pair/request') routes['/remote/state'] = approved;
      },
    });

    page = await renderPage(
      createElement(
        MemoryRouter,
        { initialEntries: ['/settings?section=remote'] },
        createElement(Settings),
        createElement(ToastStack),
      ),
      (text) => text.includes('Mac Studio M4 Ultra'),
    );

    await act(async () => byRole(page!.container, 'button', 'Pair with Mac Studio M4 Ultra')!.click());
    await waitFor(() => document.querySelector('[role="dialog"]') !== null);
    const dialog = document.querySelector<HTMLElement>('[role="dialog"]')!;
    await waitFor(() => byRole(dialog, 'group', 'PIN') !== null);

    // A short code is not sent.
    typeCode(dialog, 'PIN', '6543');
    await act(async () => byRole(dialog, 'button', 'Pair')!.click());
    await waitFor(() => (dialog.textContent ?? '').includes('Type the 6-digit PIN shown on Mac Studio M4 Ultra.'));
    expect(calls.filter((call) => call.path === '/api/remote/pair')).toHaveLength(0);

    // Wrong PIN: the PIN cells clear and say so.
    typeCode(dialog, 'PIN', '654321');
    typeCode(dialog, 'Verification code', 'a1b2c3d4');
    await waitFor(() =>
      (dialog.textContent ?? '').includes('This PIN is not right. Check the PIN on Mac Studio M4 Ultra.'),
    );
    expect(codeCellValues(dialog, 'PIN')).toBe('');
    expect(codeCellValues(dialog, 'Verification code')).toBe('A1B2C3D4');

    // Mismatch: the verification code field warns, and the host's own code is never shown.
    typeCode(dialog, 'PIN', '123456');
    await waitFor(() => calls.filter((call) => call.path === '/api/remote/pair').length === 2);
    await waitFor(() =>
      (dialog.textContent ?? '').includes(
        'This code does not match Mac Studio M4 Ultra. Do not pair if the code on Mac Studio M4 Ultra is different.',
      ),
    );
    expect(document.body.textContent).not.toContain('DEAD-BEEF');
    expect(calls.filter((call) => call.path === '/api/remote/pair').map((call) => call.body)).toEqual([
      { pin: '654321', expectedShortCode: 'A1B2-C3D4' },
      { pin: '123456', expectedShortCode: 'A1B2-C3D4' },
    ]);

    // Cancel withdraws the request.
    await act(async () => byRole(dialog, 'button', 'Cancel')!.click());
    await waitFor(() => calls.some((call) => call.path === '/api/remote/pair/request/cancel'));
    await waitFor(() => document.querySelector('[role="dialog"]') === null);
  });
});

describe('TitleBar HostSwitcher', () => {
  let currentPath = '';

  function LocationProbe(): ReactElement {
    const loc = useLocation();
    currentPath = `${loc.pathname}${loc.search}`;
    return createElement('div', null, `route:${currentPath}`);
  }

  function mountShellWithRemote(
    initialEntry: string,
    remoteRoutes: Record<string, unknown>,
    onCall?: (call: ApiCall) => void,
  ): Promise<RenderedPage> {
    api = stubApi({ '/downloads': { jobs: [] }, ...remoteRoutes }, { onCall });
    return renderPage(
      createElement(
        MemoryRouter,
        { initialEntries: [initialEntry] },
        createElement(
          Routes,
          null,
          createElement(
            Route,
            { element: createElement(AppShell) },
            createElement(Route, { path: 'sessions', element: createElement(LocationProbe) }),
            createElement(Route, { path: 'sessions/:id', element: createElement(LocationProbe) }),
            createElement(Route, { path: 'chat', element: createElement(LocationProbe) }),
            createElement(Route, { path: 'settings', element: createElement(LocationProbe) }),
          ),
        ),
      ),
      (text) => text.includes('route:'),
      { scrollRoot: false },
    );
  }

  it('hides cleanly when remote.available is false', async () => {
    const unavailable = makeRemoteState({ available: false });
    page = await mountShellWithRemote('/sessions', { '/remote/state': unavailable });
    // Wait a tick for /remote/state to settle and confirm no host switcher pill appeared.
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 20));
    });
    expect(page.container.querySelector('header[data-titlebar] button[aria-label^="Host:"]')).toBeNull();
  });

  it('renders active target, switches to Remote Control, and navigates safely away from /sessions/:id', async () => {
    const savedStudio = {
      hostId: 'host-studio-1',
      name: 'Mac Studio',
      kind: 'portato' as const,
      host: '192.168.1.42',
      port: 8443,
      addresses: ['192.168.1.42'],
      shortCode: 'STUD-1234',
      scope: 'control' as const,
      pqVerified: true,
      lastConnectedAt: null,
      addedAt: Date.now(),
      tokenLink: null,
    };
    const localSharing = makeRemoteState({
      host: { ...makeRemoteState().host, mode: 'inference', running: true, boundPort: 8443 },
      savedHosts: [savedStudio],
    });
    const remoteControl = makeRemoteState({
      isRemoteSession: true,
      savedHosts: [savedStudio],
      active: {
        mode: 'remote-control',
        status: 'connected',
        hostId: savedStudio.hostId,
        hostName: savedStudio.name,
        hostAddress: '192.168.1.42:8443',
        pqGroup: PQ_TLS_GROUP,
        error: null,
      },
    });

    const calls: ApiCall[] = [];
    page = await mountShellWithRemote(
      '/sessions/session-42',
      {
        '/remote/state': sequence(localSharing, remoteControl),
        'POST /remote/connect': remoteControl,
      },
      (call) => calls.push(call),
    );

    await waitFor(() => byRole(page!.container, 'button', 'Host: This Mac · Sharing') !== null);
    const pill = byRole(page.container, 'button', 'Host: This Mac · Sharing')!;
    await act(async () => pill.click());

    await waitFor(() => byRole(document.body, 'button', 'Remote control Mac Studio') !== null);
    await act(async () => byRole(document.body, 'button', 'Remote control Mac Studio')!.click());

    await waitFor(() => byRole(page!.container, 'button', 'Host: Mac Studio · Remote') !== null);
    await waitFor(() => currentPath === '/sessions');
    expect(calls.some((call) => call.method === 'POST' && call.path === '/api/remote/connect')).toBe(true);
    expect(page.text()).toContain('Controlling Mac Studio · PQ TLS (X25519MLKEM768)');
  });

  it('asks on any page when another Mac requests to pair, shows the PIN after Approve, and confirms the pairing', async () => {
    const now = Date.now();
    const sharing = makeRemoteState({
      host: { ...makeRemoteState().host, mode: 'control', running: true, boundPort: 8443 },
    });
    const pending = {
      id: 'req-1',
      deviceName: 'MacBook Pro',
      address: '192.168.1.77',
      createdAt: now - 2_000,
      expiresAt: now + 58_000,
      status: 'pending' as const,
    };
    const second = { ...pending, id: 'req-2', deviceName: 'iMac', address: '192.168.1.80', createdAt: now - 1_000 };
    const asking: RemoteState = { ...sharing, host: { ...sharing.host, pairRequests: [second, pending] } };
    const session = {
      pin: '739204',
      scope: 'inference' as const,
      expiresAt: now + 118_000,
      pairingCode: 'portato-pair-v1:bound',
      shortCode: 'AIR1-9988',
      requestId: 'req-1',
      deviceName: 'MacBook Pro',
    };
    const approved: RemoteState = {
      ...sharing,
      host: {
        ...sharing.host,
        activePairing: session,
        pairRequests: [second, { ...pending, status: 'approved', scope: 'inference', expiresAt: session.expiresAt }],
      },
    };
    const paired: RemoteState = {
      ...sharing,
      host: {
        ...sharing.host,
        pairRequests: [
          second,
          { ...pending, status: 'paired', scope: 'inference', expiresAt: session.expiresAt, pairedDeviceId: 'dev-mbp' },
        ],
      },
    };

    const calls: ApiCall[] = [];
    page = await mountShellWithRemote(
      '/sessions',
      {
        '/remote/state': asking,
        'POST /remote/host/pair/requests/req-1/approve': session,
      },
      (call) => calls.push(call),
    );

    // The oldest request shows first, with the queue count.
    await waitFor(() => document.querySelector('[role="dialog"]') !== null);
    const dialog = document.querySelector<HTMLElement>('[role="dialog"]')!;
    await waitFor(() => (dialog.textContent ?? '').includes('MacBook Pro wants to pair'));
    expect(dialog.textContent).toContain('192.168.1.77 · 1 of 2');

    await act(async () => byRole(dialog, 'button', 'Inference only')!.click());
    await act(async () => byRole(dialog, 'button', 'Approve')!.click());
    await waitFor(() =>
      calls.some((call) => call.method === 'POST' && call.path === '/api/remote/host/pair/requests/req-1/approve'),
    );
    const approveCall = calls.find((call) => call.path === '/api/remote/host/pair/requests/req-1/approve');
    expect(approveCall?.body).toEqual({ scope: 'inference' });

    act(() => {
      api!.emitLive({ type: 'remote', state: approved });
    });
    await waitFor(() => (dialog.textContent ?? '').includes('Type this on MacBook Pro'));
    expect(dialog.textContent).toContain('PIN 7 3 9 2 0 4');
    expect(dialog.textContent).toContain('Verification code A I R 1 9 9 8 8');
    expect(dialog.textContent).toContain('Expires in');
    expect(dialog.textContent).not.toContain('portato-pair-v1:');

    act(() => {
      api!.emitLive({ type: 'remote', state: paired });
    });
    await waitFor(() => (document.body.textContent ?? '').includes('MacBook Pro is paired'));
    expect(document.body.textContent).toContain('Inference only');
  });
});

describe('ConnectionBanner & StatusFooter remote states', () => {
  it('renders PQ TLS banner when controlling remotely, and warning with Reconnect + Back to This Mac when disconnected', async () => {
    const calls: ApiCall[] = [];
    const connectedState = makeRemoteState({
      isRemoteSession: true,
      active: {
        mode: 'remote-control',
        status: 'connected',
        hostId: 'host-studio-1',
        hostName: 'Mac Studio',
        hostAddress: '192.168.1.42:8443',
        pqGroup: PQ_TLS_GROUP,
        error: null,
      },
    });
    const disconnectedState: RemoteState = {
      ...connectedState,
      active: {
        ...connectedState.active,
        status: 'reconnecting',
        error: 'TLS connection reset',
      },
    };
    const localState = makeRemoteState();

    api = stubApi({ 'POST /remote/connect': localState }, { onCall: (call) => calls.push(call) });

    page = await renderPage(createElement(ConnectionBanner, { connected: true, remote: connectedState }), (text) =>
      text.includes('Controlling Mac Studio · PQ TLS (X25519MLKEM768)'),
    );
    expect(byRole(page.container, 'button', 'Back to this Mac')).not.toBeNull();
    page.unmount();

    page = await renderPage(createElement(ConnectionBanner, { connected: true, remote: disconnectedState }), (text) =>
      text.includes('Disconnected from Mac Studio'),
    );
    expect(page.text()).toContain('TLS connection reset');
    const reconnectBtn = byRole(page.container, 'button', 'Reconnect');
    const backBtn = byRole(page.container, 'button', 'Back to this Mac');
    expect(reconnectBtn).not.toBeNull();
    expect(backBtn).not.toBeNull();

    await act(async () => reconnectBtn!.click());
    await waitFor(() =>
      calls.some(
        (call) =>
          call.method === 'POST' &&
          call.path === '/api/remote/connect' &&
          (call.body as { mode?: string; hostId?: string }).mode === 'remote-control',
      ),
    );

    await waitFor(() => !(backBtn as HTMLButtonElement).disabled);

    await act(async () => backBtn!.click());
    await waitFor(() =>
      calls.some(
        (call) =>
          call.method === 'POST' &&
          call.path === '/api/remote/connect' &&
          (call.body as { mode?: string }).mode === 'local',
      ),
    );
    page.unmount();

    const engineErrorState = makeRemoteState({
      active: {
        mode: 'remote-engine',
        status: 'error',
        hostId: 'host-studio-1',
        hostName: 'Mac Studio',
        hostAddress: '192.168.1.42:8443',
        pqGroup: PQ_TLS_GROUP,
        error: 'ECONNREFUSED',
      },
    });
    page = await renderPage(createElement(ConnectionBanner, { connected: true, remote: engineErrorState }), (text) =>
      text.includes('Remote engine unreachable (Mac Studio)'),
    );
    expect(page.text()).toContain('ECONNREFUSED');
    expect(byRole(page.container, 'button', 'Use this Mac')).not.toBeNull();
  });

  it('reflects remote-engine status in footerLine while preserving local mode unchanged', () => {
    const base: ShellStatus = {
      engine: 'stopped',
      primary: null,
      runningDownloads: null,
      connected: true,
      chat: null,
    };
    expect(footerLine(base).line1).toBe('Engine stopped');

    const remoteConnected = makeRemoteState({
      active: {
        mode: 'remote-engine',
        status: 'connected',
        hostId: 'host-studio-1',
        hostName: 'Mac Studio',
        hostAddress: '192.168.1.42:8443',
        pqGroup: PQ_TLS_GROUP,
        error: null,
      },
    });
    expect(footerLine({ ...base, remote: remoteConnected })).toMatchObject({
      tone: 'success',
      line1: 'Remote engine',
      line2: 'Mac Studio',
    });

    const remoteReconnecting: RemoteState = {
      ...remoteConnected,
      active: { ...remoteConnected.active, status: 'reconnecting' },
    };
    expect(footerLine({ ...base, remote: remoteReconnecting })).toMatchObject({
      tone: 'warning',
      line1: 'Reconnecting engine…',
      line2: 'Mac Studio',
    });

    const remoteError: RemoteState = {
      ...remoteConnected,
      active: { ...remoteConnected.active, status: 'error', error: 'Connection refused' },
    };
    expect(footerLine({ ...base, remote: remoteError })).toMatchObject({
      tone: 'danger',
      line1: 'Remote engine offline',
      line2: 'Mac Studio',
    });
  });
});

describe('RemoteFolderDialog + pickFolder', () => {
  it('intercepts pickFolder("work") in Remote Control mode, navigates subfolders, and resolves selected path', async () => {
    const remoteControlState = makeRemoteState({
      isRemoteSession: true,
      active: {
        mode: 'remote-control',
        status: 'connected',
        hostId: 'host-studio-1',
        hostName: 'Mac Studio',
        hostAddress: '192.168.1.42:8443',
        pqGroup: PQ_TLS_GROUP,
        error: null,
      },
    });

    const homeListing: RemoteFsListResponse = {
      path: '/Users/studio',
      parent: '/Users',
      home: '/Users/studio',
      entries: [
        { name: 'workspace', path: '/Users/studio/workspace', isDirectory: true, isGitRepo: false },
        { name: 'mlx-node', path: '/Users/studio/mlx-node', isDirectory: true, isGitRepo: true },
      ],
    };

    const workspaceListing: RemoteFsListResponse = {
      path: '/Users/studio/workspace',
      parent: '/Users/studio',
      home: '/Users/studio',
      entries: [{ name: 'portato', path: '/Users/studio/workspace/portato', isDirectory: true, isGitRepo: true }],
    };

    const fsCalls: string[] = [];
    api = stubApi(
      {
        '/remote/state': remoteControlState,
        '/remote/fs': sequence(homeListing, workspaceListing),
      },
      {
        onCall: (call) => {
          if (call.path.startsWith('/api/remote/fs')) fsCalls.push(call.path);
        },
      },
    );

    page = await renderPage(
      createElement(Fragment, null, createElement(RemoteFolderDialog), createElement('span', null, 'ready')),
      (text) => text.includes('ready'),
    );

    await waitFor(() => isRemoteControlSession() === true);

    let pickPromise!: Promise<string | null>;
    act(() => {
      pickPromise = pickFolder('work');
    });

    await waitFor(() => document.querySelector('[role="dialog"]') !== null);
    const dialog = document.querySelector<HTMLElement>('[role="dialog"]')!;
    await waitFor(() => dialog.textContent?.includes('mlx-node') === true);
    expect(dialog.textContent).toContain('Choose folder on Mac Studio');
    expect(dialog.textContent).toContain('Git');

    // Navigate into workspace subfolder.
    const workspaceBtn = [...dialog.querySelectorAll<HTMLButtonElement>('button')].find((btn) =>
      btn.textContent?.includes('workspace'),
    );
    expect(workspaceBtn).toBeDefined();
    await act(async () => workspaceBtn!.click());

    await waitFor(() => dialog.textContent?.includes('portato') === true);
    expect(fsCalls.some((path) => path.includes('path=%2FUsers%2Fstudio%2Fworkspace'))).toBe(true);

    // Select the currently opened folder (/Users/studio/workspace).
    const selectBtn = byRole(dialog, 'button', 'Choose folder');
    expect(selectBtn).not.toBeNull();
    await act(async () => selectBtn!.click());

    expect(await pickPromise).toBe('/Users/studio/workspace');
    await waitFor(() => document.querySelector('[role="dialog"]') === null);
  });

  it('reacts to live remote events pushed on watchLive', async () => {
    const initial = makeRemoteState();
    api = stubApi({ '/remote/state': initial });

    page = await renderPage(
      createElement(MemoryRouter, { initialEntries: ['/settings?section=remote'] }, createElement(Settings)),
      (text) => text.includes('This Mac is not shared on the network.'),
    );

    const liveSharing = makeRemoteState({
      host: {
        ...initial.host,
        mode: 'control',
        running: true,
        boundPort: 8443,
        activeConnections: 2,
      },
    });
    act(() => {
      api!.emitLive({ type: 'remote', state: liveSharing });
    });

    await waitFor(() => page!.text().includes('2 active connections'));
    await act(async () => byRole(page!.container, 'button', 'Connection details')!.click());
    await waitFor(() => page!.text().includes('TLS 1.3 · X25519MLKEM768 + ML-DSA-65'));
  });

  it('leaves native mlx:pick-folder postMessage untouched when in local mode', async () => {
    const localState = makeRemoteState({ isRemoteSession: false });
    api = stubApi({ '/remote/state': localState });

    page = await renderPage(
      createElement(Fragment, null, createElement(RemoteFolderDialog), createElement('span', null, 'local-ready')),
      (text) => text.includes('local-ready'),
    );

    await waitFor(() => isRemoteControlSession() === false);

    const seen: unknown[] = [];
    const onMessage = (event: MessageEvent): void => {
      const data = event.data as { type?: unknown; requestId?: unknown };
      if (data?.type !== PICK_FOLDER_MESSAGE) return;
      seen.push(data);
      window.dispatchEvent(
        new MessageEvent('message', {
          data: { type: FOLDER_PICKED_MESSAGE, requestId: data.requestId, path: '/Users/local/project' },
          source: window,
        }),
      );
    };
    window.addEventListener('message', onMessage);
    try {
      expect(await pickFolder('work')).toBe('/Users/local/project');
      expect(seen).toHaveLength(1);
      expect(document.querySelector('[role="dialog"]')).toBeNull();
    } finally {
      window.removeEventListener('message', onMessage);
    }
  });

  it('discards an in-flight native mlx:pick-folder result when the active host switches before it replies', async () => {
    setDraftHostScope('local');
    let pendingRequestId: string | null = null;
    const onMessage = (event: MessageEvent): void => {
      const data = event.data as { type?: unknown; requestId?: unknown };
      if (data?.type === PICK_FOLDER_MESSAGE && typeof data.requestId === 'string') {
        pendingRequestId = data.requestId;
      }
    };
    window.addEventListener('message', onMessage);
    try {
      const pickPromise = pickFolder('work');
      await waitFor(() => pendingRequestId !== null);

      // Host switches to remote Mac Studio while the native local dialog is still open.
      setDraftHostScope('remote:studio-1');

      // Native dialog later answers with a local path from the previous Mac.
      window.dispatchEvent(
        new MessageEvent('message', {
          data: { type: FOLDER_PICKED_MESSAGE, requestId: pendingRequestId, path: '/Users/me/local-repo' },
          source: window,
        }),
      );

      expect(await pickPromise).toBeNull();
    } finally {
      window.removeEventListener('message', onMessage);
    }
  });

  it('closes RemoteFolderDialog and resolves pickFolder to null when switching back to local while open', async () => {
    const remoteControlState = makeRemoteState({
      isRemoteSession: true,
      active: {
        mode: 'remote-control',
        status: 'connected',
        hostId: 'studio-1',
        hostName: 'Mac Studio',
        hostAddress: '192.168.1.42:8443',
        pqGroup: PQ_TLS_GROUP,
        error: null,
      },
    });
    const localState = makeRemoteState({ isRemoteSession: false });
    const homeListing: RemoteFsListResponse = {
      path: '/Users/studio',
      parent: '/Users',
      home: '/Users/studio',
      entries: [{ name: 'workspace', path: '/Users/studio/workspace', isDirectory: true, isGitRepo: false }],
    };

    api = stubApi({
      '/remote/state': remoteControlState,
      '/remote/fs': homeListing,
    });

    page = await renderPage(
      createElement(Fragment, null, createElement(RemoteFolderDialog), createElement('span', null, 'dialog-ready')),
      (text) => text.includes('dialog-ready'),
    );

    await waitFor(() => isRemoteControlSession() === true && getDraftHostScope() === 'remote:studio-1');

    let pickPromise!: Promise<string | null>;
    act(() => {
      pickPromise = pickFolder('work');
    });

    await waitFor(() => document.querySelector('[role="dialog"]') !== null);
    const dialog = document.querySelector<HTMLElement>('[role="dialog"]')!;
    await waitFor(() => dialog.textContent?.includes('workspace') === true);

    // Switch back to local Mac via live remote update while RemoteFolderDialog is open.
    act(() => {
      api!.emitLive({ type: 'remote', state: localState });
    });

    expect(await pickPromise).toBeNull();
    await waitFor(() => document.querySelector('[role="dialog"]') === null);
    expect(getDraftHostScope()).toBe('local');
  });
});

describe('Host-scoped Chat/Work drafts & Work folder isolation', () => {
  it('isolates draft text, attachments, placeEpoch writes, and Work folder per host and preserves each host bucket across switches', async () => {
    const localState = makeRemoteState({ isRemoteSession: false });
    const remoteStudioState = makeRemoteState({
      isRemoteSession: true,
      active: {
        mode: 'remote-control',
        status: 'connected',
        hostId: 'studio-1',
        hostName: 'Mac Studio',
        hostAddress: '192.168.1.42:8443',
        pqGroup: PQ_TLS_GROUP,
        error: null,
      },
    });

    const localAttachment: DraftAttachment = {
      id: 'att-local-1',
      kind: 'file',
      name: 'local-secret.txt',
      bytes: 12,
      numbered: 16,
      text: 'local secret',
    };
    const remoteAttachment: DraftAttachment = {
      id: 'att-studio-1',
      kind: 'file',
      name: 'studio-notes.txt',
      bytes: 12,
      numbered: 16,
      text: 'studio notes',
    };

    api = stubApi(
      {
        '/remote/state': localState,
        '/chat/conversations': { conversations: [] },
        '/chat/commands': { commands: [] },
        '/home': { home: '/Users/me' },
      },
      {
        chat: {
          host: {
            ...READY_CHAT_HOST,
            modes: {
              ...READY_CHAT_HOST.modes,
              work: { ...READY_CHAT_HOST.modes.chat },
            },
          },
        },
      },
    );

    // Seed local draft, attachment, and Work folder before rendering Chat in Work mode.
    setDraftHostScope('local');
    writeDraft(NEW_PLACE, 'Local unsent prompt');
    writeAttachments(NEW_PLACE, [localAttachment]);
    chooseFolder({ kind: 'folder', path: '/Users/me/repo' });
    const localEpoch = placeEpoch(NEW_PLACE);

    page = await renderPage(
      createElement(
        MemoryRouter,
        { initialEntries: ['/chat?mode=work'] },
        createElement(RemoteFolderDialog),
        createElement(Routes, null, createElement(Route, { path: '/chat', element: createElement(Chat) })),
      ),
      (text) => text.includes('repo') && text.includes('local-secret.txt'),
    );

    const composer = (): HTMLTextAreaElement =>
      page!.container.querySelector<HTMLTextAreaElement>('textarea[aria-label]')!;
    expect(composer().value).toBe('Local unsent prompt');
    expect(chosenFolder()).toEqual({ kind: 'folder', path: '/Users/me/repo' });

    // Switch active host to remote Mac Studio via live push -> local draft/attachments/Work folder must NOT leak.
    act(() => {
      api!.emitLive({ type: 'remote', state: remoteStudioState });
    });

    await waitFor(() => getDraftHostScope() === 'remote:studio-1');
    await waitFor(() => composer().value === '');
    expect(readDraft(NEW_PLACE)).toBe('');
    expect(readAttachments(NEW_PLACE)).toEqual([]);
    expect(chosenFolder()).toBeNull();
    expect(page.text()).not.toContain('local-secret.txt');
    expect(page.text()).not.toContain('/Users/me/repo');

    // A stale async write captured with the previous host's epoch must NOT write into Mac Studio's bucket.
    writeAttachments(NEW_PLACE, [localAttachment], localEpoch);
    expect(readAttachments(NEW_PLACE)).toEqual([]);

    // Write a separate draft, attachment, and Work folder on Mac Studio.
    act(() => {
      writeDraft(NEW_PLACE, 'Mac Studio prompt');
      writeAttachments(NEW_PLACE, [remoteAttachment]);
      chooseFolder({ kind: 'folder', path: '/Users/studio/ml-bench' });
    });

    await waitFor(() => composer().value === 'Mac Studio prompt');
    await waitFor(() => page!.text().includes('ml-bench') && page!.text().includes('studio-notes.txt'));
    expect(chosenFolder()).toEqual({ kind: 'folder', path: '/Users/studio/ml-bench' });

    // Switch back to This Mac -> original local draft, attachment, and Work folder are preserved.
    act(() => {
      api!.emitLive({ type: 'remote', state: localState });
    });

    await waitFor(() => getDraftHostScope() === 'local');
    await waitFor(() => composer().value === 'Local unsent prompt');
    await waitFor(() => page!.text().includes('repo') && page!.text().includes('local-secret.txt'));
    expect(readDraft(NEW_PLACE)).toBe('Local unsent prompt');
    expect(readAttachments(NEW_PLACE)).toEqual([localAttachment]);
    expect(chosenFolder()).toEqual({ kind: 'folder', path: '/Users/me/repo' });
    expect(page.text()).not.toContain('studio-notes.txt');
    expect(page.text()).not.toContain('ml-bench');
  });

  it('preserves unsent message, attachments, and failure notice in the originating host bucket when switching hosts mid-send', async () => {
    const localState = makeRemoteState({ isRemoteSession: false });
    const remoteStudioState = makeRemoteState({
      isRemoteSession: true,
      active: {
        mode: 'remote-control',
        status: 'connected',
        hostId: 'studio-1',
        hostName: 'Mac Studio',
        hostAddress: '192.168.1.42:8443',
        pqGroup: PQ_TLS_GROUP,
        error: null,
      },
    });
    const localAttachment: DraftAttachment = {
      id: 'att-mid-send-1',
      kind: 'file',
      name: 'local-mid-send.txt',
      bytes: 14,
      numbered: 18,
      text: 'important data',
    };

    const pendingCreate = deferred(STUB_FAILURE);
    const calls: ApiCall[] = [];
    api = stubApi(
      {
        '/remote/state': localState,
        '/chat/conversations': { conversations: [] },
        '/chat/commands': { commands: [] },
        '/home': { home: '/Users/me' },
        'POST /chat/conversations': pendingCreate.body,
      },
      {
        onCall: (call) => calls.push(call),
        chat: { host: READY_CHAT_HOST },
      },
    );

    setDraftHostScope('local');
    writeDraft(NEW_PLACE, 'Do not lose this message');
    writeAttachments(NEW_PLACE, [localAttachment]);

    page = await renderPage(
      createElement(
        MemoryRouter,
        { initialEntries: ['/chat?mode=chat'] },
        createElement(RemoteFolderDialog),
        createElement(Routes, null, createElement(Route, { path: '/chat', element: createElement(Chat) })),
      ),
      (text) => text.includes('local-mid-send.txt'),
    );

    const composer = (): HTMLTextAreaElement =>
      page!.container.querySelector<HTMLTextAreaElement>('textarea[aria-label]')!;
    expect(composer().value).toBe('Do not lose this message');

    // Submit the message while POST /chat/conversations stays pending.
    const sendBtn = byRole(page.container, 'button', CHAT.send);
    expect(sendBtn).not.toBeNull();
    await act(async () => sendBtn!.click());

    await waitFor(() => calls.some((c) => c.method === 'POST' && c.path === '/api/chat/conversations'));
    await waitFor(() => composer().value === '');

    // Switch host scope to remote Mac Studio before the RPC settles.
    act(() => {
      api!.emitLive({ type: 'remote', state: remoteStudioState });
    });
    await waitFor(() => getDraftHostScope() === 'remote:studio-1');
    expect(composer().value).toBe('');

    // Reject/fail the in-flight RPC (simulating cancellation on port swap).
    await act(async () => pendingCreate.release());
    await waitFor(() => readDraftInScope('local', NEW_PLACE) === 'Do not lose this message');

    // Remote Mac Studio composer must remain completely clean (no leaked draft, attachments, or failure strip).
    expect(getDraftHostScope()).toBe('remote:studio-1');
    expect(composer().value).toBe('');
    expect(readDraft(NEW_PLACE)).toBe('');
    expect(readAttachments(NEW_PLACE)).toEqual([]);
    expect(readFailed(NEW_PLACE)).toBeNull();
    expect(page.text()).not.toContain('Do not lose this message');
    expect(page.text()).not.toContain('local-mid-send.txt');
    expect(page.text()).not.toContain(CHAT.sendErrors.other[0]);

    // Originating 'local' bucket holds restored draft, attachments, and failure notice.
    expect(readAttachmentsInScope('local', NEW_PLACE)).toEqual([localAttachment]);
    expect(readFailedInScope('local', NEW_PLACE)).toMatchObject({
      text: 'Do not lose this message',
      files: [localAttachment],
      restored: true,
      strip: { tone: 'danger', text: CHAT.sendErrors.other[0] },
    });

    // Switching back to This Mac surfaces the restored draft, attachment, and failure notice without auto-resending.
    act(() => {
      api!.emitLive({ type: 'remote', state: localState });
    });
    await waitFor(() => getDraftHostScope() === 'local');
    await waitFor(() => composer().value === 'Do not lose this message');
    await waitFor(() => page!.text().includes('local-mid-send.txt') && page!.text().includes(CHAT.sendErrors.other[0]));
    expect(calls.filter((c) => c.method === 'POST' && c.path === '/api/chat/conversations')).toHaveLength(1);
  });

  it('preserves a failed queued message in the originating host bucket when switching hosts mid-queue, while blocking restoration for deleted conversations', async () => {
    const localState = makeRemoteState({ isRemoteSession: false });
    const remoteStudioState = makeRemoteState({
      isRemoteSession: true,
      active: {
        mode: 'remote-control',
        status: 'connected',
        hostId: 'studio-1',
        hostName: 'Mac Studio',
        hostAddress: '192.168.1.42:8443',
        pqGroup: PQ_TLS_GROUP,
        error: null,
      },
    });
    const now = Date.now();
    const busySync: ChatSync = {
      type: 'sync',
      seq: 0,
      conversation: {
        id: 'conv-busy-1',
        mode: 'chat',
        title: 'Busy chat',
        cwd: null,
        modelId: 'qwen3.5-4b',
        createdAt: now - 60_000,
        updatedAt: now - 10_000,
        hot: true,
        permissionMode: 'ask',
      },
      entries: [{ kind: 'user', ts: now - 10_000, text: 'First prompt', promptIndex: 0 }],
      turns: [],
      turn: { turnId: 'turn-1', phase: 'running', startedAt: now - 10_000, wait: null },
      interactions: [],
      notices: [],
      transcriptError: null,
      permissionMarks: [],
      runs: [],
      live: { helpers: [], agents: [], tasks: [], schedules: [], reports: [], stoppedByYou: [] },
    };

    const pendingQueue = deferred(STUB_FAILURE);
    const calls: ApiCall[] = [];
    api = stubApi(
      {
        '/remote/state': localState,
        '/chat/conversations': {
          conversations: [{ ...busySync.conversation, turns: 1 }],
        },
        '/chat/commands': { commands: [] },
        '/home': { home: '/Users/me' },
        'POST /chat/conversations/conv-busy-1/prompt': pendingQueue.body,
      },
      {
        onCall: (call) => calls.push(call),
        chat: { host: READY_CHAT_HOST, conversations: { 'conv-busy-1': busySync } },
      },
    );

    setDraftHostScope('local');
    writeDraft('conv-busy-1', 'Queued follow-up before switch');

    page = await renderPage(
      createElement(
        MemoryRouter,
        { initialEntries: ['/chat?c=conv-busy-1'] },
        createElement(RemoteFolderDialog),
        createElement(Routes, null, createElement(Route, { path: '/chat', element: createElement(Chat) })),
      ),
      (text) => text.includes('First prompt'),
    );

    const composer = (): HTMLTextAreaElement =>
      page!.container.querySelector<HTMLTextAreaElement>('textarea[aria-label]')!;
    expect(composer().value).toBe('Queued follow-up before switch');

    // Queue the follow-up while the turn is running.
    await act(async () => {
      composer().dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', bubbles: true, cancelable: true }));
    });
    await waitFor(() =>
      calls.some((c) => c.method === 'POST' && c.path === '/api/chat/conversations/conv-busy-1/prompt'),
    );
    await waitFor(() => composer().value === '');

    // Switch host to remote Mac Studio before the queue RPC rejects.
    act(() => {
      api!.emitLive({ type: 'remote', state: remoteStudioState });
    });
    await waitFor(() => getDraftHostScope() === 'remote:studio-1');

    // Fail the pending queue RPC.
    await act(async () => pendingQueue.release());
    await waitFor(() => readDraftInScope('local', 'conv-busy-1') === 'Queued follow-up before switch');

    // Remote bucket stayed untouched; local bucket preserved both draft text and failure notice.
    expect(readDraft('conv-busy-1')).toBe('');
    expect(readFailed('conv-busy-1')).toBeNull();
    expect(readFailedInScope('local', 'conv-busy-1')).toMatchObject({
      text: 'Queued follow-up before switch',
      restored: true,
      strip: { tone: 'danger', text: CHAT.sendErrors.other[0] },
    });

    // Forgetting a conversation in its own host STILL blocks stale scope-targeted restoration.
    const staleForgetEpoch = placeForgetEpochInScope('local', 'conv-busy-1');
    setDraftHostScope('local');
    forgetPlace('conv-busy-1');
    setDraftHostScope('remote:studio-1');
    const att: DraftAttachment = {
      id: 'att-deleted',
      kind: 'file',
      name: 'deleted.txt',
      bytes: 4,
      numbered: 8,
      text: 'gone',
    };
    writeAttachmentsInScope('local', 'conv-busy-1', [att], staleForgetEpoch);
    writeFailedInScope(
      'local',
      'conv-busy-1',
      { text: 'stale', files: [att], strip: { tone: 'danger', text: 'err' }, restored: false },
      staleForgetEpoch,
    );
    expect(readAttachmentsInScope('local', 'conv-busy-1')).toEqual([]);
    expect(readFailedInScope('local', 'conv-busy-1')).toBeNull();
  });
});

describe('Engine control in Remote Engine mode', () => {
  it('disables local Start engine button while remote-engine mode is active and re-enables it in local mode', async () => {
    const calls: ApiCall[] = [];
    const remoteEngineState = makeRemoteState({
      active: {
        mode: 'remote-engine',
        status: 'connected',
        hostId: 'studio-1',
        hostName: 'Mac Studio',
        hostAddress: '192.168.1.42:8443',
        pqGroup: PQ_TLS_GROUP,
        error: null,
        localProxyUrl: 'http://127.0.0.1:59001',
      },
    });
    const localState = makeRemoteState();
    const stoppedSnapshot = live({
      status: 'stopped',
      processes: [],
      supervisor: {
        state: 'stopped',
        pid: null,
        generation: 1,
        streak: 0,
        shortLivedFailures: 0,
        lastExit: null,
        healthStatus: null,
        nativeErrorCount: 0,
        nativeErrorsCapped: false,
        lastNativeErrorContext: null,
        lastNativeErrorAt: null,
        failureReason: null,
        writtenAt: Date.now(),
      },
    });

    api = stubApi(
      {
        '/host': { totalMemBytes: 64 * 1024 ** 3, diskFreeBytes: 100 * 1024 ** 3, engineControl: true },
        '/runtime/series': runtimeSeries(),
        '/models': { models: [], warnings: [], dir: '/models' },
        'POST /engine/start': { requested: 'start' },
      },
      { onCall: (call) => calls.push(call) },
    );

    page = await renderPage(
      createElement(MemoryRouter, { initialEntries: ['/engine'] }, createElement(Engine)),
      (text) => text.includes('History'),
    );

    // Push stopped local supervisor + remote-engine active state.
    await waitFor(() => {
      act(() => {
        api!.emitLive({ type: 'runtime', snapshot: stoppedSnapshot });
        api!.emitLive({ type: 'remote', state: remoteEngineState });
      });
      return byRole(page!.container, 'button', ENGINE.control.start) !== null;
    });

    const startBtn = byRole(page.container, 'button', ENGINE.control.start) as HTMLButtonElement;
    expect(startBtn.disabled).toBe(true);

    // Clicking the disabled Start button must not issue POST /api/engine/start.
    await act(async () => startBtn.click());
    expect(calls.filter((call) => call.method === 'POST' && call.path === '/api/engine/start')).toHaveLength(0);

    // Switching back to local mode clears the previous remote snapshot until the local snapshot arrives,
    // then re-enables Start engine and allows starting the local engine.
    act(() => {
      api!.emitLive({ type: 'remote', state: localState });
      api!.emitLive({ type: 'runtime', snapshot: stoppedSnapshot });
    });
    await waitFor(() => {
      const btn = byRole(page!.container, 'button', ENGINE.control.start) as HTMLButtonElement | null;
      return btn !== null && !btn.disabled;
    });

    const enabledBtn = byRole(page.container, 'button', ENGINE.control.start) as HTMLButtonElement;
    expect(enabledBtn.title).toBe('');
    await act(async () => enabledBtn.click());
    await waitFor(() => calls.some((call) => call.method === 'POST' && call.path === '/api/engine/start'));
  });

  it('shows remote host identity, live metrics, and remote-specific copy in Overview EnginePanel', async () => {
    const studioConnected = makeRemoteState({
      active: {
        mode: 'remote-engine',
        status: 'connected',
        hostId: 'studio-1',
        hostName: 'Mac Studio',
        hostAddress: '192.168.1.42:8443',
        pqGroup: PQ_TLS_GROUP,
        error: null,
        localProxyUrl: 'http://127.0.0.1:59001',
      },
    });
    const studioConnecting: RemoteState = {
      ...studioConnected,
      active: { ...studioConnected.active, status: 'connecting' },
    };
    const studioError: RemoteState = {
      ...studioConnected,
      active: { ...studioConnected.active, status: 'error', error: 'ECONNREFUSED' },
    };

    api = stubApi({
      '/metrics/summary': summary(),
      '/metrics/timeseries': timeseries([]),
      '/metrics/turns': turnsPage([turnRow('local-turn-1')]),
      '/models': { models: [], warnings: [], dir: '/models' },
      '/cache': cacheResponse(),
      '/downloads': { jobs: [] },
      '/metrics/token-activity': {
        today: '2026-11-25',
        firstDay: '2026-11-25',
        grid: { start: '2025-11-24', weeks: 53, weekStart: 'monday' },
        days: [],
        before: 0,
        stats: {
          lifetime: { tokens: 0, turns: 0, activeDays: 0 },
          peak: null,
          longestTurn: null,
          longestStreak: null,
          currentStreak: { days: 0, activeToday: false },
          lastActiveDay: null,
        },
      },
    });

    page = await renderPage(createElement(MemoryRouter, { initialEntries: ['/'] }, createElement(Overview)), (text) =>
      text.includes('Latest turns'),
    );

    const engineRegionText = (): string => byRole(page!.container, 'region', 'Engine')?.textContent ?? '';

    const runningRemote = live({
      status: 'running',
      supervisor: null,
      processes: [
        liveProcess({
          pid: 7777,
          port: 52114,
          rates: { windowMs: 10_000, outputTps: 58.2, prefillTps: 1_200 },
          models: [liveModel('qwen3-72b-studio', { inFlight: 0 })],
          turns: [],
        }),
      ],
    });

    await waitFor(() => {
      act(() => {
        api!.emitLive({ type: 'remote', state: studioConnected });
        api!.emitLive({ type: 'runtime', snapshot: runningRemote });
      });
      return engineRegionText().includes('Remote · Mac Studio · up') && engineRegionText().includes('qwen3-72b-studio');
    });

    expect(engineRegionText()).toContain('58.2');
    expect(engineRegionText()).not.toContain('App · :52114');
    // Local turn history must not leak into remote engine card's Idle line.
    expect(engineRegionText()).toContain('Idle.');
    expect(engineRegionText()).not.toContain('Last turn finished');

    // Connecting state.
    act(() => {
      api!.emitLive({ type: 'remote', state: studioConnecting });
      api!.emitLive({ type: 'runtime', snapshot: live({ status: 'starting', supervisor: null, processes: [] }) });
    });
    await waitFor(() => engineRegionText().includes('Connecting to Mac Studio…'));
    expect(engineRegionText()).toContain('Remote · Mac Studio');

    // Stopped remote engine -> never suggests starting a local engine on the Engine page.
    act(() => {
      api!.emitLive({ type: 'remote', state: studioConnected });
      api!.emitLive({ type: 'runtime', snapshot: live({ status: 'stopped', supervisor: null, processes: [] }) });
    });
    await waitFor(() => engineRegionText().includes('Inference is not running on Mac Studio.'));
    expect(engineRegionText()).toContain('Remote · Mac Studio');
    expect(engineRegionText()).not.toContain('Start it on the Engine page.');

    // Unreachable remote engine -> shows host error, never local start copy.
    act(() => {
      api!.emitLive({ type: 'remote', state: studioError });
      api!.emitLive({ type: 'runtime', snapshot: live({ status: 'unresponsive', supervisor: null, processes: [] }) });
    });
    await waitFor(() => engineRegionText().includes('Cannot reach Mac Studio.'));
    expect(engineRegionText()).toContain('Remote · Mac Studio');
    expect(engineRegionText()).toContain('ECONNREFUSED');
    expect(engineRegionText()).not.toContain('Start it on the Engine page.');
  });

  it('resets live history, clears snapshot, and bumps dataVersion when switching engine source', async () => {
    function LiveSourceProbe(): ReactElement {
      const snap = useRuntimeLive();
      const history = useLiveHistory();
      const version = useDataVersion();
      const pid = snap?.processes[0]?.pid ?? 'none';
      return createElement('div', null, `pid:${String(pid)}|hist:${String(history.length)}|ver:${String(version)}`);
    }

    const localState = makeRemoteState();
    const localState2 = makeRemoteState({ discovering: false });
    const studio1 = makeRemoteState({
      active: {
        mode: 'remote-engine',
        status: 'connected',
        hostId: 'studio-1',
        hostName: 'Mac Studio 1',
        hostAddress: '192.168.1.42:8443',
        pqGroup: PQ_TLS_GROUP,
        error: null,
      },
    });
    const studio2 = makeRemoteState({
      active: {
        mode: 'remote-engine',
        status: 'connected',
        hostId: 'studio-2',
        hostName: 'Mac Studio 2',
        hostAddress: '192.168.1.43:8443',
        pqGroup: PQ_TLS_GROUP,
        error: null,
      },
    });

    api = stubApi({});
    page = await renderPage(createElement(LiveSourceProbe), (text) => text.startsWith('pid:none|hist:0|ver:'));
    const v0 = Number(page.text().split('|ver:')[1]);
    const t0 = Date.now();

    // Establish local source + one live sample.
    await waitFor(() => {
      act(() => {
        api!.emitLive({ type: 'remote', state: localState });
        api!.emitLive({
          type: 'runtime',
          snapshot: live({ now: t0, processes: [liveProcess({ pid: 101, ts: t0 })] }),
        });
      });
      return page!.text() === `pid:101|hist:1|ver:${String(v0)}`;
    });

    // Updating remote state without changing engine source preserves history, snapshot, and dataVersion.
    act(() => {
      api!.emitLive({ type: 'remote', state: localState2 });
    });
    await act(async () => {
      await new Promise((resolve) => setTimeout(resolve, 10));
    });
    expect(page.text()).toBe(`pid:101|hist:1|ver:${String(v0)}`);

    // Switching local -> remote-engine(studio-1) resets live history, clears snapshot, and bumps dataVersion.
    act(() => {
      api!.emitLive({ type: 'remote', state: studio1 });
    });
    await waitFor(() => page!.text() === `pid:none|hist:0|ver:${String(v0 + 1)}`);

    // Record a sample on studio-1, then switch remote-engine(studio-1) -> remote-engine(studio-2).
    act(() => {
      api!.emitLive({
        type: 'runtime',
        snapshot: live({ now: t0 + 2_000, processes: [liveProcess({ pid: 202, ts: t0 + 2_000 })] }),
      });
    });
    await waitFor(() => page!.text() === `pid:202|hist:1|ver:${String(v0 + 1)}`);

    act(() => {
      api!.emitLive({ type: 'remote', state: studio2 });
    });
    await waitFor(() => page!.text() === `pid:none|hist:0|ver:${String(v0 + 2)}`);

    // Record a sample on studio-2, then switch back to local -> resets again.
    act(() => {
      api!.emitLive({
        type: 'runtime',
        snapshot: live({ now: t0 + 4_000, processes: [liveProcess({ pid: 303, ts: t0 + 4_000 })] }),
      });
    });
    await waitFor(() => page!.text() === `pid:303|hist:1|ver:${String(v0 + 2)}`);

    act(() => {
      api!.emitLive({ type: 'remote', state: localState });
    });
    await waitFor(() => page!.text() === `pid:none|hist:0|ver:${String(v0 + 3)}`);
  });

  it('caps seriesStarts against huge or malformed bucket spans without hanging', () => {
    expect(seriesStarts({ range: { from: 0, to: 1_000_000_000_000 }, bucketMs: 1 })).toEqual([]);
    expect(seriesStarts({ range: { from: Number.NaN, to: 100 }, bucketMs: 1 })).toEqual([]);
    expect(seriesStarts({ range: { from: 0, to: Number.POSITIVE_INFINITY }, bucketMs: 60_000 })).toEqual([]);
    expect(seriesStarts({ range: { from: 100, to: 50 }, bucketMs: 10 })).toEqual([]);
    expect(seriesStarts({ range: { from: 0, to: 100 }, bucketMs: 0 })).toEqual([]);
    expect(seriesStarts({ range: { from: 1e16, to: 1e16 + 100 }, bucketMs: 1 })).toEqual([]);
    expect(seriesStarts({ range: { from: 0, to: 60 * 60_000 }, bucketMs: 60_000 })).toHaveLength(60);
  });
});

describe('useRemoteState stale mutation & live precedence guards', () => {
  function RemoteStateProbe(): ReactElement {
    const { data } = useRemoteState();
    if (data === null) return createElement('div', null, 'remote:none');
    return createElement(
      'div',
      null,
      `remote:${data.active.mode}:${data.active.hostId ?? 'local'}:${data.discovering ? 'discovering' : 'idle'}`,
    );
  }

  function remoteControlFor(hostId: string, hostName: string, discovering = false): RemoteState {
    return makeRemoteState({
      isRemoteSession: true,
      discovering,
      active: {
        mode: 'remote-control',
        status: 'connected',
        hostId,
        hostName,
        hostAddress: '192.168.1.42:8443',
        pqGroup: PQ_TLS_GROUP,
        error: null,
      },
    });
  }

  it('ignores late mutation responses draining from a retired connection generation without reverting draftHostScope', async () => {
    const localState = makeRemoteState({ isRemoteSession: false, discovering: false });
    const studio1State = remoteControlFor('studio-1', 'Mac Studio 1', true);
    const studio2State = remoteControlFor('studio-2', 'Mac Studio 2', false);

    const pendingGen1Connect = deferred(studio1State);
    const gen1Calls: ApiCall[] = [];
    const api1 = stubApi(
      {
        '/remote/state': localState,
        'POST /remote/connect': pendingGen1Connect.body,
      },
      { onCall: (call) => gen1Calls.push(call) },
    );

    const pendingGen2Discover = deferred(studio2State);
    const gen2Calls: ApiCall[] = [];
    let api2: StubbedApi | undefined;
    let api3: StubbedApi | undefined;

    try {
      page = await renderPage(createElement(RemoteStateProbe), (text) => text === 'remote:local:local:idle');
      expect(getDraftHostScope()).toBe('local');

      // Start connectRemoteHost on generation N and wait for it to reach the retired port.
      const lateConnectPromise = connectRemoteHost({ mode: 'remote-control', hostId: 'studio-1' });
      await waitFor(() => gen1Calls.some((c) => c.method === 'POST' && c.path === '/api/remote/connect'));

      // Swap port via connectDashboardApi (generation N+1) and deliver studio-2 remote state.
      act(() => {
        api2 = stubApi(
          {
            '/remote/state': studio2State,
            'POST /remote/discover': pendingGen2Discover.body,
          },
          { onCall: (call) => gen2Calls.push(call) },
        );
        api = api2;
      });

      await waitFor(() => page!.text() === 'remote:remote-control:studio-2:idle');
      await waitFor(() => getDraftHostScope() === 'remote:studio-2');
      expect(isRemoteControlSession()).toBe(true);

      // Now let the retired generation-N mutation drain with old studio-1 RemoteState.
      await act(async () => {
        pendingGen1Connect.release();
        expect(await lateConnectPromise).toEqual(studio1State);
        await new Promise((resolve) => setTimeout(resolve, 20));
      });

      // Generation N+1's state and draftHostScope must remain untouched.
      expect(page.text()).toBe('remote:remote-control:studio-2:idle');
      expect(getDraftHostScope()).toBe('remote:studio-2');
      expect(isRemoteControlSession()).toBe(true);

      // Repeat for swapping back to local (generation N+2) while generation N+1 triggerRemoteDiscover is in flight.
      const lateDiscoverPromise = triggerRemoteDiscover();
      await waitFor(() => gen2Calls.some((c) => c.method === 'POST' && c.path === '/api/remote/discover'));

      act(() => {
        api3 = stubApi({ '/remote/state': localState });
        api = api3;
      });

      await waitFor(() => page!.text() === 'remote:local:local:idle');
      await waitFor(() => getDraftHostScope() === 'local');
      expect(isRemoteControlSession()).toBe(false);

      await act(async () => {
        pendingGen2Discover.release();
        expect(await lateDiscoverPromise).toEqual(studio2State);
        await new Promise((resolve) => setTimeout(resolve, 20));
      });

      expect(page.text()).toBe('remote:local:local:idle');
      expect(getDraftHostScope()).toBe('local');
      expect(isRemoteControlSession()).toBe(false);
    } finally {
      // Unmount and tear down the active stub first so retired stubs don't disrupt cleanup.
      page?.unmount();
      page = undefined;
      api = undefined;
      if (api3 !== undefined) {
        api3();
        await api3.closed;
      }
      if (api2 !== undefined) {
        api2();
        await api2.closed;
      }
      api1();
      await api1.closed;
    }
  });

  it('prefers a newer same-generation live remote push over both a slower older mutation reply and a slower initial GET', async () => {
    const staleInitialLocal = makeRemoteState({ isRemoteSession: false, discovering: false });
    const olderMutationState = remoteControlFor('studio-1', 'Mac Studio 1', true);
    const fresherLiveState = remoteControlFor('studio-2', 'Mac Studio 2', false);

    const pendingInitialGet = deferred(staleInitialLocal);
    const pendingDiscover = deferred(olderMutationState);
    const calls: ApiCall[] = [];
    api = stubApi(
      {
        '/remote/state': pendingInitialGet.body,
        'POST /remote/discover': pendingDiscover.body,
      },
      { onCall: (call) => calls.push(call) },
    );

    page = await renderPage(createElement(RemoteStateProbe), (text) => text === 'remote:none');
    await waitFor(() => calls.some((c) => c.method === 'GET' && c.path === '/api/remote/state'));

    // Start an older mutation while initial GET is also pending.
    const discoverPromise = triggerRemoteDiscover();
    await waitFor(() => calls.some((c) => c.method === 'POST' && c.path === '/api/remote/discover'));

    // Deliver a fresher live push on the same generation before either the mutation or initial GET answers.
    await waitFor(() => {
      act(() => {
        api!.emitLive({ type: 'remote', state: fresherLiveState });
      });
      return page!.text() === 'remote:remote-control:studio-2:idle';
    });
    expect(getDraftHostScope()).toBe('remote:studio-2');
    expect(isRemoteControlSession()).toBe(true);

    // Release the slower older mutation reply -> must NOT overwrite the fresher live state.
    await act(async () => {
      pendingDiscover.release();
      expect(await discoverPromise).toEqual(olderMutationState);
      await new Promise((resolve) => setTimeout(resolve, 20));
    });
    expect(page.text()).toBe('remote:remote-control:studio-2:idle');
    expect(getDraftHostScope()).toBe('remote:studio-2');
    expect(isRemoteControlSession()).toBe(true);

    // Release the slower initial GET /api/remote/state reply -> live state must still take precedence.
    await act(async () => {
      pendingInitialGet.release();
      await new Promise((resolve) => setTimeout(resolve, 20));
    });
    expect(page.text()).toBe('remote:remote-control:studio-2:idle');
    expect(getDraftHostScope()).toBe('remote:studio-2');
    expect(isRemoteControlSession()).toBe(true);
  });

  it('settles a Work folder attachment checking placeholder in the originating host bucket across a host switch', async () => {
    const pendingCheck = deferred({ ok: true, name: 'shared-lib', path: '/Users/me/shared-lib' });
    api = stubApi({
      '/chat/work/attach-folder': pendingCheck.body,
    });

    setDraftHostScope('local');
    const startedScope = getDraftHostScope();
    const forgetEpoch = placeForgetEpochInScope(startedScope, NEW_PLACE);

    // Start addFolderDraft on 'local' using the exact scope-targeted callbacks wired in chat.tsx.
    const checkPromise = addFolderDraft('/Users/me/shared-lib', {
      read: () => readAttachmentsInScope(startedScope, NEW_PLACE),
      write: (items) => {
        writeAttachmentsInScope(startedScope, NEW_PLACE, items, forgetEpoch);
      },
    });

    // Placeholder ('checking') is now inserted in 'local'.
    await waitFor(() => readAttachmentsInScope('local', NEW_PLACE).length === 1);
    expect(readAttachmentsInScope('local', NEW_PLACE)[0]).toMatchObject({
      kind: 'folder',
      path: '/Users/me/shared-lib',
      checking: true,
    });

    // User switches to Mac Studio before the folder check completes.
    setDraftHostScope('remote:studio-1');
    expect(readAttachments(NEW_PLACE)).toEqual([]);

    // Folder check settles while 'remote:studio-1' is active -> settles 'local' bucket without leaking to 'remote:studio-1'.
    pendingCheck.release();
    expect(await checkPromise).toBeNull();
    expect(readAttachmentsInScope('remote:studio-1', NEW_PLACE)).toEqual([]);

    // Switching back to 'local' shows the settled (non-checking) folder attachment, never stuck checking!
    setDraftHostScope('local');
    const settled = readAttachments(NEW_PLACE);
    expect(settled).toHaveLength(1);
    expect(settled[0]).toMatchObject({
      kind: 'folder',
      name: 'shared-lib',
      path: '/Users/me/shared-lib',
    });
    expect('checking' in settled[0]! ? settled[0].checking : undefined).not.toBe(true);
  });
});

describe('Cloudflare row and address helpers', () => {
  const cf = (overrides: Partial<CloudflareState>): CloudflareState => ({
    ...DEFAULT_CLOUDFLARE_STATE,
    oauthAvailable: true,
    tokenTemplateUrl: 'https://dash.cloudflare.com/?to=/:account/api-tokens',
    ...overrides,
  });
  const row = (state: CloudflareState): ReturnType<typeof cloudflareRowView> => cloudflareRowView(state, 'mac');

  it('gives each state its line, tone, button and hairline', () => {
    expect(row(cf({ status: 'sharing-off' }))).toMatchObject({
      line: { text: 'Pick a sharing mode first.', tone: 'quiet' },
      action: { kind: 'set-up', disabled: true },
      canTurnOff: false,
    });
    expect(row(cf({ status: 'not-set-up' })).action).toEqual({
      kind: 'set-up',
      label: 'Set up',
      via: 'browser',
      disabled: false,
    });
    expect(row(cf({ status: 'not-set-up', oauthAvailable: false })).action).toMatchObject({
      via: 'token',
    });
    expect(row(cf({ status: 'browser' }))).toMatchObject({
      line: { text: 'Finish in your browser', tone: 'live' },
      action: { kind: 'cancel' },
      progress: null,
    });
    expect(row(cf({ status: 'deploying', progress: 0.5, setUp: true }))).toMatchObject({
      line: { text: 'Deploying the relay', tone: 'live' },
      action: null,
      progress: 0.5,
      canTurnOff: false,
    });
    expect(row(cf({ status: 'warming', progress: 0.9, setUp: true })).line.text).toBe(
      'Cloudflare is setting up your address. This can take a few minutes.',
    );
    const ready = row(
      cf({
        status: 'ready',
        setUp: true,
        hostName: 'portato-relay-1a2b3c4d5e6f7a8b.alice.workers.dev',
        accountName: 'Alice',
      }),
    );
    expect(ready).toMatchObject({
      line: { text: 'Ready · portato-relay-1a2b3c4d5e6f7a8b.alice.workers.dev', tone: 'quiet' },
      action: { kind: 'copy-address' },
      canTurnOff: true,
    });
    expect(ready.details[0]).toBe('Runs in your Cloudflare account (Alice)');
    const resetsAt = Date.UTC(2026, 11, 9);
    expect(row(cf({ status: 'limit', setUp: true, limitResetsAt: resetsAt })).line).toEqual({
      text: `Cloudflare's free daily limit is used up. It resets at ${formatLocalClock(resetsAt)}.`,
      tone: 'warning',
    });
    expect(row(cf({ status: 'needs-sign-in', setUp: true, auth: 'token' })).action).toEqual({
      kind: 'sign-in',
      label: 'Sign in',
      via: 'token',
    });
    expect(row(cf({ status: 'needs-sign-in', setUp: true })).line.text).toBe(
      'Sign in to Cloudflare again to update the relay.',
    );
    const account = 'Sign in to the Cloudflare account that holds this relay (Alice).';
    expect(row(cf({ status: 'needs-sign-in', setUp: true, error: account })).line).toEqual({
      text: account,
      tone: 'warning',
    });
    expect(row(cf({ status: 'error', setUp: true, error: 'Nope.' }))).toMatchObject({
      line: { text: 'Nope.', tone: 'error' },
      action: { kind: 'retry', label: 'Try again' },
    });
    expect(row(cf({ status: 'error', error: 'Nope.' })).action).toMatchObject({
      kind: 'set-up',
      label: 'Try again',
    });
  });

  it('formats a local clock and the saved host line', () => {
    const local = new Date(2026, 11, 9, 8, 5).getTime();
    expect(formatLocalClock(local)).toBe('08:05');
    const saved = makeRemoteState().savedHosts;
    expect(saved).toEqual([]);
    const host = {
      hostId: 'h',
      name: 'Studio',
      kind: 'portato' as const,
      host: '',
      port: 0,
      addresses: [],
      scope: 'control' as const,
      pqVerified: true,
      lastConnectedAt: null,
      addedAt: 1,
      tokenLink: null,
    };
    expect(savedHostPathLine({ ...host, path: 'relay' })).toBe('Connected through Cloudflare');
    expect(savedHostPathLine({ ...host, path: 'direct' })).toBeNull();
    expect(savedHostPathLine(host)).toBeNull();
  });

  it('tells a Cloudflare address from a host name', () => {
    const key = 'A'.repeat(43);
    expect(isCloudflareAddress(`https://portato-relay-1a2b3c4d5e6f7a8b.alice.workers.dev/#k=${key}`)).toBe(true);
    expect(isCloudflareAddress(`  https://portato-relay-1a2b3c4d5e6f7a8b.alice.workers.dev/#k=${key} `)).toBe(true);
    expect(isCloudflareAddress(`https://portato-relay-1a2b3c4d5e6f7a8b.alice.workers.dev/#k=${key.slice(1)}`)).toBe(
      false,
    );
    expect(isCloudflareAddress(`https://example.com/#k=${key}`)).toBe(false);
    expect(isCloudflareAddress(`https://a.alice.workers.dev/x#k=${key}`)).toBe(false);
    expect(isCloudflareAddress('192.168.1.20')).toBe(false);
    expect(isCloudflareAddress('studio.local')).toBe(false);
    expect(relayHostName(` https://portato-relay-1a2b3c4d5e6f7a8b.alice.workers.dev/#k=${key}`)).toBe(
      'portato-relay-1a2b3c4d5e6f7a8b.alice.workers.dev',
    );
    expect(relayHostName('https://portato-relay-1a2b3c4d5e6f7a8b.alice.workers.dev')).toBe(
      'portato-relay-1a2b3c4d5e6f7a8b.alice.workers.dev',
    );
    expect(relayHostName(`not a url #k=${key}`)).toBe('');
  });
});
