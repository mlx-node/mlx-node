/**
 * @vitest-environment happy-dom
 */

import { act, createElement, Fragment, type ReactElement } from 'react';
import { MemoryRouter, Route, Routes, useLocation } from 'react-router-dom';
import { afterEach, describe, expect, it } from 'vite-plus/test';

import type { ApiCall } from '../src/runtime.js';
import { ToastStack } from '../ui/src/components/arc/toast-stack/toast-stack.js';
import { RemoteFolderDialog } from '../ui/src/components/remote-folder-dialog.js';
import { addFolderDraft } from '../ui/src/lib/attach-folder.js';
import type { DraftAttachment } from '../ui/src/lib/chat-attachments.js';
import { CHAT } from '../ui/src/lib/chat-strings.js';
import { ENGINE } from '../ui/src/lib/engine-strings.js';
import { FOLDER_PICKED_MESSAGE, PICK_FOLDER_MESSAGE, pickFolder } from '../ui/src/lib/pick-folder.js';
import {
  connectRemoteHost,
  DEFAULT_REMOTE_PORT,
  isRemoteControlSession,
  PQ_TLS_GROUP,
  triggerRemoteDiscover,
  useRemoteState,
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
import Settings from '../ui/src/pages/settings.js';
import { AppShell } from '../ui/src/shell/app-shell.js';
import { ConnectionBanner } from '../ui/src/shell/connection-banner.js';
import { footerLine } from '../ui/src/shell/status-footer.js';
import type { ShellStatus } from '../ui/src/shell/use-shell-status.js';
import { live, runtimeSeries } from './helpers/observability-fixtures.js';
import {
  byLabel,
  byRole,
  deferred,
  READY_CHAT_HOST,
  renderPage,
  sequence,
  STUB_FAILURE,
  stubApi,
  waitFor,
  type ChatSync,
  type RenderedPage,
  type StubbedApi,
} from './render.js';

function makeRemoteState(overrides: Partial<RemoteState> = {}): RemoteState {
  return {
    available: true,
    isRemoteSession: false,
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
    ...overrides,
  };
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
  it('switches host sharing mode to Full Control, starts pairing with 6-digit PIN + pairing code, and revokes a paired device', async () => {
    const initial = makeRemoteState({
      host: {
        ...makeRemoteState().host,
        hostName: 'Mac Studio',
        devices: [
          {
            id: 'dev-air',
            name: 'MacBook Air',
            scope: 'control',
            createdAt: Date.now() - 60_000,
            lastSeenAt: Date.now() - 5_000,
            connected: true,
          },
        ],
      },
    });

    const controlRunning: RemoteState = {
      ...initial,
      host: {
        ...initial.host,
        mode: 'control',
        running: true,
        boundPort: 8443,
        activeConnections: 1,
      },
    };

    const pairingSession = {
      pin: '739204',
      scope: 'control' as const,
      expiresAt: Date.now() + 180_000,
      pairingCode: 'portato-pair-v1:eyJob3N0IjoiMTkyLjE2OC4xLjI1In0',
      shortCode: 'AIR1-9988',
    };

    const pairingOpen: RemoteState = {
      ...controlRunning,
      host: {
        ...controlRunning.host,
        activePairing: pairingSession,
      },
    };

    const afterRevoke: RemoteState = {
      ...pairingOpen,
      host: {
        ...pairingOpen.host,
        devices: [],
        activeConnections: 0,
      },
    };

    const calls: ApiCall[] = [];
    api = stubApi(
      {
        '/remote/state': sequence(initial, controlRunning, pairingOpen, controlRunning, afterRevoke),
        'PUT /remote/host': controlRunning,
        'POST /remote/host/pair/start': pairingSession,
        'POST /remote/host/pair/cancel': controlRunning,
        'DELETE /remote/host/devices/dev-air': afterRevoke,
      },
      { onCall: (call) => calls.push(call) },
    );

    page = await renderPage(
      createElement(
        MemoryRouter,
        { initialEntries: ['/settings?section=remote'] },
        createElement(Settings),
        createElement(ToastStack),
      ),
      (text) => text.includes('Share This Mac') && text.includes('MacBook Air'),
    );

    // Switch sharing mode to Full Control.
    const fullControlBtn = byRole(page.container, 'button', 'Full Control');
    expect(fullControlBtn).not.toBeNull();
    await act(async () => fullControlBtn!.click());

    await waitFor(() => page!.text().includes('TLS 1.3 · X25519MLKEM768 + ML-DSA-65'));
    expect(page.text()).toContain('AIR1-9988');
    expect(page.text()).toContain('192.168.1.25:8443');
    expect(calls.some((call) => call.method === 'PUT' && call.path === '/api/remote/host')).toBe(true);

    // Start pairing and verify 6-digit PIN + pairing code appear.
    const startPairBtn = byRole(page.container, 'button', 'Pair New Device');
    expect(startPairBtn).not.toBeNull();
    await act(async () => startPairBtn!.click());

    await waitFor(() => page!.text().includes('739204'));
    expect(page.text()).toContain('portato-pair-v1:eyJob3N0IjoiMTkyLjE2OC4xLjI1In0');
    expect(page.text()).toContain('Expires in');
    expect(calls.some((call) => call.method === 'POST' && call.path === '/api/remote/host/pair/start')).toBe(true);

    // Cancel pairing.
    const cancelPairBtn = byRole(page.container, 'button', 'Cancel');
    expect(cancelPairBtn).not.toBeNull();
    await act(async () => cancelPairBtn!.click());
    await waitFor(() => calls.some((call) => call.method === 'POST' && call.path === '/api/remote/host/pair/cancel'));
    await waitFor(() => byRole(page!.container, 'button', 'Pair New Device') !== null);

    // Revoke the paired device via ConfirmPopover.
    const revokeTrigger = byRole(page.container, 'button', 'Revoke');
    expect(revokeTrigger).not.toBeNull();
    await act(async () => revokeTrigger!.click());
    await waitFor(() => document.querySelector('[data-radix-popper-content-wrapper]') !== null);
    const popover = document.querySelector<HTMLElement>('[data-radix-popper-content-wrapper]')!;
    const confirmRevoke = byRole(popover, 'button', 'Revoke');
    expect(confirmRevoke).not.toBeNull();
    await act(async () => confirmRevoke!.click());

    await waitFor(() =>
      calls.some((call) => call.method === 'DELETE' && call.path === '/api/remote/host/devices/dev-air'),
    );
    await waitFor(() => page!.text().includes('No devices paired with this Mac yet.'));
  });

  it('pairs a Bonjour-discovered Mac Studio, connects in Engine and Remote Control modes, and adds a manual mlx serve host', async () => {
    const discoveredStudio = {
      hostId: 'host-studio-1',
      name: 'Mac Studio M4 Ultra',
      addresses: ['192.168.1.42'],
      port: 8443,
      certFpPrefix: 'aabbccdd',
      capabilities: ['inference', 'control'] as ('inference' | 'control')[],
      hardware: 'M4 Ultra',
      pairingOpen: true,
      lastSeenAt: Date.now(),
    };

    const savedStudio = {
      hostId: 'host-studio-1',
      name: 'Mac Studio M4 Ultra',
      kind: 'portato' as const,
      host: '192.168.1.42',
      port: 8443,
      addresses: ['192.168.1.42'],
      certFingerprint256: 'FF:EE:DD',
      shortCode: 'STUD-4422',
      scope: 'control' as const,
      pqVerified: true,
      lastConnectedAt: null,
      addedAt: Date.now(),
    };

    const manualHost = {
      hostId: 'mlx-serve-1',
      name: 'Lab Inference Box',
      kind: 'mlx-serve' as const,
      host: '10.0.0.15',
      port: 8080,
      addresses: ['10.0.0.15'],
      baseUrl: 'http://10.0.0.15:8080',
      scope: 'inference' as const,
      pqVerified: false,
      lastConnectedAt: null,
      addedAt: Date.now(),
    };

    const s0 = makeRemoteState({ discovered: [discoveredStudio] });
    const s1 = makeRemoteState({ discovered: [discoveredStudio], savedHosts: [savedStudio] });
    const s2 = makeRemoteState({
      discovered: [discoveredStudio],
      savedHosts: [savedStudio],
      active: {
        mode: 'remote-engine',
        status: 'connected',
        hostId: savedStudio.hostId,
        hostName: savedStudio.name,
        hostAddress: '192.168.1.42:8443',
        pqGroup: PQ_TLS_GROUP,
        error: null,
        localProxyUrl: 'http://127.0.0.1:59001',
      },
    });
    const s3 = makeRemoteState({
      isRemoteSession: true,
      discovered: [discoveredStudio],
      savedHosts: [savedStudio],
      active: {
        mode: 'remote-control',
        status: 'connected',
        hostId: savedStudio.hostId,
        hostName: savedStudio.name,
        hostAddress: '192.168.1.42:8443',
        pqGroup: PQ_TLS_GROUP,
        error: null,
        localProxyUrl: null,
      },
    });
    const s4 = { ...s3, savedHosts: [savedStudio, manualHost] };

    const calls: ApiCall[] = [];
    let currentState: RemoteState = s0;
    api = stubApi(
      {
        '/remote/state': sequence(s0, s1, s2, s3, s4),
        'POST /remote/pair': savedStudio,
        'POST /remote/connect': sequence(s2, s3),
        'POST /remote/hosts/manual': manualHost,
      },
      {
        onCall: (call) => {
          calls.push(call);
          if (call.method === 'POST' && call.path === '/api/remote/pair') currentState = s1;
          if (call.method === 'POST' && call.path === '/api/remote/hosts/manual') currentState = s4;
        },
      },
    );

    page = await renderPage(
      createElement(
        MemoryRouter,
        { initialEntries: ['/settings?section=remote'] },
        createElement(Settings),
        createElement(ToastStack),
      ),
      (text) => text.includes('Mac Studio M4 Ultra') && text.includes('Pairing open'),
    );

    // Open Pair dialog from the discovered peer row.
    const pairPeerBtn = byRole(page.container, 'button', 'Pair…');
    expect(pairPeerBtn).not.toBeNull();
    await act(async () => pairPeerBtn!.click());

    await waitFor(() => document.querySelector('[role="dialog"]') !== null);
    const pairDialog = document.querySelector<HTMLElement>('[role="dialog"]')!;
    expect(pairDialog.textContent).toContain('Pair with Mac Studio M4 Ultra');
    const hostInput = byLabel(pairDialog, 'Host') as HTMLInputElement;
    expect(hostInput.value).toBe('192.168.1.42');

    const pinInput = byLabel(pairDialog, '6-Digit PIN') as HTMLInputElement;
    setInputValue(pinInput, '654321');

    const codeInput = byLabel(pairDialog, 'Verification code') as HTMLInputElement;
    expect(codeInput).not.toBeNull();
    expect(codeInput.value).toBe('');
    setInputValue(codeInput, 'a1b2 c3d4');

    const submitPair = byRole(pairDialog, 'button', 'Pair');
    expect(submitPair).not.toBeNull();
    await act(async () => submitPair!.click());

    await waitFor(() => calls.some((call) => call.method === 'POST' && call.path === '/api/remote/pair'));
    const pairCall = calls.find((call) => call.method === 'POST' && call.path === '/api/remote/pair');
    expect(pairCall?.body).toMatchObject({
      host: '192.168.1.42',
      port: 8443,
      pin: '654321',
      scope: 'control',
      expectedShortCode: 'A1B2-C3D4',
    });
    await waitFor(() => document.querySelector('[role="dialog"]') === null);
    await waitFor(() => page!.text().includes('STUD-4422'));

    // Connect saved host in Remote Engine mode.
    const savedGroup = byRole(page.container, 'group', 'Saved hosts')!;
    const useEngineBtn = byRole(savedGroup, 'button', 'Use Engine');
    expect(useEngineBtn).not.toBeNull();
    await act(async () => useEngineBtn!.click());

    await waitFor(() => page!.text().includes('Active Engine'));
    expect(
      calls.some(
        (call) =>
          call.method === 'POST' &&
          call.path === '/api/remote/connect' &&
          (call.body as { mode?: string }).mode === 'remote-engine',
      ),
    ).toBe(true);

    // Connect saved host in Remote Control mode.
    const controlBtn = byRole(savedGroup, 'button', 'Remote Control');
    expect(controlBtn).not.toBeNull();
    await act(async () => controlBtn!.click());

    await waitFor(() => page!.text().includes('You are controlling Mac Studio M4 Ultra.'));
    expect(
      calls.some(
        (call) =>
          call.method === 'POST' &&
          call.path === '/api/remote/connect' &&
          (call.body as { mode?: string }).mode === 'remote-control',
      ),
    ).toBe(true);

    // Add manual mlx serve host.
    const addManualBtn = byRole(page.container, 'button', 'Add mlx serve…');
    expect(addManualBtn).not.toBeNull();
    await act(async () => addManualBtn!.click());
    await waitFor(() => document.querySelector('[role="dialog"]') !== null);
    const manualDialog = document.querySelector<HTMLElement>('[role="dialog"]')!;
    setInputValue(byLabel(manualDialog, 'Name') as HTMLInputElement, 'Lab Inference Box');
    setInputValue(byLabel(manualDialog, 'Server URL') as HTMLInputElement, 'http://10.0.0.15:8080');
    setInputValue(byLabel(manualDialog, 'Bearer Token (optional)') as HTMLInputElement, 'secret-token');

    await act(async () => byRole(manualDialog, 'button', 'Add Server')!.click());

    await waitFor(() => calls.some((call) => call.method === 'POST' && call.path === '/api/remote/hosts/manual'));
    const addCall = calls.find((call) => call.method === 'POST' && call.path === '/api/remote/hosts/manual');
    expect(addCall?.body).toEqual({
      name: 'Lab Inference Box',
      url: 'http://10.0.0.15:8080',
      token: 'secret-token',
    });
    expect(currentState).toBe(s4);
    await waitFor(() => page!.text().includes('Lab Inference Box'));
  });

  it('requires an 8-hex-character Verification code on Host & PIN pairing and never pre-fills it from Bonjour data', async () => {
    const discoveredStudio = {
      hostId: 'host-studio-1',
      name: 'Mac Studio M4 Ultra',
      addresses: ['192.168.1.42'],
      port: 8443,
      certFpPrefix: 'aabbccdd',
      capabilities: ['inference', 'control'] as ('inference' | 'control')[],
      hardware: 'M4 Ultra',
      pairingOpen: true,
      lastSeenAt: Date.now(),
    };

    const savedStudio = {
      hostId: 'host-studio-1',
      name: 'Mac Studio M4 Ultra',
      kind: 'portato' as const,
      host: '192.168.1.42',
      port: 8443,
      addresses: ['192.168.1.42'],
      certFingerprint256: 'AA:BB:CC:DD',
      shortCode: 'A1B2-C3D4',
      scope: 'control' as const,
      pqVerified: true,
      lastConnectedAt: null,
      addedAt: Date.now(),
    };

    const initial = makeRemoteState({ discovered: [discoveredStudio] });
    const afterPair = makeRemoteState({ discovered: [discoveredStudio], savedHosts: [savedStudio] });
    const calls: ApiCall[] = [];
    api = stubApi(
      {
        '/remote/state': sequence(initial, afterPair),
        'POST /remote/pair': savedStudio,
      },
      { onCall: (call) => calls.push(call) },
    );

    page = await renderPage(
      createElement(
        MemoryRouter,
        { initialEntries: ['/settings?section=remote'] },
        createElement(Settings),
        createElement(ToastStack),
      ),
      (text) => text.includes('Mac Studio M4 Ultra') && text.includes('Pairing open'),
    );

    await act(async () => byRole(page!.container, 'button', 'Pair…')!.click());
    await waitFor(() => document.querySelector('[role="dialog"]') !== null);
    const dialog = document.querySelector<HTMLElement>('[role="dialog"]')!;

    const codeInput = byLabel(dialog, 'Verification code') as HTMLInputElement;
    expect(codeInput).not.toBeNull();
    // Never pre-filled from unauthenticated Bonjour certFpPrefix ("aabbccdd").
    expect(codeInput.value).toBe('');
    expect(codeInput.required).toBe(true);
    expect(codeInput.placeholder).toBe('A1B2-C3D4');
    expect(dialog.textContent).toContain('8-character code shown next to the PIN on the host Mac');

    const pinInput = byLabel(dialog, '6-Digit PIN') as HTMLInputElement;
    setInputValue(pinInput, '654321');

    // Empty Verification code is rejected with inline error and zero network calls.
    const submitPair = byRole(dialog, 'button', 'Pair')!;
    await act(async () => submitPair.click());
    await waitFor(() => codeInput.getAttribute('aria-invalid') === 'true');
    expect(dialog.textContent).toContain('Enter the 8-character verification code');
    expect(calls.filter((call) => call.path === '/api/remote/pair')).toHaveLength(0);

    // Invalid (non-hex / wrong-length) format is rejected with inline error.
    setInputValue(codeInput, 'ZZZZ-1234');
    await act(async () => submitPair.click());
    await waitFor(() => codeInput.getAttribute('aria-invalid') === 'true');
    expect(dialog.textContent).toContain('8 hex characters');
    expect(calls.filter((call) => call.path === '/api/remote/pair')).toHaveLength(0);

    setInputValue(codeInput, '1234');
    await act(async () => submitPair.click());
    await waitFor(() => codeInput.getAttribute('aria-invalid') === 'true');
    expect(calls.filter((call) => call.path === '/api/remote/pair')).toHaveLength(0);

    // Valid 8-hex-character code (spaces + lowercase) normalizes to uppercase XXXX-XXXX and submits.
    setInputValue(codeInput, 'a1b2 c3d4');
    await act(async () => submitPair.click());

    await waitFor(() => calls.some((call) => call.method === 'POST' && call.path === '/api/remote/pair'));
    const pairCall = calls.find((call) => call.method === 'POST' && call.path === '/api/remote/pair');
    expect(pairCall?.body).toEqual({
      host: '192.168.1.42',
      port: 8443,
      pin: '654321',
      scope: 'control',
      expectedShortCode: 'A1B2-C3D4',
    });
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

    await waitFor(() => byRole(document.body, 'button', 'Remote Control Mac Studio') !== null);
    await act(async () => byRole(document.body, 'button', 'Remote Control Mac Studio')!.click());

    await waitFor(() => byRole(page!.container, 'button', 'Host: Mac Studio · Remote') !== null);
    await waitFor(() => currentPath === '/sessions');
    expect(calls.some((call) => call.method === 'POST' && call.path === '/api/remote/connect')).toBe(true);
    expect(page.text()).toContain('Controlling Mac Studio · PQ TLS (X25519MLKEM768)');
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
    expect(byRole(page.container, 'button', 'Back to This Mac')).not.toBeNull();
    page.unmount();

    page = await renderPage(createElement(ConnectionBanner, { connected: true, remote: disconnectedState }), (text) =>
      text.includes('Disconnected from Mac Studio'),
    );
    expect(page.text()).toContain('TLS connection reset');
    const reconnectBtn = byRole(page.container, 'button', 'Reconnect');
    const backBtn = byRole(page.container, 'button', 'Back to This Mac');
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
    expect(byRole(page.container, 'button', 'Use This Mac')).not.toBeNull();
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
    const selectBtn = byRole(dialog, 'button', 'Select Folder');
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
    expect(page.text()).toContain('TLS 1.3 · X25519MLKEM768 + ML-DSA-65');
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
    expect(startBtn.title).toBe(ENGINE.control.startDisabledRemoteEngine);

    // Clicking the disabled Start button must not issue POST /api/engine/start.
    await act(async () => startBtn.click());
    expect(calls.filter((call) => call.method === 'POST' && call.path === '/api/engine/start')).toHaveLength(0);

    // Switching back to local mode re-enables Start engine and allows starting the local engine.
    act(() => {
      api!.emitLive({ type: 'remote', state: localState });
    });
    await waitFor(() => !(byRole(page!.container, 'button', ENGINE.control.start) as HTMLButtonElement).disabled);

    const enabledBtn = byRole(page.container, 'button', ENGINE.control.start) as HTMLButtonElement;
    expect(enabledBtn.title).toBe('');
    await act(async () => enabledBtn.click());
    await waitFor(() => calls.some((call) => call.method === 'POST' && call.path === '/api/engine/start'));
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
