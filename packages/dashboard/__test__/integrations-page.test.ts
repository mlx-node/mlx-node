/**
 * @vitest-environment happy-dom
 */

/** Settings, Integrations mounted: the Gmail and GitHub rows, the inline sign-in, and the Coding tab without GitHub. */

import { act, createElement, Fragment } from 'react';
import { MemoryRouter } from 'react-router-dom';
import { afterEach, describe, expect, it } from 'vite-plus/test';

import type { ApiCall } from '../src/runtime.js';
import type { GhAuthState } from '../ui/src/lib/github-types.js';
import { cancelGmailSignIn, startGmailSignIn } from '../ui/src/lib/gmail-connect.js';
import type { GmailState } from '../ui/src/lib/gmail-types.js';
import { CodingTab } from '../ui/src/pages/settings/coding.js';
import { IntegrationsTab } from '../ui/src/pages/settings/integrations.js';
import { GmailConnectDialog } from '../ui/src/shell/gmail-connect-dialog.js';
import { byRole, READY_CHAT_HOST, renderPage, stubApi, waitFor, type RenderedPage, type StubbedApi } from './render.js';

let page: RenderedPage | undefined;
let restore: StubbedApi | undefined;

afterEach(() => {
  act(() => cancelGmailSignIn());
  page?.unmount();
  page = undefined;
  restore?.();
  restore = undefined;
  document.body.innerHTML = '';
});

const AUTH_URL = 'https://accounts.google.com/o/oauth2/v2/auth?x=1';

function gmail(change: Partial<GmailState>): GmailState {
  return { ...READY_CHAT_HOST.gmail, ...change };
}

const NOT_CONNECTED = gmail({ status: 'not-connected' });
const CONNECTED = gmail({
  status: 'connected',
  accounts: [
    {
      email: 'dana.lee@gmail.com',
      status: 'connected',
      canRead: true,
      canSend: false,
      checkedAt: Date.now(),
      useInChat: true,
      useInWork: false,
      useInPersonal: false,
      addedAt: Date.now(),
    },
  ],
});
const SIGNED_IN: GhAuthState = {
  kind: 'signed-in',
  reason: null,
  login: 'octo',
  path: '/opt/homebrew/bin/gh',
  version: '2.105.0',
  checkedAt: Date.now(),
};
const SIGNED_OUT: GhAuthState = { ...SIGNED_IN, kind: 'signed-out', reason: 'no-account', login: null };

async function mount(
  state: GmailState,
  auth: GhAuthState,
  calls: ApiCall[] = [],
  routes: Record<string, unknown> = {},
): Promise<RenderedPage> {
  restore = stubApi(
    { '/gmail': state, '/github/auth': auth, ...routes },
    { chat: { host: { ...READY_CHAT_HOST, gmail: state } }, onCall: (call) => calls.push(call) },
  );
  const tree = createElement(
    MemoryRouter,
    null,
    createElement(Fragment, null, createElement(IntegrationsTab), createElement(GmailConnectDialog)),
  );
  // Both rows say "Checking" until their state arrives.
  page = await renderPage(tree, (text) => text.includes('Gmail') && !text.includes('Checking'));
  return page;
}

function click(element: Element | null): void {
  if (element === null) throw new Error('click: no element');
  act(() => {
    (element as HTMLElement).click();
  });
}

function dialog(): Element | null {
  return document.querySelector('[role="dialog"]');
}

describe('Settings, Integrations', () => {
  it('lists Gmail and GitHub with the header, the footer and each row state', async () => {
    const shown = await mount(NOT_CONNECTED, SIGNED_IN);
    const text = shown.text();
    expect(text).toContain('Integrations');
    expect(text).toContain('Apps Portato can use in Chat, Work, Personal and Peek.');
    expect(text).toContain('Search, read and draft mail. Only you can send.');
    expect(text).toContain('octo · github.com');
    expect(text).toContain('Portato has no server.');
    expect(byRole(shown.container, 'button', 'Connect Gmail')).not.toBeNull();
  });

  it('shows a Connect started here in the row, not in the dialog', async () => {
    const calls: ApiCall[] = [];
    const shown = await mount(NOT_CONNECTED, SIGNED_IN, calls, {
      'POST /gmail/connect': {
        authUrl: AUTH_URL,
        opened: true,
        gmail: gmail({
          status: 'connecting',
          signIn: { purpose: 'connect', account: null, authUrl: AUTH_URL, startedAt: 10, expiresAt: 300_010 },
        }),
      },
    });
    click(byRole(shown.container, 'button', 'Connect Gmail'));
    await waitFor(() => shown.text().includes('Waiting for Google'));
    expect(calls.some((call) => call.method === 'POST' && call.path === '/api/gmail/connect')).toBe(true);
    expect(shown.text()).toContain('Finish in your browser');
    expect(byRole(shown.container, 'button', 'Cancel connecting Gmail')).not.toBeNull();
    expect(byRole(shown.container, 'button', 'Open again')).not.toBeNull();
    expect(dialog()).toBeNull();
  });

  it('keeps the dialog for a sign-in started elsewhere', async () => {
    await mount(NOT_CONNECTED, SIGNED_IN, [], {
      'POST /gmail/connect': { authUrl: AUTH_URL, opened: true, gmail: NOT_CONNECTED },
    });
    await act(async () => {
      await startGmailSignIn('connect');
    });
    await waitFor(() => dialog() !== null);
    expect(dialog()?.textContent).toContain('Finish in your browser');
  });

  it('opens the account behind Connected: checks, Allow sending, the switches, and Disconnect that asks first', async () => {
    const calls: ApiCall[] = [];
    const shown = await mount(CONNECTED, SIGNED_IN, calls, { 'POST /gmail/disconnect': NOT_CONNECTED });
    expect(shown.text()).toContain('dana.lee@gmail.com · Read only');
    const toggles = [...shown.container.querySelectorAll('button[aria-expanded]')];
    click(toggles.find((button) => button.getAttribute('aria-label')?.startsWith('Gmail')) ?? null);
    await waitFor(() => shown.text().includes('Use in Work'));
    expect(shown.text()).toContain('Search and read');
    expect(shown.text()).not.toContain('Send after you click Send');
    expect(byRole(shown.container, 'button', 'Allow sending from dana.lee@gmail.com')).not.toBeNull();
    click(byRole(shown.container, 'button', 'Disconnect'));
    await waitFor(() => shown.text().includes('Remove access?'));
    expect(shown.text()).toContain('Portato deletes the sign-in from the');
    click(byRole(shown.container, 'button', "Disconnect dana.lee@gmail.com and remove Portato's access"));
    await waitFor(() => calls.some((call) => call.method === 'POST' && call.path === '/api/gmail/disconnect'));
  });

  it('shows a Disconnect that could not finish, and Retry asks the disconnect route again with no account', async () => {
    const calls: ApiCall[] = [];
    const pending = gmail({ status: 'not-connected', cleanupPending: true });
    const shown = await mount(pending, SIGNED_IN, calls, { 'POST /gmail/disconnect': NOT_CONNECTED });
    expect(shown.text()).toContain('Disconnect is not finished');
    expect(byRole(shown.container, 'button', 'Connect Gmail')).toBeNull();
    click(byRole(shown.container, 'button', 'Finish disconnecting Gmail'));
    await waitFor(() => calls.some((call) => call.method === 'POST' && call.path === '/api/gmail/disconnect'));
    expect(calls.find((call) => call.path === '/api/gmail/disconnect')?.body).toBeUndefined();
  });

  it('opens the GitHub fix on its own when signed out, with the command to run', async () => {
    const shown = await mount(NOT_CONNECTED, SIGNED_OUT);
    expect(shown.text()).toContain('No account is signed in for github.com');
    expect(shown.text()).toContain('gh auth login --hostname github.com');
    expect(byRole(shown.container, 'button', 'Recheck the GitHub CLI sign-in')).not.toBeNull();
  });
});

describe('Settings, Coding', () => {
  it('keeps only Claude Code in Work', async () => {
    restore = stubApi({ '/chat/work/settings': { claudeCode: true }, '/github/auth': SIGNED_IN });
    page = await renderPage(createElement(MemoryRouter, null, createElement(CodingTab)), (text) =>
      text.includes('Claude Code in Work'),
    );
    expect(page.text()).not.toContain('GitHub');
  });
});
