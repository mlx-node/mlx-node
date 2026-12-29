/**
 * GitHub in the page: the result-text copy stays byte-equal to the server's, both call shapes read, where a reference
 * leads, and what "off" and the choices of a routine mean with the accounts of Personal.
 */

import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

import { describe, expect, it } from 'vite-plus/test';

import { readsChoices } from '../ui/src/components/arc-x/agent-routines/routine-plan.js';
import { readsText } from '../ui/src/components/arc-x/agent-routines/routine-words.js';
import { errorText, formatListText, parseGithubResultText } from '../ui/src/lib/github-result-text.js';
import { githubCallOf, parseGithubCall } from '../ui/src/lib/github-tools.js';
import { checksDetail, githubErrorText, githubPage } from '../ui/src/lib/github-view.js';
import { formatErrorText } from '../ui/src/lib/gmail-result-text.js';
import type { GmailAccount, GmailState } from '../ui/src/lib/gmail-types.js';
import { onForMode, usesGmail } from '../ui/src/lib/gmail-view.js';
import type { IMessageState } from '../ui/src/lib/imessage-types.js';
import { imessageOff, imessageOnForMode } from '../ui/src/lib/imessage-view.js';

describe('the GitHub result text', () => {
  it('is byte-equal in the page and in the server', () => {
    const server = readFileSync(fileURLToPath(new URL('../src/chat/github/result-text.ts', import.meta.url)));
    const page = readFileSync(fileURLToPath(new URL('../ui/src/lib/github-result-text.ts', import.meta.url)));
    expect(page.equals(server)).toBe(true);
  });
});

describe('GitHub calls', () => {
  const list = formatListText({ query: 'flaky test', repo: null, total: 0, rows: [] });

  it('reads both shapes and nothing else', () => {
    const input = { query: 'flaky test' };
    const call = { kind: 'search', query: 'flaky test', repo: null };
    const name = 'mlx_github__github_search';
    expect(parseGithubCall('use_tool', JSON.stringify({ tool_name: name, tool_input: input }))).toEqual(call);
    expect(parseGithubCall(name, JSON.stringify(input))).toEqual(call);
    expect(parseGithubCall(name, JSON.stringify({ variant: 'MCPTool', tool_name: name, tool_input: input }))).toEqual(
      call,
    );
    expect(parseGithubCall('use_tool', JSON.stringify({ tool_name: 'mlx_web__web_search', tool_input: input }))).toBe(
      null,
    );
    expect(parseGithubCall('mlx_github__github_inbox', undefined)).toEqual({ kind: 'inbox' });
  });

  it('takes only a result that answers the call, and any error', () => {
    const entry = (tool: string, input: object, output: string) =>
      githubCallOf({
        kind: 'tool',
        id: tool,
        name: tool,
        title: '',
        status: 'completed',
        input: JSON.stringify(input),
        output,
        ts: 1,
      } as Parameters<typeof githubCallOf>[0]);
    expect(entry('mlx_github__github_search', { query: 'flaky test' }, list)?.result?.kind).toBe('list');
    expect(entry('mlx_github__github_read', { ref: 'acme/rocket#1' }, list)?.result).toBe(null);
    expect(entry('mlx_github__github_read', { ref: 'acme/rocket#2' }, errorText('not-found'))?.result).toEqual(
      parseGithubResultText(errorText('not-found')),
    );
    expect(entry('mlx_github__github_read', { ref: 'acme/rocket#3' }, formatErrorText('offline'))?.result).toBe(null);
  });

  it('says what went wrong to the person, not to the model', () => {
    expect(githubErrorText('off')).toBe('GitHub is off for Personal.');
    expect(githubErrorText('bad-request')).toBe('GitHub did not answer.');
  });

  it('leads a reference to its page on github.com', () => {
    expect(githubPage('acme/rocket#12', 'pull')).toBe('https://github.com/acme/rocket/pull/12');
    expect(githubPage('acme/rocket#12', 'issue')).toBe('https://github.com/acme/rocket/issues/12');
    expect(githubPage('acme/rocket@fix/io', 'branch')).toBe('https://github.com/acme/rocket/tree/fix/io');
    expect(githubPage('acme/rocket', 'release')).toBe('https://github.com/acme/rocket');
    expect(githubPage('../rocket#1', 'pull')).toBe(null);
  });

  it('names the worst state of the checks', () => {
    expect(checksDetail({ failed: 2, running: 1, passed: 5, skipped: 0 })).toBe('2 failed');
    expect(checksDetail({ failed: 0, running: 1, passed: 5, skipped: 0 })).toBe('1 running');
    expect(checksDetail({ failed: 0, running: 0, passed: 0, skipped: 0 })).toBe('No checks');
  });
});

describe('what a routine can read', () => {
  const none = { mail: false, messages: false, github: false };

  it('offers an account only while Personal can read it, and keeps the one it has', () => {
    expect(readsChoices('routine', 'web', none)).toEqual(['web', 'private', 'nothing']);
    expect(readsChoices('task', 'web', { ...none, mail: true, github: true })).toEqual([
      'web',
      'private',
      'mail',
      'github',
      'nothing',
    ]);
    expect(readsChoices('routine', 'messages', none)).toEqual(['web', 'private', 'messages', 'nothing']);
  });

  it('offers a monitor no account', () => {
    expect(readsChoices('monitor', 'nothing', { mail: true, messages: true, github: true })).toEqual([
      'nothing',
      'web',
    ]);
  });

  it('has words for each', () => {
    expect(readsText({ reads: 'mail', target: null })).toBe('Your mail, not the web');
    expect(readsText({ reads: 'github', target: null })).toBe('GitHub, not the web');
  });
});

describe('the accounts in Settings', () => {
  const off = { useInChat: false, useInWork: false, useInPersonal: false };

  it('counts Personal as a mode of its own', () => {
    const account = { ...off, useInPersonal: true, status: 'connected', canRead: true } as GmailAccount;
    expect(usesGmail(account, 'personal')).toBe(true);
    expect(usesGmail(account, 'work')).toBe(false);
    const state = { status: 'connected', accounts: [account] } as GmailState;
    expect(onForMode(state, 'personal')).toBe(true);
    expect(onForMode(state, 'work')).toBe(false);
  });

  it('calls iMessage off only when no mode uses it', () => {
    expect(imessageOff(off as IMessageState)).toBe(true);
    expect(imessageOff({ ...off, useInPersonal: true } as IMessageState)).toBe(false);
    const ready = { ...off, useInPersonal: true, status: 'ready' } as IMessageState;
    expect(imessageOnForMode(ready, 'personal')).toBe(true);
    expect(imessageOnForMode(ready, 'work')).toBe(false);
  });
});
