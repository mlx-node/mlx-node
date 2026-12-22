/**
 * Dev-server plugin: serves the real dashboard runtime to the browser tab over Vite's HMR websocket. The tab's
 * `bridge.ts` turns that socket into the MessagePort `main.tsx` expects from the desktop preload, so the SPA runs
 * unchanged. Dev only: nothing under `ui/` imports this, and the production build never sees it.
 */

import { randomBytes } from 'node:crypto';
import { chmodSync, mkdirSync, readFileSync, realpathSync, writeFileSync } from 'node:fs';
import { join, resolve } from 'node:path';

import type { Plugin } from 'vite-plus';

import { failure } from '../../src/api/errors.js';
import type { AllowedRoot } from '../../src/chat/agent/roots.js';
import { readWorkIndexSync, workIds } from '../../src/chat/index-file.js';
import { MemorySecretStore, type SecretStore } from '../../src/chat/providers/secrets.js';
import { PROVIDER_IDS } from '../../src/chat/providers/settings.js';
import type { ProviderId } from '../../src/chat/providers/types.js';
import type { AppEnd } from '../../src/chat/types.js';
import { isLoopbackHttpOrigin } from '../../src/chat/web/http.js';
import { type RpcRuntime, serveRuntimeOverPort } from '../../src/rpc/host.js';
import type { RpcPort, RpcPortEvents } from '../../src/rpc/port.js';
import type { ChatRuntimeOptions } from '../../src/runtime.js';
import { withFakeImages } from './fake-images.js';
import { personalWorlds } from './fake-personal.js';

export const DEV_OPEN = 'mlx:dev-open';
export const DEV_RPC = 'mlx:dev-rpc';
export const DEV_RPC_REPLY = 'mlx:dev-rpc-reply';
export const DEV_CLOSE = 'mlx:dev-close';
/** The bridge asks for a folder (the desktop's native dialog), and the plugin answers with the harness folder. */
export const DEV_PICK_FOLDER = 'mlx:dev-pick-folder';
export const DEV_FOLDER = 'mlx:dev-folder';
const CLIENT_DISCONNECT = 'vite:client:disconnect';

/** Absolute path of the browser half, served by Vite under `/@fs/`. */
export const BRIDGE_FILE = join(import.meta.dirname, 'bridge.ts');

/** The component gallery: an HTML page outside `ui/`, served at {@link GALLERY_PATH}. */
export const GALLERY_PATH = '/__gallery';
const GALLERY_DIR = join(import.meta.dirname, 'gallery');

/** `gallery.html` with its entry script pointed at the absolute `/@fs/` path of `gallery.tsx`. */
export function galleryHtml(): string {
  const html = readFileSync(join(GALLERY_DIR, 'gallery.html'), 'utf8');
  return html.replaceAll('src="./gallery.tsx"', `src="/@fs${join(GALLERY_DIR, 'gallery.tsx')}"`);
}

function isGalleryUrl(url: string | undefined): boolean {
  if (url === undefined) return false;
  const query = url.indexOf('?');
  const path = query === -1 ? url : url.slice(0, query);
  return path === GALLERY_PATH || path === `${GALLERY_PATH}/`;
}

/**
 * Routes that would reach the network. They answer E_UNAVAILABLE unless `MLX_DEV_NETWORK=1`. The provider routes are
 * not here: they reach only the fake providers on 127.0.0.1, and a key must be checked to be saved.
 */
const GUARDED: ReadonlyArray<{ method: string; path: string }> = [
  { method: 'POST', path: '/api/downloads' },
  { method: 'POST', path: '/api/downloads/adopt-plan' },
  { method: 'POST', path: '/api/downloads/locate-plan' },
  { method: 'GET', path: '/api/catalog/updates' },
];

/** One connected browser tab, as the plugin sees the HMR socket's client. */
export interface HarnessClient {
  send(event: string, payload?: unknown): void;
}

/** The slice of Vite's `server.ws` the plugin uses. */
export interface HarnessChannel {
  on(event: string, listener: (data: unknown, client: HarnessClient) => void): void;
  off(event: string, listener: (data: unknown, client: HarnessClient) => void): void;
}

export interface HarnessOptions {
  /** Let the guarded routes through (a real download, the update check). Default: `MLX_DEV_NETWORK === '1'`. */
  allowNetwork?: boolean;
  /** The Chat options the served runtime was built with; checked by {@link assertHarnessChat}. */
  chat: ChatRuntimeOptions;
  /** What the folder dialog answers for each purpose: a throwaway folder in the fixture home. */
  folders?: HarnessFolders;
}

/** The folder dialog's answer per purpose; null answers "nothing chosen". */
export interface HarnessFolders {
  work: string | null;
  model: string | null;
  attach: string | null;
  skill?: string | null;
}

const NO_FOLDERS: HarnessFolders = { work: null, model: null, attach: null, skill: null };

/** The scripted stand-in for `mlx-agent`; Chat in the harness runs only on it. */
export const FAKE_AGENT_FILE = resolve(import.meta.dirname, '../../__test__/helpers/fake-agent.mjs');
/**
 * The fake agent's script in the harness, picked by a word of the prompt. Chat: "search", "read <address>", "shell",
 * "error", "long", "slow", "agent-stop" (the agent ends the turn as cancelled on its own), "untitled" (the agent writes no
 * title), "genui-trip" (a trip with a cover, tabs and a map, and a card of controls: both open as a page), "genui-broken" (an
 * answer whose view does not draw: its Fix), "genui" (an answer with two views, a stat card
 * and a choice, and a view the app builds after the turn: with no engine for it here, it shows as failed); any other
 * prompt gets a Markdown answer. Chat and Work: "retry" (the model stalls twice, then answers),
 * "retryfail" (three server errors, then the agent gives up), "picture" (Chat: the message's picture made smaller, then
 * left out of the retry the engine refused; Work: a read whose picture the agent left out), "nomodel" (the agent has no
 * model it can use: nothing runs, the answer ends "No model answered" with its words), "hookstop" (after the answer two
 * stop hooks run 4 s: the wait line from 1 s, then "Hook failed" for the lint hook, counted on the same row when sent
 * again, and the other hook's note), "hookblock" (a prompt hook blocks the message after 1.5 s: its note, then "Stopped
 * by a hook."). Work: "hookdeny" (a hook blocks `rm -rf build`: the row reads "Blocked · by a hook" with the hook's
 * words), "run" (a command with an always option),
 * "write" (a file edit), "edit" (a read, then an edit with the edits-for-this-conversation option), "look" (a listing,
 * a search and a read), "risky" (a flagged command), "plan" (the model enters plan mode itself, then a plan to approve;
 * approving it leaves plan mode), "key" (a command that prints the
 * selected provider key), "auto" (three known commands, an edit, then a command that is not on Auto's list),
 * "everything" (a printf, an edit outside the folder, an MCP tool and a helper's request with no tool call),
 * "longcmd" (a long command that reads `/tmp/napi-rs-a6ih`: Auto allows it), "tmpshared" (a read under `/tmp`, then the
 * same long command on a folder its group can write: Auto asks and names it), "colors" (a `yarn test` whose colored
 * output comes in three ticks 600 ms apart), "needs" (a subagent's request, the turn's own `rm -rf build/` and a workflow
 * helper's `cargo publish`; the subagent gives up after 30 s and its card closes as withdrawn), "diff" (five edits with
 * their diffs, each asking: a change, a replace-all with two matches, a new file, a whole-file write, an edit that
 * fails), "leftpad" (an `npm install left-pad` to deny with a note: with one the agent goes on with `pnpm add
 * left-pad`, with a plain Deny the answer ends), "background" (a dev server for 10 min, a build watch that ends after
 * 2 min and wakes the agent, a subagent that ends after 45 s and a schedule for 10 min that fires once at 25 s (its
 * run is a subagent for 20 s; Delete on the rail removes it, also once paused): the process stays for them, and a
 * settings change or an engine restart waits; each wake row names what ended from its first line; Stop on the rail
 * kills the dev server or the build watch, and the agent wakes to hear of it; the subagent ticks
 * every 2 s for 20 s, its context climbing to 86% with 1 error, then is quiet until its end; the build watch prints
 * seven lines from 4 s, then the agent wakes once to read them), "ended" (`npm test`
 * and `cargo build` end after 3 s and 5 s with no wake of their own; 7 s in, the agent reports both in one turn whose
 * row reads "2 commands ended: npm test, cargo build" once it ends), "question" (three questions on one card: a single
 * pick with a Recommended option, checks to pick any of, a yes or no; the answer becomes the row "Asked 3 questions"),
 * "interview" (the model enters plan mode itself, then asks two questions: layouts whose previews show under the list,
 * and pages to pick any of; the card adds Talk it over and Plan now, and the row says which one you chose),
 * "mcp" (the MCP server "github" asks for input: a form of eight fields, its answer the line "github asked for input"),
 * "signin" (the MCP server "github" asks you to open its sign-in page: Open page leaves "opened", and 3 s later the
 * server's done leaves "github · finished in the browser"),
 * "noloop" (the agent's list drops /loop: its scheduler is off for that conversation), "lateopen" (the next agent
 * process opens that conversation 40 s late, once); any other Work prompt lists the folder. The "Plan first" chip works
 * with any Work word: the fake agent enters and leaves plan mode on the prompt's `_meta.mode`, as the agent does.
 */
export const HARNESS_CHAT_SCENARIO = resolve(
  import.meta.dirname,
  '../../__test__/fixtures/chat-scenarios/chat-harness.json',
);

/**
 * The harness's temp root: `<home>/tmp`, spelled `/tmp` so the thread and the cards read as they do on a Mac, while the
 * gate reads only this folder (the fake agent runs no command). `napi-rs-a6ih` is a folder of yours with a plain Git
 * repository; `napi-rs-b7kq` can be written by its group, so Auto asks for it.
 */
export function harnessTempRoot(home: string): AllowedRoot[] {
  const top = join(home, 'tmp');
  const folder = (name: string, mode: number): void => {
    const path = join(top, name);
    for (const sub of ['.git/objects', '.git/refs/heads']) mkdirSync(join(path, sub), { recursive: true, mode: 0o755 });
    writeFileSync(join(path, '.git', 'HEAD'), 'ref: refs/heads/main\n');
    writeFileSync(join(path, '.git', 'config'), '[core]\n\trepositoryformatversion = 0\n\tbare = false\n');
    writeFileSync(join(path, 'notes.txt'), 'build notes\n');
    chmodSync(path, mode);
  };
  mkdirSync(top, { recursive: true, mode: 0o755 });
  folder('napi-rs-a6ih', 0o755);
  folder('napi-rs-b7kq', 0o775);
  const real = realpathSync(top);
  return [{ top: real, spellings: [real, '/tmp'], kind: 'temp' }];
}

/** A 60-character model name in the harness's endpoint and the agent's model list. */
export const HARNESS_LONG_MODEL = 'qwen3.6-35b-a3b-agentworld-instruct-ud-q4-k-xl-mlx-dwq-8bits';

interface HarnessModel {
  name: string;
  /** Under the fixture home's `models` folder. */
  path: string;
  base: string;
  variant: string;
  format: 'gguf' | 'mlx';
  gb: number;
}

/** The harness models whose endpoint row sees images (Qwen3.5 family): pictures in Chat, PDF pages in both modes. */
const IMAGE_MODELS = new Set(['qwen3.5-4b', 'qwen3.5-9b']);
/** `MLX_DEV_IMAGE_FAMILY`: the family the image models report (default `qwen3_5`). */
const IMAGE_FAMILY = process.env.MLX_DEV_IMAGE_FAMILY ?? 'qwen3_5';

const model = (
  name: string,
  path: string,
  base: string,
  variant: string,
  format: 'gguf' | 'mlx',
  gb: number,
): HarnessModel => ({ name, path, base, variant, format, gb });

/** The 16 GGUF builds of the real `Qwen3.6-35B-A3B` repo with their sizes in GB; with three MLX builds, 19. */
const QWEN36_GGUF: ReadonlyArray<readonly [string, number]> = [
  ['UD-IQ1_M', 11.4],
  ['UD-IQ2_XXS', 11.8],
  ['UD-IQ2_M', 11.9],
  ['UD-Q2_K_XL', 12.6],
  ['UD-IQ3_XXS', 14.1],
  ['UD-IQ3_S', 15.3],
  ['UD-Q3_K_M', 17.1],
  ['UD-Q3_K_XL', 17.2],
  ['UD-IQ4_XS', 18.2],
  ['UD-IQ4_NL', 18.5],
  ['UD-Q4_K_M', 22.7],
  ['UD-Q4_K_XL', 22.9],
  ['UD-Q5_K_M', 27.1],
  ['UD-Q5_K_XL', 27.2],
  ['UD-Q6_K_XL', 32.6],
  ['UD-Q8_K_XL', 39.1],
];

/**
 * The served models of the harness: three bases with one build each, a base with three builds in two formats, a base
 * with nineteen, a split GGUF, a base whose second copy has a long variant, and a model too small for Work. Each name is
 * also in the fake agent's model list (`chat-harness.json`).
 */
export const HARNESS_MODELS: readonly HarnessModel[] = [
  model('qwen3.5-4b', 'qwen3.5-4b', 'qwen3.5-4b', 'BF16', 'mlx', 9.3),
  model('qwen3.5-9b', 'qwen3.5-9b', 'qwen3.5-9b', 'BF16', 'mlx', 18.8),
  model(HARNESS_LONG_MODEL, HARNESS_LONG_MODEL, HARNESS_LONG_MODEL, '8-bit', 'mlx', 37.1),
  model(
    'Qwen3.8-27B-UD-Q4_K_M',
    'qwen3.8-27b-gguf/Qwen3.8-27B-UD-Q4_K_M.gguf',
    'Qwen3.8-27B',
    'UD-Q4_K_M',
    'gguf',
    16.5,
  ),
  model(
    'Qwen3.8-27B-UD-Q4_K_XL',
    'qwen3.8-27b-gguf/Qwen3.8-27B-UD-Q4_K_XL.gguf',
    'Qwen3.8-27B',
    'UD-Q4_K_XL',
    'gguf',
    17.6,
  ),
  model('qwen3.8-27b-bf16', 'qwen3.8-27b-bf16', 'Qwen3.8-27B', 'BF16', 'mlx', 55.6),
  ...QWEN36_GGUF.map(([tag, gb]) =>
    model(
      `Qwen3.6-35B-A3B-${tag}`,
      `qwen3.6-35b-a3b-gguf/Qwen3.6-35B-A3B-${tag}.gguf`,
      'Qwen3.6-35B-A3B',
      tag,
      'gguf',
      gb,
    ),
  ),
  model('qwen3.6-35b-a3b-nvfp4', 'qwen3.6-35b-a3b-nvfp4', 'Qwen3.6-35B-A3B', 'NVFP4', 'mlx', 26.5),
  model('qwen3.6-35b-a3b-mxfp8-mtp', 'qwen3.6-35b-a3b-mxfp8-mtp', 'Qwen3.6-35B-A3B', 'MXFP8', 'mlx', 39.3),
  model('qwen3.6-35b-a3b-bf16', 'qwen3.6-35b-a3b-bf16', 'Qwen3.6-35B-A3B', 'BF16', 'mlx', 71.9),
  model(
    'Qwen3.8-Flash-Next-UD-Q4_K_XL',
    'qwen3.8-flash-next-gguf/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf',
    'Qwen3.8-Flash-Next',
    'UD-Q4_K_XL',
    'gguf',
    111.3,
  ),
  model('lfm2.5-1.2b-thinking', 'lfm2.5-1.2b-thinking', 'lfm2.5-1.2b-thinking', 'BF16', 'mlx', 2.3),
  model(
    'lfm2.5-1.2b-thinking-mlx',
    'lfm2.5-1.2b-thinking-mlx',
    'lfm2.5-1.2b-thinking',
    'BF16 (lfm2.5-1.2b-thinking-mlx)',
    'mlx',
    2.3,
  ),
  model('example-small-Q4_0', 'example-small-Q4_0.gguf', 'example-small', 'Q4_0', 'gguf', 0.4),
];

/** The release the harness's fake agent reports: one that sends thinking levels, so the Thinking row shows. */
export const HARNESS_AGENT_TAG = 'mlx-agent-v0.5.2';

/**
 * Chat for the harness: the fake agent, keys in memory, the fake providers (`providerBaseUrls`, all loopback), an app
 * folder inside the fixture home, an endpoint that names {@link HARNESS_MODELS} with a throwaway token, and their fixture
 * sizes (the paths do not exist). `engineUrl` is the
 * harness's fake engine on loopback (`startHarnessEngine`): the app selects the model there before each prompt.
 */
/** A Keychain that never answers a read, as a locked one: `MLX_DEV_KEYS_DOWN=1`. */
class DownSecretStore extends MemorySecretStore {
  override get(): ReturnType<SecretStore['get']> {
    return Promise.reject(new Error('The Keychain is locked.'));
  }
}

export function harnessChatOptions(
  home: string,
  providerBaseUrls: Record<ProviderId, string>,
  engineUrl = 'http://127.0.0.1:9',
): ChatRuntimeOptions {
  const token = randomBytes(24).toString('hex');
  return {
    root: join(home, 'chat'),
    homeDir: home,
    baseEnv: { PATH: process.env.PATH ?? '/usr/bin:/bin', HOME: home, LANG: 'en_US.UTF-8' },
    agentCommand: {
      command: process.execPath,
      args: [FAKE_AGENT_FILE, HARNESS_CHAT_SCENARIO],
      tag: process.env.MLX_DEV_AGENT_TAG ?? HARNESS_AGENT_TAG,
    },
    secrets: process.env.MLX_DEV_KEYS_DOWN === '1' ? new DownSecretStore() : new MemorySecretStore(),
    providerBaseUrls,
    readEndpoint: () =>
      Promise.resolve({
        version: 1,
        pid: process.pid,
        url: engineUrl,
        token,
        models: HARNESS_MODELS.map((entry) => ({
          name: entry.name,
          path: join(home, 'models', entry.path),
          base: entry.base,
          variant: entry.variant,
          format: entry.format,
          ...(IMAGE_MODELS.has(entry.name) ? { modelType: IMAGE_FAMILY, images: true } : {}),
        })),
      }),
    modelSize: (path) => {
      const entry = HARNESS_MODELS.find((candidate) => join(home, 'models', candidate.path) === path);
      return Promise.resolve(entry === undefined ? null : Math.round(entry.gb * 1024 ** 3));
    },
  };
}

/**
 * `MLX_DEV_APP_END=no-ping|crash|signal|user`: one earlier Control Panel end, as MAIN's ledger would hand it to the next
 * panel, ending at `at` and listing every Work conversation of the fixture home. The last unfinished turn of each then
 * shows the line of that end. Anything else: no end.
 */
export function harnessAppEnds(kind: string | undefined, home: string, at: number): AppEnd[] {
  const trigger = kind === 'no-ping' || kind === 'crash' || kind === 'signal' || kind === 'user' ? kind : null;
  if (trigger === null) return [];
  let ids: string[] = [];
  try {
    ids = [...workIds(readWorkIndexSync(join(home, 'chat', 'conversations.json')))].slice(0, 8);
  } catch {
    ids = [];
  }
  return [
    {
      trigger,
      decidedAt: at - (trigger === 'no-ping' ? 2_000 : 12_000),
      exitAt: at,
      silentMs: trigger === 'no-ping' ? 120_000 : null,
      code: trigger === 'crash' ? 1 : 0,
      convs: ids,
      cancelled: ids,
    },
  ];
}

/**
 * The start refusals: Chat create and prompt spawn processes and the provider routes call provider APIs, which no route
 * guard would stop, so the harness runs only on the fake agent, with keys in memory and the providers on loopback.
 */
export function assertHarnessChat(chat: ChatRuntimeOptions | undefined): void {
  if (chat === undefined) throw new Error('dev harness: Chat options are required');
  const command = chat.agentCommand;
  if (command === undefined || command.args.length === 0 || resolve(command.args[0]!) !== FAKE_AGENT_FILE) {
    throw new Error('dev harness: Chat must run on the fake agent');
  }
  if (!(chat.secrets instanceof MemorySecretStore)) throw new Error('dev harness: keys must be kept in memory');
  const home = chat.baseEnv?.HOME;
  if (chat.homeDir === undefined || home === undefined || resolve(home) !== resolve(chat.homeDir)) {
    throw new Error('dev harness: Work must run in the fixture home');
  }
  const urls = chat.providerBaseUrls;
  if (urls === undefined || !PROVIDER_IDS.every((id) => urls[id] !== undefined && isLoopbackHttpOrigin(urls[id]))) {
    throw new Error('dev harness: every provider base URL must be a loopback http origin');
  }
}

/** `runtime` with the network routes answered locally unless `allowNetwork`. */
export function guardRuntime(runtime: RpcRuntime, allowNetwork: boolean): RpcRuntime {
  const guarded: RpcRuntime = {
    call(call, signal) {
      if (!allowNetwork) {
        const query = call.path.indexOf('?');
        const path = query === -1 ? call.path : call.path.slice(0, query);
        const method = call.method.toUpperCase();
        if (GUARDED.some((route) => route.method === method && route.path === path)) {
          return Promise.resolve(failure('E_UNAVAILABLE', 'Disabled in the dev harness'));
        }
      }
      return runtime.call(call, signal);
    },
    subscribe: (jobId, listener) => runtime.subscribe(jobId, listener),
    watchLive: (listener) => runtime.watchLive(listener),
    ...(runtime.watchChat === undefined ? {} : { watchChat: runtime.watchChat.bind(runtime) }),
    ...(runtime.watchSystemOne === undefined ? {} : { watchSystemOne: runtime.watchSystemOne.bind(runtime) }),
    ...(runtime.watchImages === undefined ? {} : { watchImages: runtime.watchImages.bind(runtime) }),
  };
  return guarded;
}

interface Channel {
  client: HarnessClient;
  events: RpcPortEvents | null;
  dispose: () => void;
  closed: boolean;
}

function channelOf(data: unknown): string | null {
  if (typeof data !== 'object' || data === null) return null;
  const channel = (data as { channel?: unknown }).channel;
  return typeof channel === 'string' && channel.length > 0 ? channel : null;
}

/**
 * Serve `runtime` to every tab that opens a channel on `ws`. Returns the detach, which also closes every channel.
 * `worldOf`: the runtime of a tab that names the start of its Personal.
 * Messages cross as JSON: RPC requests, replies and download / live events are plain data.
 */
export function attachHarness(
  ws: HarnessChannel,
  runtime: RpcRuntime,
  folders: HarnessFolders = NO_FOLDERS,
  worldOf: (scenario: string | null) => RpcRuntime = () => runtime,
): () => void {
  const channels = new Map<string, Channel>();

  const close = (id: string): void => {
    const channel = channels.get(id);
    if (channel === undefined) return;
    channels.delete(id);
    channel.closed = true;
    channel.events?.onClose();
    channel.dispose();
  };

  const onOpen = (data: unknown, client: HarnessClient): void => {
    const id = channelOf(data);
    if (id === null || channels.has(id)) return;
    const channel: Channel = { client, events: null, dispose: () => {}, closed: false };
    const port: RpcPort = {
      postMessage(message: unknown): void {
        if (!channel.closed) client.send(DEV_RPC_REPLY, { channel: id, message });
      },
      listen(events: RpcPortEvents): () => void {
        channel.events = events;
        return () => {
          if (channel.events === events) channel.events = null;
        };
      },
      close(): void {
        channel.closed = true;
        channels.delete(id);
      },
    };
    channels.set(id, channel);
    const { personal } = data as { personal?: unknown };
    channel.dispose = serveRuntimeOverPort(worldOf(typeof personal === 'string' ? personal : null), port);
  };

  const onRpc = (data: unknown): void => {
    const id = channelOf(data);
    if (id === null) return;
    channels.get(id)?.events?.onMessage((data as { message?: unknown }).message);
  };

  const onClose = (data: unknown): void => {
    const id = channelOf(data);
    if (id !== null) close(id);
  };

  const onPickFolder = (data: unknown, client: HarnessClient): void => {
    if (typeof data !== 'object' || data === null) return;
    const { requestId, purpose } = data as { requestId?: unknown; purpose?: unknown };
    if (typeof requestId !== 'string' || requestId === '' || requestId.length > 64) return;
    const path =
      purpose === 'work'
        ? folders.work
        : purpose === 'model'
          ? folders.model
          : purpose === 'attach' || purpose === 'watch'
            ? folders.attach
            : purpose === 'skill'
              ? (folders.skill ?? null)
              : null;
    client.send(DEV_FOLDER, { requestId, path });
  };

  const onDisconnect = (_data: unknown, client: HarnessClient): void => {
    for (const [id, channel] of channels) if (channel.client === client) close(id);
  };

  ws.on(DEV_OPEN, onOpen);
  ws.on(DEV_RPC, onRpc);
  ws.on(DEV_CLOSE, onClose);
  ws.on(DEV_PICK_FOLDER, onPickFolder);
  ws.on(CLIENT_DISCONNECT, onDisconnect);
  return () => {
    ws.off(DEV_OPEN, onOpen);
    ws.off(DEV_RPC, onRpc);
    ws.off(DEV_CLOSE, onClose);
    ws.off(DEV_PICK_FOLDER, onPickFolder);
    ws.off(CLIENT_DISCONNECT, onDisconnect);
    for (const id of channels.keys()) close(id);
  };
}

/** The Vite plugin: injects the bridge after the entry script and serves `runtime` over the HMR socket. */
export function devHarness(runtime: RpcRuntime, options: HarnessOptions): Plugin {
  assertHarnessChat(options.chat);
  const allowNetwork = options.allowNetwork ?? process.env.MLX_DEV_NETWORK === '1';
  const served = withFakeImages(guardRuntime(runtime, allowNetwork));
  const worlds = personalWorlds(served);
  const worldOf = (scenario: string | null): RpcRuntime => {
    const usual = process.env.MLX_DEV_PERSONAL ?? 'full';
    try {
      return worlds(scenario ?? usual);
    } catch (error) {
      console.error(error instanceof Error ? error.message : error);
      return worlds('full');
    }
  };
  return {
    name: 'mlx-node-dev-harness',
    apply: 'serve',
    transformIndexHtml: {
      order: 'post',
      handler: (_html, context) =>
        isGalleryUrl(context.originalUrl ?? context.path)
          ? []
          : [{ tag: 'script', attrs: { type: 'module', src: `/@fs${BRIDGE_FILE}` }, injectTo: 'body' }],
    },
    configureServer(server) {
      const detach = attachHarness(
        server.ws as unknown as HarnessChannel,
        served,
        options.folders ?? NO_FOLDERS,
        worldOf,
      );
      server.httpServer?.once('close', detach);
      server.middlewares.use((request, response, next) => {
        if (request.method !== 'GET' || !isGalleryUrl(request.url)) {
          next();
          return;
        }
        server.transformIndexHtml(GALLERY_PATH, galleryHtml(), request.originalUrl).then(
          (html) => {
            response.statusCode = 200;
            response.setHeader('Content-Type', 'text/html; charset=utf-8');
            response.end(html);
          },
          (err: unknown) => next(err),
        );
      });
    },
  };
}
