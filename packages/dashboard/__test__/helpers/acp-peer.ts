/**
 * A Work or Chat agent in the test process, behind the host's `spawn`: the same replies as `fake-agent.mjs` for the
 * calls of a start, a session, a steer, a subagent message and a recap, each answered at once, and each
 * `session/prompt` held until the test ends it. No child process, no gate file, no timer: the test drives every step.
 * Each process knows only the sessions it started or loaded; a session's model and prompt count outlive it, as the
 * agent's store, but no transcript is written, so a Control Panel restart cannot find its conversations.
 * It does not model a cold load's timing or a session's folder on reload: a test of the host's load order or folder
 * check must use `fake-agent.mjs` (as chat-harness-scenario and chat-agent-guard do), or a host bug there passes here.
 *
 * A `ChatService` has no `spawn` option: its test routes `node:child_process` `spawn` through {@link peerSpawn} and
 * gives the service {@link AcpPeer.launch}.
 */

import type { ChildProcess, SpawnOptions } from 'node:child_process';
import { randomUUID } from 'node:crypto';
import { EventEmitter } from 'node:events';
import { readFileSync, realpathSync } from 'node:fs';
import { PassThrough } from 'node:stream';

import type { AgentCommand, SpawnAgent } from '../../src/chat/acp/process.js';
import type { AgentLaunch } from '../../src/chat/agent/agent-host.js';
import type { Json } from './chat-fake.js';

const MODELS = [
  { modelId: 'qwen3.5-4b', totalContextTokens: 32768 },
  { modelId: 'qwen3.5-9b', totalContextTokens: 65536 },
];
const APP_SERVERS = ['mlx_web', 'mlx_browser', 'mlx_gmail', 'mlx_logins'];
// The built-ins a Work session of the app lists, as `fake-agent.mjs` builds them.
const WORK_GATES = [
  'AlwaysOn',
  'Goal',
  'Scheduler',
  'WorkflowLaunches',
  'WorkflowManagement',
  'Hooks',
  'Plugins',
  'Feedback',
];
const BUILTINS = (
  JSON.parse(readFileSync(new URL('../fixtures/agent-builtins.json', import.meta.url), 'utf8')) as {
    commands: Array<{ name: string; description: string; hint: string | null; gate: string }>;
  }
).commands;

/** What a session keeps across processes: a later process reads it at `session/load`. */
interface StoredSession {
  model: string;
  /** Prompts that ended. */
  prompts: number;
}

/** A session in one process. */
interface PeerSession {
  id: string;
  cwd: string;
  stored: StoredSession;
  /** Started with no `agentProfile`, as `fake-agent.mjs` tells Work from Chat. */
  work: boolean;
  /** The app servers it was given, ready once the reply went. */
  servers: number;
  mcpReady: boolean;
  /** The address of each subagent still running → its id. */
  helpers: Map<string, string>;
  open: PeerPrompt | null;
}

/** A request the peer answers only at {@link Held.answer}. */
export interface Held {
  message: Json;
  answer(): void;
}

let seq = 0;
let peers = 0;
const routes = new Map<string, AcpPeer>();

/** `spawn` of `node:child_process` that starts an {@link AcpPeer} for its launch command, else the real one. */
export function peerSpawn(real: (...args: never[]) => ChildProcess) {
  return (...call: unknown[]): ChildProcess => {
    const peer = routes.get(String(call[0]));
    if (peer === undefined) return (real as (...a: unknown[]) => ChildProcess)(...call);
    // The host's own call: `spawn(command, args, options)`.
    const [command, args, options] = call as [string, string[], SpawnOptions];
    const env = Object.fromEntries(
      Object.entries(options.env ?? {}).filter((entry): entry is [string, string] => typeof entry[1] === 'string'),
    );
    return peer.spawn({ command, args, env, cwd: String(options.cwd ?? '') });
  };
}

/** One `session/prompt`, open until {@link end}. */
export class PeerPrompt {
  /** The texts `_x.ai/interject` sent into it, in order: the model reads them before {@link end}. */
  readonly steers: string[] = [];
  private steps = 0;

  constructor(
    private readonly proc: PeerProcess,
    private readonly session: PeerSession,
    private readonly id: unknown,
    /** The text of its first block, which `fake-agent.mjs` matches its scripts against. */
    readonly text: string,
  ) {}

  say(text: string): void {
    this.proc.update(this.session, 'agent_message_chunk', { content: { type: 'text', text } });
  }

  /** A subagent started in the background (`spawn_subagent`); it runs until the process ends. */
  helper(child: string): void {
    const toolCallId = `toolu_${++this.steps}`;
    const description = 'Find the flaky test';
    const address = `addr-${child}`;
    const tool = { version: 1, name: 'spawn_subagent', kind: 'task', namespace: 'grok_build', label: 'Subagent' };
    this.proc.update(this.session, 'tool_call', {
      toolCallId,
      title: 'spawn_subagent',
      rawInput: { description, prompt: description, subagent_type: 'general-purpose' },
      _meta: { 'x.ai/tool': { ...tool, read_only: false }, subagentBackground: true },
    });
    this.proc.update(
      this.session,
      'subagent_spawned',
      {
        subagent_id: child,
        parent_session_id: this.session.id,
        parent_prompt_id: randomUUID(),
        child_session_id: child,
        subagent_type: 'general-purpose',
        description,
        effective_context_source: 'new',
        model: this.session.stored.model,
        agentAddress: address,
      },
      true,
    );
    this.session.helpers.set(address, child);
    this.proc.update(this.session, 'tool_call_update', {
      toolCallId,
      status: 'completed',
      content: [{ type: 'content', content: { type: 'text', text: `Subagent ${child} started in the background` } }],
    });
  }

  end(stopReason = 'end_turn'): void {
    if (this.session.open !== this) throw new Error('prompt already ended');
    this.session.open = null;
    this.session.stored.prompts += 1;
    this.proc.send({ id: this.id, result: { stopReason, _meta: { sessionId: this.session.id } } });
  }
}

/** The agent process: newline-framed JSON-RPC on its stdin and stdout; it exits at stdin EOF or any signal. */
class PeerProcess extends EventEmitter {
  readonly stdin = new PassThrough();
  readonly stdout = new PassThrough();
  readonly stderr = new PassThrough();
  // No pid: the host starts no memory guard for it.
  readonly pid = undefined;
  /** The sessions it started or loaded. */
  readonly sessions = new Map<string, PeerSession>();
  private exited = false;

  constructor(
    private readonly peer: AcpPeer,
    readonly command: AgentCommand,
  ) {
    super();
    let buffer = '';
    this.stdin.setEncoding('utf8');
    this.stdin.on('data', (chunk: string) => {
      buffer += chunk;
      for (let nl = buffer.indexOf('\n'); nl !== -1; nl = buffer.indexOf('\n')) {
        const line = buffer.slice(0, nl);
        buffer = buffer.slice(nl + 1);
        const message = JSON.parse(line) as Json;
        // A pipe hands the line over on a later turn of the loop, never inside the host's own write.
        setImmediate(() => {
          if (!this.exited) peer.receive(this, message);
        });
      }
    });
    this.stdin.on('end', () => this.exit(0, null));
  }

  kill(signal: NodeJS.Signals = 'SIGTERM'): boolean {
    this.exit(null, signal);
    return true;
  }

  send(message: Json): void {
    if (!this.exited) this.stdout.write(`${JSON.stringify({ jsonrpc: '2.0', ...message })}\n`);
  }

  update(session: PeerSession, sessionUpdate: string, fields: Json, xai = false): void {
    this.send({
      method: xai ? '_x.ai/session_notification' : 'session/update',
      params: {
        sessionId: session.id,
        update: { sessionUpdate, ...fields },
        _meta: { eventId: `${session.id}-${++seq}`, agentTimestampMs: Date.now() },
      },
    });
  }

  private exit(code: number | null, signal: NodeJS.Signals | null): void {
    if (this.exited) return;
    this.exited = true;
    for (const session of this.sessions.values()) session.open = null;
    this.sessions.clear();
    this.stdout.end();
    this.stderr.end();
    setImmediate(() => this.emit('close', code, signal));
  }
}

export class AcpPeer {
  /** A launch for a `ChatService`: its command routes {@link peerSpawn} here. */
  readonly launch: AgentLaunch;
  readonly spawn: SpawnAgent = (command) => new PeerProcess(this, command) as unknown as ChildProcess;
  private readonly received: Json[] = [];
  private readonly stored = new Map<string, StoredSession>();
  private readonly prompts: PeerPrompt[] = [];
  private readonly promptWaiters: Array<(prompt: PeerPrompt) => void> = [];
  private readonly holds = new Map<string, Array<(held: Held) => void>>();

  constructor() {
    const command = `in-process-agent-${++peers}`;
    routes.set(command, this);
    this.launch = { command, args: [], source: 'test', tag: null, versionVerified: false };
  }

  /** Every message the host sent, in order; only those of `method` when given. */
  sent(method?: string): Json[] {
    return method === undefined ? [...this.received] : this.received.filter((m) => m.method === method);
  }

  /** The next `session/prompt` the test has not taken yet, once it came. */
  prompt(): Promise<PeerPrompt> {
    const next = this.prompts.shift();
    if (next !== undefined) return Promise.resolve(next);
    return new Promise((resolve) => this.promptWaiters.push(resolve));
  }

  /** The next request of `method` waits for its {@link Held.answer}. */
  hold(method: string): Promise<Held> {
    return new Promise((resolve) => {
      const list = this.holds.get(method) ?? [];
      list.push(resolve);
      this.holds.set(method, list);
    });
  }

  receive(proc: PeerProcess, message: Json): void {
    this.received.push(message);
    const method = typeof message.method === 'string' ? message.method : null;
    if (method === null) return;
    const held = this.holds.get(method)?.shift();
    if (held !== undefined) {
      held({ message, answer: () => this.answer(proc, method, message) });
      return;
    }
    this.answer(proc, method, message);
  }

  private answer(proc: PeerProcess, method: string, message: Json): void {
    const id = message.id;
    const params = (message.params ?? {}) as Json;
    const reply = (result: unknown): void => proc.send({ id, result });
    // As `fake-agent.mjs`, whose map lookups match only a string: an id of another type names no session.
    const sessionId = typeof params.sessionId === 'string' ? params.sessionId : null;
    const session = sessionId === null ? undefined : proc.sessions.get(sessionId);
    switch (method) {
      case 'initialize':
        return reply({
          protocolVersion: 1,
          agentCapabilities: {
            loadSession: true,
            promptCapabilities: { image: false, audio: false, embeddedContext: true },
            mcpCapabilities: { http: true, sse: true },
            sessionCapabilities: { list: {}, resume: {}, close: {} },
          },
          authMethods: [{ id: 'xai.api_key', name: 'xai.api_key' }],
          _meta: {
            'x.ai/pluginDirs': true,
            'x.ai/workflowControl': true,
            agentVersion: '1.0.45',
            modelState: modelsBlock(MODELS[0]!.modelId),
          },
        });
      case 'session/new':
      case 'session/load': {
        const loaded = method === 'session/load';
        const created = loaded ? sessionId : randomUUID();
        if (created === null || typeof params.cwd !== 'string') {
          return proc.send({ id, error: { code: -32602, message: 'Invalid params' } });
        }
        const servers = Array.isArray(params.mcpServers) ? (params.mcpServers as Json[]) : [];
        const ready = servers
          .map((server) => server.name)
          .filter((n): n is string => typeof n === 'string' && APP_SERVERS.includes(n));
        const stored = (loaded ? this.stored.get(created) : undefined) ?? { model: requestedModel(params), prompts: 0 };
        this.stored.set(created, stored);
        const s = proc.sessions.get(created) ?? {
          id: created,
          cwd: '',
          stored,
          work: true,
          servers: 0,
          mcpReady: false,
          helpers: new Map<string, string>(),
          open: null,
        };
        const meta = params._meta as Json | undefined;
        s.cwd = realCwd(params.cwd);
        s.work = !(typeof meta?.agentProfile === 'object' && meta.agentProfile !== null);
        s.servers = ready.length;
        s.mcpReady = false;
        proc.sessions.set(created, s);
        proc.update(s, 'available_commands_update', { availableCommands: commandRows(s), _meta: { tools: [] } });
        proc.send({
          method: '_x.ai/session_notification',
          params: { sessionId: created, update: { sessionUpdate: 'model_changed', model_id: stored.model } },
        });
        const detail = { sessionId: created, kind: 'build', cwd: s.cwd, currentModelId: stored.model };
        const replied = { models: modelsBlock(stored.model), configOptions: configOptions(stored.model) };
        reply(
          loaded
            ? { ...replied, _meta: { sessionId: created, 'x.ai/sessionDetail': detail } }
            : {
                sessionId: created,
                ...replied,
                _meta: { currentWorkingDirectory: s.cwd, 'x.ai/sessionDetail': detail },
              },
        );
        // The app servers it was given report ready at once: the host's start waits on no timer.
        s.mcpReady = true;
        for (const name of ready) {
          proc.send({
            method: '_x.ai/mcp/server_status',
            params: { sessionId: created, name, source: 'local', status: 'ready', reason: 'initialized', tools: null },
          });
        }
        return;
      }
      case '_x.ai/session/info':
        if (session === undefined) return proc.send({ id, error: { code: -32601, message: 'Method not found' } });
        return reply({ result: infoResult(session) });
      case '_x.ai/commands/list':
        if (session === undefined) {
          return proc.send({ id, error: { code: -32600, message: 'Invalid request', data: 'unknown session id' } });
        }
        return reply({ commands: commandRows(session), tools: [] });
      case 'session/set_model':
        if (session === undefined || !MODELS.some((m) => m.modelId === params.modelId)) {
          return proc.send({ id, error: { code: -32602, message: 'Invalid params' } });
        }
        session.stored.model = params.modelId as string;
        return reply({ _meta: { model: { Ok: session.stored.model } } });
      case 'session/prompt': {
        if (session === undefined) return proc.send({ id, error: { code: -32602, message: 'Invalid params' } });
        const blocks = Array.isArray(params.prompt) ? (params.prompt as Json[]) : [];
        const prompt = new PeerPrompt(proc, session, id, typeof blocks[0]?.text === 'string' ? blocks[0].text : '');
        session.open = prompt;
        const waiter = this.promptWaiters.shift();
        if (waiter !== undefined) waiter(prompt);
        else this.prompts.push(prompt);
        return;
      }
      case 'session/cancel':
        session?.open?.end('cancelled');
        return;
      case '_x.ai/interject': {
        if (session === undefined) return proc.send({ id, error: { code: -32602, message: 'Invalid params' } });
        // The agent runs a steer that finds no open prompt as a turn of its own; this peer runs none.
        const text = typeof params.text === 'string' ? params.text : '';
        if (session.open === null) throw new Error(`steer with no open prompt: ${text}`);
        reply({ result: { status: 'queued' } });
        proc.send({
          method: '_x.ai/session/interjection',
          params: {
            sessionId: session.id,
            text,
            ...(typeof params.interjectionId === 'string' ? { interjectionId: params.interjectionId } : {}),
          },
        });
        session.open.steers.push(text);
        return;
      }
      case '_x.ai/subagent/message': {
        if (proc.command.env.GROK_ACTIVE_AGENT_MESSAGES !== '1') {
          return proc.send({ id, error: { code: -32601, message: 'Method not found' } });
        }
        // As `fake-agent.mjs`: one text block, 1 byte to 32 KiB, to a running subagent of the session.
        const content = Array.isArray(params.content) ? (params.content as Json[]) : [];
        const text = content.length === 1 && content[0]?.type === 'text' ? content[0].text : null;
        if (typeof text !== 'string') return reply({ result: { kind: 'unsupported_content' } });
        const bytes = Buffer.byteLength(text, 'utf8');
        if (bytes === 0 || bytes > 32 * 1024) {
          return reply({ result: { kind: 'limit', maxBytes: 32 * 1024, observedBytes: bytes } });
        }
        const address = typeof params.agentAddress === 'string' ? params.agentAddress : null;
        const running = address !== null && session?.helpers.has(address) === true;
        return reply({ result: running ? { kind: 'accepted', messageId: randomUUID() } : { kind: 'rejected' } });
      }
      case '_x.ai/recap': {
        if (session === undefined) return proc.send({ id, error: { code: -32602, message: 'Invalid params' } });
        reply({ result: { ok: true } });
        if (session.stored.prompts > 0) {
          proc.update(session, 'session_recap', { summary: 'The fix is in.', auto: params.auto === true }, true);
        } else if (params.auto !== true) {
          proc.update(session, 'session_recap_unavailable', {}, true);
        }
        return;
      }
      case '_x.ai/session/delete':
        if (sessionId !== null) {
          this.stored.delete(sessionId);
          proc.sessions.delete(sessionId);
        }
        return reply({ success: true });
      default:
        if (id !== undefined) proc.send({ id, error: { code: -32601, message: 'Method not found' } });
    }
  }
}

function realCwd(cwd: string): string {
  try {
    return realpathSync(cwd);
  } catch {
    return cwd;
  }
}

function requestedModel(params: Json): string {
  const id = (params._meta as Json | undefined)?.modelId;
  return MODELS.some((m) => m.modelId === id) ? String(id) : MODELS[0]!.modelId;
}

function modelsBlock(current: string): Json {
  return {
    currentModelId: current,
    availableModels: MODELS.map((m) => ({
      modelId: m.modelId,
      name: m.modelId,
      _meta: { totalContextTokens: m.totalContextTokens },
    })),
  };
}

function configOptions(model: string): Json[] {
  return [
    {
      id: 'model',
      name: 'Model',
      category: 'model',
      type: 'select',
      currentValue: model,
      options: MODELS.map((m) => ({ value: m.modelId, name: m.modelId })),
    },
  ];
}

function commandRows(session: PeerSession): Json[] {
  const gates = session.work ? WORK_GATES : ['AlwaysOn'];
  return BUILTINS.filter((b) => gates.includes(b.gate)).map((b) => ({
    name: b.name,
    description: b.description,
    ...(b.hint === null ? {} : { input: { hint: b.hint } }),
    ...(b.name === 'deep-research' ? { _meta: { workflowSource: 'builtin' } } : {}),
  }));
}

function infoResult(session: PeerSession): Json {
  const total = MODELS.find((m) => m.modelId === session.stored.model)?.totalContextTokens ?? 32768;
  const used = 432;
  const turns = session.stored.prompts;
  return {
    sessionId: session.id,
    cwd: session.cwd,
    agentName: session.work ? 'grok-build-plan' : 'mlx-chat',
    model: session.stored.model,
    apiBackend: 'Messages',
    turns,
    turnIndex: Math.max(0, turns - 1),
    context: {
      used,
      total,
      systemPromptTokens: 432,
      toolDefinitionsCount: session.work ? 20 : 2,
      toolDefinitionsTokens: 261,
      compactionCount: 0,
      turnCount: turns,
      toolCallCount: 0,
      messageCount: turns * 2 + 1,
      messageTokens: 0,
      freeTokens: total - used,
      usagePct: Math.round((used / total) * 100),
      autoCompactThresholdPercent: 85,
      usageCategories: [
        { label: 'Skills', tokens: 94, detail: '1 skill' },
        { label: 'Workflows', tokens: 119, detail: '1 workflow' },
        ...(session.mcpReady && session.servers > 0
          ? [{ label: 'MCP servers', tokens: 61, detail: `${session.servers} server` }]
          : []),
      ],
    },
  };
}
