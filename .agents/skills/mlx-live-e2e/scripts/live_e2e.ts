import { spawn, spawnSync } from 'node:child_process';
import { randomBytes } from 'node:crypto';
import {
  closeSync,
  copyFileSync,
  existsSync,
  mkdirSync,
  openSync,
  readdirSync,
  readFileSync,
  rmSync,
  statSync,
  writeFileSync,
} from 'node:fs';
import { homedir } from 'node:os';
import { basename, join, resolve } from 'node:path';

interface BenchGuard {
  elapsed_sec?: number;
  returncode?: number;
  aborted?: boolean;
  abort_reason?: string;
  peak_group_phys_footprint_bytes?: number;
  peak_group_resident_bytes?: number;
  peak_swap_delta_bytes?: number;
}

interface ProfilePhase {
  name?: string;
  totalMs?: number;
  avgUsPerToken?: number;
  count?: number;
}

interface ItlStats {
  samples?: number;
  mean?: number;
  p50?: number;
  p95?: number;
  p99?: number;
  max?: number;
  stallsOver500Ms?: number;
}

interface TurnMem {
  physFootprint?: number;
  peakPhysFootprint?: number;
  swapUsed?: number;
  diskReadBytesDelta?: number;
  memorystatusLevel?: number | null;
}

interface TurnTrace {
  clientSession?: string;
  perfMetrics?: boolean;
  promptTokens?: number;
  cachedTokens?: number;
  prefillTokens?: number;
  outputTokens?: number;
  prefixReuseLostTokens?: number;
  prefixMatchSource?: string;
  concurrency?: number;
  concurrencyPeak?: number;
  outcome?: string;
  error?: string;
  ttftMs?: number;
  prefillMs?: number;
  prefillOwnMs?: number;
  decodeElapsedMs?: number;
  decodeTps?: number;
  durationMs?: number;
  memActiveBytes?: number;
  memPeakBytes?: number;
  ttftPartsMs?: Record<string, number>;
  decodeGapCauses?: Record<string, number>;
  itlMs?: ItlStats;
  profilePhases?: ProfilePhase[];
  turnMem?: TurnMem;
  [key: string]: unknown;
}

interface RunOptions {
  model: string;
  worktree: string;
  modelsDir: string;
  maxMemory: string;
  maxSubagents: number;
  maxTurns: number;
  timeoutSec: number;
  maxFootprintGb: number;
  maxSwapDeltaMb: number;
  prefillChunkSize: number;
  outDir: string;
  promptFile: string;
  agentBin: string;
  extraServeArgs: string[];
}

function usage(): void {
  console.log(`Usage:
  oxnode live_e2e.ts run --model <MODEL_NAME> [options]
  oxnode live_e2e.ts analyze <out_dir>

Run options:
  --model <NAME>           Model ID to preload and test (required)
  --worktree <PATH>        mlx-node repo/worktree path (default: cwd)
  --models-dir <PATH>      Models directory (default: ~/models)
  --max-memory <SIZE>      mlx serve --max-memory value, or "auto" (default: auto)
  --max-subagents <N>      Concurrent subagent limit (default: 4)
  --max-turns <N>          Max orchestrator turns (default: 12)
  --timeout <SEC>          Hard wall-clock timeout in seconds (default: 900)
  --max-footprint-gb <GB>  Peak memory footprint abort ceiling in GiB (default: 60)
  --max-swap-delta-mb <MB> Swap delta abort ceiling in MiB (default: 1024)
  --out-dir <DIR>          Output directory for logs and traces
  --prompt-file <FILE>     Custom prompt file (default: standard live E2E prompt)
  --agent-bin <PATH>       Explicit path to mlx-agent binary
  --serve-arg <ARG>        Extra argument passed to mlx serve (repeatable)
  -h, --help               Show this help`);
}

function sleep(ms: number): Promise<void> {
  return new Promise((r) => setTimeout(r, ms));
}

function sanitizeName(value: string): string {
  let out = '';
  for (let i = 0; i < value.length; i++) {
    const ch = value[i];
    out += ch === '/' || ch === ':' || ch === ' ' ? '_' : ch;
  }
  return out;
}

function timestampTag(): string {
  const d = new Date();
  const pad = (n: number) => String(n).padStart(2, '0');
  return (
    `${d.getFullYear()}${pad(d.getMonth() + 1)}${pad(d.getDate())}-` +
    `${pad(d.getHours())}${pad(d.getMinutes())}${pad(d.getSeconds())}`
  );
}

function discoverAgentBin(explicit: string): string {
  if (explicit) {
    if (!existsSync(explicit)) {
      throw new Error(`mlx-agent binary not found at ${explicit}`);
    }
    return explicit;
  }
  const binDir = join(homedir(), '.mlx-node', 'bin');
  const tagFile = join(binDir, 'mlx-agent.tag');
  if (existsSync(tagFile)) {
    const tag = readFileSync(tagFile, 'utf8').trim();
    for (const name of [`mlx-agent-${tag}`, tag]) {
      const cand = join(binDir, name);
      if (existsSync(cand) && statSync(cand).isFile()) return cand;
    }
  }
  if (existsSync(binDir)) {
    const candidates = readdirSync(binDir)
      .filter((n) => n.startsWith('mlx-agent-v') && !n.includes('.lease-'))
      .map((n) => {
        const full = join(binDir, n);
        return { full, mtime: statSync(full).mtimeMs };
      })
      .sort((a, b) => b.mtime - a.mtime);
    if (candidates.length > 0) return candidates[0].full;
  }
  throw new Error('Could not locate mlx-agent binary under ~/.mlx-node/bin; pass --agent-bin <path>');
}

function readSwapUsedBytes(): number {
  const res = spawnSync('sysctl', ['-n', 'vm.swapusage'], { encoding: 'utf8' });
  if (res.status !== 0 || !res.stdout) return 0;
  const text = res.stdout;
  const marker = 'used = ';
  const idx = text.indexOf(marker);
  if (idx < 0) return 0;
  const rest = text.slice(idx + marker.length).trimStart();
  let end = 0;
  while (end < rest.length && (rest[end] === '.' || (rest[end] >= '0' && rest[end] <= '9'))) {
    end++;
  }
  const num = Number.parseFloat(rest.slice(0, end));
  if (!Number.isFinite(num)) return 0;
  const unit = rest[end] ?? 'M';
  if (unit === 'G' || unit === 'g') return Math.round(num * 1024 ** 3);
  if (unit === 'K' || unit === 'k') return Math.round(num * 1024);
  return Math.round(num * 1024 ** 2);
}

function readProcessMemoryBytes(pids: number[]): { phys: number; rss: number } {
  let rss = 0;
  let phys = 0;
  for (const pid of pids) {
    if (pid <= 0) continue;
    const ps = spawnSync('ps', ['-o', 'rss=', '-p', String(pid)], { encoding: 'utf8' });
    if (ps.status === 0 && ps.stdout) {
      const kb = Number.parseInt(ps.stdout.trim(), 10);
      if (Number.isFinite(kb) && kb > 0) rss += kb * 1024;
    }
    const fp = spawnSync('footprint', ['-p', String(pid)], { encoding: 'utf8', timeout: 1500 });
    if (fp.status === 0 && fp.stdout) {
      for (const line of fp.stdout.split('\n')) {
        const key = 'phys_footprint:';
        const i = line.indexOf(key);
        if (i >= 0) {
          const parts = line
            .slice(i + key.length)
            .trim()
            .split(' ')
            .filter(Boolean);
          const num = Number.parseFloat(parts[0] ?? '');
          const unit = (parts[1] ?? '').toUpperCase();
          if (Number.isFinite(num)) {
            if (unit.startsWith('GB') || unit === 'G') phys += Math.round(num * 1024 ** 3);
            else if (unit.startsWith('MB') || unit === 'M') phys += Math.round(num * 1024 ** 2);
            else if (unit.startsWith('KB') || unit === 'K') phys += Math.round(num * 1024);
            else phys += Math.round(num);
          }
          break;
        }
      }
    }
  }
  return { phys: phys > 0 ? phys : rss, rss };
}

function extractListeningUrl(stdoutPath: string): string | null {
  if (!existsSync(stdoutPath)) return null;
  const content = readFileSync(stdoutPath, 'utf8');
  const marker = 'listening on http://';
  const idx = content.indexOf(marker);
  if (idx < 0) return null;
  const rest = content.slice(idx + 'listening on '.length);
  let end = 0;
  while (end < rest.length) {
    const ch = rest[end];
    if (ch === ' ' || ch === '\t' || ch === '\r' || ch === '\n') break;
    end++;
  }
  const first = rest.slice(0, end);
  return first.startsWith('http://') ? first : null;
}

function parseRunOptions(args: string[]): RunOptions {
  const opts: RunOptions = {
    model: '',
    worktree: process.cwd(),
    modelsDir: process.env.MLX_MODELS_DIR ?? join(homedir(), 'models'),
    maxMemory: 'auto',
    maxSubagents: 4,
    maxTurns: 12,
    timeoutSec: 900,
    maxFootprintGb: 60,
    maxSwapDeltaMb: 1024,
    prefillChunkSize: Number.parseInt(process.env.MLX_PAGED_PREFILL_CHUNK_SIZE ?? '2048', 10) || 2048,
    outDir: '',
    promptFile: '',
    agentBin: '',
    extraServeArgs: [],
  };

  for (let i = 0; i < args.length; i++) {
    const a = args[i];
    const next = () => {
      if (i + 1 >= args.length) throw new Error(`Missing value for ${a}`);
      return args[++i];
    };
    switch (a) {
      case '--model':
        opts.model = next();
        break;
      case '--worktree':
        opts.worktree = next();
        break;
      case '--models-dir':
        opts.modelsDir = next();
        break;
      case '--max-memory':
        opts.maxMemory = next();
        break;
      case '--max-subagents':
        opts.maxSubagents = Number.parseInt(next(), 10);
        break;
      case '--max-turns':
        opts.maxTurns = Number.parseInt(next(), 10);
        break;
      case '--timeout':
        opts.timeoutSec = Number.parseInt(next(), 10);
        break;
      case '--max-footprint-gb':
        opts.maxFootprintGb = Number.parseFloat(next());
        break;
      case '--max-swap-delta-mb':
        opts.maxSwapDeltaMb = Number.parseFloat(next());
        break;
      case '--out-dir':
        opts.outDir = next();
        break;
      case '--prompt-file':
        opts.promptFile = next();
        break;
      case '--agent-bin':
        opts.agentBin = next();
        break;
      case '--serve-arg':
        opts.extraServeArgs.push(next());
        break;
      case '-h':
      case '--help':
        usage();
        process.exit(0);
      default:
        throw new Error(`Unknown option: ${a}`);
    }
  }

  if (!opts.model) {
    throw new Error('--model <MODEL_NAME> is required');
  }
  opts.worktree = resolve(opts.worktree);
  if (!existsSync(join(opts.worktree, 'packages', 'cli', 'src', 'cli.ts'))) {
    throw new Error(`packages/cli/src/cli.ts not found in ${opts.worktree}`);
  }
  opts.agentBin = discoverAgentBin(opts.agentBin);
  if (!opts.outDir) {
    opts.outDir = `/tmp/mlx-live-e2e-${sanitizeName(opts.model)}-${opts.maxMemory}-${timestampTag()}`;
  }
  return opts;
}

async function runLiveE2e(opts: RunOptions): Promise<number> {
  rmSync(opts.outDir, { recursive: true, force: true });
  mkdirSync(join(opts.outDir, 'agent-home'), { recursive: true });

  // Enable /perf-metrics on for BOTH parent and every spawned subagent
  writeFileSync(
    join(opts.outDir, 'agent-home', 'config.toml'),
    '[models]\nextra_headers = { "x-mlx-perf-metrics" = "1" }\n',
  );

  const promptPath = join(opts.outDir, 'prompt.txt');
  if (opts.promptFile) {
    copyFileSync(opts.promptFile, promptPath);
  } else {
    writeFileSync(
      promptPath,
      `Deepresearch the ${opts.model} inference control flow on this device, find if there are anything we can do to optimize it, like reduce CPU <=> GPU wait and GPU computation bubble during the concurrency inference.\n\nNo need to run live profiler, yourself are already in a live session!\n`,
    );
  }

  console.log('Starting live mlx-agent E2E:');
  console.log(`  model=${opts.model}  max_memory=${opts.maxMemory}  max_subagents=${opts.maxSubagents}`);
  console.log(`  worktree=${opts.worktree}`);
  console.log(`  agent_bin=${opts.agentBin}`);
  console.log(`  out_dir=${opts.outDir}`);

  const token = `live-e2e-${randomBytes(12).toString('hex')}`;
  const serveArgs = [
    join(opts.worktree, 'packages', 'cli', 'src', 'cli.ts'),
    'serve',
    '--port',
    '0',
    `--auth-token=${token}`,
    '--models-dir',
    opts.modelsDir,
    '--preload',
    opts.model,
    '--persist-cache',
    '--persist-whole-prompt',
    '--thinking-token-budget',
    '8192',
    '--thinking-cycle-guard',
    '--thinking-levels',
  ];
  if (opts.maxMemory && opts.maxMemory !== 'auto') {
    serveArgs.push('--max-memory', opts.maxMemory);
  }
  serveArgs.push(...opts.extraServeArgs);

  const serveStdoutPath = join(opts.outDir, 'serve.stdout.log');
  const serveStderrPath = join(opts.outDir, 'serve.stderr.log');
  const serveOutFd = openSync(serveStdoutPath, 'w');
  const serveErrFd = openSync(serveStderrPath, 'w');

  const serveEnv: NodeJS.ProcessEnv = {
    ...process.env,
    NODE_OPTIONS: '--conditions=@mlx-node/source --import @oxc-node/core/register',
    MLX_NODE_LOG:
      process.env.MLX_NODE_LOG ??
      'mlx_core=warn,mlx_core::inference=info,mlx_core::decode=info,mlx_core::models::qwen4_exp=info,mlx_core::models::qwen4_exp::ssd_kv=debug,mlx_core::qwen4_exp::ssd_kv=debug,mlx_core::qwen4_exp::prefix=debug',
    MLX_NODE_LOG_FILE: join(opts.outDir, 'inference.log'),
    MLX_PAGED_PREFILL_CHUNK_SIZE: String(opts.prefillChunkSize),
  };

  const startedAt = Date.now();
  const baseSwap = readSwapUsedBytes();
  let peakPhys = 0;
  let peakRss = 0;
  let peakSwapDelta = 0;
  let aborted = false;
  let abortReason = '';

  const serve = spawn('node', serveArgs, {
    cwd: opts.worktree,
    env: serveEnv,
    stdio: ['ignore', serveOutFd, serveErrFd],
  });
  closeSync(serveOutFd);
  closeSync(serveErrFd);

  const servePid = serve.pid ?? 0;
  writeFileSync(join(opts.outDir, 'serve.pid'), `${servePid}\n`);

  let serveExited = false;
  serve.on('exit', () => {
    serveExited = true;
  });

  let agentPid = 0;
  let agentRef: ReturnType<typeof spawn> | null = null;

  const cleanup = () => {
    try {
      agentRef?.kill('SIGTERM');
    } catch {}
    try {
      serve.kill('SIGTERM');
    } catch {}
  };
  process.on('SIGINT', () => {
    aborted = true;
    abortReason = 'SIGINT';
    cleanup();
  });
  process.on('SIGTERM', () => {
    aborted = true;
    abortReason = 'SIGTERM';
    cleanup();
  });

  const maxFootprintBytes = opts.maxFootprintGb * 1024 ** 3;
  const maxSwapDeltaBytes = opts.maxSwapDeltaMb * 1024 ** 2;

  const monitorTimer = setInterval(() => {
    const elapsedSec = (Date.now() - startedAt) / 1000;
    const mem = readProcessMemoryBytes([servePid, agentPid]);
    if (mem.phys > peakPhys) peakPhys = mem.phys;
    if (mem.rss > peakRss) peakRss = mem.rss;
    const swapDelta = Math.max(0, readSwapUsedBytes() - baseSwap);
    if (swapDelta > peakSwapDelta) peakSwapDelta = swapDelta;

    if (!aborted) {
      if (elapsedSec >= opts.timeoutSec) {
        aborted = true;
        abortReason = `timeout (${opts.timeoutSec}s)`;
        cleanup();
      } else if (mem.phys > maxFootprintBytes) {
        aborted = true;
        abortReason = `footprint ${(mem.phys / 1024 ** 3).toFixed(2)} GiB > ${opts.maxFootprintGb} GiB`;
        cleanup();
      } else if (swapDelta > maxSwapDeltaBytes) {
        aborted = true;
        abortReason = `swap_delta ${(swapDelta / 1024 ** 2).toFixed(1)} MiB > ${opts.maxSwapDeltaMb} MiB`;
        cleanup();
      }
    }
  }, 2000);

  let rc = 1;
  try {
    let baseUrl: string | null = null;
    for (let i = 0; i < 240 && !aborted; i++) {
      baseUrl = extractListeningUrl(serveStdoutPath);
      if (baseUrl) break;
      if (serveExited) {
        console.error('mlx serve exited early:\n', readFileSync(serveStderrPath, 'utf8'));
        throw new Error('mlx serve exited early');
      }
      await sleep(250);
    }
    if (!baseUrl) {
      throw new Error('Timed out waiting for mlx serve listening URL');
    }
    console.log(`mlx serve listening at ${baseUrl} (pid=${servePid})`);

    let preloaded = false;
    for (let i = 0; i < 360 && !aborted; i++) {
      if (serveExited) {
        console.error('mlx serve died during preload:\n', readFileSync(serveStderrPath, 'utf8'));
        throw new Error('mlx serve died during preload');
      }
      try {
        const res = await fetch(`${baseUrl}/health`, {
          headers: { authorization: `Bearer ${token}` },
        });
        if (res.ok) {
          const body = await res.text();
          if (body.includes(`"${opts.model}"`)) {
            preloaded = true;
            break;
          }
        }
      } catch {}
      await sleep(500);
    }
    if (!preloaded) {
      throw new Error(`Model ${opts.model} did not become ready`);
    }
    console.log(`Model ${opts.model} preloaded and ready`);

    const agentEnv: NodeJS.ProcessEnv = { ...process.env };
    delete agentEnv.NODE_OPTIONS;
    delete agentEnv.GROK_AUTH_PATH;
    delete agentEnv.GROK_CONFIG_PATH;
    agentEnv.GROK_HOME = join(opts.outDir, 'agent-home');
    agentEnv.GROK_MODELS_BASE_URL = `${baseUrl}/v1`;
    agentEnv.GROK_CLI_CHAT_PROXY_BASE_URL = `${baseUrl}/v1`;
    agentEnv.GROK_XAI_API_BASE_URL = `${baseUrl}/v1`;
    agentEnv.XAI_API_KEY = token;
    agentEnv.GROK_IMAGE_GEN = '0';
    agentEnv.GROK_IMAGE_EDIT = '0';
    agentEnv.GROK_VIDEO_GEN = '0';
    agentEnv.GROK_MAX_CONCURRENT_SUBAGENTS = String(opts.maxSubagents);
    agentEnv.GROK_SUBAGENT_SAMPLING_LIMIT = String(opts.maxSubagents);

    const agentOutFd = openSync(join(opts.outDir, 'agent.ndjson'), 'w');
    const agentErrFd = openSync(join(opts.outDir, 'agent.stderr.log'), 'w');

    const agent = spawn(
      opts.agentBin,
      [
        '--disable-web-search',
        '-m',
        opts.model,
        '--agent',
        'grok-build-orchestrator',
        '--cwd',
        opts.worktree,
        '--permission-mode',
        'bypassPermissions',
        '--always-approve',
        '--output-format',
        'streaming-json',
        '--background-wait-timeout',
        '600',
        '--max-turns',
        String(opts.maxTurns),
        '--prompt-file',
        promptPath,
      ],
      {
        cwd: opts.worktree,
        env: agentEnv,
        stdio: ['ignore', agentOutFd, agentErrFd],
      },
    );
    closeSync(agentOutFd);
    closeSync(agentErrFd);

    agentRef = agent;
    agentPid = agent.pid ?? 0;

    rc = await new Promise<number>((resolveExit) => {
      agent.on('exit', (code, signal) => {
        if (aborted) resolveExit(124);
        else if (typeof code === 'number') resolveExit(code);
        else resolveExit(signal ? 128 : 1);
      });
    });
  } finally {
    clearInterval(monitorTimer);
    cleanup();
    if (!serveExited) {
      await Promise.race([
        new Promise<void>((r) => serve.once('exit', () => r())),
        sleep(5000).then(() => {
          try {
            serve.kill('SIGKILL');
          } catch {}
        }),
      ]);
    }
    const guard: BenchGuard = {
      elapsed_sec: (Date.now() - startedAt) / 1000,
      returncode: rc,
      aborted,
      abort_reason: abortReason || undefined,
      peak_group_phys_footprint_bytes: peakPhys,
      peak_group_resident_bytes: peakRss,
      peak_swap_delta_bytes: peakSwapDelta,
    };
    writeFileSync(join(opts.outDir, 'bench_guard.json'), `${JSON.stringify(guard, null, 2)}\n`);
  }

  analyzeRunDir(opts.outDir);
  return rc;
}

function percentile(values: number[], p: number): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.round((p / 100) * (sorted.length - 1))));
  return sorted[idx];
}

function padLeft(value: string | number, width: number): string {
  return String(value).padStart(width, ' ');
}

function findTraceFile(servePid: string): string | null {
  const tracesDir = join(homedir(), '.mlx-node', 'metrics', 'traces');
  if (!existsSync(tracesDir)) return null;
  const suffix = `-${servePid}.jsonl`;
  const matches = readdirSync(tracesDir)
    .filter((name) => name.endsWith(suffix))
    .sort();
  if (matches.length === 0) return null;
  return join(tracesDir, matches[matches.length - 1]);
}

function analyzeRunDir(runDir: string): void {
  const guardPath = join(runDir, 'bench_guard.json');
  if (existsSync(guardPath)) {
    const guard = JSON.parse(readFileSync(guardPath, 'utf8')) as BenchGuard;
    const elapsed = (guard.elapsed_sec ?? 0).toFixed(1);
    const peakPhys = ((guard.peak_group_phys_footprint_bytes ?? 0) / 1024 ** 3).toFixed(2);
    const peakRss = ((guard.peak_group_resident_bytes ?? 0) / 1024 ** 3).toFixed(2);
    const swapDelta = ((guard.peak_swap_delta_bytes ?? 0) / 1024 ** 2).toFixed(1);
    const reason = guard.abort_reason ? `  reason=${guard.abort_reason}` : '';
    console.log(`\n=== BENCH GUARD (${basename(runDir)}) ===`);
    console.log(
      `elapsed=${elapsed}s  rc=${guard.returncode}  aborted=${guard.aborted}${reason}  ` +
        `peak_phys=${peakPhys} GiB  peak_rss=${peakRss} GiB  swap_delta=${swapDelta} MiB`,
    );
  }

  const pidPath = join(runDir, 'serve.pid');
  if (!existsSync(pidPath)) {
    console.log(`WARNING: ${pidPath} missing`);
    return;
  }

  const servePid = readFileSync(pidPath, 'utf8').trim();
  const tracePath = findTraceFile(servePid);
  if (!tracePath) {
    console.log(`WARNING: no trace file found for serve_pid=${servePid}`);
    return;
  }

  const turns: TurnTrace[] = readFileSync(tracePath, 'utf8')
    .split('\n')
    .map((line) => line.trim())
    .filter((line) => line.length > 0)
    .map((line) => JSON.parse(line) as TurnTrace);

  console.log(`\n=== PERF-METRICS TRACE (${basename(tracePath)}, ${turns.length} turns) ===`);

  const sessionSet = new Set<string>();
  let perfOn = 0;
  let totPrompt = 0;
  let totCached = 0;
  let totPrefill = 0;
  let totOut = 0;
  let totLost = 0;
  let maxConc = 0;
  const srcCounts = new Map<string, number>();
  const errTurns: TurnTrace[] = [];
  let cancelledCount = 0;

  const seenSess = new Set<string>();
  let warmPrompt = 0;
  let warmCached = 0;
  const warmColdCliffs: Array<{ idx: number; pt: number; ct: number; lost: number }> = [];

  let totPfMs = 0;
  let totPfOwnMs = 0;
  let totDcMs = 0;
  const dcByConc = new Map<string, number[]>();
  const ttfts: number[] = [];
  const itlP50s: number[] = [];
  const itlP95s: number[] = [];
  const itlMaxs: number[] = [];
  let stallsOver500 = 0;

  const ttftParts = new Map<string, number>();
  const gapCauses = new Map<string, number>();
  const phaseMs = new Map<string, number>();
  const phaseCnt = new Map<string, number>();
  const engineCounters = new Map<string, number>();
  let maxMemActive = 0;
  let maxMemPeak = 0;
  let minMemLevel = 100;

  const trackedEngineKeys = [
    'prefixPublished',
    'prefixRestored',
    'prefixRefusedRoom',
    'prefixRefusedRegister',
    'prefixDroppedKv',
    'prefixDroppedMemory',
    'prefixPromptDiverged',
    'routeReplays',
    'hostTailLayers',
    'slotMisses',
    'lateRows',
    'fillCalls',
    'fillMicros',
    'prefillFillMicros',
    'treeSoloCycles',
    'treeMultiCycles',
    'treeMultiNodes',
    'treeMultiAccepted',
    'treeCommitWaitCalls',
    'treeCommitWaitMicros',
  ] as const;

  for (let idx = 0; idx < turns.length; idx++) {
    const t = turns[idx];
    const sid = t.clientSession ?? 'unknown';
    sessionSet.add(sid);
    if (t.perfMetrics) perfOn++;

    const pt = t.promptTokens ?? 0;
    const ct = t.cachedTokens ?? 0;
    const pft = t.prefillTokens ?? 0;
    const ot = t.outputTokens ?? 0;
    const lost = t.prefixReuseLostTokens ?? 0;
    const conc = t.concurrencyPeak ?? t.concurrency ?? 1;

    totPrompt += pt;
    totCached += ct;
    totPrefill += pft;
    totOut += ot;
    totLost += lost;
    if (conc > maxConc) maxConc = conc;

    const src = t.prefixMatchSource ?? 'none';
    srcCounts.set(src, (srcCounts.get(src) ?? 0) + 1);

    if (t.outcome === 'cancelled' || t.outcome === 'aborted') {
      cancelledCount++;
    } else if (t.error || (t.outcome !== undefined && t.outcome !== 'ok' && t.outcome !== 'completed')) {
      errTurns.push(t);
    }

    if (seenSess.has(sid)) {
      warmPrompt += pt;
      warmCached += ct;
      if (pt >= 4096 && ct / pt < 0.5) {
        warmColdCliffs.push({ idx, pt, ct, lost });
      }
    } else {
      seenSess.add(sid);
    }

    totPfMs += t.prefillMs ?? 0;
    totPfOwnMs += t.prefillOwnMs ?? 0;
    totDcMs += t.decodeElapsedMs ?? 0;

    const bucket = conc >= 4 ? '4+' : String(conc);
    if ((t.decodeTps ?? 0) > 0 && ot >= 16) {
      const list = dcByConc.get(bucket) ?? [];
      list.push(t.decodeTps!);
      dcByConc.set(bucket, list);
    }
    if ((t.ttftMs ?? 0) > 0) ttfts.push(t.ttftMs!);
    const itl = t.itlMs;
    if (itl && (itl.samples ?? 0) > 0) {
      itlP50s.push(itl.p50 ?? 0);
      itlP95s.push(itl.p95 ?? 0);
      itlMaxs.push(itl.max ?? 0);
      stallsOver500 += itl.stallsOver500Ms ?? 0;
    }

    if (t.ttftPartsMs) {
      for (const [k, v] of Object.entries(t.ttftPartsMs)) {
        if (typeof v === 'number') ttftParts.set(k, (ttftParts.get(k) ?? 0) + v);
      }
    }
    if (t.decodeGapCauses) {
      for (const [k, v] of Object.entries(t.decodeGapCauses)) {
        if (typeof v === 'number') gapCauses.set(k, (gapCauses.get(k) ?? 0) + v);
      }
    }
    if (t.profilePhases) {
      for (const ph of t.profilePhases) {
        if (ph.name) {
          phaseMs.set(ph.name, (phaseMs.get(ph.name) ?? 0) + (ph.totalMs ?? 0));
          phaseCnt.set(ph.name, (phaseCnt.get(ph.name) ?? 0) + (ph.count ?? 0));
        }
      }
    }
    for (const key of trackedEngineKeys) {
      const val = t[key];
      if (typeof val === 'number' && val > 0) {
        engineCounters.set(key, (engineCounters.get(key) ?? 0) + val);
      }
    }
    if ((t.memActiveBytes ?? 0) > maxMemActive) maxMemActive = t.memActiveBytes!;
    if ((t.memPeakBytes ?? 0) > maxMemPeak) maxMemPeak = t.memPeakBytes!;
    const memLevel = t.turnMem?.memorystatusLevel;
    if (typeof memLevel === 'number' && memLevel < minMemLevel) minMemLevel = memLevel;
  }

  const hitPct = totPrompt > 0 ? (100 * totCached) / totPrompt : 0;
  const warmHitPct = warmPrompt > 0 ? (100 * warmCached) / warmPrompt : 0;
  const weightedPfTps = totPfMs > 0 ? (totPrefill * 1000) / totPfMs : 0;
  const weightedPfOwnTps = totPfOwnMs > 0 ? (totPrefill * 1000) / totPfOwnMs : 0;
  const weightedDcTps = totDcMs > 0 ? (totOut * 1000) / totDcMs : 0;

  const srcSummary = [...srcCounts.entries()].map(([k, v]) => `${k}:${v}`).join(', ');

  console.log(
    `sessions=${sessionSet.size}  turns=${turns.length}  perfMetrics_on=${perfOn}/${turns.length}  ` +
      `peak_concurrency=${maxConc}  errors=${errTurns.length}  cancelled=${cancelledCount}`,
  );
  console.log(
    `KV cache: total=${totCached}/${totPrompt} (${hitPct.toFixed(1)}%)  ` +
      `warm=${warmCached}/${warmPrompt} (${warmHitPct.toFixed(1)}%)  ` +
      `reuse_lost=${totLost}  sources={${srcSummary}}`,
  );
  console.log(
    `Prefill:  tokens=${totPrefill}  wall=${weightedPfTps.toFixed(1)} tok/s  ` +
      `own=${weightedPfOwnTps.toFixed(1)} tok/s  ` +
      `ttft p50=${percentile(ttfts, 50).toFixed(0)}ms ` +
      `p95=${percentile(ttfts, 95).toFixed(0)}ms ` +
      `max=${(ttfts.length > 0 ? Math.max(...ttfts) : 0).toFixed(0)}ms`,
  );
  console.log(
    `Decode:   tokens=${totOut}  weighted=${weightedDcTps.toFixed(1)} tok/s  ` +
      `itl p50=${percentile(itlP50s, 50).toFixed(1)}ms ` +
      `p95=${percentile(itlP95s, 95).toFixed(1)}ms ` +
      `max=${(itlMaxs.length > 0 ? Math.max(...itlMaxs) : 0).toFixed(0)}ms ` +
      `stalls>500ms=${stallsOver500}`,
  );
  if (dcByConc.size > 0) {
    const concStr = [...dcByConc.entries()]
      .sort(([a], [b]) => a.localeCompare(b))
      .map(([k, vals]) => {
        const avg = vals.reduce((acc, v) => acc + v, 0) / vals.length;
        return `c=${k}:${avg.toFixed(1)}t/s(n=${vals.length})`;
      })
      .join('  ');
    console.log(`          by concurrency: ${concStr}`);
  }

  console.log('\n=== CPU <=> GPU STALLS, BUBBLES & MEMORY ===');
  const partsStr = [...ttftParts.entries()]
    .filter(([, v]) => v > 0)
    .map(([k, v]) => `${k}=${(v / 1000).toFixed(2)}s`)
    .join('  ');
  console.log(`TTFT breakdown:  ${partsStr || 'none'}`);

  const gapsStr = [...gapCauses.entries()]
    .filter(([, v]) => v > 0)
    .map(([k, v]) => `${k}=${v.toFixed(0)}`)
    .join('  ');
  console.log(`Decode gaps:     ${gapsStr || 'none'}`);

  if (phaseMs.size > 0) {
    const phaseStr = [...phaseMs.entries()]
      .filter(([, ms]) => ms > 0.1)
      .sort(([a], [b]) => a.localeCompare(b))
      .map(([name, ms]) => {
        const cnt = phaseCnt.get(name) ?? 0;
        const usPerTok = cnt > 0 ? (ms * 1000) / cnt : 0;
        return `${name}=${(ms / 1000).toFixed(2)}s (${usPerTok.toFixed(0)}us/tok)`;
      })
      .join('  ');
    console.log(`Decode phases:   ${phaseStr}`);
  }

  if (engineCounters.size > 0) {
    const engStr = [...engineCounters.entries()]
      .sort(([a], [b]) => a.localeCompare(b))
      .map(([k, v]) => `${k}=${Math.trunc(v)}`)
      .join('  ');
    console.log(`Engine counters: ${engStr}`);
  }
  console.log(
    `MLX memory:      max_active=${(maxMemActive / 1024 ** 3).toFixed(2)} GiB  ` +
      `max_peak=${(maxMemPeak / 1024 ** 3).toFixed(2)} GiB  ` +
      `min_memorystatus_level=${minMemLevel}%`,
  );

  console.log('\n--- Per-turn waterfall ---');
  console.log(
    `${padLeft('#', 2)} ${padLeft('sess', 5)} ${padLeft('c', 2)} ${padLeft('prompt', 7)} ` +
      `${padLeft('cached', 7)} ${padLeft('hit%', 5)} ${padLeft('src', 9)} ${padLeft('out', 5)} ` +
      `${padLeft('ttft', 6)} ${padLeft('pf_tps', 6)} ${padLeft('dc_tps', 6)} ` +
      `${padLeft('fwd_ms', 6)} ${padLeft('evl_ms', 6)} ${padLeft('wall', 6)} ${padLeft('lost', 6)} err`,
  );
  const sessAlias = new Map<string, string>();
  for (let idx = 0; idx < turns.length; idx++) {
    const t = turns[idx];
    const sid = t.clientSession ?? '?';
    if (!sessAlias.has(sid)) sessAlias.set(sid, `S${sessAlias.size}`);
    const pt = t.promptTokens ?? 0;
    const ct = t.cachedTokens ?? 0;
    const pftok = t.prefillTokens ?? 0;
    const pfms = t.prefillMs ?? 0;
    const pftps = pfms > 0 && pftok >= 32 ? (pftok * 1000) / pfms : 0;
    const hp = pt > 0 ? (100 * ct) / pt : 0;
    const src = (t.prefixMatchSource ?? 'none').slice(0, 9);
    const ot = t.outputTokens ?? 0;
    const ttft = t.ttftMs ?? 0;
    const dct = t.decodeTps ?? 0;
    const wall = t.durationMs ?? 0;
    const conc = t.concurrencyPeak ?? t.concurrency ?? 1;
    const lost = t.prefixReuseLostTokens ?? 0;
    const err =
      t.error ?? (t.outcome === undefined || t.outcome === 'ok' || t.outcome === 'completed' ? '' : t.outcome);

    let fwdMs = 0;
    let evlMs = 0;
    for (const ph of t.profilePhases ?? []) {
      if (ph.name === 'forward') fwdMs = (ph.avgUsPerToken ?? 0) / 1000;
      else if (ph.name === 'sample_eval') evlMs = (ph.avgUsPerToken ?? 0) / 1000;
    }

    console.log(
      `${padLeft(idx, 2)} ${padLeft(sessAlias.get(sid)!, 5)} ${padLeft(conc, 2)} ` +
        `${padLeft(pt, 7)} ${padLeft(ct, 7)} ${padLeft(hp.toFixed(1), 5)} ` +
        `${padLeft(src, 9)} ${padLeft(ot, 5)} ${padLeft(ttft.toFixed(0), 6)} ` +
        `${padLeft(pftps.toFixed(0), 6)} ${padLeft(dct.toFixed(1), 6)} ` +
        `${padLeft(fwdMs.toFixed(1), 6)} ${padLeft(evlMs.toFixed(1), 6)} ` +
        `${padLeft(wall.toFixed(0), 6)} ${padLeft(lost, 6)} ${err.slice(0, 30)}`,
    );
  }

  console.log('\n=== ANOMALY SUMMARY ===');
  if (warmColdCliffs.length > 0) {
    const items = warmColdCliffs
      .slice(0, 10)
      .map((c) => `T${c.idx}(${c.ct}/${c.pt}, lost=${c.lost})`)
      .join(', ');
    console.log(`Warm turns with hit% < 50% (${warmColdCliffs.length}): ${items}`);
  } else {
    console.log('Warm turns with hit% < 50%: 0 (healthy)');
  }
  const slowTtft = turns.map((t, i) => ({ i, ms: t.ttftMs ?? 0 })).filter((x) => x.ms >= 10000);
  if (slowTtft.length > 0) {
    const items = slowTtft
      .slice(0, 10)
      .map((x) => `T${x.i}(${(x.ms / 1000).toFixed(1)}s)`)
      .join(', ');
    console.log(`Slow TTFT >= 10s (${slowTtft.length}): ${items}`);
  }
  if (errTurns.length > 0) {
    const items = errTurns
      .slice(0, 5)
      .map((t) => t.outcome ?? t.error ?? 'error')
      .join(', ');
    console.log(`Failed turns (${errTurns.length}): ${items}`);
  }

  const infLog = join(runDir, 'inference.log');
  if (existsSync(infLog)) {
    const lines = readFileSync(infLog, 'utf8').split('\n');
    const markers = ['ssd_kv', 'WARN', 'ERROR', 'promoted LayerKVPool', 'deactivating', 'unsealed'];
    const interesting = lines.map((l) => l.trim()).filter((l) => l.length > 0 && markers.some((m) => l.includes(m)));
    console.log(`\n=== INFERENCE.LOG HIGHLIGHTS (${interesting.length} matching / ${lines.length} total) ===`);
    for (const l of interesting.slice(0, 25)) console.log(' ', l.slice(0, 240));
    if (interesting.length > 25) {
      console.log(`  ... (${interesting.length - 25} more lines; showing last 15) ...`);
      for (const l of interesting.slice(-15)) console.log(' ', l.slice(0, 240));
    }
  }

  const ndjsonPath = join(runDir, 'agent.ndjson');
  if (existsSync(ndjsonPath)) {
    let subMentions = 0;
    for (const line of readFileSync(ndjsonPath, 'utf8').split('\n')) {
      if (line.includes('spawn_subagent') || line.includes('subagent:')) subMentions++;
    }
    console.log(`\n=== AGENT NDJSON: subagent_events=${subMentions} ===`);
  }
}

async function main(): Promise<void> {
  const [cmd, ...rest] = process.argv.slice(2);
  if (!cmd || cmd === '-h' || cmd === '--help') {
    usage();
    process.exit(0);
  }
  if (cmd === 'analyze') {
    const runDir = rest[0];
    if (!runDir) {
      console.error('Usage: oxnode live_e2e.ts analyze <out_dir>');
      process.exit(2);
    }
    analyzeRunDir(runDir);
    return;
  }
  if (cmd === 'run') {
    const opts = parseRunOptions(rest);
    const rc = await runLiveE2e(opts);
    process.exit(rc);
  }
  throw new Error(`Unknown subcommand: ${cmd}`);
}

main().catch((err) => {
  console.error(err instanceof Error ? err.message : String(err));
  process.exit(1);
});
