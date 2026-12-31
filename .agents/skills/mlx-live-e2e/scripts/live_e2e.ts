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
import { homedir, tmpdir, totalmem } from 'node:os';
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

interface ItlTopStall {
  tokenIndex?: number;
  ms?: number;
  offsetMs?: number;
}

interface ItlStats {
  samples?: number;
  mean?: number;
  p50?: number;
  p95?: number;
  p99?: number;
  max?: number;
  stallsOver500Ms?: number;
  topStalls?: ItlTopStall[];
}

interface TurnMem {
  physFootprint?: number;
  peakPhysFootprint?: number;
  swapUsed?: number;
  diskReadBytesDelta?: number;
  memorystatusLevel?: number | null;
}

interface PoolGrowStats {
  count?: number;
  totalMs?: number;
  drainMs?: number;
  growMs?: number;
  allocMs?: number;
  copyMs?: number;
  syncMs?: number;
  oomRetries?: number;
}

interface TurnTrace {
  ts?: number;
  startTs?: number;
  firstTokenTs?: number;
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
  mtpCycles?: number;
  memActiveBytes?: number;
  memPeakBytes?: number;
  ttftPartsMs?: Record<string, number>;
  decodeGapCauses?: Record<string, number>;
  itlMs?: ItlStats;
  profilePhases?: ProfilePhase[];
  turnMem?: TurnMem;
  poolGrow?: PoolGrowStats;
  [key: string]: unknown;
}

interface RuntimeContendedPrefill {
  samples?: number;
  p50?: number;
  p95?: number;
  p99?: number;
  max?: number;
  total?: number;
}

interface RuntimeGovSchedulerEntry {
  model?: string;
  decodeBatches?: number;
  decodeBatchesByWidth?: Record<string, number>;
  contendedPrefillMs?: RuntimeContendedPrefill;
}

interface RuntimeRecord {
  k?: string;
  scheduler?: RuntimeGovSchedulerEntry[];
  occHist?: Array<[number, number]>;
}

interface RuntimeSummary {
  source: 'gov' | 'sched';
  widthCounts: Record<string, number>;
  totalBatches: number;
  meanBatchWidth: number;
  contendedPrefill: {
    samples: number;
    p50: number;
    p95: number;
    max: number;
    mean: number;
  } | null;
}

interface ContextBucketStats {
  label: string;
  turns: number;
  cycleTurns: number;
  totalPhaseMs: number;
  totalCycles: number;
  totalCycleOutTokens: number;
  decodeTpsSum: number;
  decodeTpsCount: number;
}

interface RunSummary {
  runDir: string;
  guard: BenchGuard | null;
  servePid: string;
  tracePath: string;
  runtimePath: string | null;
  turns: TurnTrace[];
  sessionCount: number;
  perfOn: number;
  totPrompt: number;
  totCached: number;
  totPrefill: number;
  totOut: number;
  totLost: number;
  maxConc: number;
  srcCounts: Map<string, number>;
  errTurns: TurnTrace[];
  cancelledCount: number;
  warmPrompt: number;
  warmCached: number;
  warmColdCliffs: Array<{ idx: number; pt: number; ct: number; lost: number }>;
  totPfMs: number;
  totPfOwnMs: number;
  totDcMs: number;
  dcByConc: Map<string, number[]>;
  ttfts: number[];
  itlP50s: number[];
  itlP95s: number[];
  itlMaxs: number[];
  stallsOver500: number;
  distinctStallEvents: number;
  ttftParts: Map<string, number>;
  gapCauses: Map<string, number>;
  phaseMs: Map<string, number>;
  phaseCnt: Map<string, number>;
  engineCounters: Map<string, number>;
  poolGrowCalls: number;
  poolGrowMs: number;
  maxMemActive: number;
  maxMemPeak: number;
  minMemLevel: number;
  runtime: RuntimeSummary | null;
  contextBuckets: {
    c1: ContextBucketStats[];
    c4Plus: ContextBucketStats[];
  };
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
  fanout: boolean;
  agentBin: string;
  extraServeArgs: string[];
}

const MTP_CYCLE_PHASES = ['mtp_draft', 'mtp_verify_dispatch', 'mtp_wave_eval', 'mtp_accept', 'mtp_commit'] as const;

const TREE_CYCLE_PHASES = ['tree_verify', 'tree_accept', 'tree_commit'] as const;

const CONTEXT_BUCKETS: ReadonlyArray<{ label: string; min: number; max: number }> = [
  { label: '<20K', min: 0, max: 20_000 },
  { label: '20-40K', min: 20_000, max: 40_000 },
  { label: '40-60K', min: 40_000, max: 60_000 },
  { label: '60-80K', min: 60_000, max: 80_000 },
  { label: '80-100K', min: 80_000, max: 100_000 },
  { label: '100K+', min: 100_000, max: Number.POSITIVE_INFINITY },
];

const TRACKED_ENGINE_KEYS = [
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
  'treePleCalls',
  'treePleMicros',
  'treeSoloCycles',
  'treeSoloProposeMicros',
  'treeSoloVerifyMicros',
  'treeSoloVerifyForwardMicros',
  'treeSoloVerifyEvalMicros',
  'treeSoloCommitMicros',
  'treeMultiCycles',
  'treeMultiNodes',
  'treeMultiAccepted',
  'treeMultiProposeMicros',
  'treeMultiVerifyMicros',
  'treeMultiVerifyForwardMicros',
  'treeMultiVerifyEvalMicros',
  'treeMultiCommitMicros',
  'treeCommitWaitCalls',
  'treeCommitWaitMicros',
] as const;

function defaultMaxFootprintGb(): number {
  return Math.max(60, Math.floor((totalmem() / 1024 ** 3) * 0.85));
}

function usage(): void {
  console.log(`Usage:
  oxnode live_e2e.ts run --model <MODEL_NAME> [options]
  oxnode live_e2e.ts analyze <out_dir>
  oxnode live_e2e.ts compare <base_dir> <opt_dir>

Run options:
  --model <NAME>           Model ID to preload and test (required)
  --worktree <PATH>        mlx-node repo/worktree path (default: cwd)
  --models-dir <PATH>      Models directory (default: ~/models)
  --max-memory <SIZE>      mlx serve --max-memory value, or "auto" (default: auto)
  --max-subagents <N>      Concurrent subagent limit (default: 4)
  --max-turns <N>          Max orchestrator turns (default: 12)
  --timeout <SEC>          Hard wall-clock timeout in seconds (default: 900)
  --max-footprint-gb <GB>  Peak memory footprint abort ceiling in GiB (default: ${defaultMaxFootprintGb()}, 85% RAM min 60)
  --max-swap-delta-mb <MB> Swap delta abort ceiling in MiB (default: 1024)
  --out-dir <DIR>          Output directory for logs and traces
  --prompt-file <FILE>     Custom prompt file (default: standard live E2E prompt)
  --fanout                 Instruct orchestrator to spawn max-subagents in parallel immediately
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
    for (const name of [`mlx-agent-${tag}`, `mlx-agent-${tag}.exe`, tag, `${tag}.exe`]) {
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

let cachedWinShell: 'pwsh' | 'powershell.exe' | null = null;

function runWinPowerShell(script: string, timeoutMs = 1500): string | null {
  const shells: Array<'pwsh' | 'powershell.exe'> = cachedWinShell ? [cachedWinShell] : ['pwsh', 'powershell.exe'];
  for (const shell of shells) {
    const res = spawnSync(shell, ['-NoProfile', '-NonInteractive', '-Command', script], {
      encoding: 'utf8',
      timeout: timeoutMs,
      windowsHide: true,
    });
    if (res.error && (res.error as NodeJS.ErrnoException).code === 'ENOENT') {
      continue;
    }
    cachedWinShell = shell;
    if (res.status === 0 && typeof res.stdout === 'string') {
      return res.stdout.trim();
    }
    return null;
  }
  return null;
}

function parseLinuxProcKb(text: string, key: string): number {
  for (const line of text.split('\n')) {
    if (!line.startsWith(key)) continue;
    const rest = line.slice(key.length).trim();
    const num = Number.parseInt(rest.split(/\s+/)[0] ?? '', 10);
    return Number.isFinite(num) && num > 0 ? num : 0;
  }
  return 0;
}

function readSwapUsedBytes(): number {
  if (process.platform === 'darwin') {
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

  if (process.platform === 'linux') {
    try {
      const text = readFileSync('/proc/meminfo', 'utf8');
      const swapTotalKb = parseLinuxProcKb(text, 'SwapTotal:');
      const swapFreeKb = parseLinuxProcKb(text, 'SwapFree:');
      return Math.max(0, (swapTotalKb - swapFreeKb) * 1024);
    } catch {
      return 0;
    }
  }

  if (process.platform === 'win32') {
    const out = runWinPowerShell(
      '$s = 0L; foreach ($x in (Get-CimInstance Win32_PageFileUsage -ErrorAction SilentlyContinue)) { $s += [int64]$x.CurrentUsage }; $s',
      1500,
    );
    if (!out) return 0;
    const mb = Number.parseFloat(out);
    return Number.isFinite(mb) && mb > 0 ? Math.round(mb * 1024 ** 2) : 0;
  }

  return 0;
}

function readProcessMemoryBytes(pids: number[]): { phys: number; rss: number } {
  const activePids = pids.filter((pid) => Number.isInteger(pid) && pid > 0);
  if (activePids.length === 0) return { phys: 0, rss: 0 };

  if (process.platform === 'darwin') {
    let rss = 0;
    let phys = 0;
    for (const pid of activePids) {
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

  if (process.platform === 'linux') {
    let rss = 0;
    let phys = 0;
    for (const pid of activePids) {
      try {
        const status = readFileSync(`/proc/${pid}/status`, 'utf8');
        const vmRss = parseLinuxProcKb(status, 'VmRSS:') * 1024;
        const vmHwm = parseLinuxProcKb(status, 'VmHWM:') * 1024;
        rss += vmRss;
        phys += Math.max(vmRss, vmHwm);
      } catch {
        // Process may have exited between polls.
      }
    }
    return { phys: phys > 0 ? phys : rss, rss };
  }

  if (process.platform === 'win32') {
    const pidList = activePids.join(',');
    const out = runWinPowerShell(
      `$p = Get-Process -Id ${pidList} -ErrorAction SilentlyContinue; $w = 0L; $pv = 0L; foreach ($x in $p) { $w += [int64]$x.WorkingSet64; $pv += [int64]$x.PrivateMemorySize64 }; "$w,$pv"`,
      1500,
    );
    if (!out) return { phys: 0, rss: 0 };
    const [wsStr, privStr] = out.split(',');
    const rss = Number.parseInt(wsStr ?? '0', 10);
    const priv = Number.parseInt(privStr ?? '0', 10);
    const safeRss = Number.isFinite(rss) && rss > 0 ? rss : 0;
    const safePriv = Number.isFinite(priv) && priv > 0 ? priv : 0;
    return { phys: Math.max(safePriv, safeRss), rss: safeRss };
  }

  return { phys: 0, rss: 0 };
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

function buildFanoutPrompt(model: string, maxSubagents: number): string {
  const count = Math.max(1, maxSubagents);
  return (
    `Deepresearch the ${model} inference control flow on this device, find if there are anything we can do to optimize it, like reduce CPU <=> GPU wait and GPU computation bubble during the concurrency inference.\n\n` +
    `Spawn ${count} concurrent subagents in parallel immediately, splitting coverage across these 4 focus areas:\n` +
    `1. Scheduler, turn-close, KV-pool sizing/growth, and prefill/decode sync points or contention stalls.\n` +
    `2. Multi-lane decode, speculative decoding (MTP / DFlash2 / DSpark / tree verify), CUDA Graphs, block-table caching, and batched sampling.\n` +
    `3. Disk-tier persistence, prefix-cache capture/restore, SSD-KV swap I/O, and concurrent peer stall risks.\n` +
    `4. Custom GPU kernels (MoE, paged/sliding attention, LM head, ops) for launch overhead, fusion gaps, and bandwidth bottlenecks.\n\n` +
    `Have each subagent read the actual files and report concrete file:line findings, then synthesize a prioritized optimization plan.\n` +
    `No need to run live profiler, yourself are already in a live session!\n`
  );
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
    maxFootprintGb: defaultMaxFootprintGb(),
    maxSwapDeltaMb: 1024,
    prefillChunkSize: Number.parseInt(process.env.MLX_PAGED_PREFILL_CHUNK_SIZE ?? '2048', 10) || 2048,
    outDir: '',
    promptFile: '',
    fanout: false,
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
      case '--fanout':
        opts.fanout = true;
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
    opts.outDir = join(tmpdir(), `mlx-live-e2e-${sanitizeName(opts.model)}-${opts.maxMemory}-${timestampTag()}`);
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
  } else if (opts.fanout) {
    writeFileSync(promptPath, buildFanoutPrompt(opts.model, opts.maxSubagents));
  } else {
    writeFileSync(
      promptPath,
      `Deepresearch the ${opts.model} inference control flow on this device, find if there are anything we can do to optimize it, like reduce CPU <=> GPU wait and GPU computation bubble during the concurrency inference.\n\nNo need to run live profiler, yourself are already in a live session!\n`,
    );
  }

  console.log('Starting live mlx-agent E2E:');
  console.log(
    `  model=${opts.model}  max_memory=${opts.maxMemory}  max_subagents=${opts.maxSubagents}  fanout=${opts.fanout}`,
  );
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

function average(values: number[]): number {
  if (values.length === 0) return 0;
  return values.reduce((acc, v) => acc + v, 0) / values.length;
}

function padLeft(value: string | number, width: number): string {
  return String(value).padStart(width, ' ');
}

function padRight(value: string | number, width: number): string {
  return String(value).padEnd(width, ' ');
}

function findMetricsFile(subdir: 'traces' | 'runtime', servePid: string): string | null {
  const dir = join(homedir(), '.mlx-node', 'metrics', subdir);
  if (!existsSync(dir)) return null;
  const suffix = `-${servePid}.jsonl`;
  const matches = readdirSync(dir)
    .filter((name) => name.endsWith(suffix))
    .sort();
  if (matches.length === 0) return null;
  return join(dir, matches[matches.length - 1]);
}

function parseWidthKeyNumber(key: string): number {
  const match = /^b(\d+)/.exec(key);
  if (!match) return 0;
  return Number.parseInt(match[1], 10);
}

function computeMeanBatchWidth(widthCounts: Record<string, number>): { totalBatches: number; meanBatchWidth: number } {
  let totalBatches = 0;
  let weightedSum = 0;
  for (const [k, count] of Object.entries(widthCounts)) {
    const w = parseWidthKeyNumber(k);
    if (w > 0 && count > 0) {
      totalBatches += count;
      weightedSum += w * count;
    }
  }
  return {
    totalBatches,
    meanBatchWidth: totalBatches > 0 ? weightedSum / totalBatches : 0,
  };
}

function parseRuntimeSummary(runtimePath: string | null): RuntimeSummary | null {
  if (!runtimePath || !existsSync(runtimePath)) return null;
  const lines = readFileSync(runtimePath, 'utf8')
    .split('\n')
    .map((line) => line.trim())
    .filter((line) => line.length > 0);

  let latestGovSched: RuntimeGovSchedulerEntry[] | null = null;
  let latestSchedOccHist: Array<[number, number]> | null = null;

  for (const line of lines) {
    let rec: RuntimeRecord;
    try {
      rec = JSON.parse(line) as RuntimeRecord;
    } catch {
      continue;
    }
    if (rec.k === 'gov' && Array.isArray(rec.scheduler) && rec.scheduler.length > 0) {
      latestGovSched = rec.scheduler;
    } else if (rec.k === 'sched' && Array.isArray(rec.occHist) && rec.occHist.length > 0) {
      latestSchedOccHist = rec.occHist;
    }
  }

  if (latestGovSched) {
    const widthCounts: Record<string, number> = { b1: 0, b2: 0, b3: 0, b4: 0 };
    let cpSamples = 0;
    let cpTotal = 0;
    let cpP50 = 0;
    let cpP95 = 0;
    let cpMax = 0;

    for (const entry of latestGovSched) {
      if (entry.decodeBatchesByWidth) {
        for (const [k, v] of Object.entries(entry.decodeBatchesByWidth)) {
          if (typeof v === 'number' && v >= 0) {
            widthCounts[k] = (widthCounts[k] ?? 0) + v;
          }
        }
      }
      const cp = entry.contendedPrefillMs;
      if (cp && (cp.samples ?? 0) > 0) {
        cpSamples += cp.samples ?? 0;
        cpTotal += cp.total ?? 0;
        cpP50 = Math.max(cpP50, cp.p50 ?? 0);
        cpP95 = Math.max(cpP95, cp.p95 ?? 0);
        cpMax = Math.max(cpMax, cp.max ?? 0);
      }
    }

    const { totalBatches, meanBatchWidth } = computeMeanBatchWidth(widthCounts);
    if (totalBatches > 0 || cpSamples > 0) {
      return {
        source: 'gov',
        widthCounts,
        totalBatches,
        meanBatchWidth,
        contendedPrefill:
          cpSamples > 0
            ? {
                samples: cpSamples,
                p50: cpP50,
                p95: cpP95,
                max: cpMax,
                mean: cpTotal / cpSamples,
              }
            : null,
      };
    }
  }

  if (latestSchedOccHist) {
    const widthCounts: Record<string, number> = { b1: 0, b2: 0, b3: 0, b4: 0 };
    for (const [width, count] of latestSchedOccHist) {
      if (width > 0 && count > 0) {
        const key = `b${width}`;
        widthCounts[key] = (widthCounts[key] ?? 0) + count;
      }
    }
    const { totalBatches, meanBatchWidth } = computeMeanBatchWidth(widthCounts);
    if (totalBatches > 0) {
      return {
        source: 'sched',
        widthCounts,
        totalBatches,
        meanBatchWidth,
        contendedPrefill: null,
      };
    }
  }

  return null;
}

function countDistinctStallEvents(turns: TurnTrace[]): number {
  const intervals: Array<{ start: number; end: number }> = [];
  let unmappedStalls = 0;

  for (const t of turns) {
    const itl = t.itlMs;
    const stallCount = itl?.stallsOver500Ms ?? 0;
    if (!itl || stallCount <= 0) continue;

    const anchorTs = t.firstTokenTs ?? t.startTs;
    let mapped = 0;
    if (typeof anchorTs === 'number' && Array.isArray(itl.topStalls)) {
      for (const s of itl.topStalls) {
        if (typeof s.ms === 'number' && s.ms > 500 && typeof s.offsetMs === 'number') {
          const end = anchorTs + s.offsetMs;
          const start = end - s.ms;
          intervals.push({ start, end });
          mapped++;
        }
      }
    }
    if (stallCount > mapped) {
      unmappedStalls += stallCount - mapped;
    }
  }

  if (intervals.length === 0) return unmappedStalls;

  intervals.sort((a, b) => a.start - b.start);
  const MERGE_TOLERANCE_MS = 50;
  let mergedCount = 1;
  let curEnd = intervals[0].end;
  for (let i = 1; i < intervals.length; i++) {
    const iv = intervals[i];
    if (iv.start <= curEnd + MERGE_TOLERANCE_MS) {
      if (iv.end > curEnd) curEnd = iv.end;
    } else {
      mergedCount++;
      curEnd = iv.end;
    }
  }

  return mergedCount + unmappedStalls;
}

function extractTurnCycleStats(turn: TurnTrace): { phaseSumMs: number; cycles: number } {
  const phases = turn.profilePhases;
  if (!phases || phases.length === 0) return { phaseSumMs: 0, cycles: 0 };

  let mtpMs = 0;
  let mtpCycles = 0;
  let treeMs = 0;
  let treeCycles = 0;
  let allMs = 0;
  let forwardCount = 0;

  for (const ph of phases) {
    const name = ph.name ?? '';
    const ms = ph.totalMs ?? 0;
    const cnt = ph.count ?? 0;
    allMs += ms;
    if ((MTP_CYCLE_PHASES as readonly string[]).includes(name)) {
      mtpMs += ms;
      if (cnt > mtpCycles) mtpCycles = cnt;
    } else if ((TREE_CYCLE_PHASES as readonly string[]).includes(name)) {
      treeMs += ms;
      if (cnt > treeCycles) treeCycles = cnt;
    } else if (name === 'forward') {
      forwardCount = Math.max(forwardCount, cnt);
    }
  }

  const specCycles = mtpCycles + treeCycles;
  if (specCycles > 0) {
    return { phaseSumMs: mtpMs + treeMs, cycles: specCycles };
  }
  if (forwardCount > 0 && allMs > 0) {
    return { phaseSumMs: allMs, cycles: forwardCount };
  }
  return { phaseSumMs: 0, cycles: 0 };
}

function createEmptyContextBuckets(): ContextBucketStats[] {
  return CONTEXT_BUCKETS.map((b) => ({
    label: b.label,
    turns: 0,
    cycleTurns: 0,
    totalPhaseMs: 0,
    totalCycles: 0,
    totalCycleOutTokens: 0,
    decodeTpsSum: 0,
    decodeTpsCount: 0,
  }));
}

function findContextBucketIndex(promptTokens: number): number {
  for (let i = 0; i < CONTEXT_BUCKETS.length; i++) {
    const b = CONTEXT_BUCKETS[i];
    if (promptTokens >= b.min && promptTokens < b.max) return i;
  }
  return CONTEXT_BUCKETS.length - 1;
}

function loadRunSummary(runDir: string): RunSummary | null {
  const guardPath = join(runDir, 'bench_guard.json');
  const guard = existsSync(guardPath) ? (JSON.parse(readFileSync(guardPath, 'utf8')) as BenchGuard) : null;

  const pidPath = join(runDir, 'serve.pid');
  if (!existsSync(pidPath)) {
    console.log(`WARNING: ${pidPath} missing`);
    return null;
  }

  const servePid = readFileSync(pidPath, 'utf8').trim();
  const tracePath = findMetricsFile('traces', servePid);
  if (!tracePath) {
    console.log(`WARNING: no trace file found for serve_pid=${servePid}`);
    return null;
  }
  const runtimePath = findMetricsFile('runtime', servePid);

  const turns: TurnTrace[] = readFileSync(tracePath, 'utf8')
    .split('\n')
    .map((line) => line.trim())
    .filter((line) => line.length > 0)
    .map((line) => JSON.parse(line) as TurnTrace);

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
  let poolGrowCalls = 0;
  let poolGrowMs = 0;
  let maxMemActive = 0;
  let maxMemPeak = 0;
  let minMemLevel = 100;

  const c1Buckets = createEmptyContextBuckets();
  const c4PlusBuckets = createEmptyContextBuckets();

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

      const ctxTarget = conc === 1 ? c1Buckets : conc >= 4 ? c4PlusBuckets : null;
      if (ctxTarget) {
        const b = ctxTarget[findContextBucketIndex(pt)];
        b.turns++;
        b.decodeTpsSum += t.decodeTps!;
        b.decodeTpsCount++;
        const cyc = extractTurnCycleStats(t);
        if (cyc.cycles > 0 && cyc.phaseSumMs > 0) {
          b.cycleTurns++;
          b.totalPhaseMs += cyc.phaseSumMs;
          b.totalCycles += cyc.cycles;
          b.totalCycleOutTokens += ot;
        }
      }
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
    for (const key of TRACKED_ENGINE_KEYS) {
      const val = t[key];
      if (typeof val === 'number' && val > 0) {
        engineCounters.set(key, (engineCounters.get(key) ?? 0) + val);
      }
    }

    const pgCount =
      typeof t.poolGrow?.count === 'number'
        ? t.poolGrow.count
        : typeof t.poolGrowCalls === 'number'
          ? t.poolGrowCalls
          : 0;
    const pgMs =
      typeof t.poolGrow?.totalMs === 'number'
        ? t.poolGrow.totalMs
        : typeof t.poolGrowMs === 'number'
          ? t.poolGrowMs
          : 0;
    if (pgCount > 0) {
      poolGrowCalls += pgCount;
      engineCounters.set('poolGrowCalls', (engineCounters.get('poolGrowCalls') ?? 0) + pgCount);
    }
    if (pgMs > 0) {
      poolGrowMs += pgMs;
      engineCounters.set('poolGrowMs', (engineCounters.get('poolGrowMs') ?? 0) + pgMs);
    }

    if ((t.memActiveBytes ?? 0) > maxMemActive) maxMemActive = t.memActiveBytes!;
    if ((t.memPeakBytes ?? 0) > maxMemPeak) maxMemPeak = t.memPeakBytes!;
    const memLevel = t.turnMem?.memorystatusLevel;
    if (typeof memLevel === 'number' && memLevel < minMemLevel) minMemLevel = memLevel;
  }

  const distinctStallEvents = countDistinctStallEvents(turns);
  const runtime = parseRuntimeSummary(runtimePath);

  return {
    runDir,
    guard,
    servePid,
    tracePath,
    runtimePath,
    turns,
    sessionCount: sessionSet.size,
    perfOn,
    totPrompt,
    totCached,
    totPrefill,
    totOut,
    totLost,
    maxConc,
    srcCounts,
    errTurns,
    cancelledCount,
    warmPrompt,
    warmCached,
    warmColdCliffs,
    totPfMs,
    totPfOwnMs,
    totDcMs,
    dcByConc,
    ttfts,
    itlP50s,
    itlP95s,
    itlMaxs,
    stallsOver500,
    distinctStallEvents,
    ttftParts,
    gapCauses,
    phaseMs,
    phaseCnt,
    engineCounters,
    poolGrowCalls,
    poolGrowMs,
    maxMemActive,
    maxMemPeak,
    minMemLevel,
    runtime,
    contextBuckets: {
      c1: c1Buckets,
      c4Plus: c4PlusBuckets,
    },
  };
}

function formatWidthBuckets(widthCounts: Record<string, number>): string {
  return Object.entries(widthCounts)
    .filter(([k, v]) => parseWidthKeyNumber(k) > 0 && (parseWidthKeyNumber(k) <= 4 || v > 0))
    .sort(([a], [b]) => parseWidthKeyNumber(a) - parseWidthKeyNumber(b))
    .map(([k, v]) => `${k}:${v}`)
    .join(' ');
}

function analyzeRunDir(runDir: string): void {
  const s = loadRunSummary(runDir);
  if (!s) return;

  if (s.guard) {
    const elapsed = (s.guard.elapsed_sec ?? 0).toFixed(1);
    const peakPhys = ((s.guard.peak_group_phys_footprint_bytes ?? 0) / 1024 ** 3).toFixed(2);
    const peakRss = ((s.guard.peak_group_resident_bytes ?? 0) / 1024 ** 3).toFixed(2);
    const swapDelta = ((s.guard.peak_swap_delta_bytes ?? 0) / 1024 ** 2).toFixed(1);
    const reason = s.guard.abort_reason ? `  reason=${s.guard.abort_reason}` : '';
    console.log(`\n=== BENCH GUARD (${basename(runDir)}) ===`);
    console.log(
      `elapsed=${elapsed}s  rc=${s.guard.returncode}  aborted=${s.guard.aborted}${reason}  ` +
        `peak_phys=${peakPhys} GiB  peak_rss=${peakRss} GiB  swap_delta=${swapDelta} MiB`,
    );
  }

  console.log(`\n=== PERF-METRICS TRACE (${basename(s.tracePath)}, ${s.turns.length} turns) ===`);

  const hitPct = s.totPrompt > 0 ? (100 * s.totCached) / s.totPrompt : 0;
  const warmHitPct = s.warmPrompt > 0 ? (100 * s.warmCached) / s.warmPrompt : 0;
  const weightedPfTps = s.totPfMs > 0 ? (s.totPrefill * 1000) / s.totPfMs : 0;
  const weightedPfOwnTps = s.totPfOwnMs > 0 ? (s.totPrefill * 1000) / s.totPfOwnMs : 0;
  const weightedDcTps = s.totDcMs > 0 ? (s.totOut * 1000) / s.totDcMs : 0;

  const srcSummary = [...s.srcCounts.entries()].map(([k, v]) => `${k}:${v}`).join(', ');

  console.log(
    `sessions=${s.sessionCount}  turns=${s.turns.length}  perfMetrics_on=${s.perfOn}/${s.turns.length}  ` +
      `peak_concurrency=${s.maxConc}  errors=${s.errTurns.length}  cancelled=${s.cancelledCount}`,
  );
  console.log(
    `KV cache: total=${s.totCached}/${s.totPrompt} (${hitPct.toFixed(1)}%)  ` +
      `warm=${s.warmCached}/${s.warmPrompt} (${warmHitPct.toFixed(1)}%)  ` +
      `reuse_lost=${s.totLost}  sources={${srcSummary}}`,
  );
  console.log(
    `Prefill:  tokens=${s.totPrefill}  wall=${weightedPfTps.toFixed(1)} tok/s  ` +
      `own=${weightedPfOwnTps.toFixed(1)} tok/s  ` +
      `ttft p50=${percentile(s.ttfts, 50).toFixed(0)}ms ` +
      `p95=${percentile(s.ttfts, 95).toFixed(0)}ms ` +
      `max=${(s.ttfts.length > 0 ? Math.max(...s.ttfts) : 0).toFixed(0)}ms`,
  );
  console.log(
    `Decode:   tokens=${s.totOut}  weighted=${weightedDcTps.toFixed(1)} tok/s  ` +
      `itl p50=${percentile(s.itlP50s, 50).toFixed(1)}ms ` +
      `p95=${percentile(s.itlP95s, 95).toFixed(1)}ms ` +
      `max=${(s.itlMaxs.length > 0 ? Math.max(...s.itlMaxs) : 0).toFixed(0)}ms ` +
      `stalls>500ms=${s.stallsOver500} distinct_events=${s.distinctStallEvents}`,
  );
  if (s.dcByConc.size > 0) {
    const concStr = [...s.dcByConc.entries()]
      .sort(([a], [b]) => a.localeCompare(b))
      .map(([k, vals]) => `c=${k}:${average(vals).toFixed(1)}t/s(n=${vals.length})`)
      .join('  ');
    console.log(`          by concurrency: ${concStr}`);
  }

  console.log('\n=== CPU <=> GPU STALLS, BUBBLES & MEMORY ===');
  const partsStr = [...s.ttftParts.entries()]
    .filter(([, v]) => v > 0)
    .map(([k, v]) => `${k}=${(v / 1000).toFixed(2)}s`)
    .join('  ');
  console.log(`TTFT breakdown:  ${partsStr || 'none'}`);

  const gapsStr = [...s.gapCauses.entries()]
    .filter(([, v]) => v > 0)
    .map(([k, v]) => `${k}=${v.toFixed(0)}`)
    .join('  ');
  console.log(`Decode gaps:     ${gapsStr || 'none'}`);

  if (s.phaseMs.size > 0) {
    const phaseStr = [...s.phaseMs.entries()]
      .filter(([, ms]) => ms > 0.1)
      .sort(([a], [b]) => a.localeCompare(b))
      .map(([name, ms]) => {
        const cnt = s.phaseCnt.get(name) ?? 0;
        const usPerTok = cnt > 0 ? (ms * 1000) / cnt : 0;
        return `${name}=${(ms / 1000).toFixed(2)}s (${usPerTok.toFixed(0)}us/cyc)`;
      })
      .join('  ');
    console.log(`Decode phases:   ${phaseStr}`);

    const cycleParts: string[] = [];
    let mtpTotalMs = 0;
    let mtpTotalCycles = 0;
    for (const name of MTP_CYCLE_PHASES) {
      mtpTotalMs += s.phaseMs.get(name) ?? 0;
      mtpTotalCycles = Math.max(mtpTotalCycles, s.phaseCnt.get(name) ?? 0);
    }
    if (mtpTotalCycles > 0 && mtpTotalMs > 0) {
      cycleParts.push(
        `mtp_total=${(mtpTotalMs / 1000).toFixed(2)}s (${(mtpTotalMs / mtpTotalCycles).toFixed(2)}ms/cyc, n=${mtpTotalCycles})`,
      );
    }
    let treeTotalMs = 0;
    let treeTotalCycles = 0;
    for (const name of TREE_CYCLE_PHASES) {
      treeTotalMs += s.phaseMs.get(name) ?? 0;
      treeTotalCycles = Math.max(treeTotalCycles, s.phaseCnt.get(name) ?? 0);
    }
    if (treeTotalCycles > 0 && treeTotalMs > 0) {
      cycleParts.push(
        `tree_total=${(treeTotalMs / 1000).toFixed(2)}s (${(treeTotalMs / treeTotalCycles).toFixed(2)}ms/cyc, n=${treeTotalCycles})`,
      );
    }
    if (cycleParts.length > 0) {
      console.log(`Decode cycles:   ${cycleParts.join('  ')}`);
    }
  }

  if (s.engineCounters.size > 0) {
    const engStr = [...s.engineCounters.entries()]
      .sort(([a], [b]) => a.localeCompare(b))
      .map(([k, v]) => `${k}=${k === 'poolGrowMs' ? v.toFixed(1) : Math.trunc(v)}`)
      .join('  ');
    console.log(`Engine counters: ${engStr}`);
  }

  if (s.runtime) {
    const rtParts: string[] = [];
    if (s.runtime.totalBatches > 0) {
      rtParts.push(
        `decodeBatches={${formatWidthBuckets(s.runtime.widthCounts)}} mean_width=${s.runtime.meanBatchWidth.toFixed(2)}`,
      );
    }
    if (s.runtime.contendedPrefill) {
      const cp = s.runtime.contendedPrefill;
      rtParts.push(
        `contendedPrefill(n=${cp.samples}): p50=${cp.p50.toFixed(0)}ms p95=${cp.p95.toFixed(0)}ms max=${cp.max.toFixed(0)}ms mean=${cp.mean.toFixed(1)}ms`,
      );
    }
    if (rtParts.length > 0) {
      console.log(`Runtime stats:   ${rtParts.join('  ')}`);
    }
  }

  console.log(
    `MLX memory:      max_active=${(s.maxMemActive / 1024 ** 3).toFixed(2)} GiB  ` +
      `max_peak=${(s.maxMemPeak / 1024 ** 3).toFixed(2)} GiB  ` +
      `min_memorystatus_level=${s.minMemLevel}%`,
  );

  console.log('\n--- Per-turn waterfall ---');
  console.log(
    `${padLeft('#', 2)} ${padLeft('sess', 5)} ${padLeft('c', 2)} ${padLeft('prompt', 7)} ` +
      `${padLeft('cached', 7)} ${padLeft('hit%', 5)} ${padLeft('src', 9)} ${padLeft('out', 5)} ` +
      `${padLeft('ttft', 6)} ${padLeft('pf_tps', 6)} ${padLeft('dc_tps', 6)} ` +
      `${padLeft('fwd_ms', 6)} ${padLeft('evl_ms', 6)} ${padLeft('wall', 6)} ${padLeft('lost', 6)} err`,
  );
  const sessAlias = new Map<string, string>();
  for (let idx = 0; idx < s.turns.length; idx++) {
    const t = s.turns[idx];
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
  if (s.warmColdCliffs.length > 0) {
    const items = s.warmColdCliffs
      .slice(0, 10)
      .map((c) => `T${c.idx}(${c.ct}/${c.pt}, lost=${c.lost})`)
      .join(', ');
    console.log(`Warm turns with hit% < 50% (${s.warmColdCliffs.length}): ${items}`);
  } else {
    console.log('Warm turns with hit% < 50%: 0 (healthy)');
  }
  const slowTtft = s.turns.map((t, i) => ({ i, ms: t.ttftMs ?? 0 })).filter((x) => x.ms >= 10000);
  if (slowTtft.length > 0) {
    const items = slowTtft
      .slice(0, 10)
      .map((x) => `T${x.i}(${(x.ms / 1000).toFixed(1)}s)`)
      .join(', ');
    console.log(`Slow TTFT >= 10s (${slowTtft.length}): ${items}`);
  }
  if (s.errTurns.length > 0) {
    const items = s.errTurns
      .slice(0, 5)
      .map((t) => t.outcome ?? t.error ?? 'error')
      .join(', ');
    console.log(`Failed turns (${s.errTurns.length}): ${items}`);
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

function fmtSigned(delta: number, decimals: number, suffix = ''): string {
  const sign = delta > 0 ? '+' : '';
  return `${sign}${delta.toFixed(decimals)}${suffix}`;
}

function fmtDeltaWithPct(baseVal: number, optVal: number, decimals: number, suffix = ''): string {
  const diff = optVal - baseVal;
  const absPart = fmtSigned(diff, decimals, suffix);
  if (baseVal === 0) return absPart;
  const pct = (diff / baseVal) * 100;
  return `${absPart} (${fmtSigned(pct, 1, '%')})`;
}

function fmtConcCell(vals: number[] | undefined): string {
  if (!vals || vals.length === 0) return '-';
  return `${average(vals).toFixed(1)} t/s (n=${vals.length})`;
}

function fmtConcDelta(baseVals: number[] | undefined, optVals: number[] | undefined): string {
  if (!baseVals || baseVals.length === 0 || !optVals || optVals.length === 0) return '-';
  return fmtDeltaWithPct(average(baseVals), average(optVals), 1, ' t/s');
}

function printContextBucketTable(
  title: string,
  baseBuckets: ContextBucketStats[],
  optBuckets: ContextBucketStats[],
): void {
  console.log(`\n=== MATCHED CONTEXT BUCKETS (${title}) ===`);
  const activeIndices = CONTEXT_BUCKETS.map((_, i) => i).filter(
    (i) => baseBuckets[i].turns > 0 || optBuckets[i].turns > 0,
  );
  if (activeIndices.length === 0) {
    console.log('  (no turns with output >= 16)');
    return;
  }

  console.log(
    `${padRight('Bucket', 8)} ${padLeft('n(B/O)', 9)}  ` +
      `${padLeft('cyc_ms B', 9)} ${padLeft('cyc_ms O', 9)} ${padLeft('cyc delta', 18)}  ` +
      `${padLeft('tok/c B', 7)} ${padLeft('tok/c O', 7)} ${padLeft('tok/c d', 8)}  ` +
      `${padLeft('dc B', 6)} ${padLeft('dc O', 6)} ${padLeft('dc delta', 16)}`,
  );
  console.log('-'.repeat(118));

  for (const i of activeIndices) {
    const b = baseBuckets[i];
    const o = optBuckets[i];

    const bCycMs = b.totalCycles > 0 ? b.totalPhaseMs / b.totalCycles : null;
    const oCycMs = o.totalCycles > 0 ? o.totalPhaseMs / o.totalCycles : null;
    const cycDelta = bCycMs !== null && oCycMs !== null ? fmtDeltaWithPct(bCycMs, oCycMs, 2, 'ms') : '-';

    const bTokCyc = b.totalCycles > 0 ? b.totalCycleOutTokens / b.totalCycles : null;
    const oTokCyc = o.totalCycles > 0 ? o.totalCycleOutTokens / o.totalCycles : null;
    const tokDelta = bTokCyc !== null && oTokCyc !== null ? fmtSigned(oTokCyc - bTokCyc, 2) : '-';

    const bDc = b.decodeTpsCount > 0 ? b.decodeTpsSum / b.decodeTpsCount : null;
    const oDc = o.decodeTpsCount > 0 ? o.decodeTpsSum / o.decodeTpsCount : null;
    const dcDelta = bDc !== null && oDc !== null ? fmtDeltaWithPct(bDc, oDc, 1) : '-';

    console.log(
      `${padRight(b.label, 8)} ${padLeft(`${b.turns}/${o.turns}`, 9)}  ` +
        `${padLeft(bCycMs !== null ? `${bCycMs.toFixed(2)}ms` : '-', 9)} ` +
        `${padLeft(oCycMs !== null ? `${oCycMs.toFixed(2)}ms` : '-', 9)} ` +
        `${padLeft(cycDelta, 18)}  ` +
        `${padLeft(bTokCyc !== null ? bTokCyc.toFixed(2) : '-', 7)} ` +
        `${padLeft(oTokCyc !== null ? oTokCyc.toFixed(2) : '-', 7)} ` +
        `${padLeft(tokDelta, 8)}  ` +
        `${padLeft(bDc !== null ? bDc.toFixed(1) : '-', 6)} ` +
        `${padLeft(oDc !== null ? oDc.toFixed(1) : '-', 6)} ` +
        `${padLeft(dcDelta, 16)}`,
    );
  }
}

function compareRunDirs(baseDir: string, optDir: string): void {
  const base = loadRunSummary(baseDir);
  const opt = loadRunSummary(optDir);
  if (!base || !opt) {
    process.exitCode = 1;
    return;
  }

  const baseName = basename(resolve(baseDir));
  const optName = basename(resolve(optDir));

  const baseWarmHit = base.warmPrompt > 0 ? (100 * base.warmCached) / base.warmPrompt : 0;
  const optWarmHit = opt.warmPrompt > 0 ? (100 * opt.warmCached) / opt.warmPrompt : 0;
  const basePfWall = base.totPfMs > 0 ? (base.totPrefill * 1000) / base.totPfMs : 0;
  const optPfWall = opt.totPfMs > 0 ? (opt.totPrefill * 1000) / opt.totPfMs : 0;
  const basePfOwn = base.totPfOwnMs > 0 ? (base.totPrefill * 1000) / base.totPfOwnMs : 0;
  const optPfOwn = opt.totPfOwnMs > 0 ? (opt.totPrefill * 1000) / opt.totPfOwnMs : 0;

  const baseTtftP50 = percentile(base.ttfts, 50);
  const optTtftP50 = percentile(opt.ttfts, 50);
  const baseTtftP95 = percentile(base.ttfts, 95);
  const optTtftP95 = percentile(opt.ttfts, 95);
  const baseTtftMax = base.ttfts.length > 0 ? Math.max(...base.ttfts) : 0;
  const optTtftMax = opt.ttfts.length > 0 ? Math.max(...opt.ttfts) : 0;

  const baseItlP95 = percentile(base.itlP95s, 95);
  const optItlP95 = percentile(opt.itlP95s, 95);
  const baseItlMax = base.itlMaxs.length > 0 ? Math.max(...base.itlMaxs) : 0;
  const optItlMax = opt.itlMaxs.length > 0 ? Math.max(...opt.itlMaxs) : 0;

  const baseMeanWidth = base.runtime && base.runtime.totalBatches > 0 ? base.runtime.meanBatchWidth : null;
  const optMeanWidth = opt.runtime && opt.runtime.totalBatches > 0 ? opt.runtime.meanBatchWidth : null;

  const rows: Array<[string, string, string, string]> = [
    ['turns', String(base.turns.length), String(opt.turns.length), fmtSigned(opt.turns.length - base.turns.length, 0)],
    ['output tok', String(base.totOut), String(opt.totOut), fmtDeltaWithPct(base.totOut, opt.totOut, 0)],
    [
      'warm KV hit%',
      `${baseWarmHit.toFixed(1)}%`,
      `${optWarmHit.toFixed(1)}%`,
      fmtSigned(optWarmHit - baseWarmHit, 1, 'pp'),
    ],
    ['reuse_lost', String(base.totLost), String(opt.totLost), fmtSigned(opt.totLost - base.totLost, 0)],
    [
      'prefill wall',
      `${basePfWall.toFixed(1)} t/s`,
      `${optPfWall.toFixed(1)} t/s`,
      fmtDeltaWithPct(basePfWall, optPfWall, 1, ' t/s'),
    ],
    [
      'prefill own',
      `${basePfOwn.toFixed(1)} t/s`,
      `${optPfOwn.toFixed(1)} t/s`,
      fmtDeltaWithPct(basePfOwn, optPfOwn, 1, ' t/s'),
    ],
    [
      'ttft p50',
      `${baseTtftP50.toFixed(0)} ms`,
      `${optTtftP50.toFixed(0)} ms`,
      fmtDeltaWithPct(baseTtftP50, optTtftP50, 0, 'ms'),
    ],
    [
      'ttft p95',
      `${baseTtftP95.toFixed(0)} ms`,
      `${optTtftP95.toFixed(0)} ms`,
      fmtDeltaWithPct(baseTtftP95, optTtftP95, 0, 'ms'),
    ],
    [
      'ttft max',
      `${baseTtftMax.toFixed(0)} ms`,
      `${optTtftMax.toFixed(0)} ms`,
      fmtDeltaWithPct(baseTtftMax, optTtftMax, 0, 'ms'),
    ],
    [
      'decode c=1',
      fmtConcCell(base.dcByConc.get('1')),
      fmtConcCell(opt.dcByConc.get('1')),
      fmtConcDelta(base.dcByConc.get('1'), opt.dcByConc.get('1')),
    ],
    [
      'decode c=2',
      fmtConcCell(base.dcByConc.get('2')),
      fmtConcCell(opt.dcByConc.get('2')),
      fmtConcDelta(base.dcByConc.get('2'), opt.dcByConc.get('2')),
    ],
    [
      'decode c=3',
      fmtConcCell(base.dcByConc.get('3')),
      fmtConcCell(opt.dcByConc.get('3')),
      fmtConcDelta(base.dcByConc.get('3'), opt.dcByConc.get('3')),
    ],
    [
      'decode c=4+',
      fmtConcCell(base.dcByConc.get('4+')),
      fmtConcCell(opt.dcByConc.get('4+')),
      fmtConcDelta(base.dcByConc.get('4+'), opt.dcByConc.get('4+')),
    ],
    [
      'itl p95',
      `${baseItlP95.toFixed(1)} ms`,
      `${optItlP95.toFixed(1)} ms`,
      fmtDeltaWithPct(baseItlP95, optItlP95, 1, 'ms'),
    ],
    [
      'itl max',
      `${baseItlMax.toFixed(0)} ms`,
      `${optItlMax.toFixed(0)} ms`,
      fmtDeltaWithPct(baseItlMax, optItlMax, 0, 'ms'),
    ],
    [
      'stalls>500ms',
      `${base.stallsOver500} (${base.distinctStallEvents} ev)`,
      `${opt.stallsOver500} (${opt.distinctStallEvents} ev)`,
      `${fmtSigned(opt.stallsOver500 - base.stallsOver500, 0)} (${fmtSigned(opt.distinctStallEvents - base.distinctStallEvents, 0)} ev)`,
    ],
    [
      'poolGrow',
      `${base.poolGrowCalls} / ${base.poolGrowMs.toFixed(0)}ms`,
      `${opt.poolGrowCalls} / ${opt.poolGrowMs.toFixed(0)}ms`,
      `${fmtSigned(opt.poolGrowCalls - base.poolGrowCalls, 0)} / ${fmtSigned(opt.poolGrowMs - base.poolGrowMs, 0, 'ms')}`,
    ],
    [
      'mean batch width',
      baseMeanWidth !== null ? baseMeanWidth.toFixed(2) : '-',
      optMeanWidth !== null ? optMeanWidth.toFixed(2) : '-',
      baseMeanWidth !== null && optMeanWidth !== null ? fmtDeltaWithPct(baseMeanWidth, optMeanWidth, 2) : '-',
    ],
  ];

  console.log(`\n=== LIVE E2E COMPARE: ${baseName} -> ${optName} ===`);
  const metricW = 18;
  const colW = 22;
  const deltaW = 24;
  console.log(
    `${padRight('Metric', metricW)} ${padLeft('Base', colW)} ${padLeft('Opt', colW)} ${padLeft('Delta', deltaW)}`,
  );
  console.log('-'.repeat(metricW + colW * 2 + deltaW + 3));
  for (const [label, bVal, oVal, dVal] of rows) {
    console.log(`${padRight(label, metricW)} ${padLeft(bVal, colW)} ${padLeft(oVal, colW)} ${padLeft(dVal, deltaW)}`);
  }

  printContextBucketTable('c=1', base.contextBuckets.c1, opt.contextBuckets.c1);
  printContextBucketTable('c=4+', base.contextBuckets.c4Plus, opt.contextBuckets.c4Plus);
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
  if (cmd === 'compare') {
    const [baseDir, optDir] = rest;
    if (!baseDir || !optDir) {
      console.error('Usage: oxnode live_e2e.ts compare <base_dir> <opt_dir>');
      process.exit(2);
    }
    compareRunDirs(baseDir, optDir);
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
