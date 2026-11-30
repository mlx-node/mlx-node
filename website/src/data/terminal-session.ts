import type { TypewriterTerminalStep } from '@/components/arc/typewriter-terminal/typewriter-terminal';

/**
 * The quickstart run behind the landing terminal (C4), recorded once: @mlx-node/cli 0.0.26 from the public registry,
 * a fresh home folder and npm prefix, an M5 Max, 2026-11-29. Port 8080, stopped after the ready lines.
 *
 * Only whole lines were dropped, and the home folder is written as ~. Nothing else was edited.
 * Dropped: npm's own update notice; the download's anonymous-access notice, title box, file list, per-file lines,
 * Hugging Face rate-limit warning, convert hint and verify lines; serve's disk capture line.
 */
export const recording = { cli: '0.0.26', machine: 'M5 Max', date: '2026-11-29', port: 8080 } as const;

export const quickstartSession: readonly TypewriterTerminalStep[] = [
  {
    command: 'npm install --global @mlx-node/cli',
    output: ['added 52 packages in 5s'],
  },
  {
    command: 'mlx download model --model Qwen/Qwen3-0.6B',
    output: [
      { text: 'Model: Qwen/Qwen3-0.6B', tone: 'muted' },
      { text: 'Output: ~/.mlx-node/models/qwen3-0.6b', tone: 'muted' },
      { text: 'Downloading 9 file(s) (~1.41 GB)...', tone: 'muted' },
      { text: 'Model downloaded successfully!', tone: 'success' },
    ],
  },
  {
    command: 'mlx serve --port 8080',
    output: [
      '[mlx] models dir: ~/.mlx-node/models | listening on http://127.0.0.1:8080 | discovered 1 model(s) | default: qwen3-0.6b',
      { text: '[mlx] paged KV disk cache: on', tone: 'muted' },
      { text: 'Press Ctrl+C to stop.', tone: 'muted' },
    ],
  },
];

/** The three commands, one per line: what the copy button copies and what readers without JavaScript see. */
export const quickstartCommands = quickstartSession.map((step) => step.command);
