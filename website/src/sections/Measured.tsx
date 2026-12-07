import { StatsBand, type Stat } from '@/components/arc/blocks/stats-band/stats-band';
import benchmarks from '@/data/benchmarks.json';
import { CONCURRENT_NOTES, DEEPSEEK_NOTES, I142 } from '@/data/links';
import { IslandIds } from '@/ui/IslandIds';
import { SourceLines, type SourceLine } from '@/ui/SourceLines';

import l from './landing.module.css';
import styles from './Measured.module.css';

/** Every figure on this section comes from benchmarks.json. Numbers are printed with fixed decimals, never raw JSON. */
const int = (value: number) => value.toLocaleString('en-US');
const fixed = (value: number, digits: number) => value.toFixed(digits);

const qwen = benchmarks.llamacppQwen;
const best = qwen.rows.reduce((top, row) => (row.prefillRatio > top.prefillRatio ? row : top));
const [otherA, otherB] = qwen.rows.filter((row) => row !== best);

const four = benchmarks.chats.rows.find((row) => row.chats === 4)!;
const restart = benchmarks.chats.restart;
const secondRun = benchmarks.chats.secondRun;
const [stepLow, stepHigh] = secondRun.rows.find((row) => row.chats === 4)!.stepRatio;

const deepseek = benchmarks.deepseek;
const peaks = deepseek.rows.map((row) => row.peakGiB);
const decodes = deepseek.rows.map((row) => row.decodeTokPerSec);
const peakMax = Math.max(...peaks);
const peakMin = Math.min(...peaks);

const gemmaShort = benchmarks.llamacppGemma.rows[0];
const qwenLong = qwen.rows[qwen.rows.length - 1];

const TITLE = 'Measured on one M5 Max';
const DESCRIPTION = 'One machine with 128 GB of memory. The setup and the source for each number are listed below.';

const STATS: Stat[] = [
  {
    value: best.prefillRatio,
    decimals: 3,
    suffix: 'x',
    label: `Prefill speed against llama.cpp at ${int(best.promptTokens)} prompt tokens`,
    detail: `${fixed(best.prefill[0], 1)} against ${fixed(best.prefill[1], 1)} tok/s, same GGUF file`,
    context: `${fixed(otherA.prefillRatio, 3)}x at ${int(otherA.promptTokens)} tokens and ${fixed(otherB.prefillRatio, 3)}x at ${int(otherB.promptTokens)}`,
  },
  {
    value: four.ratio,
    decimals: 2,
    suffix: 'x',
    label: 'Total output of four chats on one model, against one chat alone',
    detail: `${fixed(four.sumTokPerSec, 2)} tok/s summed across the four`,
    context: "The ratio is the source's own. One trial per case",
  },
  {
    value: restart.prefillMs,
    decimals: 0,
    suffix: 'ms',
    label: `Prefill after a restart, for a ${int(restart.conversationTokens)}-token chat`,
    detail: `${int(restart.cachedTokens)} tokens came back from the disk cache`,
    context: `${int(restart.firstStartPrefillMs)} ms on the first start. One trial`,
  },
  {
    value: peakMax,
    decimals: 1,
    suffix: 'GiB',
    label: 'Peak memory while running a model of about 500 GB',
    detail: 'DeepSeek V4.1 Flash, experts read from the SSD',
    context: `It is slow: ${fixed(Math.min(...decodes), 2)} to ${fixed(Math.max(...decodes), 2)} tok/s. Peak was ${fixed(peakMin, 1)} to ${fixed(peakMax, 1)} GiB across prompts`,
  },
];

const SOURCES: SourceLine[] = [
  {
    text: `${fixed(best.prefillRatio, 3)}x prefill. Qwen3.8-27B UD-Q4_K_XL, the same GGUF file in both runtimes. Matched 2,048-token prefill chunks; BF16 K/V in mlx-node, F16 in llama.cpp. Greedy, 512 new tokens, no speculative decoding, median of 3. M5 Max with 40 GPU cores and 128 GB, ${qwen.os}, ${qwen.date}.`,
    link: { label: 'Issue #142', href: I142 },
  },
  {
    text: `${fixed(four.ratio, 2)}x with four chats. Qwen3.8-27B UD-Q4_K_XL with its DFlash2 draft, 20 tools, thinking on, temperature 1.0. M5 Max, 128 GB, one trial per case, ${benchmarks.chats.date}. The four-chat row has its own one-chat baseline in the source, so do not divide ${fixed(four.sumTokPerSec, 2)} by a figure from another row. The source says to read its step ratio and not tok/s, because tok/s carries sampling luck; on ${secondRun.date} its per-step ratio for four chats was ${fixed(stepLow, 2)}x to ${fixed(stepHigh, 2)}x.`,
    link: { label: 'Concurrent inference notes', href: CONCURRENT_NOTES },
  },
  {
    text: `${int(restart.prefillMs)} ms. Same model, machine and date as line 2. One trial.`,
    link: { label: 'Concurrent inference notes', href: CONCURRENT_NOTES },
  },
  {
    text: `${fixed(peakMax, 1)} GiB peak. DeepSeek V4.1 Flash UD-Q4_K_XL, a 9-file GGUF of about 500 GB. 32 new tokens, greedy, each prompt cold in a fresh process, other apps holding about 69 GiB. M5 Max, 128 GB, internal SSD, ${deepseek.date}.`,
    link: { label: 'Model notes', href: DEEPSEEK_NOTES },
  },
];

/**
 * C6. Arc stats-band with four numbers, then their sources as text. The band keeps every stat hidden until a script
 * marks it in view, so it sits in a script-only box; without JavaScript the heading below and the source lines carry
 * the same figures.
 */
export default function Measured() {
  return (
    <IslandIds name="measured">
      <div id="measured" className={styles.measured}>
        <div data-js-only="">
          <StatsBand layout="divided" title={TITLE} description={DESCRIPTION} stats={STATS} />
        </div>
        <noscript>
          <div className={`${l.inner} ${styles.plainHeader}`}>
            <h2 className={l.heading}>{TITLE}</h2>
            <p className={l.lead}>{DESCRIPTION}</p>
          </div>
        </noscript>
        <div className={`${l.inner} ${styles.sources}`}>
          <SourceLines items={SOURCES} />
          <p className={l.note}>
            Not every row wins. Gemma 4 12B prefill ran at {fixed(gemmaShort.prefillRatio, 3)}x of llama.cpp at{' '}
            {int(gemmaShort.promptTokens)} prompt tokens, and Qwen3.8-27B decode at {fixed(qwenLong.decodeRatio, 3)}x at{' '}
            {int(qwenLong.promptTokens)}.
          </p>
          <p className={l.note}>
            <a className={l.link} href="/docs/performance">
              See every measurement
            </a>
          </p>
        </div>
      </div>
    </IslandIds>
  );
}
