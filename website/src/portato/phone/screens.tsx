import { Check, ChevronRight, FileText, Laptop, Search, SquareTerminal, TriangleAlert } from 'lucide-react';
import type { ReactNode } from 'react';

import { Answer } from './markdown';
import { Bubble, MenuButton, SendButton, ThreadScreen } from './Phone';
import ph from './phone.module.css';
import styles from './screens.module.css';

/** The example computer of the app's own pairing demo (packages/dashboard/ui/src/lib/whats-new-strings.ts). */
export const HOST = 'Mac Studio';
export const PIN = '482913';
export const CODE = '7F3A-C21E';

const MODEL = 'Qwen4-35B-A3B';

const KEYS: readonly (readonly [string, string])[] = [
  ['1', ''],
  ['2', 'ABC'],
  ['3', 'DEF'],
  ['4', 'GHI'],
  ['5', 'JKL'],
  ['6', 'MNO'],
  ['7', 'PQRS'],
  ['8', 'TUV'],
  ['9', 'WXYZ'],
];

/** The sheet that takes the PIN (Pair/CodeStage.swift), filled in. */
export function PairScreen() {
  return (
    <div className={styles.dim}>
      <div className={styles.sheet}>
        <span className={styles.grabber} />
        <p className={styles.sheetTitle}>Enter the PIN from {HOST}</p>
        <p className={styles.label}>PIN</p>
        <div className={styles.cells} data-pin="">
          {[...PIN].map((digit, index) => (
            <span key={index} className={styles.cell}>
              <span className={styles.digit} style={{ '--n': index } as object}>
                {digit}
              </span>
            </span>
          ))}
        </div>
        <p className={styles.label}>Verification code</p>
        <div className={styles.cells}>
          {[...CODE].map((char, index) => (
            <span key={index} className={char === '-' ? styles.dash : `${styles.cell} ${styles.code}`}>
              {char}
            </span>
          ))}
        </div>
        <p className={styles.hint}>Check that {HOST} shows the same code. If it does not, tap Cancel.</p>
        <div className={styles.buttons}>
          <span className={styles.button}>Cancel</span>
          <span className={`${styles.button} ${styles.primary} ${styles.pairButton}`}>Pair</span>
        </div>
      </div>
      <div className={styles.keypad}>
        {KEYS.map(([digit, letters]) => (
          <span key={digit} className={styles.key}>
            {digit}
            {letters === '' ? null : <small>{letters}</small>}
          </span>
        ))}
        <span />
        <span className={styles.key}>0</span>
      </div>
    </div>
  );
}

const CAMERAS = `Take the **Sony RX100** if weight counts most. It fits in a pocket and has a real zoom.

| Camera | Weight | Zoom | Price |
| :--- | ---: | ---: | ---: |
| Sony RX100 VII | 302 g | 24 to 200 mm | $1,298 |
| Ricoh GR III | 257 g | 28 mm | $1,069 |
| Canon G7 X III | 304 g | 24 to 100 mm | $749 |

- The Sony lasts about 260 shots, so carry one spare battery.
- None of the three is sealed. A small dry bag helps.`;

/** A finished chat. */
export function ChatScreen() {
  return (
    <ThreadScreen
      title="Compare three small cameras"
      detail={MODEL}
      model={MODEL}
      effort="High"
      placeholder="Message"
      fromTop
    >
      <Bubble>Compare three small cameras for a hiking trip.</Bubble>
      <Thought>Thought for 4 s</Thought>
      <div className={styles.answer}>
        <Answer text={CAMERAS} />
      </div>
    </ThreadScreen>
  );
}

export function Thought({ children }: { children: ReactNode }) {
  return (
    <p className={styles.thought}>
      {children}
      <ChevronRight size={15} strokeWidth={2} />
    </p>
  );
}

export function Tool({
  icon,
  verb,
  waits = false,
  children,
}: {
  icon: ReactNode;
  verb: string;
  waits?: boolean;
  children: ReactNode;
}) {
  return (
    <span className={styles.row}>
      {icon}
      <span className={styles.call}>
        <b>{verb}</b> {children}
      </span>
      {waits ? null : <Check className={styles.done} size={16} strokeWidth={2} />}
    </span>
  );
}

/** A Work command that waits for the person, and what the agent does after "Allow once". */
export function ApproveScreen() {
  return (
    <ThreadScreen
      title="Fix the watering reminder"
      detail="garden-app"
      work
      model={MODEL}
      effort="High"
      placeholder={
        <span className={styles.swap}>
          <span className={styles.before}>Answer on the card above…</span>
          <span className={styles.after}>Give the agent a task</span>
        </span>
      }
      send={
        <span className={`${styles.swap} ${styles.sendSwap}`}>
          <SendButton busy className={styles.before} />
          <SendButton className={styles.after} />
        </span>
      }
      fromTop
    >
      <Bubble>The watering reminder fires twice on days with a time change. Find out why and fix it.</Bubble>
      <span className={styles.rows}>
        <Tool icon={<Search size={17} strokeWidth={1.75} />} verb="Searched files">
          “nextReminder”
        </Tool>
        <Tool icon={<FileText size={17} strokeWidth={1.75} />} verb="Read">
          src/reminders.ts
        </Tool>
      </span>
      <div className={styles.swap}>
        <div className={`${styles.ask} ${styles.before}`}>
          <p className={styles.askTitle}>Run this command?</p>
          <p className={styles.askFolder}>in ~/Code/garden-app</p>
          <p className={styles.command}>yarn install &amp;&amp; yarn test reminders</p>
          <p className={styles.warning}>
            <TriangleAlert size={15} strokeWidth={2} />
            This command downloads or installs software.
          </p>
          <div className={styles.buttons}>
            <span className={styles.button}>Deny</span>
            <span className={`${styles.button} ${styles.primary} ${styles.allow}`}>Allow once</span>
          </div>
          <p className={styles.always}>Always allow this command</p>
        </div>
        <div className={`${styles.result} ${styles.after}`}>
          <span className={styles.rows}>
            <Tool icon={<SquareTerminal size={17} strokeWidth={1.75} />} verb="Ran">
              <code>yarn test reminders</code>
            </Tool>
          </span>
          <Answer text="The scheduler added 24 hours. It now adds one calendar day, and the tests pass." />
        </div>
      </div>
    </ThreadScreen>
  );
}

type Point = readonly [x: number, y: number];

/** Output speed over two runs: seconds before now, tok/s. Example data, as in the app's own demo. */
const RUNS: readonly (readonly Point[])[] = [
  [
    [-96, 82],
    [-88, 86],
    [-78, 60],
    [-73, 63],
    [-67, 58],
    [-57, 85],
    [-52, 81],
    [-46, 87],
  ],
  [
    [-36, 61],
    [-29, 63],
    [-22, 57],
    [-12, 84],
    [-7, 81],
    [0, 86],
  ],
];

type Band = readonly [
  color: 'decode' | 'prefill' | 'other' | 'waiting',
  from: number,
  to: number,
  y: number,
  h: number,
];

const LANES: readonly Band[] = [
  ['prefill', -96, -90, 0, 1],
  ['other', -96, -90, 1, 0.15],
  ['decode', -90, -45, 0, 2],
  ['prefill', -75, -53, 1, 1],
  ['other', -75, -53, 2, 0.15],
  ['waiting', -69, -53, 2.15, 1],
  ['prefill', -36, -30, 0, 1],
  ['other', -36, -30, 1, 0.15],
  ['decode', -30, 0, 0, 2],
  ['prefill', -15, 0, 1, 1],
  ['other', -15, 0, 2, 0.15],
  ['waiting', -9, 0, 2.15, 1],
];

const PLOT = { left: 34, width: 302, speed: 128, lanes: 60 } as const;
const at = (second: number): number => PLOT.left + ((second + 120) / 120) * PLOT.width;
const speed = (value: number): number => PLOT.speed * (1 - value / 100);

/** A soft line through the points: each step keeps a flat tangent at both ends. */
function curve(points: readonly Point[]): string {
  return points
    .map(([x, y], index) => {
      const before = points[index - 1];
      if (before === undefined) return `M${at(x)} ${speed(y)}`;
      const half = (at(before[0]) + at(x)) / 2;
      return `C${half} ${speed(before[1])} ${half} ${speed(y)} ${at(x)} ${speed(y)}`;
    })
    .join('');
}

function area(points: readonly Point[]): string {
  const [first] = points;
  const last = points[points.length - 1];
  if (first === undefined || last === undefined) return '';
  return `${curve(points)}L${at(last[0])} ${speed(0)}L${at(first[0])} ${speed(0)}Z`;
}

function Grid({ height, marks }: { height: number; marks: readonly string[] }) {
  return marks.map((mark, index) => {
    const y = (height * index) / (marks.length - 1);
    return (
      <g key={mark}>
        <line x1={PLOT.left} x2={PLOT.left + PLOT.width} y1={y} y2={y} data-base={mark === '0' ? '' : undefined} />
        <text x={PLOT.left - 8} y={y + 4} textAnchor="end">
          {mark}
        </text>
      </g>
    );
  });
}

/** The Engine page: the state, the two speeds with the last two minutes, and the memory. */
export function EngineScreen() {
  return (
    <div className={ph.page}>
      <div className={ph.bar} data-plain="">
        <MenuButton />
        <span className={ph.titles}>
          <span className={ph.title}>Engine</span>
        </span>
        <span className={ph.round}>
          <Laptop size={24} strokeWidth={1.75} />
          <span className={ph.online} />
        </span>
      </div>
      <div className={styles.engine}>
        <div className={`${styles.card} ${styles.state}`}>
          <span className={styles.badge} data-tone="good">
            Running
          </span>
          <span className={styles.stop}>Stop</span>
          <span className={styles.machine}>Apple M5 Max · up 2h 35m</span>
        </div>
        <div className={styles.card}>
          <span className={styles.badge} data-tone="busy">
            Prefill + decode
          </span>
          <p className={styles.machine}>3 lanes · 1 decode · 1 prefill · 1 waiting</p>
          <div className={styles.speeds}>
            <Speed label="Output rate" value="86.1" />
            <Speed label="Prefill speed" value="1,840" />
          </div>
          <svg className={styles.chart} viewBox="0 -6 336 250" width="336" height="250">
            <Grid height={PLOT.speed} marks={['100', '50', '0']} />
            <g className={styles.draw}>
              {RUNS.map((run) => (
                <g key={run[0]?.[0]}>
                  <path d={area(run)} data-area="" />
                  <path d={curve(run)} data-line="" />
                </g>
              ))}
            </g>
            <circle className={styles.now} cx={at(0)} cy={speed(86)} r="5" />
            <g transform={`translate(0 ${PLOT.speed + 20})`}>
              <Grid height={PLOT.lanes} marks={['4', '2', '0']} />
              <g className={styles.draw}>
                {LANES.map(([color, from, to, y, h]) => (
                  <rect
                    key={`${color}${from}`}
                    data-lane={color}
                    x={at(from)}
                    width={at(to) - at(from)}
                    y={PLOT.lanes * (1 - (y + h) / 4)}
                    height={(PLOT.lanes * h) / 4}
                  />
                ))}
              </g>
              <text x={PLOT.left} y={PLOT.lanes + 18}>
                −2m
              </text>
              <text x={at(-60)} y={PLOT.lanes + 18} textAnchor="middle">
                −1m
              </text>
              <text x={at(0)} y={PLOT.lanes + 18} textAnchor="end">
                now
              </text>
            </g>
          </svg>
          <div className={styles.legend}>
            <span data-lane="decode">Decode</span>
            <span data-lane="prefill">Prefill</span>
            <span data-lane="other">Other</span>
            <span data-lane="waiting">Waiting</span>
          </div>
        </div>
        <div className={styles.card}>
          <p className={styles.memory}>
            Memory <span>Total</span> <b>41.4 GB</b>
          </p>
          <div className={styles.meter}>
            <span data-part="active" />
            <span data-part="cache" />
          </div>
          <p className={styles.part} data-part="active">
            MLX active <b>35.7 GB</b>
          </p>
          <p className={styles.part} data-part="cache">
            MLX cache (reusable) <b>5.7 GB</b>
          </p>
        </div>
      </div>
    </div>
  );
}

function Speed({ label, value }: { label: string; value: string }) {
  return (
    <span className={styles.speed}>
      <span>{label}</span>
      <span>
        <b>{value}</b> tok/s
      </span>
    </span>
  );
}
