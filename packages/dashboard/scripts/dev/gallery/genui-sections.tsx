/**
 * Gallery sections for generated views: the engine's recordings (`crates/mlx-genui/fixtures/ui-*.json`) drawn in their
 * answers, settled from the snapshot and streaming call by call, and the states no recording holds (broken, failed,
 * waiting, a refused Try again). A stand-in host answers inputs and presses: values echo back, sent marks draw.
 */

import type { UiEntry, UiFenceMeta, UiLive, UiNode, UiOp } from '@mlx-node/genui/types';
import { type ReactElement, useEffect, useMemo, useState } from 'react';

import { ChatMarkdown } from '../../../ui/src/components/arc-x/chat-markdown/chat-markdown';
import { UiEchoContext, type UiAct } from '../../../ui/src/components/arc-x/gen-ui/gen-ui-block';
import { Message } from '../../../ui/src/components/arc-x/message/message';
import { CHAT } from '../../../ui/src/lib/chat-strings';
import type { LinkRule } from '../../../ui/src/lib/link-rule';
import { toast } from '../../../ui/src/lib/toast';
import { createUiEcho, type UiEcho } from '../../../ui/src/lib/ui-echo';
import { applyUiOps, uiFromSnapshot, type UiEntries } from '../../../ui/src/lib/ui-store';

interface TextChange {
  entry: number;
  text?: string;
  append?: string;
  done: boolean;
}

interface Step {
  call: 'update' | 'input' | 'sent' | 'pass';
  args: unknown[];
  result: { ops?: UiOp[]; result?: { ops: UiOp[] } };
}

interface Fixture {
  name: string;
  about: string;
  steps: Step[];
  snapshot: UiEntry[];
}

const FILES = import.meta.glob<Fixture>('../../../../../crates/mlx-genui/fixtures/ui-*.json', {
  eager: true,
  import: 'default',
});

export function fixture(name: string): Fixture {
  for (const [path, value] of Object.entries(FILES)) if (path.endsWith(`/ui-${name}.json`)) return value;
  throw new Error(`crates/mlx-genui/fixtures/ui-${name}.json is missing`);
}

const NAMES = ['genui', 'tokyo', 'budget', 'widgets', 'parts', 'travel', 'broken'] as const;
const LINKS: LinkRule = { mode: 'chat', hosts: new Set() };
const NOW = Date.now();
/** One engine call per tick while a recording streams. */
const STEP_MS = 45;
/** The stand-in host's round trip. */
const HOST_MS = 90;

interface Replay {
  at: number;
  texts: ReadonlyMap<number, string>;
  done: ReadonlySet<number>;
  ui: UiEntries;
}

const START: Replay = { at: 0, texts: new Map(), done: new Set(), ui: uiFromSnapshot(undefined) };

function advance(fx: Fixture, state: Replay): Replay {
  const step = fx.steps[state.at];
  if (step === undefined) return state;
  let { texts, done } = state;
  if (step.call === 'update') {
    const nextTexts = new Map(texts);
    const nextDone = new Set(done);
    for (const change of step.args[0] as TextChange[]) {
      const before = nextTexts.get(change.entry) ?? '';
      nextTexts.set(change.entry, change.text ?? before + (change.append ?? ''));
      if (change.done) nextDone.add(change.entry);
    }
    texts = nextTexts;
    done = nextDone;
  }
  const ops = step.call === 'sent' ? (step.result.result?.ops ?? []) : (step.result.ops ?? []);
  return { at: state.at + 1, texts, done, ui: applyUiOps(state.ui, ops) };
}

export function settledOf(fx: Fixture): Replay {
  let state = START;
  while (state.at < fx.steps.length) state = advance(fx, state);
  return { ...state, done: new Set(state.texts.keys()), ui: uiFromSnapshot(fx.snapshot) };
}

function withLive(ui: UiEntries, e: number, f: number, change: (live: UiLive) => UiLive): UiEntries {
  const fence = ui.get(e)?.fences.find((x) => x.f === f);
  if (fence === undefined) return ui;
  return applyUiOps(ui, [{ op: 'live', e, f, live: change(fence.live ?? { values: {}, sent: [] }) }]);
}

export function withMeta(ui: UiEntries, e: number, f: number, change: (meta: UiFenceMeta) => UiFenceMeta): UiEntries {
  const fence = ui.get(e)?.fences.find((x) => x.f === f);
  if (fence === undefined) return ui;
  return applyUiOps(ui, [{ op: 'fence', e, f, meta: change(fence.meta) }]);
}

export type SetUi = (change: (ui: UiEntries) => UiEntries) => void;

/** What the app's host does with a view's calls, without an engine: values and sent marks come back after a beat. */
export function useStandIn(setUi: SetUi, refusePass = false): { echo: UiEcho | null; act: UiAct | undefined } {
  const [echo, setEcho] = useState<UiEcho | null>(null);
  useEffect(() => {
    const made = createUiEcho({
      post: (input) =>
        new Promise((resolve) => {
          setTimeout(() => {
            setUi((ui) =>
              withLive(ui, input.entry, input.ordinal, (live) => ({
                ...live,
                values: { ...live.values, [input.name]: input.value },
                echo: { ...live.echo, [input.client]: input.n },
              })),
            );
            resolve({});
          }, HOST_MS);
        }),
      message: () => CHAT.genui.noAnswer,
    });
    setEcho(made);
    return () => made.close();
  }, [setUi]);
  const act = useMemo<UiAct | undefined>(() => {
    if (echo === null) return undefined;
    return {
      send(text, event) {
        echo.action(event, (now, textNow) => {
          toast.info(textNow ?? text, { description: now.kind === 'fix' ? 'Fix turn' : `Sent from ${now.node}` });
          if (now.kind !== 'send') return;
          setTimeout(() => {
            setUi((ui) =>
              withLive(ui, now.entry, now.ordinal, (live) => ({
                ...live,
                sent: live.sent.includes(now.node) ? live.sent : [...live.sent, now.node],
              })),
            );
          }, HOST_MS);
        });
      },
      input: (ref, name, value) => echo.input(ref, name, value),
      pass(ref) {
        if (refusePass) {
          setTimeout(() => echo.problem(ref, CHAT.genui.refused['ui-busy']), HOST_MS);
          return;
        }
        echo.problem(ref, null);
        setUi((ui) => withMeta(ui, ref.entry, ref.ordinal, (meta) => ({ ...meta, status: 'waiting' })));
        setTimeout(() => {
          setUi((ui) => withMeta(ui, ref.entry, ref.ordinal, (meta) => ({ ...meta, status: 'failed' })));
        }, 1_600);
      },
    };
  }, [echo, setUi, refusePass]);
  return { echo, act };
}

export function useEchoConfirm(echo: UiEcho | null, ui: UiEntries): void {
  useEffect(() => {
    echo?.confirm(ui);
  }, [echo, ui]);
}

export function Answers({ replay, act }: { replay: Replay; act: UiAct | undefined }): ReactElement {
  const entries = Array.from(replay.texts.keys()).sort((a, b) => a - b);
  return (
    <div className="gallery-stage" style={{ maxWidth: 720 }}>
      {entries.map((entry) => {
        const streaming = !replay.done.has(entry);
        return (
          <Message key={entry} role="assistant" variant="chat" ts={NOW} streaming={streaming} status={CHAT.writing}>
            <ChatMarkdown
              text={replay.texts.get(entry) ?? ''}
              streaming={streaming}
              links={LINKS}
              ui={replay.ui.get(entry)}
              uiEntry={entry}
              uiAct={act}
            />
          </Message>
        );
      })}
    </div>
  );
}

function SettledAnswer({ name }: { name: (typeof NAMES)[number] }): ReactElement {
  const fx = fixture(name);
  const [replay, setReplay] = useState(() => settledOf(fx));
  const setUi = useMemo<SetUi>(() => (change) => setReplay((now) => ({ ...now, ui: change(now.ui) })), []);
  const { echo, act } = useStandIn(setUi);
  useEchoConfirm(echo, replay.ui);
  return (
    <UiEchoContext.Provider value={echo}>
      <div className="gallery-cell">
        <span>
          ui-{fx.name}: {fx.about}
        </span>
        <Answers replay={replay} act={act} />
      </div>
    </UiEchoContext.Provider>
  );
}

function StreamingAnswer({ name }: { name: (typeof NAMES)[number] }): ReactElement {
  const fx = fixture(name);
  const [replay, setReplay] = useState(START);
  useEffect(() => {
    const timer = setInterval(() => {
      setReplay((now) => {
        if (now.at >= fx.steps.length) {
          clearInterval(timer);
          return now.done.size === now.texts.size ? now : { ...now, done: new Set(now.texts.keys()) };
        }
        return advance(fx, now);
      });
    }, STEP_MS);
    return () => clearInterval(timer);
  }, [fx]);
  const setUi = useMemo<SetUi>(() => (change) => setReplay((now) => ({ ...now, ui: change(now.ui) })), []);
  const { echo, act } = useStandIn(setUi);
  useEchoConfirm(echo, replay.ui);
  return (
    <UiEchoContext.Provider value={echo}>
      <div className="gallery-cell">
        <span>
          ui-{fx.name}: call {replay.at} of {fx.steps.length}
        </span>
        <Answers replay={replay} act={act} />
      </div>
    </UiEchoContext.Provider>
  );
}

export function GenUiSettledSection(): ReactElement {
  return (
    <div className="gallery-stage">
      {NAMES.map((name) => (
        <SettledAnswer key={name} name={name} />
      ))}
    </div>
  );
}

export function GenUiStreamingSection(): ReactElement {
  return (
    <div className="gallery-stage">
      {NAMES.map((name) => (
        <StreamingAnswer key={name} name={name} />
      ))}
    </div>
  );
}

const FENCE = '```';

/** The first 32 UTF-16 units of a fence body: what alignment compares (docs/intelligent-ui.md 10.2). */
function headOf(body: string): string {
  return body.slice(0, 32);
}

export interface Built {
  label: string;
  text: string;
  snapshot: UiEntry[];
  refusePass?: boolean;
  /** A phone's width, for example 340; none is the width of the gallery. */
  width?: number;
}

const BROKEN_BODY = '<Card title="Week"\n  <Stat label="Steps" value={8200}\n</Card>';
const REQUEST_BODY = '{intent: "compare the three plans by price"}';
const BUILT_SOURCE = '<Card title="Plans">\n  <Table columns={["Plan", {label: "Price", unit: "$"}]}>\n';
const CHART_BODY = '<Columns>\n  <Chart kind="line" .../>\n  <Chart kind="area" .../>\n</Columns>';

function meta(kind: 'inline' | 'pass', status: UiFenceMeta['status'], body: string, key: string): UiFenceMeta {
  return { kind, status, head: headOf(body), roots: [], errors: [], key };
}

const LINE_SERIES = [
  { name: 'Prefill', values: [820, 910, 1040, 990, 1120] },
  { name: 'Decode', values: [62, 64, 61, 66, 68] },
];

/** One settled view of these nodes, the first of them its root. */
export function builtOf(label: string, nodes: UiNode[], values: UiLive['values'] = {}, width?: number): Built {
  const key = `1:0:${label}`;
  return {
    label,
    text: `${FENCE}ui\n<Card/>\n${FENCE}`,
    snapshot: [
      {
        e: 1,
        fences: [
          {
            f: 0,
            meta: { ...meta('inline', 'settled', '<Card/>', key), roots: [nodes[0]!.id] },
            nodes,
            live: { values, sent: [] },
          },
        ],
      },
    ],
    width,
  };
}

const BUILT: readonly Built[] = [
  {
    label: 'inline, broken: the code, then Fix',
    text: `Here is the week.\n\n${FENCE}ui\n${BROKEN_BODY}\n${FENCE}`,
    snapshot: [
      {
        e: 1,
        fences: [
          {
            f: 0,
            meta: {
              ...meta('inline', 'broken', BROKEN_BODY, '1:0:b0'),
              errors: [{ line: 1, col: 19, code: 'syntax', message: 'expected ">" to end the start tag' }],
            },
            nodes: [],
          },
        ],
      },
    ],
  },
  {
    label: 'inline, failed: the code, then Fix',
    text: `${FENCE}ui\n${BROKEN_BODY}\n${FENCE}`,
    snapshot: [{ e: 1, fences: [{ f: 0, meta: meta('inline', 'failed', BROKEN_BODY, '1:0:f0'), nodes: [] }] }],
  },
  {
    label: 'inline, waiting: nothing yet',
    text: `The view comes under this line.\n\n${FENCE}ui\n${BROKEN_BODY}\n${FENCE}`,
    snapshot: [{ e: 1, fences: [{ f: 0, meta: meta('inline', 'waiting', BROKEN_BODY, '1:0:w0'), nodes: [] }] }],
  },
  {
    label: 'pass, waiting: building',
    text: `The app builds the comparison.\n\n${FENCE}ui-request\n${REQUEST_BODY}\n${FENCE}`,
    snapshot: [{ e: 1, fences: [{ f: 0, meta: meta('pass', 'waiting', REQUEST_BODY, '1:0:pw'), nodes: [] }] }],
  },
  {
    label: 'pass, failed: Try again goes to building, then fails again',
    text: `${FENCE}ui-request\n${REQUEST_BODY}\n${FENCE}`,
    snapshot: [
      {
        e: 1,
        fences: [
          { f: 0, meta: { ...meta('pass', 'failed', REQUEST_BODY, '1:0:pf'), source: BUILT_SOURCE }, nodes: [] },
        ],
      },
    ],
  },
  {
    label: 'pass, broken: Try again refused (the problem line)',
    text: `${FENCE}ui-request\n${REQUEST_BODY}\n${FENCE}`,
    snapshot: [{ e: 1, fences: [{ f: 0, meta: meta('pass', 'broken', REQUEST_BODY, '1:0:pb'), nodes: [] }] }],
    refusePass: true,
  },
  {
    label: 'line and area charts (no recording has them)',
    text: `${FENCE}ui\n${CHART_BODY}\n${FENCE}`,
    snapshot: [
      {
        e: 1,
        fences: [
          {
            f: 0,
            meta: { ...meta('inline', 'settled', CHART_BODY, '1:0:ch'), roots: ['0'] },
            nodes: [
              { id: '0', tag: 'Columns', props: {}, kids: ['0/0', '0/1'] },
              {
                id: '0/0',
                tag: 'Chart',
                props: {
                  kind: 'line',
                  title: 'Speed by turn',
                  unit: 'tok/s',
                  labels: ['1', '2', '3', '4', '5'],
                  series: LINE_SERIES,
                },
              },
              {
                id: '0/1',
                tag: 'Chart',
                props: {
                  kind: 'area',
                  unit: 'GB',
                  labels: ['Mon', 'Tue', 'Wed', 'Thu', 'Fri'],
                  series: [{ name: 'Memory', values: [18.2, 21.5, 19.8, 24.1, 22.7] }],
                },
              },
            ],
            live: { values: {}, sent: [] },
          },
        ],
      },
    ],
  },
];

export function BuiltAnswer({ built }: { built: Built }): ReactElement {
  const [replay, setReplay] = useState<Replay>(() => ({
    at: 0,
    texts: new Map([[1, built.text]]),
    done: new Set([1]),
    ui: uiFromSnapshot(built.snapshot),
  }));
  const setUi = useMemo<SetUi>(() => (change) => setReplay((now) => ({ ...now, ui: change(now.ui) })), []);
  const { echo, act } = useStandIn(setUi, built.refusePass === true);
  useEchoConfirm(echo, replay.ui);
  return (
    <UiEchoContext.Provider value={echo}>
      <div className="gallery-cell" style={built.width === undefined ? undefined : { width: built.width }}>
        <span>{built.label}</span>
        <Answers replay={replay} act={act} />
      </div>
    </UiEchoContext.Provider>
  );
}

export function GenUiStatesSection(): ReactElement {
  return (
    <div className="gallery-stage">
      {BUILT.map((built) => (
        <BuiltAnswer key={built.label} built={built} />
      ))}
    </div>
  );
}
