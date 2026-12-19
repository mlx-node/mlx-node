// The newest version's demos. Older versions' demos live on the website (website/src/portato/past-demos.tsx), built
// from the parts this file exports.
import { Check, Sparkles } from 'lucide-react';
import { AnimatePresence, motion } from 'motion/react';
import { type CSSProperties, Fragment, type ReactElement, type ReactNode } from 'react';

import { ChatMarkdown } from '../components/arc-x/chat-markdown/chat-markdown';
import { Composer } from '../components/arc-x/composer/composer';
import { LiveDot } from '../components/arc-x/live-dot/live-dot';
import { Message } from '../components/arc-x/message/message';
import { ModelBadge } from '../components/arc-x/model-badge/model-badge';
import { ModelLogo, parseModelDisplay } from '../components/arc-x/model-badge/model-logos';
import { type ModelBaseOption, ModelPicker } from '../components/arc-x/model-picker/model-picker';
import pickerStyles from '../components/arc-x/model-picker/model-picker.module.css';
import { motionX } from '../components/arc-x/motion/motion';
import { useStaticMotion } from '../components/arc-x/motion/use-static-motion';
import pictureStyles from '../components/arc-x/picture-strip/picture-strip.module.css';
import { RowLookContext } from '../components/arc-x/row-look';
import { SwapCell } from '../components/arc-x/swap-cell/swap-cell';
import { Badge } from '../components/arc/badge/badge';
import { motionTokens } from '../components/arc/motion-tokens';
import { MessageText } from '../components/command-text';
import { PicturesBelowContext, WorkRow } from '../components/tool-rows';
import type { DemoKey } from '../lib/changelog';
import { CHAT, fill } from '../lib/chat-strings';
import type { TranscriptEntry } from '../lib/types';
import { WHATS_NEW } from '../lib/whats-new-strings';
import { workCallOf } from '../lib/work-tools';
import styles from './whats-new-demos.module.css';

const DEMO = WHATS_NEW.demo;

export const INSTANT = { duration: 0 } as const;
const PRESS_MS = 160;

export function pressedAt(time: number, at: number): boolean {
  return time >= at && time < at + PRESS_MS;
}

export const NOOP = (): void => {};

/** A press, a short scale on the snappy spring: `down` shrinks the buttons that `className` gives `scale: var(--press)`. */
export function PressIn({
  down,
  className,
  children,
}: {
  down: boolean;
  className: string;
  children: ReactNode;
}): ReactElement {
  const still = useStaticMotion();
  return (
    <motion.div
      className={className}
      initial={false}
      animate={{ '--press': down ? 0.97 : 1 }}
      transition={still ? INSTANT : motionTokens.spring.snappy}
    >
      {children}
    </motion.div>
  );
}

/** Any fixed instant: the rows' times count from it. */
const SINCE = 1_767_225_600_000;

export type ToolEntry = Extract<TranscriptEntry, { kind: 'tool' }>;

/** A tool call that runs from `at` to `end`, as the thread holds it at `time`. */
export function toolAt(time: number, at: number, end: number, name: string, input: object, output: string): ToolEntry {
  const done = time >= end;
  return {
    kind: 'tool',
    ts: SINCE + at,
    id: `${name}:${at}`,
    name,
    title: name,
    status: done ? 'completed' : 'in_progress',
    input: JSON.stringify(input),
    ...(done ? { output, endTs: SINCE + end } : {}),
  };
}

/** The words of a text, each with the white space after it. */
export function words(text: string): string[] {
  const out: string[] = [];
  let at = 0;
  while (at < text.length) {
    let end = at;
    while (end < text.length && text[end] !== ' ') end += 1;
    while (end < text.length && text[end] === ' ') end += 1;
    out.push(text.slice(at, end));
    at = end;
  }
  return out;
}

/** How far `time` is from `from` to `to`, 0 to 1. */
export function part(time: number, from: number, to: number): number {
  return Math.min(1, Math.max(0, (time - from) / (to - from)));
}

/** What is typed of `text` at `time`, from `from` to `to`. */
export function typedAt(text: string, time: number, from: number, to: number): string {
  return text.slice(0, Math.ceil(part(time, from, to) * text.length));
}

/** A Work row as the thread draws it. */
export function DemoWorkRow({ entry, folder }: { entry: ToolEntry; folder: string | null }): ReactElement | null {
  const call = workCallOf(entry, folder);
  if (call === null) return null;
  return (
    <WorkRow
      entry={entry}
      call={call}
      live={entry.status === 'in_progress'}
      temp={null}
      folder={folder}
      asking={false}
    />
  );
}

/** ms: a file is read, its picture comes under the row, and the answer says what it shows. */
const PICTURE_AT = { run: 500, ran: 1500, picture: 1700, answer: 2900, answerEnd: 3900 } as const;

const SALES_ANSWER = words(DEMO.salesAnswer);
const SALES_PICTURE = { n: 0, mediaType: 'image/png', bytes: DEMO.salesBytes, width: 272, height: 128 } as const;
const BEST = Math.max(...DEMO.salesMonths.map((month) => month.orders));
const WORK_LINKS = { mode: 'work' } as const;
const CHAT_LINKS = { mode: 'chat', hosts: new Set<string>() } as const;

/** The example picture, drawn: the orders of six months. */
function SalesChart(): ReactElement {
  const { width, height } = SALES_PICTURE;
  const base = 104;
  const step = (width - 32) / DEMO.salesMonths.length;
  return (
    <svg className={styles.chart} viewBox={`0 0 ${width} ${height}`} aria-hidden="true">
      <text x={16} y={20}>
        {DEMO.salesChart}
      </text>
      {DEMO.salesMonths.map(({ month, orders }, index) => {
        const middle = 16 + step * (index + 0.5);
        const [left, right] = [middle - 12, middle + 12];
        const top = base - (orders / BEST) * 64;
        const best = orders === BEST;
        return (
          <g key={month} data-best={best ? '' : undefined} textAnchor="middle">
            <path
              d={`M${left} ${base}V${top + 4}Q${left} ${top} ${left + 4} ${top}H${right - 4}Q${right} ${top} ${right} ${top + 4}V${base}Z`}
            />
            {best ? (
              <text x={middle} y={top - 6}>
                {orders}
              </text>
            ) : null}
            <text x={middle} y={base + 15}>
              {month}
            </text>
          </g>
        );
      })}
      <line x1={16} x2={width - 16} y1={base} y2={base} />
    </svg>
  );
}

/** Work reads a picture, and the picture stands in the thread under its row. */
function PictureInThread({ time }: { time: number }): ReactElement {
  const still = useStaticMotion();
  const at = PICTURE_AT;
  const entry = toolAt(time, at.run, at.ran, 'read_file', { path: `${DEMO.salesFolder}/${DEMO.salesFile}` }, '');
  const shown = Math.ceil(part(time, at.answer, at.answerEnd) * SALES_ANSWER.length);
  const streaming = time >= at.answer && time < at.answerEnd;
  const { width, height } = SALES_PICTURE;
  return (
    <div className={styles.fit}>
      <div className={`${styles.stretch} ${styles.window} ${styles.sales}`} inert>
        <p className={styles.taskHead}>
          <LiveDot tone="success" pulse={time < at.answerEnd} size={6} label={CHAT.workRun[0]} />
          {DEMO.salesTitle}
        </p>
        <div className={styles.thread}>
          <Message role="user" variant="chat">
            <MessageText text={DEMO.salesAsk} />
          </Message>
          {time >= at.run ? (
            <RowLookContext.Provider value="flush">
              <div className={styles.steps}>
                <PicturesBelowContext.Provider value>
                  <DemoWorkRow
                    folder={DEMO.salesFolder}
                    entry={time >= at.ran ? { ...entry, pictures: [SALES_PICTURE] } : entry}
                  />
                </PicturesBelowContext.Provider>
                <AnimatePresence initial={false}>
                  {time >= at.picture ? (
                    <motion.div
                      key="picture"
                      className={styles.salesPicture}
                      initial={{ opacity: 0, y: still ? 0 : motionX.reveal.rise }}
                      animate={{ opacity: 1, y: 0 }}
                      transition={
                        still ? INSTANT : { duration: motionX.reveal.duration, ease: [...motionX.reveal.ease] }
                      }
                    >
                      <ul className={pictureStyles.list} data-one="sized">
                        <li className={pictureStyles.item}>
                          <span className={pictureStyles.tile} style={{ '--w': width, '--h': height } as CSSProperties}>
                            <SalesChart />
                          </span>
                        </li>
                      </ul>
                    </motion.div>
                  ) : null}
                </AnimatePresence>
              </div>
            </RowLookContext.Provider>
          ) : null}
          {time >= at.answer ? (
            <Message role="assistant" variant="chat" streaming={streaming} status={CHAT.writing}>
              <ChatMarkdown text={SALES_ANSWER.slice(0, shown).join('')} streaming={streaming} links={WORK_LINKS} />
            </Message>
          ) : null}
        </div>
      </div>
    </div>
  );
}

/** ms: a message goes to a model on the computer, the iPhone's next conversation takes that model, both are marked. */
const START_AT = {
  type: 500,
  typed: 1300,
  send: 1500,
  sent: 1660,
  same: 2400,
  dots: 2900,
  answer: 3200,
  answerEnd: 4400,
} as const;

const START_ANSWER = words(DEMO.remoteAnswer);

/** A model's badge and, once `on`, the dot that says both devices have it. */
function SameModel({ on, children }: { on: boolean; children: ReactNode }): ReactElement {
  const still = useStaticMotion();
  return (
    <span className={styles.model}>
      {children}
      <span className={styles.modelDot}>
        <AnimatePresence initial={false}>
          {on ? (
            <motion.span
              key="dot"
              className={styles.model}
              initial={{ opacity: 0, scale: still ? 1 : 0.5 }}
              animate={{ opacity: 1, scale: 1 }}
              transition={still ? INSTANT : motionTokens.spring.snappy}
            >
              <LiveDot tone="success" size={6} label={DEMO.sameModel} />
            </motion.span>
          ) : null}
        </AnimatePresence>
      </span>
    </span>
  );
}

/** A message on the computer, and the iPhone's New screen starts on the same model. */
function StartModel({ time }: { time: number }): ReactElement {
  const at = START_AT;
  const sent = time >= at.sent;
  const shown = Math.ceil(part(time, at.answer, at.answerEnd) * START_ANSWER.length);
  const streaming = time >= at.answer && time < at.answerEnd;
  return (
    <div className={styles.fit}>
      <div className={`${styles.stretch} ${styles.start}`} inert>
        <div className={`${styles.window} ${styles.desk}`}>
          {sent ? (
            <div className={styles.thread}>
              <Message role="user" variant="chat">
                <MessageText text={DEMO.remoteAsk} />
              </Message>
              {time >= at.answer ? (
                <Message role="assistant" variant="chat" streaming={streaming} status={CHAT.writing}>
                  <ChatMarkdown text={START_ANSWER.slice(0, shown).join('')} streaming={streaming} links={CHAT_LINKS} />
                </Message>
              ) : null}
            </div>
          ) : (
            <p className={styles.hero}>
              <b>{CHAT.heroChatTitle}</b>
              {fill(CHAT.heroChatModel, { model: DEMO.remoteModel, device: DEMO.hostName })}
            </p>
          )}
          <PressIn down={pressedAt(time, at.send)} className={styles.box}>
            <Composer
              value={sent ? '' : typedAt(DEMO.remoteAsk, time, at.type, at.typed)}
              onValueChange={NOOP}
              placeholder={sent ? CHAT.placeholderReply : CHAT.placeholderChat}
              phase={sent && time < at.answerEnd ? 'running' : 'idle'}
              onSend={NOOP}
              onStop={NOOP}
              tools={
                <SameModel on={time >= at.dots}>
                  <ModelBadge name={DEMO.remoteModel} showLogo size="sm" />
                </SameModel>
              }
            />
          </PressIn>
        </div>
        <div className={styles.phone}>
          <span className={styles.phoneIsland} />
          <p className={styles.hero}>
            <b>{DEMO.phoneTitle}</b>
            {fill(DEMO.phoneNote, { host: DEMO.hostName })}
          </p>
          <div className={styles.phoneBox}>
            <span>{DEMO.phonePrompt}</span>
            <div className={styles.phonePill}>
              <SameModel on={time >= at.dots}>
                <SwapCell
                  active={time >= at.same ? 'same' : 'own'}
                  items={{
                    own: <ModelBadge name={DEMO.phoneModel} showLogo size="sm" />,
                    same: <ModelBadge name={DEMO.remoteModel} showLogo size="sm" />,
                  }}
                />
              </SameModel>
            </div>
          </div>
          <span className={styles.phoneBar} />
        </div>
      </div>
    </div>
  );
}

/** ms: the model menu opens, NemoChonk is picked, and it answers a question. */
const NANO_AT = {
  open: 300,
  over: 1100,
  pick: 1500,
  picked: 1660,
  type: 2000,
  typed: 2800,
  send: 3000,
  sent: 3160,
  answer: 3600,
  answerEnd: 4700,
} as const;

const NANO_ANSWER = words(DEMO.nanoAnswer);

function oneModel(id: string): ModelBaseOption {
  return {
    base: id,
    state: 'idle',
    facts: [],
    variants: [{ id, label: id, state: 'idle', facts: [] }],
    preselect: id,
  };
}

const NANO_MODELS: readonly ModelBaseOption[] = [oneModel(DEMO.remoteModel), oneModel(DEMO.nanoModel)];

/** The menu's groups: the provider and its model. */
const NANO_MENU = [
  { provider: 'Qwen', model: DEMO.remoteModel },
  { provider: 'Mistral', model: DEMO.nanoModel },
] as const;

/** The model menu, drawn with its own styles: the real one opens in a layer over the page. */
function ModelMenu({ over }: { over: boolean }): ReactElement {
  return (
    <div className={pickerStyles.list}>
      {NANO_MENU.map(({ provider, model }) => {
        const shown = parseModelDisplay(model);
        return (
          <Fragment key={provider}>
            <div className={pickerStyles.groupLabel}>{provider}</div>
            <div
              className={`${pickerStyles.item} ${pickerStyles.compact}`}
              data-over={over && shown.preview ? '' : undefined}
            >
              <ModelLogo model={model} className={pickerStyles.compactMark} />
              <span className={pickerStyles.compactName}>
                <span className={pickerStyles.compactNameText}>{shown.name}</span>
                {shown.preview ? (
                  <Badge color="amber" size="sm" outline pill className={pickerStyles.previewBadge}>
                    {CHAT.modelPreview.badge}
                  </Badge>
                ) : null}
              </span>
              {shown.preview ? null : (
                <span className={pickerStyles.check}>
                  <Check aria-hidden="true" />
                </span>
              )}
            </div>
          </Fragment>
        );
      })}
    </div>
  );
}

/** Chat with NemoChonk Nano: picked in the model menu, then asked. */
function Nemochonk({ time }: { time: number }): ReactElement {
  const still = useStaticMotion();
  const at = NANO_AT;
  const picked = time >= at.picked;
  const sent = time >= at.sent;
  const shown = Math.ceil(part(time, at.answer, at.answerEnd) * NANO_ANSWER.length);
  const streaming = time >= at.answer && time < at.answerEnd;
  return (
    <div className={styles.fit}>
      <div className={`${styles.stretch} ${styles.window} ${styles.nano}`} inert>
        <p className={styles.taskHead}>{CHAT.modeChat}</p>
        {sent ? (
          <div className={styles.thread}>
            <Message role="user" variant="chat">
              <MessageText text={DEMO.nanoAsk} />
            </Message>
            {time >= at.answer ? (
              <Message role="assistant" variant="chat" streaming={streaming} status={CHAT.writing}>
                <ChatMarkdown text={NANO_ANSWER.slice(0, shown).join('')} streaming={streaming} links={CHAT_LINKS} />
              </Message>
            ) : null}
          </div>
        ) : (
          <p className={styles.hero}>
            <b>{CHAT.heroChatTitle}</b>
          </p>
        )}
        <PressIn down={pressedAt(time, at.send)} className={styles.box}>
          <Composer
            value={sent ? '' : typedAt(DEMO.nanoAsk, time, at.type, at.typed)}
            onValueChange={NOOP}
            placeholder={sent ? CHAT.placeholderReply : CHAT.placeholderChat}
            phase={sent && time < at.answerEnd ? 'running' : 'idle'}
            onSend={NOOP}
            onStop={NOOP}
            tools={
              <ModelPicker
                value={picked ? DEMO.nanoModel : DEMO.remoteModel}
                bases={NANO_MODELS}
                onValueChange={NOOP}
              />
            }
          />
        </PressIn>
        <AnimatePresence initial={false}>
          {time >= at.open && !picked ? (
            <motion.div
              key="menu"
              className={`${pickerStyles.menu} ${pickerStyles.moreMenu} ${styles.modelMenu}`}
              // The real menu's own CSS transition would run on top of this motion.
              style={{ transition: 'none' }}
              initial={still ? false : { opacity: 0, y: 6, scale: 0.97 }}
              animate={{ opacity: 1, y: 0, scale: 1 }}
              exit={{ opacity: 0, transition: still ? INSTANT : motionX.swap.out }}
              transition={still ? INSTANT : motionTokens.spring.snappy}
            >
              <ModelMenu over={time >= at.over} />
            </motion.div>
          ) : null}
        </AnimatePresence>
      </div>
    </div>
  );
}

/** A highlight with no demo: one icon on the stage. */
export function IconTile(): ReactElement {
  return (
    <div className={styles.iconTile}>
      <Sparkles size={24} strokeWidth={1.75} aria-hidden="true" />
    </div>
  );
}

/** The demo of a highlight, as a function of the loop time; a still icon tile when it has none. */
export function demoFor(key: DemoKey | undefined): ReactNode | ((time: number) => ReactNode) {
  switch (key) {
    case 'thread-pictures':
      return (time: number) => <PictureInThread time={time} />;
    case 'start-model':
      return (time: number) => <StartModel time={time} />;
    case 'nemochonk':
      return (time: number) => <Nemochonk time={time} />;
    case undefined:
      return <IconTile />;
  }
}

/** The still frame of each demo under reduced motion: the moment that shows the change. */
export function posterFor(key: DemoKey | undefined): number | undefined {
  switch (key) {
    case 'thread-pictures':
      return 5600;
    case 'start-model':
      return 5600;
    case 'nemochonk':
      return 5600;
    case undefined:
      return undefined;
  }
}
