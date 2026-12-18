// The newest version's demos. Older versions' demos live on the website (website/src/portato/past-demos.tsx), built
// from the parts this file exports.
import { ArrowUp, Download, Lock, Sparkles } from 'lucide-react';
import { AnimatePresence, motion } from 'motion/react';
import type { ReactElement, ReactNode } from 'react';

import { type AttachmentChipItem, AttachmentStrip } from '../components/arc-x/attachment-strip/attachment-strip';
import { ChatMarkdown } from '../components/arc-x/chat-markdown/chat-markdown';
import { Composer, type ComposerNotice } from '../components/arc-x/composer/composer';
import { InteractionCard, InteractionPresence } from '../components/arc-x/interaction-card/interaction-card';
import { LiveDot } from '../components/arc-x/live-dot/live-dot';
import { Message } from '../components/arc-x/message/message';
import { ModelBadge } from '../components/arc-x/model-badge/model-badge';
import { motionX } from '../components/arc-x/motion/motion';
import { useStaticMotion } from '../components/arc-x/motion/use-static-motion';
import { RowLookContext } from '../components/arc-x/row-look';
import { StageSwap } from '../components/arc-x/stage-swap/stage-swap';
import { SwapText } from '../components/arc-x/swap-text/swap-text';
import { Badge } from '../components/arc/badge/badge';
import { Button } from '../components/arc/button/button';
import { motionTokens } from '../components/arc/motion-tokens';
import { MessageText } from '../components/command-text';
import { WorkRow } from '../components/tool-rows';
import type { DemoKey } from '../lib/changelog';
import { CHAT, fill } from '../lib/chat-strings';
import { imageModelLicense, modelTitle } from '../lib/images/families';
import { IMAGES } from '../lib/images/strings';
import type { TranscriptEntry } from '../lib/types';
import { WHATS_NEW } from '../lib/whats-new-strings';
import { workCallOf } from '../lib/work-tools';
import { ModeSwitch } from '../pages/chat/thread-bar';
import { Exact } from '../pages/chat/work/permission';
import { Coast } from '../pages/images/art';
import { bytesText } from '../pages/images/bytes';
import { LicenseNotice } from '../pages/images/license-notice';
import cardStyles from '../pages/images/models-drawer.module.css';
import { PartsBar } from '../pages/images/parts-bar';
import styles from './whats-new-demos.module.css';
import appIcon from './whats-new-icon.webp';

const DEMO = WHATS_NEW.demo;

export const INSTANT = { duration: 0 } as const;
const PRESS_MS = 160;

export function pressedAt(time: number, at: number): boolean {
  return time >= at && time < at + PRESS_MS;
}

export const NOOP = (): void => {};

/** A press: a short scale on the snappy spring. */
function Press({ down, children }: { down: boolean; children: ReactNode }): ReactElement {
  const still = useStaticMotion();
  return (
    <motion.span
      className={styles.press}
      initial={false}
      animate={{ scale: down ? 0.97 : 1 }}
      transition={still ? INSTANT : motionTokens.spring.snappy}
    >
      {children}
    </motion.span>
  );
}

/** `Press` for a button inside a real part: `down` shrinks the buttons that `className` gives `scale: var(--press)`. */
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
function DemoWorkRow({ entry, folder }: { entry: ToolEntry; folder: string | null }): ReactElement | null {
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

/**
 * ms: the notification comes over another app, a click on it opens the request, and the command is allowed. Then the
 * computer is locked, and the end of the work shows on it and on the iPhone.
 */
const NOTIFY_AT = {
  ask: 400,
  press: 1500,
  open: 1660,
  allow: 2700,
  allowed: 2860,
  lock: 3700,
  done: 4400,
} as const;

/** A notification, drawn (the system draws the real one): it comes from the right on the computer, from the top on the phone. */
function Notice({ on, down, body }: { on: 'desk' | 'phone'; down: boolean; body: string }): ReactElement {
  const still = useStaticMotion();
  const from = still ? {} : on === 'desk' ? { x: 32 } : { y: -16 };
  return (
    <motion.div
      className={on === 'desk' ? styles.deskNotice : styles.phoneNotice}
      initial={{ opacity: 0, ...from }}
      animate={{ opacity: 1, x: 0, y: 0, scale: down ? 0.97 : 1 }}
      exit={{ opacity: 0, transition: still ? INSTANT : motionX.swap.out }}
      transition={still ? INSTANT : motionTokens.spring.smooth}
    >
      <img className={styles.noticeIcon} src={appIcon} alt="" draggable={false} />
      <span className={styles.noticeText}>
        <b>{DEMO.taskTitle}</b>
        <span>{body}</span>
      </span>
    </motion.div>
  );
}

/** The Work conversation that asks: the command waits on its card, then runs. */
function TaskWindow({ time }: { time: number }): ReactElement {
  const at = NOTIFY_AT;
  const asks = time < at.allowed;
  return (
    <>
      <p className={styles.taskHead}>
        <LiveDot
          tone={asks ? 'warning' : 'success'}
          pulse={time < at.done}
          size={6}
          label={asks ? DEMO.noticeRun : CHAT.workRun[0]}
        />
        {DEMO.taskTitle}
      </p>
      <div className={styles.thread}>
        <RowLookContext.Provider value="flush">
          <div className={styles.steps}>
            <DemoWorkRow
              folder={DEMO.taskFolder}
              entry={toolAt(time, -240, 0, 'read_file', { path: `${DEMO.taskFolder}/${DEMO.taskFile}` }, '')}
            />
            {asks ? null : (
              <DemoWorkRow
                folder={DEMO.taskFolder}
                entry={toolAt(
                  time,
                  at.allowed,
                  at.done,
                  'run_terminal_command',
                  { command: DEMO.taskCommand },
                  '12 passed',
                )}
              />
            )}
          </div>
        </RowLookContext.Provider>
        <PressIn down={pressedAt(time, at.allow)} className={styles.ask}>
          <InteractionPresence>
            {asks ? (
              <InteractionCard
                key="ask"
                title={CHAT.permRun}
                meta={`in ${DEMO.taskFolder}`}
                actions={
                  <>
                    <Button type="button" variant="secondary" size="sm">
                      {CHAT.deny}
                    </Button>
                    <Button type="button" variant="primary" size="sm">
                      {CHAT.allowOnce}
                    </Button>
                  </>
                }
              >
                <Exact label={CHAT.command} text={DEMO.taskCommand} />
              </InteractionCard>
            ) : null}
          </InteractionPresence>
        </PressIn>
      </div>
    </>
  );
}

/** Portato asks for the person over another app, and tells the iPhone about the end while the person is away. */
function Notify({ time }: { time: number }): ReactElement {
  const still = useStaticMotion();
  const at = NOTIFY_AT;
  const layer = { initial: { opacity: 0 }, animate: { opacity: 1 }, exit: { opacity: 0 } };
  return (
    <div className={styles.fit}>
      <div className={`${styles.stretch} ${styles.notify}`} inert>
        <div className={`${styles.window} ${styles.desk}`}>
          <div className={styles.notes}>
            <p>{DEMO.notesApp}</p>
            <span />
            <span />
            <span />
            <span />
          </div>
          <AnimatePresence initial={false}>
            {time >= at.open ? (
              <motion.div
                key="task"
                className={`${styles.window} ${styles.task}`}
                initial={still ? false : { opacity: 0, scale: 0.96, y: 8 }}
                animate={{ opacity: 1, scale: 1, y: 0 }}
                transition={still ? INSTANT : motionTokens.spring.smooth}
              >
                <TaskWindow time={time} />
              </motion.div>
            ) : null}
            {time >= at.lock ? (
              <motion.div
                key="lock"
                className={styles.deskLock}
                {...layer}
                transition={still ? INSTANT : { duration: motionTokens.duration.standard }}
              >
                <Lock size={18} strokeWidth={1.75} aria-hidden="true" />
                <span>{DEMO.clock}</span>
              </motion.div>
            ) : null}
          </AnimatePresence>
          <AnimatePresence initial={false}>
            {time >= at.ask && time < at.open ? (
              <Notice key="ask" on="desk" down={pressedAt(time, at.press)} body={DEMO.noticeRun} />
            ) : time >= at.done ? (
              <Notice key="done" on="desk" down={false} body={DEMO.noticeDone} />
            ) : null}
          </AnimatePresence>
        </div>
        <div className={styles.phone}>
          <span className={styles.phoneIsland} />
          <p className={styles.phoneClock}>{DEMO.clock}</p>
          <AnimatePresence initial={false}>
            {time >= at.done ? <Notice key="done" on="phone" down={false} body={DEMO.noticeDone} /> : null}
          </AnimatePresence>
          <span className={styles.phoneBar} />
        </div>
      </div>
    </div>
  );
}

/** ms: a video joins a question in Chat, Switch to Work takes both along, and the agent opens the file by its path. */
const FILE_AT = {
  type: 150,
  typed: 750,
  file: 1000,
  press: 2100,
  work: 2260,
  send: 3100,
  sent: 3260,
  run: 3560,
  ran: 4260,
  answer: 4460,
  answerEnd: 5060,
} as const;

const FILE_ANSWER = words(DEMO.clipAnswer);
const FILE_LINKS = { mode: 'work' } as const;

/** Any file: Chat names the one it cannot read, and Work opens it. */
function AnyFile({ time }: { time: number }): ReactElement {
  const at = FILE_AT;
  const mode = time < at.work ? 'chat' : 'work';
  const sent = time >= at.sent;
  const chip: AttachmentChipItem = {
    id: 'clip',
    kind: 'file',
    name: DEMO.clipName,
    bytes: DEMO.clipBytes,
    path: DEMO.clipPath,
    problem: mode === 'chat' ? CHAT.attach.folderWorkOnly : undefined,
  };
  const added = time >= at.file && !sent;
  const notice: ComposerNotice | undefined =
    added && mode === 'chat'
      ? {
          tone: 'neutral',
          text: fill(CHAT.attach.fileToWork, { name: DEMO.clipName }),
          action: { label: CHAT.attach.toWork, onSelect: NOOP },
        }
      : undefined;
  const shown = Math.ceil(part(time, at.answer, at.answerEnd) * FILE_ANSWER.length);
  const streaming = time >= at.answer && time < at.answerEnd;
  return (
    <div className={styles.fit}>
      <div className={`${styles.stretch} ${styles.window} ${styles.file}`} inert>
        <div className={styles.fileHead}>
          <ModeSwitch mode={mode} active={[]} onChange={NOOP} />
        </div>
        <div className={styles.thread}>
          {sent ? (
            <Message role="user" variant="chat">
              <div className={styles.fileSent}>
                <MessageText text={DEMO.clipAsk} />
                <AttachmentStrip readOnly items={[chip]} />
              </div>
            </Message>
          ) : null}
          {time >= at.run ? (
            <RowLookContext.Provider value="flush">
              <div className={styles.steps}>
                <DemoWorkRow
                  folder={null}
                  entry={toolAt(
                    time,
                    at.run,
                    at.ran,
                    'run_terminal_command',
                    { command: DEMO.clipCommand },
                    'Duration: 00:00:59',
                  )}
                />
              </div>
            </RowLookContext.Provider>
          ) : null}
          {time >= at.answer ? (
            <Message role="assistant" variant="chat" streaming={streaming} status={CHAT.writing}>
              <ChatMarkdown text={FILE_ANSWER.slice(0, shown).join('')} streaming={streaming} links={FILE_LINKS} />
            </Message>
          ) : null}
        </div>
        <PressIn down={pressedAt(time, at.press) || pressedAt(time, at.send)} className={styles.fileBox}>
          <Composer
            value={sent ? '' : typedAt(DEMO.clipAsk, time, at.type, at.typed)}
            onValueChange={NOOP}
            placeholder={sent ? CHAT.placeholderReply : CHAT.placeholderChat}
            phase={sent && time < at.answerEnd ? 'running' : 'idle'}
            blocked={notice === undefined ? undefined : CHAT.attach.blockedFileChat}
            onSend={NOOP}
            onStop={NOOP}
            notice={notice}
            attachments={added ? <AttachmentStrip items={[chip]} onRemove={NOOP} /> : null}
            tools={<ModelBadge name={DEMO.remoteModel} showLogo size="sm" />}
          />
        </PressIn>
      </div>
    </div>
  );
}

/** ms: one model takes the place of two, it is downloaded, and then the same model changes the picture. */
const MODEL_AT = {
  one: 1300,
  press: 2300,
  start: 2460,
  ready: 3800,
  typed: 4300,
  send: 4500,
  night: 4800,
} as const;

function PictureModelCard({ name, task, children }: { name: string; task: string; children?: ReactNode }) {
  return (
    <section className={`${cardStyles.card} ${styles.model}`}>
      <div className={cardStyles.head}>
        <div className={cardStyles.names}>
          <p className={cardStyles.name}>{modelTitle(name)}</p>
          <p className={cardStyles.task}>{task}</p>
        </div>
      </div>
      {children}
    </section>
  );
}

/** The Images page's models: two became one, which makes a picture and changes it. */
function PictureModel({ time }: { time: number }): ReactElement {
  const still = useStaticMotion();
  const at = MODEL_AT;
  const words = IMAGES.drawer;
  const one = time >= at.one;
  const total = DEMO.pictureModelBytes;
  const received = Math.round(part(time, at.start, at.ready) * total);
  const ready = time >= at.ready;
  const license = imageModelLicense(DEMO.pictureModel);
  return (
    <div className={styles.fit}>
      <div className={`${styles.stretch} ${styles.window} ${styles.pictures}`} inert>
        <div className={styles.picture}>
          <div className={styles.pictureArt}>
            <Coast time="day" />
            <AnimatePresence initial={false}>
              {time >= at.night ? (
                <motion.span
                  key="night"
                  initial={{ opacity: 0 }}
                  animate={{ opacity: 1 }}
                  transition={still ? INSTANT : { duration: motionTokens.duration.standard }}
                >
                  <Coast time="night" />
                </motion.span>
              ) : null}
            </AnimatePresence>
          </div>
          <div className={styles.pictureBox} data-off={ready ? undefined : ''}>
            <span>{typedAt(DEMO.pictureChange, time, at.ready, at.typed)}</span>
            <Press down={pressedAt(time, at.send)}>
              <span className={styles.pictureSend}>
                <ArrowUp size={12} strokeWidth={2} aria-hidden="true" />
              </span>
            </Press>
          </div>
        </div>
        <div className={styles.models}>
          <p className={styles.modelsHead}>
            {words.title}
            <span>
              <SwapText text={bytesText(one ? total : DEMO.picturesBeforeBytes)} />
            </span>
          </p>
          <StageSwap stage={one ? 'one' : 'two'} order={one ? 1 : 0}>
            <div className={styles.modelList}>
              {one ? (
                <PictureModelCard name={DEMO.pictureModel} task={words.taskUnified}>
                  {license === null ? null : <LicenseNotice license={license} variant="compact" />}
                  <div className={styles.modelFoot}>
                    {ready ? (
                      <Badge tone="success" dot size="sm">
                        {words.ready}
                      </Badge>
                    ) : time >= at.start ? (
                      <div className={styles.modelBar}>
                        <PartsBar
                          title={IMAGES.setup.bothBar}
                          note={fill(IMAGES.setup.progress, {
                            done: bytesText(received, total),
                            total: bytesText(total),
                          })}
                          value={received}
                          total={total}
                        />
                      </div>
                    ) : (
                      <Press down={pressedAt(time, at.press)}>
                        <Button type="button" size="sm">
                          <Download size={14} strokeWidth={1.75} aria-hidden="true" />
                          {fill(IMAGES.setup.download, { size: bytesText(total) })}
                        </Button>
                      </Press>
                    )}
                  </div>
                </PictureModelCard>
              ) : (
                DEMO.picturesBefore.map((model) => (
                  <PictureModelCard key={model.name} name={model.name} task={words.tasks[model.task]} />
                ))
              )}
            </div>
          </StageSwap>
        </div>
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
    case 'notify':
      return (time: number) => <Notify time={time} />;
    case 'any-file':
      return (time: number) => <AnyFile time={time} />;
    case 'picture-model':
      return (time: number) => <PictureModel time={time} />;
    case undefined:
      return <IconTile />;
  }
}

/** The still frame of each demo under reduced motion: the moment that shows the change. */
export function posterFor(key: DemoKey | undefined): number | undefined {
  switch (key) {
    case 'notify':
      return 5600;
    case 'any-file':
      return 5600;
    case 'picture-model':
      return 5800;
    case undefined:
      return undefined;
  }
}
