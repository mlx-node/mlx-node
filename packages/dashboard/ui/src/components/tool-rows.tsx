import {
  ArrowLeft,
  Ban,
  Book,
  Camera,
  FilePen,
  FileText,
  Folder,
  Globe,
  Keyboard,
  KeyRound,
  ListChecks,
  MailOpen,
  MessageCircle,
  MousePointerClick,
  MoveVertical,
  PanelRight,
  PenLine,
  Radar,
  Search,
  TextCursorInput,
  Workflow,
  Wrench,
} from 'lucide-react';
import { createContext, use, useContext, useMemo, type ReactElement, type ReactNode } from 'react';

import { eventsWords, taskLiveOf } from '../lib/activity';
import { BROWSER } from '../lib/browser-strings';
import {
  type BrowserEntry,
  browserCallOf,
  browserDetail,
  browserErrorDetail,
  browserPageHost,
  browserTitle,
  type BrowserVerb,
  browserVerb,
  quietText,
} from '../lib/browser-tools';
import { CHAT, fill } from '../lib/chat-strings';
import type { ChatMode, LiveActivity, TaskLive } from '../lib/chat-types';
import type { CodeLang } from '../lib/code-lang';
import { commandProgram, programBrand } from '../lib/command-program';
import { formatCount, formatNumber } from '../lib/format';
import { githubCallOf } from '../lib/github-tools';
import { gmailCallOf } from '../lib/gmail-tools';
import { imessageCallOf } from '../lib/imessage-tools';
import { truncateMiddle } from '../lib/labels';
import { type LoginLine, loginCallOf } from '../lib/login-tools';
import { type AllowedMark, allowedWord, type DeniedMark, deniedWord } from '../lib/permission-text';
import { personalCallOf } from '../lib/personal/tools';
import { commandLanguage, outputLanguage } from '../lib/run-code';
import type { TranscriptEntry } from '../lib/types';
import { findLocalServers } from '../lib/web-address';
import type { WebResult } from '../lib/web-result-text';
import {
  errorNeedsSettings,
  httpUrl,
  oneLine,
  providerName,
  resultCountText,
  webCallOf,
  webErrorText,
  type Refusal,
  type WebCall,
} from '../lib/web-tools';
import { LINK_ACTIONS, showAgentTab, useAgentTabHost, webViewAvailable } from '../lib/web-view';
import { visibleText, type WorkCall, workCallOf, workflowFormOf } from '../lib/work-tools';
import { TaskEvents } from './arc-x/activity-rail/task-events';
import { CommandMark, GithubMark, ProviderGlyph } from './arc-x/brand-mark/brand-mark';
import { ButtonLink } from './arc-x/button-link/button-link';
import { CodePanel } from './arc-x/code-panel/code-panel';
import { diffStateOf, EditDiffs, editCounts } from './arc-x/diff-view/diff-view';
import { KeyValue } from './arc-x/key-value/key-value';
import { PictureStrip, picturesDetail, type PictureRead } from './arc-x/picture-strip/picture-strip';
import { RowLookContext } from './arc-x/row-look';
import { PeekChip, ServerChips } from './arc-x/server-chip/server-chip';
import { SourceList, type SourceItem } from './arc-x/source-list/source-list';
import { ToolCall, ToolCallField, type ToolStatus } from './arc-x/tool-call/tool-call';
import { AllowedCard } from './chat-permission-marks';
import { ShowMeHowButton, showSwitchGuide, useShowMeHow } from './onepassword-switch-guide';
import { personalMark } from './personal/personal-marks';

export type ToolEntry = Extract<TranscriptEntry, { kind: 'tool' }>;

/**
 * The host's live tasks and whether the agent process still runs. Only a call whose background task has not ended
 * reads this context, so finished tool rows do not re-render on live updates.
 */
export interface TaskLiveSource {
  live: LiveActivity | undefined;
  agentLive: boolean;
}

const NO_TASK_SOURCE: TaskLiveSource = { live: undefined, agentLive: true };

export const TaskLiveContext = createContext<TaskLiveSource>(NO_TASK_SOURCE);

export function toolStatus(raw: string): { status: ToolStatus; statusText?: string } {
  if (raw === 'completed') return { status: 'done' };
  if (raw === 'failed') return { status: 'failed' };
  if (raw === 'in_progress') return { status: 'running' };
  if (raw === 'pending') return { status: 'pending' };
  return { status: 'other', statusText: raw };
}

export function durationOf(entry: { ts: number; endTs?: number }): number | null {
  return entry.endTs !== undefined && entry.ts > 0 ? entry.endTs - entry.ts : null;
}

/** The calls' recorded time, or null when one has none (it runs, or never ended). */
export function groupTime(entries: ReadonlyArray<{ ts: number; endTs?: number }>): number | null {
  let total = 0;
  for (const entry of entries) {
    const ms = durationOf(entry);
    if (ms === null) return null;
    total += ms;
  }
  return total;
}

export const LOGIN_MARKS = {
  list: <Book size={14} strokeWidth={1.75} />,
  fill: <KeyRound size={14} strokeWidth={1.75} />,
} as const;
export const GENERIC_MARK = <Wrench size={14} strokeWidth={1.75} />;
/** Same Lucide `Radar` as the Activity rail's monitor rows. */
export const MONITOR_MARK = <Radar size={14} strokeWidth={1.75} />;
export const WORKFLOW_MARK = <Workflow size={14} strokeWidth={1.75} />;
export const MAIL_MARKS = {
  search: <Search size={14} strokeWidth={1.75} />,
  read: <MailOpen size={14} strokeWidth={1.75} />,
  draft: <PenLine size={14} strokeWidth={1.75} />,
} as const;
export const IMESSAGE_MARK = <MessageCircle size={14} strokeWidth={1.75} />;

export const BROWSER_ICONS: Readonly<Record<BrowserVerb, ReactElement>> = {
  open: <Globe size={14} strokeWidth={1.75} />,
  read: <FileText size={14} strokeWidth={1.75} />,
  click: <MousePointerClick size={14} strokeWidth={1.75} />,
  type: <TextCursorInput size={14} strokeWidth={1.75} />,
  pick: <ListChecks size={14} strokeWidth={1.75} />,
  press: <Keyboard size={14} strokeWidth={1.75} />,
  scroll: <MoveVertical size={14} strokeWidth={1.75} />,
  screenshot: <Camera size={14} strokeWidth={1.75} />,
  back: <ArrowLeft size={14} strokeWidth={1.75} />,
};

/** The conversation the thread shows: a browser row's chip brings up its agent tab. */
export const ThreadConversationContext = createContext<string | null>(null);

export const WORK_ICONS: Record<Exclude<WorkCall['kind'], 'run'>, ReactNode> = {
  edit: <FilePen size={14} strokeWidth={1.75} />,
  read: <FileText size={14} strokeWidth={1.75} />,
  list: <Folder size={14} strokeWidth={1.75} />,
  grep: <Search size={14} strokeWidth={1.75} />,
};

const GITHUB_MARK = <GithubMark size={14} />;
const SEARCH_MARK = <Search size={14} strokeWidth={1.75} />;
const PAGE_MARK = <FileText size={14} strokeWidth={1.75} />;
const PROVIDER_GLYPHS: Readonly<Record<string, ReactElement>> = {
  duckduckgo: <ProviderGlyph id="duckduckgo" />,
  exa: <ProviderGlyph id="exa" />,
  deepseek: <ProviderGlyph id="deepseek" />,
  brave: <ProviderGlyph id="brave" />,
  firecrawl: <ProviderGlyph id="firecrawl" />,
};

/** A web call's mark: the logo of the provider its result names, else the search or page glyph. */
export function webMark(call: WebCall, result: WebResult | null): { key: string; icon: ReactElement } {
  const kind = call.kind === 'search' ? 'search' : 'page';
  const glyph = result === null ? undefined : PROVIDER_GLYPHS[result.provider];
  if (result !== null && glyph !== undefined) return { key: `web:${kind}:${result.provider}`, icon: glyph };
  return { key: `web:${kind}`, icon: kind === 'search' ? SEARCH_MARK : PAGE_MARK };
}

export interface ToolMarkOptions {
  mode?: ChatMode;
  folder?: string | null;
  refusal?: Refusal | null;
  names?: ReadonlyMap<string, string>;
  login?: LoginLine | null;
}

/** The Work `monitor` tool, or a call that started a monitor task. */
export function isMonitorTool(entry: ToolEntry): boolean {
  return entry.name === 'monitor' || entry.task?.kind === 'monitor';
}

/** A tool row's mark in its group's stack, from what its row draws: a command's program, a call kind, else the tool. */
export function toolMark(entry: ToolEntry, options: ToolMarkOptions = {}): { key: string; icon: ReactNode } {
  const mode = options.mode ?? 'work';
  if (mode === 'work' && (options.refusal ?? null) === null && options.names !== undefined) {
    const form = workflowFormOf(entry, options.names);
    if (form !== null && form.form === 'row') return { key: 'workflow', icon: WORKFLOW_MARK };
  }
  const loginKind = options.login !== undefined ? options.login?.kind : loginCallOf(entry)?.call.kind;
  if (loginKind !== undefined) return { key: `login:${loginKind}`, icon: LOGIN_MARKS[loginKind] };
  const personal = personalCallOf(entry);
  if (personal !== null) return personalMark(personal);
  const gmail = gmailCallOf(entry);
  if (gmail !== null) {
    const kind = gmail.call.kind === 'search' ? 'search' : gmail.call.kind === 'read' ? 'read' : 'draft';
    return { key: `gmail:${kind}`, icon: MAIL_MARKS[kind] };
  }
  const imessage = imessageCallOf(entry);
  if (imessage !== null) return { key: `imessage:${imessage.call.kind}`, icon: IMESSAGE_MARK };
  const github = githubCallOf(entry);
  if (github !== null) return { key: `github:${github.call.kind}`, icon: GITHUB_MARK };
  const browser = browserCallOf(entry);
  if (browser !== null) {
    const verb = browserVerb(browser);
    return { key: `browser:${verb}`, icon: BROWSER_ICONS[verb] };
  }
  const work = mode === 'work' ? workCallOf(entry, options.folder ?? null) : null;
  if (work !== null) {
    if (work.kind !== 'run') return { key: work.kind, icon: WORK_ICONS[work.kind] };
    const command = work.command ?? work.title;
    const program = commandProgram(command);
    const brand = program === null ? null : programBrand(program);
    return { key: brand === null ? 'run' : `run:${brand}`, icon: <CommandMark command={command} /> };
  }
  const web = webCallOf(entry);
  if (web !== null) return webMark(web.call, web.result);
  if (isMonitorTool(entry)) return { key: 'monitor', icon: MONITOR_MARK };
  return { key: `tool:${entry.name}`, icon: GENERIC_MARK };
}

/** Deduplicated marks for a run of tool entries, in first-use order. */
export function groupMarks(
  entries: readonly ToolEntry[],
  options: ToolMarkOptions = {},
): Array<{ key: string; icon: ReactNode }> {
  const seen = new Map<string, ReactNode>();
  for (const entry of entries) {
    const mark = toolMark(entry, options);
    if (!seen.has(mark.key)) seen.set(mark.key, mark.icon);
  }
  return [...seen].map(([key, icon]) => ({ key, icon }));
}

function webTitle(call: WebCall): string {
  return call.kind === 'search' ? `"${oneLine(call.query)}"` : call.host;
}

function WebBody({ result, raw }: { result: WebResult | null; raw: string | undefined }): ReactNode {
  if (result === null)
    return raw === undefined ? undefined : <CodePanel code={raw} label={CHAT.output} maxLines={8} wrap />;
  if (result.kind === 'error') {
    return (
      <div className="grid gap-2">
        <p className="text-body text-secondary">{webErrorText(result.code)}</p>
        {errorNeedsSettings(result.code) ? (
          <span>
            <ButtonLink to="/providers" size="sm" variant="ghost">
              {CHAT.webSettings}
            </ButtonLink>
          </span>
        ) : null}
      </div>
    );
  }
  if (result.kind === 'search') {
    const sources: SourceItem[] = [];
    for (const item of result.results) {
      const url = httpUrl(item.url);
      if (url === null) continue;
      const host = url.hostname.startsWith('www.') ? url.hostname.slice(4) : url.hostname;
      sources.push({ url: item.url, host, title: item.title, date: item.date });
    }
    return (
      <div className="grid gap-1">
        <p className="text-caption text-secondary">
          {fill(CHAT.resultsBy, { provider: providerName(result.provider), n: result.results.length })}
        </p>
        <SourceList sources={sources} layout="list" />
      </div>
    );
  }
  const url = httpUrl(result.url);
  return (
    <div className="grid gap-2">
      <KeyValue
        layout="rows"
        items={[
          {
            key: 'address',
            label: CHAT.address,
            value:
              url === null ? (
                result.url
              ) : (
                <a
                  {...LINK_ACTIONS}
                  className="link"
                  href={url.href}
                  title={result.url}
                  target="_blank"
                  rel="noreferrer"
                >
                  {result.url}
                </a>
              ),
          },
          { key: 'title', label: CHAT.pageTitle, value: result.title },
          { key: 'provider', label: CHAT.provider, value: providerName(result.provider) },
        ]}
      />
      <CodePanel code={result.text} label={CHAT.pageTitle} maxLines={8} wrap />
    </div>
  );
}

/** The agent's words on a call a hook denied: the hook's name and its reason, as plain text. */
export function BlockedText({ text }: { text: string }): ReactElement {
  return (
    <p className="m-0 whitespace-pre-wrap text-body text-secondary [overflow-wrap:anywhere]" data-blocked="">
      {visibleText(text)}
    </p>
  );
}

/**
 * A sign-in call as one line: what the Password book had for the site, or how the sign-in went. The line holds the
 * site, the login's title and a reason word only: the call never saw a value. A fill refused with 1Password's SDK
 * switch off offers the guide, in the app's one dialog: the thread's keys never reach it.
 */
export function LoginRow({ entry, line, live }: { entry: ToolEntry; line: LoginLine; live: boolean }): ReactElement {
  const unfinished = !live && line.status === 'running';
  const status: ToolStatus = unfinished ? 'other' : line.status;
  const howTo = useShowMeHow() && line.linkOff === true;
  return (
    <ToolCall
      name={line.text}
      nameStyle="word"
      icon={LOGIN_MARKS[line.kind]}
      status={status}
      statusText={unfinished ? 'not finished' : undefined}
      durationMs={line.status === 'running' ? null : durationOf(entry)}
      ts={entry.ts}
      defaultOpen={false}
      live={live && status === 'running'}
      aside={howTo ? <ShowMeHowButton onPress={() => showSwitchGuide()} /> : undefined}
    />
  );
}

/** A web call as "Searched" / "Read", for both call shapes. The What's new demo draws it with example calls. */
export function WebRow(props: {
  entry: ToolEntry;
  call: WebCall;
  result: WebResult | null;
  live: boolean;
  /** Why the app refused this call, when it did. */
  refusal: Refusal | null;
  /** The user did not allow the call on its card. */
  notAllowed: boolean;
  /** Its card is open: nothing was sent yet. */
  asking: boolean;
}): ReactElement {
  const { entry, call, result } = props;
  const mapped = toolStatus(entry.status);
  const search = call.kind === 'search';
  const words = search
    ? { running: CHAT.searching, done: CHAT.searched, failed: CHAT.searchFailed, notSent: CHAT.searchNotSent }
    : { running: CHAT.reading, done: CHAT.read, failed: CHAT.readFailed, notSent: CHAT.pageNotOpened };
  let icon = webMark(call, result).icon;
  let status: ToolStatus = mapped.status;
  let statusText: string | undefined;
  let name: string = words.done;
  let detail: string | undefined;
  let body: ReactNode = undefined;
  // A call that did not run because of a decision is never a failure: a quiet row, not a red one.
  const notSent = props.notAllowed ? CHAT.notAllowed : props.refusal !== null ? CHAT.refusedCall[props.refusal] : null;
  if (props.asking && (mapped.status === 'running' || mapped.status === 'pending')) {
    status = 'pending';
    name = CHAT.webWaiting;
  } else if (mapped.status === 'running' || mapped.status === 'pending') {
    if (props.live) {
      name = words.running;
    } else {
      status = 'other';
      statusText = 'not finished';
    }
  } else if (notSent !== null && result === null) {
    status = 'other';
    statusText = notSent;
    name = words.notSent;
    icon = <Ban size={14} strokeWidth={1.75} />;
  } else if (entry.blocked !== undefined) {
    status = 'failed';
    name = CHAT.hook.blockedWord;
    detail = CHAT.hook.blockedBy;
    body = <BlockedText text={entry.blocked} />;
  } else if (result !== null && result.kind === 'error') {
    status = 'failed';
    name = words.failed;
    detail = webErrorText(result.code);
    body = <WebBody result={result} raw={entry.output} />;
  } else if (mapped.status === 'failed' || mapped.status === 'other') {
    status = 'failed';
    name = words.failed;
    detail = CHAT.webErrors['provider-error'];
    if (entry.output !== undefined && entry.output !== '') {
      body = <CodePanel code={entry.output} label={CHAT.output} maxLines={8} wrap />;
    }
  } else if (result === null) {
    body = <WebBody result={null} raw={entry.output} />;
  } else if (result.kind === 'search') {
    detail = resultCountText(result.results.length);
    body = <WebBody result={result} raw={entry.output} />;
  } else if (result.kind === 'page') {
    detail =
      result.part !== null
        ? fill(CHAT.pagePart, {
            start: formatNumber(result.part.start),
            end: formatNumber(result.part.end),
            total: formatNumber(result.part.total),
          })
        : result.cut
          ? CHAT.cut
          : undefined;
    body = <WebBody result={result} raw={entry.output} />;
  }
  return (
    <ToolCall
      name={name}
      nameStyle="word"
      icon={icon}
      title={webTitle(call)}
      status={status}
      statusText={statusText}
      detail={detail}
      durationMs={status === 'running' || status === 'pending' ? null : durationOf(entry)}
      ts={entry.ts}
      body={body}
      truncated={entry.truncated}
      defaultOpen={false}
      live={props.live && status === 'running'}
    />
  );
}

/** "Show github.com in Peek": on the last browser row of a turn while the conversation's agent tab lives. */
function AgentTabChip({ fallbackHost }: { fallbackHost: string | undefined }): ReactElement | null {
  const conv = useContext(ThreadConversationContext);
  const tabHost = useAgentTabHost(conv);
  if (conv === null || tabHost === null) return null;
  const host = tabHost !== '' ? tabHost : (fallbackHost ?? '');
  if (host === '') return null;
  return (
    <PeekChip
      icon={<PanelRight size={12} strokeWidth={1.75} aria-hidden="true" />}
      label={host}
      name={fill(BROWSER.showInPeek, { host })}
      onClick={() => showAgentTab(conv)}
    />
  );
}

/** The thread draws each call's pictures under its row, so the opened row does not draw them again. */
export const PicturesBelowContext = createContext(false);

/** The pictures a call read and the name its row gives their source; null for a call with none. */
export function pictureReadOf(entry: ToolEntry, folder: string | null): PictureRead | null {
  if (entry.pictures === undefined || entry.pictures.length === 0) return null;
  const browser = browserCallOf(entry);
  const page = browser?.result?.kind === 'shot' ? browser.result.url : undefined;
  const path = (browser === null ? workCallOf(entry, folder)?.title : browserTitle(browser)) ?? page ?? entry.title;
  return { call: entry.id, pictures: entry.pictures, path };
}

/** A browser call: what the agent did on its tab, by verb. A call that did not act because of a decision is quiet. */
export function BrowserRow(props: {
  entry: ToolEntry;
  browser: BrowserEntry;
  live: boolean;
  refusal: Refusal | null;
  /** The user did not allow the call on its card. */
  notAllowed: boolean;
  /** Its card is open: nothing was done yet. */
  asking: boolean;
  allowed?: AllowedMark | undefined;
  denied?: DeniedMark | undefined;
  temp: string | null;
  /** The last browser row of its turn: it carries the chip that shows the tab. */
  last: boolean;
}): ReactElement {
  const { entry, browser } = props;
  const picturesBelow = useContext(PicturesBelowContext);
  const verb = browserVerb(browser);
  const [running, done, failed] = BROWSER.row[verb];
  const mapped = toolStatus(entry.status);
  const result = browser.result;
  const title = browserTitle(browser);
  let icon: ReactElement = BROWSER_ICONS[verb];
  let status: ToolStatus = mapped.status;
  let statusText: string | undefined;
  let name: string = done;
  let detail: string | undefined = browserDetail(browser);
  const output = entry.output !== undefined && entry.output !== '' ? entry.output : null;
  let body: ReactNode =
    output === null ? undefined : (
      <ToolCallField label={CHAT.output}>
        <CodePanel code={output} label={CHAT.output} maxLines={12} wrap />
      </ToolCallField>
    );
  const quiet = quietText(result);
  const notSent =
    result === null
      ? props.notAllowed
        ? CHAT.notAllowed
        : props.refusal !== null
          ? CHAT.refusedCall[props.refusal]
          : null
      : null;
  if (props.asking && (mapped.status === 'running' || mapped.status === 'pending')) {
    status = 'pending';
    name = CHAT.webWaiting;
  } else if (mapped.status === 'running' || mapped.status === 'pending') {
    if (props.live) {
      name = running;
    } else {
      status = 'other';
      statusText = 'not finished';
    }
  } else if (quiet !== null || notSent !== null) {
    status = 'other';
    statusText = quiet ?? notSent ?? undefined;
    name = failed;
    icon = <Ban size={14} strokeWidth={1.75} />;
    detail = undefined;
  } else if (entry.blocked !== undefined) {
    status = 'failed';
    name = CHAT.hook.blockedWord;
    detail = CHAT.hook.blockedBy;
    body = <BlockedText text={entry.blocked} />;
  } else if (result?.kind === 'error' || mapped.status === 'failed' || mapped.status === 'other') {
    status = 'failed';
    name = failed;
    detail = result?.kind === 'error' ? browserErrorDetail(result) : undefined;
  } else if (result?.kind === 'shot' && entry.pictures !== undefined && entry.pictures.length > 0) {
    body = picturesBelow ? undefined : (
      <PictureStrip call={entry.id} pictures={entry.pictures} path={title ?? result.url} />
    );
  }
  const settled = status !== 'running' && status !== 'pending';
  return (
    <ToolCall
      name={name}
      nameStyle="word"
      icon={icon}
      title={title}
      status={status}
      statusText={statusText}
      detail={allowedDetail(detail, props.allowed ?? props.denied, props.temp)}
      durationMs={settled ? durationOf(entry) : null}
      ts={entry.ts}
      body={body}
      aside={props.last ? <AgentTabChip fallbackHost={browserPageHost(browser)} /> : undefined}
      truncated={entry.truncated}
      defaultOpen={false}
      live={props.live && status === 'running'}
    />
  );
}

/** Characters of a stop reason the agent named, on a command row. */
const SIGNAL_CHARS = 40;

/** How a command ended, when it did not end with exit code 0: a timeout, a stop the agent named, or the exit code. */
function exitLine(entry: ToolEntry): string | undefined {
  if (entry.timedOut === true) return CHAT.exitTimedOut;
  if (entry.signal !== undefined && entry.signal !== '') {
    return fill(CHAT.exitSignal, { signal: truncateMiddle(oneLine(entry.signal), SIGNAL_CHARS) });
  }
  if (entry.exitCode !== undefined) return fill(CHAT.exitCode, { code: entry.exitCode });
  return undefined;
}

/**
 * Where the background command or monitor this call started is now, with a running monitor's event count; undefined
 * for a call that started none. A task with no end whose agent process is gone ended with it.
 */
function taskWord(entry: ToolEntry, agentLive: boolean, live: TaskLive | null): string | undefined {
  const task = entry.task;
  if (task === undefined) return undefined;
  if (task.killed === true) return CHAT.task.stopped;
  if (task.endTs !== undefined || !agentLive) return CHAT.task.ended;
  return live !== null && live.events > 0
    ? `${CHAT.task.inBackground} · ${eventsWords(live.events)}`
    : CHAT.task.inBackground;
}

interface TaskState {
  agentLive: boolean;
  /** The live facts of the task while it runs in the running agent; null otherwise. */
  live: TaskLive | null;
}

const NO_TASK: TaskState = { agentLive: true, live: null };

/**
 * The agent's state and the live facts of the task this call started. Only a call whose task may still run reads the
 * live task context; any other row that read it would re-render on each live update.
 */
function useTaskLive(entry: ToolEntry): TaskState {
  const task = entry.task;
  if (task === undefined || task.endTs !== undefined || task.killed === true) return NO_TASK;
  const { live, agentLive } = use(TaskLiveContext);
  return { agentLive, live: agentLive ? taskLiveOf(live, task.id) : null };
}

/** The events under a flush row start on its title column. */
const FLUSH_EVENTS = { paddingInlineStart: 'calc(var(--space-2-5) + 14px + var(--space-2))' } as const;

/** A tool row, with a running monitor's events under it. The row keeps its place, so it is not mounted again. */
function withEvents(row: ReactElement, task: TaskLive | null, flush: boolean): ReactElement {
  return (
    <div className="grid min-w-0 gap-1">
      {row}
      {task !== null && task.events > 0 && task.recent.length > 0 ? (
        <div className="min-w-0" style={flush ? FLUSH_EVENTS : undefined}>
          <TaskEvents task={task} />
        </div>
      ) : null}
    </div>
  );
}

/** A row's detail: what a mode allowed or that the call was denied with a note, then the row's own fact. */
function allowedDetail(
  exit: string | undefined,
  mark: AllowedMark | DeniedMark | undefined,
  temp: string | null,
): string | undefined {
  if (mark === undefined) return exit;
  const word = mark.kind === 'denied' ? deniedWord(mark) : allowedWord(mark, temp);
  return exit === undefined ? word : `${word} · ${exit}`;
}

/** An edit row's counts: "+4 −2", "New file · +40", or "Writes the whole file · +40" for a write before its result. */
function editDetail(entry: ToolEntry): string | undefined {
  const edits = entry.edits;
  if (edits === undefined || edits.length === 0) return undefined;
  const { added, removed } = editCounts(edits);
  const plus = fill(CHAT.diff.addedOnly, { added: formatCount(added) });
  if (edits.every((edit) => edit.create === true)) return `${CHAT.diff.newFile} · ${plus}`;
  if (entry.name === 'write' && entry.status !== 'completed') return `${CHAT.diff.wholeFile} · ${plus}`;
  return fill(CHAT.diff.counts, { added: formatCount(added), removed: formatCount(removed) });
}

/** A read row's pictures: "1 picture · 412 KB", "3 of 12 pages · 1.4 MB". */
function readDetail(entry: ToolEntry): string | undefined {
  const pictures = entry.pictures;
  return pictures === undefined || pictures.length === 0 ? undefined : picturesDetail(pictures, entry.pdfPages);
}

/** A command's first line, whole: the hover text and the middle cut of its row. */
function firstLineOf(command: string): string {
  const end = command.indexOf('\n');
  return end === -1 ? command : command.slice(0, end);
}

export function WorkRow(props: {
  entry: ToolEntry;
  call: WorkCall;
  live: boolean;
  /** The permission mode allowed this call: the row says so and shows the text its card would have shown. */
  allowed?: AllowedMark;
  /** The user denied this call with a note: the row says so. */
  denied?: DeniedMark;
  temp: string | null;
  folder: string | null;
  /** The call's request waits for the person: the row opens, so the change shows before Allow. */
  asking: boolean;
}): ReactElement {
  const { entry, call } = props;
  const { agentLive, live: taskLive } = useTaskLive(entry);
  const flush = useContext(RowLookContext) === 'flush';
  const picturesBelow = useContext(PicturesBelowContext);
  const mapped = toolStatus(entry.status);
  const unfinished = !props.live && (mapped.status === 'running' || mapped.status === 'pending');
  const status: ToolStatus = unfinished ? 'other' : mapped.status;
  const [running, done, failed] = call.words;
  const blocked = entry.blocked;
  const name =
    blocked !== undefined
      ? CHAT.hook.blockedWord
      : status === 'running' || status === 'pending'
        ? running
        : status === 'failed'
          ? failed
          : done;
  const output = blocked === undefined && entry.output !== undefined && entry.output !== '' ? entry.output : null;
  const servers = useMemo(
    () => (call.kind === 'run' && output !== null && webViewAvailable() ? findLocalServers(output) : []),
    [call.kind, output],
  );
  const parts: ReactNode[] = [];
  const field = (key: string, label: string, code: string, maxLines?: number, language?: CodeLang): ReactNode => (
    <ToolCallField key={key} label={label}>
      <CodePanel code={code} label={label} language={language} maxLines={maxLines} wrap />
    </ToolCallField>
  );
  const card = props.allowed?.card ?? null;
  if (card !== null) parts.push(<AllowedCard key="card" card={card} />);
  else if (call.command !== undefined)
    parts.push(field('command', CHAT.command, call.command, undefined, commandLanguage(props.folder)));
  const edits = call.kind === 'edit' && entry.edits !== undefined && entry.edits.length > 0 ? entry.edits : null;
  if (edits !== null) {
    parts.push(<EditDiffs key="diff" edits={edits} state={diffStateOf(entry.status)} folder={props.folder} />);
    if (output !== null) parts.push(field('output', CHAT.output, output, 12));
  } else {
    // An edit shows the change as the agent wrote it; before it answers, the change its input asks for.
    const change = call.kind === 'edit' ? (output ?? call.change) : undefined;
    if (change !== undefined) parts.push(field('change', CHAT.change, change, 12));
    if (output !== null && call.kind !== 'edit')
      parts.push(field('output', CHAT.output, output, 12, call.kind === 'run' ? outputLanguage(output) : undefined));
  }
  if (!picturesBelow && entry.pictures !== undefined && entry.pictures.length > 0) {
    parts.push(<PictureStrip key="pictures" call={entry.id} pictures={entry.pictures} path={call.title} />);
  }
  if (blocked !== undefined) parts.push(<BlockedText key="blocked" text={blocked} />);
  const ended = status === 'done' || status === 'failed';
  if (call.kind === 'run' && ended && output === null && blocked === undefined) {
    parts.push(
      <p key="output" className="m-0 text-body text-secondary">
        {CHAT.noOutput}
      </p>,
    );
  }
  return withEvents(
    <ToolCall
      name={name}
      nameStyle="word"
      icon={call.kind === 'run' ? <CommandMark command={call.command ?? call.title} /> : WORK_ICONS[call.kind]}
      title={call.title}
      titleFull={call.kind === 'run' ? firstLineOf(call.command ?? call.title) : undefined}
      titleCut={call.kind === 'run' ? 'middle' : undefined}
      detail={
        blocked !== undefined
          ? CHAT.hook.blockedBy
          : allowedDetail(
              call.kind === 'run'
                ? (taskWord(entry, agentLive, taskLive) ?? exitLine(entry))
                : call.kind === 'edit'
                  ? editDetail(entry)
                  : readDetail(entry),
              props.allowed ?? props.denied,
              props.temp,
            )
      }
      status={status}
      statusText={unfinished ? 'not finished' : undefined}
      durationMs={status === 'running' || status === 'pending' ? null : durationOf(entry)}
      ts={entry.ts}
      body={parts.length > 0 ? <div className="grid min-w-0 gap-2">{parts}</div> : undefined}
      aside={servers.length > 0 ? <ServerChips servers={servers} /> : undefined}
      truncated={entry.truncated}
      defaultOpen={false}
      openNow={props.asking}
      live={props.live && status === 'running'}
    />,
    taskLive,
    flush,
  );
}

/** The agent's request to leave plan mode, answered on the plan card. */
const PLAN_TOOL = 'exit_plan_mode';

export function GenericRow({
  entry,
  live,
  refusal,
  allowed,
  denied,
  temp,
}: {
  entry: ToolEntry;
  live: boolean;
  refusal: Refusal | null;
  /** The permission mode allowed this call: the row says so and shows the text its card would have shown. */
  allowed?: AllowedMark;
  /** The user denied this call with a note: the row says so. */
  denied?: DeniedMark;
  temp: string | null;
}): ReactElement {
  const { agentLive, live: taskLive } = useTaskLive(entry);
  const flush = useContext(RowLookContext) === 'flush';
  const picturesBelow = useContext(PicturesBelowContext);
  const mapped = toolStatus(entry.status);
  const unfinished = !live && (mapped.status === 'running' || mapped.status === 'pending');
  // A rule of the app stopped it: nothing failed, and the agent's own text names the user.
  const isQuiet = refusal === 'app';
  const status: ToolStatus = unfinished || isQuiet ? 'other' : mapped.status;
  const output = isQuiet
    ? undefined
    : refusal !== null
      ? CHAT.refusedCall[refusal]
      : entry.blocked !== undefined
        ? visibleText(entry.blocked)
        : entry.output;
  const card = allowed?.card ?? null;
  const pictures = entry.pictures !== undefined && entry.pictures.length > 0 ? entry.pictures : null;
  const parts: ReactNode[] = [];
  if (card !== null) parts.push(<AllowedCard key="card" card={card} />);
  if (pictures !== null) {
    if (card === null && entry.input !== undefined && entry.input !== '') {
      parts.push(
        <ToolCallField key="input" label="Input">
          <CodePanel code={entry.input} label="Input" wrap />
        </ToolCallField>,
      );
    }
    if (!picturesBelow) {
      parts.push(<PictureStrip key="pictures" call={entry.id} pictures={pictures} path={entry.title} />);
    }
  }
  if (parts.length > 0 && output !== undefined && output !== '') {
    parts.push(
      <ToolCallField key="output" label={CHAT.output}>
        <CodePanel code={output} label={CHAT.output} maxLines={12} wrap />
      </ToolCallField>,
    );
  }
  const body = parts.length > 0 ? <div className="grid min-w-0 gap-2">{parts}</div> : undefined;
  return withEvents(
    <ToolCall
      name={entry.name === PLAN_TOOL ? CHAT.planReview : entry.name}
      nameStyle={entry.name === PLAN_TOOL ? 'word' : undefined}
      icon={isMonitorTool(entry) ? MONITOR_MARK : GENERIC_MARK}
      title={entry.name === PLAN_TOOL && entry.title === PLAN_TOOL ? undefined : oneLine(entry.title)}
      status={status}
      statusText={unfinished ? 'not finished' : isQuiet ? CHAT.refusedCall.app : mapped.statusText}
      durationMs={durationOf(entry)}
      ts={entry.ts}
      detail={
        entry.blocked !== undefined
          ? CHAT.hook.blockedRow
          : allowedDetail(taskWord(entry, agentLive, taskLive) ?? readDetail(entry), allowed ?? denied, temp)
      }
      input={entry.input}
      output={output}
      body={body}
      truncated={entry.truncated}
      live={live && status === 'running'}
    />,
    taskLive,
    flush,
  );
}
