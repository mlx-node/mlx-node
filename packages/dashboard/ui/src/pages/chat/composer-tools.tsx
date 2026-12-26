import {
  FileText,
  Folder,
  Gauge,
  Globe,
  ImagePlus,
  Mail,
  MessageCircle,
  NotebookPen,
  Paperclip,
  Plus,
  SquareSlash,
} from 'lucide-react';
import { type ReactElement, useCallback, useEffect, useRef, useState } from 'react';
import { useNavigate } from 'react-router-dom';

import { stepLevel } from '../../../../src/chat/thinking-levels.js';
import {
  Menu,
  MenuGroup,
  MenuItem,
  MenuList,
  MenuRadio,
  MenuSeparator,
  MenuSub,
} from '../../components/arc-x/menu/menu';
import type {
  ModelBaseOption,
  ModelEffort,
  ModelVariantOption,
} from '../../components/arc-x/model-picker/model-picker';
import { ToolChip } from '../../components/arc-x/tool-chip/tool-chip';
import { Tooltip } from '../../components/arc/tooltip/tooltip';
import type { PlanMode } from '../../components/plan-mode-line';
import { DashboardApiError, getJson, mutate } from '../../lib/api';
import { CHAT, fill } from '../../lib/chat-strings';
import type { ChatHostState, ChatMode, ThinkingLevel } from '../../lib/chat-types';
import { formatBytes } from '../../lib/format';
import { startGmailSignIn } from '../../lib/gmail-connect';
import { GMAIL } from '../../lib/gmail-strings';
import type { GmailAccount, GmailState } from '../../lib/gmail-types';
import { GMAIL_SETTINGS_PATH } from '../../lib/gmail-view';
import {
  accountIssue,
  attentionText,
  connectTarget,
  gmailPageView,
  gmailRow,
  type GmailRowView,
  storeText,
} from '../../lib/gmail-view';
import { IMAGES } from '../../lib/images/strings';
import { IMESSAGE } from '../../lib/imessage-strings';
import type { IMessageState } from '../../lib/imessage-types';
import {
  IMESSAGE_SETTINGS_PATH,
  imessageComposerRow,
  imessageSyncSummary,
  type IMessageComposerRow,
} from '../../lib/imessage-view';
import { PROVIDERS } from '../../lib/providers-strings';
import type { ProviderId, ProvidersResponse, ProviderState, SearchProviderId } from '../../lib/providers-types';
import { CRAWLER_BODIES, type CrawlerValue, crawlerValue, SEARCH_IDS } from '../../lib/providers-view';
import { useRemoteSnapshot } from '../../lib/remote';
import { toast } from '../../lib/toast';
import type { TranscriptEntry } from '../../lib/types';
import { providerName } from '../../lib/web-tools';
import { useHotkeys } from '../../shell/hotkeys';
import type { PlanArm } from './drafts';

/** Context below this is "small for Work". */
const WORK_CONTEXT = 32_768;

type HostModel = ChatHostState['models'][number];
type State = ModelBaseOption['state'];

const STATE_RANK: Record<State, number> = { loaded: 0, loading: 1, idle: 2 };

/** How much text fits in `tokens`, in English words, rounded down: "190K words". The phone's `Formats.words`. */
export function wordsText(tokens: number): string {
  const words = tokens * 0.75;
  if (words < 1) return '0 words';
  const step = 10 ** Math.max(0, Math.floor(Math.log10(words)) - 1);
  const value = Math.floor(words / step) * step;
  if (value < 1_000) return `${value} words`;
  return value < 1_000_000 ? `${value / 1_000}K words` : `${value / 1_000_000}M words`;
}

function contextText(tokens: number): string {
  return fill(CHAT.modelContext, { words: wordsText(tokens) });
}

/** Smallest on disk first, unknown sizes last, equal sizes by label. */
function bySize(a: HostModel, b: HostModel): number {
  if (a.sizeBytes !== b.sizeBytes) {
    if (a.sizeBytes === null) return 1;
    if (b.sizeBytes === null) return -1;
    return a.sizeBytes - b.sizeBytes;
  }
  return a.variant < b.variant ? -1 : a.variant > b.variant ? 1 : 0;
}

/**
 * The levels of a model the agent listed levels for: on the base of the conversation's model the conversation's level
 * (`level`, stepped to one the model has), on another base the model's default. `busy`: an answer runs.
 */
function effortOf(
  model: HostModel,
  home: boolean,
  level: ThinkingLevel | undefined,
  busy: boolean,
): ModelEffort | null {
  const thinking = model.thinking;
  if (thinking === undefined || thinking === null || thinking.levels.length === 0) return null;
  return {
    levels: thinking.levels.map((value) => ({
      value,
      label: CHAT.thinkingLevel.levels[value],
      note: CHAT.thinkingLevel.levelNotes[value],
    })),
    value: home ? stepLevel(level, thinking) : thinking.default,
    defaultValue: thinking.default,
    note: busy
      ? CHAT.thinkingLevel.next
      : thinking.levels.includes('none')
        ? CHAT.thinkingLevel.about
        : CHAT.thinkingLevel.aboutNoOff,
  };
}

/**
 * The picker rows: one per base, each with its quantizations. Both lists put the model in memory first, then the model
 * in load, then the rest (recommended bases in curated catalog order, then bases by name without case; the recommended
 * quantization, then the others by size). `value` is the conversation's model; `picked` is the last model picked per base (keys in lower case);
 * `thinking` gives each model its levels.
 */
export function modelBases(
  host: ChatHostState,
  resident: ReadonlySet<string>,
  mode: ChatMode,
  value: string | null,
  picked: Readonly<Record<string, string>>,
  thinking?: { level: ThinkingLevel | undefined; busy: boolean },
): ModelBaseOption[] {
  const stateOf = (id: string): State =>
    host.loading.some((load) => load.modelId === id) ? 'loading' : resident.has(id) ? 'loaded' : 'idle';
  const small = (model: HostModel): boolean =>
    mode === 'work' && model.contextTokens !== null && model.contextTokens < WORK_CONTEXT;
  const groups = new Map<string, HostModel[]>();
  for (const model of host.models) {
    const group = groups.get(model.base);
    if (group === undefined) groups.set(model.base, [model]);
    else group.push(model);
  }
  const bases: Array<{ option: ModelBaseOption; rank: number; recommendedOrder: number }> = [];
  for (const [base, members] of groups) {
    const sized = [...members].sort(bySize);
    const ordered = [...sized].sort(
      (a, b) =>
        STATE_RANK[stateOf(a.id)] - STATE_RANK[stateOf(b.id)] ||
        Number(b.recommendedBuild === true) - Number(a.recommendedBuild === true),
    );
    const contexts = members.flatMap((model) => (model.contextTokens === null ? [] : [model.contextTokens]));
    const differ = contexts.some((tokens) => tokens !== contexts[0]);
    const home = members.some((model) => model.id === value);
    const variants = ordered.map((model): ModelVariantOption => {
      const facts = [model.format === 'gguf' ? 'GGUF' : 'MLX'];
      if (model.sizeBytes !== null) facts.push(formatBytes(model.sizeBytes));
      if (differ && model.contextTokens !== null) facts.push(contextText(model.contextTokens));
      const option: ModelVariantOption = { id: model.id, label: model.variant, state: stateOf(model.id), facts };
      if (model.recommendedBuild === true) option.recommended = true;
      if (small(model)) option.warning = CHAT.modelSmall;
      const effort = thinking === undefined ? null : effortOf(model, home, thinking.level, thinking.busy);
      if (effort !== null) option.effort = effort;
      return option;
    });
    const loading = variants.find((variant) => variant.state === 'loading');
    const loaded = variants.find((variant) => variant.state === 'loaded');
    const stateVariant = loading ?? loaded;
    const most = contexts.length === 0 ? null : Math.max(...contexts);
    const context =
      most === null ? [] : [differ ? fill(CHAT.modelContextUpTo, { words: wordsText(most) }) : contextText(most)];
    const facts =
      variants.length === 1
        ? [...context, ...variants[0]!.facts]
        : [fill(CHAT.modelQuantCount, { n: variants.length }), ...context];
    const lastId = picked[base.toLowerCase()];
    const preselect =
      [value, loaded?.id, loading?.id, lastId, members.find((model) => model.recommendedBuild === true)?.id].find(
        (id) => id !== undefined && id !== null && members.some((model) => model.id === id),
      ) ?? sized[0]!.id;
    const option: ModelBaseOption = {
      base,
      state: stateVariant?.state ?? 'idle',
      facts,
      variants,
      preselect,
    };
    let recommendedOrder = Number.POSITIVE_INFINITY;
    if (members.some((model) => model.recommended === true)) {
      option.recommended = true;
      const description =
        members.find(
          (model) => model.recommended === true && model.description !== undefined && model.description.trim() !== '',
        )?.description ??
        members.find((model) => model.description !== undefined && model.description.trim() !== '')?.description;
      if (description !== undefined) option.note = description;
      for (const model of members) {
        if (
          model.recommended === true &&
          model.recommendedOrder !== undefined &&
          model.recommendedOrder < recommendedOrder
        ) {
          recommendedOrder = model.recommendedOrder;
        }
      }
    }
    if (stateVariant !== undefined && variants.length > 1) option.stateVariant = stateVariant.label;
    if (members.every(small)) option.warning = CHAT.modelSmall;
    bases.push({ option, rank: loaded !== undefined ? 0 : loading !== undefined ? 1 : 2, recommendedOrder });
  }
  const name = (option: ModelBaseOption): string => option.base.toLowerCase();
  return bases
    .sort((a, b) => {
      if (a.rank !== b.rank) return a.rank - b.rank;
      if (a.recommendedOrder !== b.recommendedOrder) {
        return a.recommendedOrder < b.recommendedOrder ? -1 : 1;
      }
      return name(a.option) < name(b.option) ? -1 : name(a.option) > name(b.option) ? 1 : 0;
    })
    .map((entry) => entry.option);
}

/** The model a new conversation starts on: the computer's choice, which every client of it shares. */
export function startModel(host: ChatHostState | null): string | null {
  if (host === null) return null;
  return host.models.find((model) => model.id === host.defaultModelId)?.id ?? host.models[0]?.id ?? null;
}

export interface WebRowView {
  /** Right side of the menu row: the provider, or what is wrong. */
  end: string;
  dot?: 'warning' | 'danger';
  /** Accessible name of the row: the dot has its words here. */
  name: string;
  /** Words for the dot on the `+`, or null when there is none. */
  problem: string | null;
}

/** The web search row of the composer's `+` menu, from the selected providers. */
export function webRow(providers: ChatHostState['providers']): WebRowView {
  const search = providers.search;
  if (search !== null) {
    const provider = providerName(search);
    if (providers.searchCheck === 'rejected') {
      return {
        end: CHAT.webEndRejected,
        dot: 'danger',
        name: fill(CHAT.webNameRejected, { provider }),
        problem: CHAT.webProblemRejected,
      };
    }
    if (providers.searchCheck === 'no-credit') {
      return {
        end: CHAT.webEndNoCredit,
        dot: 'warning',
        name: fill(CHAT.webNameNoCredit, { provider }),
        problem: CHAT.webProblemNoCredit,
      };
    }
    return { end: provider, name: fill(CHAT.webNameOn, { provider }), problem: null };
  }
  return { end: CHAT.webEndOff, name: CHAT.webNameOff, problem: null };
}

function firecrawlState(body: ProvidersResponse | null): ProviderState | undefined {
  return body?.providers.find((p) => p.id === 'firecrawl');
}

/**
 * The crawler row of the `+` menu. On or off comes from the host summary; what is wrong needs the `/providers` body,
 * so those words show from the menu's first read on. The dot on the `+` stays search only.
 */
export function crawlerRow(providers: ChatHostState['providers'], body: ProvidersResponse | null): WebRowView {
  if (crawlerValue(providers) === 'off') return { end: CHAT.webEndOff, name: CHAT.crawlerNameOff, problem: null };
  const check = firecrawlState(body)?.check ?? null;
  if (check === 'rejected') {
    return { end: CHAT.webEndRejected, dot: 'danger', name: CHAT.crawlerNameRejected, problem: null };
  }
  if (check === 'no-credit') {
    return { end: CHAT.webEndNoCredit, dot: 'warning', name: CHAT.crawlerNameNoCredit, problem: null };
  }
  return { end: providerName('firecrawl'), name: CHAT.crawlerNameOn, problem: null };
}

type Read = 'reading' | 'failed' | 'done';
type Caption = { text: string; tone: 'danger' | 'warning' | 'secondary' } | null;

/** What the web search panel knows besides the host summary. */
export interface WebPanelState {
  /** The last `GET /providers` body or selection reply; null before the first. */
  body: ProvidersResponse | null;
  /** The latest read. */
  read: Read;
  /** The row picked, from the click until the host state after the reply, or until the reply fails. */
  busy: { search: SearchProviderId | null } | null;
  /** The last pick failed, while the menu stays open. */
  error: string | null;
  /** The provider whose key was gone at app start, as the server reports it once. */
  vanished: ProviderId | null;
}

export interface WebChoiceRow {
  /** The provider the row picks; null is Off. */
  search: SearchProviderId | null;
  label: string;
  name: string;
  checked: boolean;
  disabled: boolean;
  end?: string;
  endTone?: 'warning' | 'danger';
}

export interface WebChoices {
  /** Exa, DeepSeek, Brave, Off. */
  rows: WebChoiceRow[];
  /** Second line of the settings row. */
  note: string;
  caption: Caption;
}

/** The captions both panels share, after their own: Keychain down, the read, a change that waits (`pending`). */
function readCaption(
  providers: ChatHostState['providers'],
  body: ProvidersResponse | null,
  read: Read,
  pending: string,
): Caption {
  if (body?.keychain === 'unavailable') return { text: storeText(CHAT.webKeychain), tone: 'warning' };
  if (body === null && read === 'reading') return { text: CHAT.webReading, tone: 'secondary' };
  if (body === null && read === 'failed') return { text: CHAT.webReadFailed, tone: 'secondary' };
  if (providers.applyPending) return { text: pending, tone: 'secondary' };
  return null;
}

/**
 * The rows of the web search panel. The check mark follows the host summary only. A provider row is disabled when it
 * has no key, when its key state is not known (no body yet, or a Keychain that does not answer) unless it is the
 * current one, and while another row's write runs.
 */
export function webChoices(providers: ChatHostState['providers'], panel: WebPanelState): WebChoices {
  const { body, busy } = panel;
  const missing: string[] = [];
  const rows = SEARCH_IDS.map((id): WebChoiceRow => {
    const provider = providerName(id);
    const checked = providers.search === id;
    const state = body?.providers.find((p) => p.id === id);
    const known = id === 'duckduckgo' || (state !== undefined && (state.configured || body?.keychain === 'ok'));
    const noKey = known && state?.configured === false;
    const unknown = !known && !checked;
    if (noKey) missing.push(provider);
    const check = state !== undefined ? state.check : checked ? providers.searchCheck : null;
    const row: WebChoiceRow = {
      search: id,
      label: provider,
      name: provider,
      checked,
      disabled: noKey || unknown || (busy !== null && busy.search !== id),
    };
    if (busy !== null && busy.search === id) row.end = CHAT.webSwitching;
    else if (id === 'duckduckgo') row.end = CHAT.webNoKeyNeeded;
    else if (noKey) row.end = CHAT.webNoKey;
    else if (check === 'rejected') {
      row.end = CHAT.webEndRejected;
      row.endTone = 'danger';
    } else if (check === 'no-credit') {
      row.end = CHAT.webEndNoCredit;
      row.endTone = 'warning';
    }
    if (noKey) row.name = fill(CHAT.webRowNoKey, { provider });
    else if (unknown) row.name = fill(CHAT.webRowUnread, { provider });
    else if (check === 'rejected') row.name = fill(CHAT.webRowRejected, { provider });
    else if (check === 'no-credit') row.name = fill(CHAT.webRowNoCredit, { provider });
    return row;
  });
  const off: WebChoiceRow = {
    search: null,
    label: CHAT.webEndOff,
    name: CHAT.webEndOff,
    checked: providers.search === null,
    disabled: busy !== null && busy.search !== null,
  };
  if (busy !== null && busy.search === null) off.end = CHAT.webSwitching;
  const [a, b, c] = missing;
  const note =
    a === undefined
      ? CHAT.webSettingsNote
      : b === undefined
        ? fill(CHAT.webAddKeyOne, { a })
        : c === undefined
          ? fill(CHAT.webAddKeyTwo, { a, b })
          : fill(CHAT.webAddKeyThree, { a, b, c });
  let caption: Caption;
  if (panel.error !== null) caption = { text: panel.error, tone: 'danger' };
  else if (panel.vanished !== null) {
    caption = { text: storeText(CHAT.webVanished, { provider: providerName(panel.vanished) }), tone: 'warning' };
  } else caption = readCaption(providers, body, panel.read, CHAT.webPending);
  return { rows: [...rows, off], note, caption };
}

/** What the crawler panel knows besides the host summary. */
export interface CrawlerPanelState {
  /** The last `/providers` body or reply; null before the first. */
  body: ProvidersResponse | null;
  read: Read;
  /** The row picked, from the click until the host summary shows it, or until the write fails. */
  busy: CrawlerValue | null;
  /** The last pick failed, while the menu stays open. */
  error: string | null;
}

export interface CrawlerChoiceRow {
  value: CrawlerValue;
  label: string;
  name: string;
  checked: boolean;
  disabled: boolean;
  end?: string;
  endTone?: 'warning' | 'danger';
  note?: string;
}

export interface CrawlerChoices {
  /** Firecrawl, Off. */
  rows: CrawlerChoiceRow[];
  /** Second line of the settings row. */
  note: string;
  caption: Caption;
}

/** Who reads pages when the crawler is off. */
function offNote(search: SearchProviderId | null): string {
  if (search === null) return CHAT.crawlerOffNone;
  if (search === 'brave') return CHAT.crawlerOffExcerpts;
  if (search === 'duckduckgo') return CHAT.crawlerOffNoReader;
  return fill(CHAT.crawlerOffReads, { provider: providerName(search) });
}

/**
 * The rows of the crawler panel, by the same rules as the web search panel: the check mark follows the host summary
 * only; Firecrawl with no key is disabled, and so is a key not read yet unless Firecrawl is the current one, and every
 * other row while a write runs. A rejected key can still be picked.
 */
export function crawlerChoices(providers: ChatHostState['providers'], panel: CrawlerPanelState): CrawlerChoices {
  const { body, busy } = panel;
  const current = crawlerValue(providers);
  const blocked = (value: CrawlerValue): boolean => busy !== null && busy !== value;
  const provider = providerName('firecrawl');

  const state = firecrawlState(body);
  const keyKnown = state !== undefined && (state.configured || body?.keychain === 'ok');
  const noKey = keyKnown && !state.configured;
  const keyUnknown = !keyKnown && current !== 'firecrawl';
  const keyCheck = state?.check ?? null;
  const firecrawl: CrawlerChoiceRow = {
    value: 'firecrawl',
    label: provider,
    name: provider,
    checked: current === 'firecrawl',
    disabled: noKey || keyUnknown || blocked('firecrawl'),
  };
  if (busy === 'firecrawl') firecrawl.end = CHAT.webSwitching;
  else if (noKey) firecrawl.end = CHAT.webNoKey;
  else if (keyCheck === 'rejected') {
    firecrawl.end = CHAT.webEndRejected;
    firecrawl.endTone = 'danger';
  } else if (keyCheck === 'no-credit') {
    firecrawl.end = CHAT.webEndNoCredit;
    firecrawl.endTone = 'warning';
  }
  if (noKey) firecrawl.name = fill(CHAT.webRowNoKey, { provider });
  else if (keyUnknown) firecrawl.name = fill(CHAT.webRowUnread, { provider });
  else if (keyCheck === 'rejected') firecrawl.name = fill(CHAT.webRowRejected, { provider });
  else if (keyCheck === 'no-credit') firecrawl.name = fill(CHAT.webRowNoCredit, { provider });

  const off: CrawlerChoiceRow = {
    value: 'off',
    label: CHAT.webEndOff,
    name: CHAT.webEndOff,
    note: offNote(providers.search),
    checked: current === 'off',
    disabled: blocked('off'),
  };
  if (busy === 'off') off.end = CHAT.webSwitching;

  const note = noKey ? CHAT.crawlerAddKey : CHAT.webSettingsNote;
  const caption: Caption =
    panel.error !== null
      ? { text: panel.error, tone: 'danger' }
      : readCaption(providers, body, panel.read, CHAT.crawlerPending);
  return { rows: [firecrawl, off], note, caption };
}

function useMounted(): { readonly current: boolean } {
  const mounted = useRef(true);
  useEffect(() => {
    mounted.current = true;
    return () => {
      mounted.current = false;
    };
  }, []);
  return mounted;
}

/** The menu's open state and the host summary as of the last render, for replies that land later. */
function useLive(open: boolean, providers: ChatHostState['providers'] | null) {
  const live = useRef({ open, providers });
  useEffect(() => {
    live.current = { open, providers };
  });
  return live;
}

/** The `/providers` read both panels use. */
interface ProvidersRead {
  body: ProvidersResponse | null;
  read: Read;
  /** The provider whose key was gone at app start, until `clearVanished`. */
  vanished: ProviderId | null;
  clearVanished: () => void;
  load: () => void;
  /** A write starts: a read already in flight is dropped when it lands. */
  begin: () => void;
  /** A write's reply: the newest body. */
  take: (reply: ProvidersResponse) => void;
}

/** `GET /providers` when the menu opens and when the host summary changes while it is open, once for both panels. */
function useProvidersRead(open: boolean, providers: ChatHostState['providers'] | null): ProvidersRead {
  const [body, setBody] = useState<ProvidersResponse | null>(null);
  const [read, setRead] = useState<Read>('reading');
  const [vanished, setVanished] = useState<ProviderId | null>(null);
  const epoch = useRef(0);
  const mounted = useMounted();

  const load = useCallback((): void => {
    const token = ++epoch.current;
    setRead('reading');
    getJson<ProvidersResponse>('/providers').then(
      (next) => {
        if (!mounted.current) return;
        // The one-time report is used up by this read even when its rows are dropped.
        const gone = next.vanished;
        if (gone !== null) setVanished((was) => was ?? gone);
        if (token !== epoch.current) return;
        setBody(next);
        setRead('done');
      },
      () => {
        if (mounted.current && token === epoch.current) setRead('failed');
      },
    );
  }, [mounted]);

  const summary =
    providers === null
      ? null
      : `${providers.search}|${providers.searchCheck}|${providers.firecrawl}|${providers.fetch}`;
  useEffect(() => {
    if (open) load();
  }, [open, summary, load]);

  const begin = useCallback((): void => {
    epoch.current += 1;
  }, []);
  const take = useCallback(
    (reply: ProvidersResponse): void => {
      if (!mounted.current) return;
      epoch.current += 1;
      setBody(reply);
      setRead('done');
    },
    [mounted],
  );
  const clearVanished = useCallback((): void => setVanished(null), []);
  return { body, read, vanished, clearVanished, load, begin, take };
}

function switchFailure(error: unknown, search: SearchProviderId | null): string {
  if (error instanceof DashboardApiError) {
    if (error.code === 'E_CONFLICT' && search !== null)
      return fill(CHAT.webNeedKey, { provider: providerName(search) });
    if (error.reason === 'skill-bundle-corrupt') return CHAT.webCorrupt;
  }
  return CHAT.webSwitchFailed;
}

interface WebPanel {
  choices: WebChoices | null;
  pick: (search: SearchProviderId | null) => void;
  setPanelOpen: (open: boolean) => void;
}

/** The web search panel on top of the shared read: the pick, its busy row, its error and the vanished key. */
function useWebPanel(
  providersRead: ProvidersRead,
  open: boolean,
  providers: ChatHostState['providers'] | null,
): WebPanel {
  const { body, read, vanished, clearVanished, load, begin, take } = providersRead;
  /** `seen`: the host summary when the reply landed; absent while the write runs. */
  const [busy, setBusy] = useState<{
    search: SearchProviderId | null;
    seen?: ChatHostState['providers'] | null;
  } | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [vanishedShown, setVanishedShown] = useState(false);
  const [panelOpen, setPanelOpen] = useState(false);
  const mounted = useMounted();
  const live = useLive(open, providers);

  useEffect(() => {
    if (busy?.seen === undefined) return;
    if (providers !== busy.seen || providers?.search === busy.search) setBusy(null);
  }, [busy, providers]);

  useEffect(() => {
    if (panelOpen && vanished !== null) setVanishedShown(true);
  }, [panelOpen, vanished]);

  useEffect(() => {
    if (open) return;
    setError(null);
    if (vanished === null) return;
    if (!vanishedShown) {
      toast.warning(fill(PROVIDERS.vanishedTitle, { provider: providerName(vanished) }), {
        description: storeText(PROVIDERS.vanishedText),
      });
    }
    clearVanished();
    setVanishedShown(false);
  }, [open, vanished, vanishedShown, clearVanished]);

  const pick = (search: SearchProviderId | null): void => {
    if (busy !== null || providers === null || providers.search === search) return;
    begin();
    setError(null);
    setBusy({ search });
    mutate<ProvidersResponse>('PUT', '/providers/selection', { search }).then(
      (reply) => {
        if (!mounted.current) return;
        take(reply);
        setBusy({ search, seen: live.current.providers });
      },
      (failure: unknown) => {
        if (!mounted.current) return;
        setBusy(null);
        const text = switchFailure(failure, search);
        if (live.current.open) {
          setError(text);
          load();
        } else {
          toast.error(text);
        }
      },
    );
  };

  const choices =
    providers === null
      ? null
      : webChoices(providers, {
          body,
          read,
          busy: busy === null ? null : { search: busy.search },
          error,
          vanished,
        });
  return { choices, pick, setPanelOpen };
}

function crawlerFailure(error: unknown, target: CrawlerValue): string {
  if (error instanceof DashboardApiError) {
    if (error.code === 'E_CONFLICT' && target === 'firecrawl') return CHAT.crawlerNeedKey;
    if (error.reason === 'skill-bundle-corrupt') return CHAT.webCorrupt;
  }
  return CHAT.crawlerSwitchFailed;
}

interface CrawlerPanel {
  choices: CrawlerChoices | null;
  pick: (target: CrawlerValue) => void;
}

/**
 * The crawler panel on top of the shared read. A pick writes `firecrawl`, never `search`, and is busy until the host
 * summary shows it.
 */
function useCrawlerPanel(
  providersRead: ProvidersRead,
  open: boolean,
  providers: ChatHostState['providers'] | null,
): CrawlerPanel {
  const { body, read, load, begin, take } = providersRead;
  const [busy, setBusy] = useState<CrawlerValue | null>(null);
  const [error, setError] = useState<string | null>(null);
  const mounted = useMounted();
  const live = useLive(open, providers);

  useEffect(() => {
    if (busy !== null && providers !== null && crawlerValue(providers) === busy) setBusy(null);
  }, [busy, providers]);

  useEffect(() => {
    if (!open) setError(null);
  }, [open]);

  const pick = (target: CrawlerValue): void => {
    if (busy !== null || providers === null || crawlerValue(providers) === target) return;
    begin();
    setError(null);
    setBusy(target);
    mutate<ProvidersResponse>('PUT', '/providers/selection', CRAWLER_BODIES[target]).then(take, (failure: unknown) => {
      if (!mounted.current) return;
      setBusy(null);
      const text = crawlerFailure(failure, target);
      if (live.current.open) {
        setError(text);
        load();
      } else {
        toast.error(text);
      }
    });
  };

  const choices = providers === null ? null : crawlerChoices(providers, { body, read, busy, error });
  return { choices, pick };
}

const CAPTION_TONE = { danger: 'text-danger', warning: 'text-warning', secondary: 'text-secondary' } as const;

/** Marks the panel open while it is drawn. */
function usePanelOpen(setPanelOpen: (open: boolean) => void): void {
  useEffect(() => {
    setPanelOpen(true);
    return () => setPanelOpen(false);
  }, [setPanelOpen]);
}

/** The live caption above a panel's list: the node stays, the text comes and goes. */
function PanelCaption({ caption }: { caption: Caption }): ReactElement {
  return (
    <div role="status">
      {caption !== null ? (
        <p className={`m-0 px-2.5 py-1.5 text-caption ${CAPTION_TONE[caption.tone]}`}>{caption.text}</p>
      ) : null}
    </div>
  );
}

/** The web search panel: a caption and the provider list with the settings row. */
function WebSearchPanel({ choices, pick, setPanelOpen }: WebPanel & { choices: WebChoices }): ReactElement {
  const navigate = useNavigate();
  usePanelOpen(setPanelOpen);
  return (
    <>
      <PanelCaption caption={choices.caption} />
      <MenuList>
        <MenuGroup label={CHAT.webProvider}>
          {choices.rows.map((row) => (
            <MenuRadio
              key={row.search ?? 'off'}
              label={row.label}
              name={row.name}
              checked={row.checked}
              disabled={row.disabled}
              end={row.end}
              endTone={row.endTone}
              onSelect={() => pick(row.search)}
            />
          ))}
        </MenuGroup>
        <MenuSeparator />
        <MenuItem label={CHAT.webSettings} note={choices.note} onSelect={() => navigate('/providers')} />
      </MenuList>
    </>
  );
}

/** The crawler panel: a caption, Firecrawl and Off with the settings row. */
function CrawlerPanelView({ choices, pick }: CrawlerPanel & { choices: CrawlerChoices }): ReactElement {
  const navigate = useNavigate();
  return (
    <>
      <PanelCaption caption={choices.caption} />
      <MenuList>
        <MenuGroup label={CHAT.crawlerGroup}>
          {choices.rows.map((row) => (
            <MenuRadio
              key={row.value}
              label={row.label}
              name={row.name}
              note={row.note}
              checked={row.checked}
              disabled={row.disabled}
              end={row.end}
              endTone={row.endTone}
              onSelect={() => pick(row.value)}
            />
          ))}
        </MenuGroup>
        <MenuSeparator />
        <MenuItem label={CHAT.webSettings} note={choices.note} onSelect={() => navigate('/providers')} />
      </MenuList>
    </>
  );
}

/** A caption over the Gmail panel: what is wrong, or the switch that failed. */
function gmailCaption(gmail: GmailState, error: string | null): Caption {
  if (error !== null) return { text: error, tone: 'danger' };
  const view = gmailPageView(gmail);
  if (view === 'access-ended') return { text: GMAIL.endedText, tone: 'warning' };
  if (view === 'keychain-error') return { text: storeText(GMAIL.draftKeychain), tone: 'warning' };
  if (view === 'no-read') return { text: GMAIL.noReadTitle, tone: 'warning' };
  const attention = view === 'connected' ? attentionText(gmail) : null;
  return attention === null ? null : { text: attention, tone: 'warning' };
}

/** One account of the panel: what keeps it off at the end, else read only and whether this mode has it off. */
function accountItem(account: GmailAccount, mode: ChatMode): { end?: string; endTone?: 'warning'; note?: string } {
  const issue = accountIssue(account);
  if (issue !== null) return { end: issue, endTone: 'warning' };
  const notes: string[] = [];
  if (!(mode === 'chat' ? account.useInChat : account.useInWork))
    notes.push(mode === 'chat' ? GMAIL.menuOffChat : GMAIL.menuOffWork);
  if (!account.canSend) notes.push(GMAIL.menuReadOnly);
  return notes.length === 0 ? {} : { note: notes.join(' · ') };
}

/**
 * The Gmail panel. Connected: On and Off for the whole app (both switches of every account), each account, Gmail
 * settings. Else Connect (or Connect again) and Gmail settings. A pick is busy until the live state shows it.
 */
function GmailPanel({
  gmail,
  row,
  mode,
  open,
}: {
  gmail: GmailState;
  row: GmailRowView;
  mode: ChatMode;
  open: boolean;
}): ReactElement {
  const navigate = useNavigate();
  const [busy, setBusy] = useState<boolean | null>(null);
  const [error, setError] = useState<string | null>(null);
  const mounted = useMounted();
  // The pick without an account sets every account whose access did not end.
  const held = gmail.accounts.filter((account) => account.status !== 'access-ended');
  const both = held.length > 0 && held.every((account) => account.useInChat && account.useInWork);
  const neither = held.every((account) => !account.useInChat && !account.useInWork);

  useEffect(() => {
    if (busy !== null && (busy ? both : neither)) setBusy(null);
  }, [busy, both, neither]);
  useEffect(() => {
    if (!open) setError(null);
  }, [open]);

  const pick = (on: boolean): void => {
    if (busy !== null || (on ? both : neither)) return;
    setBusy(on);
    setError(null);
    mutate<GmailState>('PUT', '/gmail/switches', { useInChat: on, useInWork: on }).catch(() => {
      if (!mounted.current) return;
      setBusy(null);
      setError(GMAIL.switchFailed);
    });
  };

  const view = gmailPageView(gmail);
  const connectLabel = view === 'access-ended' || view === 'no-read' ? GMAIL.connectAgainMenu : GMAIL.connectMenu;
  return (
    <>
      <PanelCaption caption={gmailCaption(gmail, error)} />
      <MenuList>
        {row.switchable ? (
          <>
            <MenuGroup label={GMAIL.menuWholeApp}>
              {[true, false].map((on) => (
                <MenuRadio
                  key={on ? 'on' : 'off'}
                  label={on ? GMAIL.endOn : GMAIL.endOff}
                  name={on ? GMAIL.endOn : GMAIL.endOff}
                  checked={busy === null ? row.on === on : busy === on}
                  disabled={busy !== null && busy !== on}
                  end={busy === on ? GMAIL.switching : undefined}
                  onSelect={() => pick(on)}
                />
              ))}
            </MenuGroup>
            <MenuSeparator />
            {gmail.accounts.map((account) => (
              <MenuItem
                key={account.email}
                label={account.email}
                {...accountItem(account, mode)}
                onSelect={() => navigate(GMAIL_SETTINGS_PATH)}
              />
            ))}
          </>
        ) : view === 'keychain-error' ? null : (
          <MenuItem label={connectLabel} onSelect={() => void startGmailSignIn('connect', connectTarget(gmail))} />
        )}
        <MenuSeparator />
        <MenuItem label={GMAIL.settings} note={GMAIL.settingsNote} onSelect={() => navigate(GMAIL_SETTINGS_PATH)} />
      </MenuList>
    </>
  );
}

/** A caption over the iMessage panel: a toggle error, missing macOS permissions, sync error, or read-only status. */
function imessageCaption(imessage: IMessageState, error: string | null): Caption {
  if (error !== null) return { text: error, tone: 'danger' };
  if (imessage.status === 'needs-permissions') {
    const text =
      imessage.permissions.fullDiskAccess !== 'granted'
        ? IMESSAGE.statusNeedsFullDisk
        : IMESSAGE.statusNeedsPermissions;
    return { text, tone: 'warning' };
  }
  if (imessage.status === 'error') {
    const text =
      imessage.sync.lastError !== null && imessage.sync.lastError.trim() !== ''
        ? fill(IMESSAGE.syncFailed, { error: imessage.sync.lastError })
        : IMESSAGE.statusError;
    return { text, tone: 'danger' };
  }
  if (imessage.status === 'ready' && imessage.permissions.automation !== 'granted') {
    return { text: IMESSAGE.statusReadyReadOnly, tone: 'secondary' };
  }
  return null;
}

function imessageMenuName(imessage: IMessageState, row: IMessageComposerRow): string {
  if (imessage.status === 'needs-permissions') return IMESSAGE.nameNeedsPermissions;
  if (imessage.status === 'error') return IMESSAGE.nameError;
  return row.on ? IMESSAGE.nameOn : IMESSAGE.nameOff;
}

/**
 * The iMessage panel in the composer `+` menu: On and Off for the whole app (Chat and Work), local mirror status,
 * and a link to Settings › Integrations.
 */
function IMessagePanel({
  imessage,
  row,
  mode,
  open,
}: {
  imessage: IMessageState;
  row: IMessageComposerRow;
  mode: ChatMode;
  open: boolean;
}): ReactElement {
  const navigate = useNavigate();
  const isRemoteSession = useRemoteSnapshot()?.isRemoteSession === true;
  const [busy, setBusy] = useState<boolean | null>(null);
  const [error, setError] = useState<string | null>(null);
  const mounted = useMounted();
  const both = imessage.useInChat && imessage.useInWork;
  const neither = !imessage.useInChat && !imessage.useInWork;

  useEffect(() => {
    if (busy !== null && (busy ? both : neither)) setBusy(null);
  }, [busy, both, neither]);
  useEffect(() => {
    if (!open) setError(null);
  }, [open]);

  const pick = (on: boolean): void => {
    if (isRemoteSession || busy !== null || (on ? both : neither)) return;
    setBusy(on);
    setError(null);
    mutate<IMessageState>('PUT', '/imessage/switches', { useInChat: on, useInWork: on }).catch(() => {
      if (!mounted.current) return;
      setBusy(null);
      setError(IMESSAGE.switchFailed);
    });
  };

  const notes: string[] = [];
  if (row.ready && !row.on) notes.push(mode === 'chat' ? IMESSAGE.menuOffChat : IMESSAGE.menuOffWork);
  if (row.ready && imessage.permissions.automation !== 'granted') notes.push(IMESSAGE.menuReadOnly);

  return (
    <>
      <PanelCaption caption={imessageCaption(imessage, error)} />
      <MenuList>
        {row.ready ? (
          <>
            <MenuGroup label={IMESSAGE.menuGroup}>
              {[true, false].map((on) => (
                <MenuRadio
                  key={on ? 'on' : 'off'}
                  label={on ? IMESSAGE.endOn : IMESSAGE.endOff}
                  name={on ? IMESSAGE.endOn : IMESSAGE.endOff}
                  checked={busy === null ? row.on === on : busy === on}
                  disabled={isRemoteSession || (busy !== null && busy !== on)}
                  end={busy === on ? IMESSAGE.switching : undefined}
                  onSelect={() => pick(on)}
                />
              ))}
            </MenuGroup>
            <MenuSeparator />
            <MenuItem
              label={imessageSyncSummary(imessage.sync)}
              note={notes.length > 0 ? notes.join(' · ') : undefined}
              onSelect={() => navigate(IMESSAGE_SETTINGS_PATH)}
            />
          </>
        ) : null}
        <MenuSeparator />
        <MenuItem
          label={IMESSAGE.settings}
          note={IMESSAGE.settingsNote}
          onSelect={() => navigate(IMESSAGE_SETTINGS_PATH)}
        />
      </MenuList>
    </>
  );
}

/** The conversation's last mode line: its key (index and time) and the mode; null when it has none. */
export function lastModeLine(entries: readonly TranscriptEntry[]): { key: string; mode: PlanMode } | null {
  for (let i = entries.length - 1; i >= 0; i -= 1) {
    const entry = entries[i]!;
    if (entry.kind === 'plan-mode') return { key: `${i}:${entry.ts}`, mode: entry.mode };
  }
  return null;
}

export interface PlanChipView {
  /** The agent's mode as its last mode line says; null when it sent none. */
  mode: PlanMode | null;
  /** The agent is in plan mode: its last mode line says `plan`. */
  agentPlan: boolean;
  /** Pressed, and what the next send carries as `plan`. */
  next: boolean;
  /** The last mode line's key, stored with a press. */
  seen: string | null;
}

/**
 * The one value of the "Plan first" chip: the user's press holds until a newer mode line arrives; with no press since
 * that line, the chip follows the agent's mode. So the chip is on whenever the agent plans, and what shows pressed is
 * what the next message carries.
 */
export function planChip(entries: readonly TranscriptEntry[], stored: PlanArm | null): PlanChipView {
  const last = lastModeLine(entries);
  const agentPlan = last?.mode === 'plan';
  const seen = last?.key ?? null;
  return {
    mode: last?.mode ?? null,
    agentPlan,
    next: stored !== null && stored.seen === seen ? stored.next : agentPlan,
    seen,
  };
}

/**
 * Work: the "Plan first" toggle in the tools row. Live while an answer runs: a press only sets what the next message
 * carries. "Planning" while the agent plans and the chip is on.
 */
export function PlanChip({
  view,
  busy,
  onToggle,
}: {
  view: PlanChipView;
  /** An answer runs: the press applies to the next message. */
  busy: boolean;
  onToggle: () => void;
}): ReactElement | null {
  // Off and not planning: the toggle lives in the `/plan` command until it is on.
  if (!view.next && !view.agentPlan) return null;
  return (
    <Tooltip content={busy ? CHAT.planMode.next : CHAT.planMode.tip}>
      <ToolChip
        icon={<NotebookPen size={14} strokeWidth={1.75} />}
        label={view.agentPlan && view.next ? CHAT.planMode.chipOn : CHAT.planMode.chip}
        aria-label={CHAT.planMode.chip}
        state={view.next ? 'on' : 'off'}
        tone={view.next ? 'active' : undefined}
        pressed={view.next}
        give={2}
        data-plan-chip=""
        onClick={onToggle}
      />
    </Tooltip>
  );
}

/**
 * Chat and Work: the opt-in `/perf-metrics` indicator chip in the tools row.
 * Hidden when off; visible when active; clicking turns perf metrics off for the conversation.
 */
export function PerfMetricsChip({
  active,
  onDisable,
}: {
  active: boolean;
  onDisable: () => void;
}): ReactElement | null {
  if (!active) return null;
  return (
    <Tooltip content={CHAT.perfMetrics.tip}>
      <ToolChip
        icon={<Gauge size={14} strokeWidth={1.75} />}
        label={CHAT.perfMetrics.chip}
        aria-label={CHAT.perfMetrics.chip}
        state="on"
        tone="active"
        pressed
        give={2}
        data-perf-metrics-chip=""
        onClick={onDisable}
      />
    </Tooltip>
  );
}

/** The "Add files or photos" row: `open` clicks the page's file input; `full` holds the most a message can carry. */
export interface AttachRow {
  open: () => void;
  note?: string;
  full: boolean;
}

/** The "Add folder" row: `open` opens the native folder dialog; off in Chat and when the message is full. */
export interface FolderRow {
  open: () => void;
  note?: string;
  off: boolean;
}

/**
 * A modal dialog is open (Rename, Confirm, the palette, a permission ask). A popover or a tooltip is not: Radix wraps
 * those in a popper wrapper, and the web search and crawler panels' `dialog` role sits inside one.
 */
function modalOpen(): boolean {
  for (const node of document.querySelectorAll('[role="dialog"], [role="alertdialog"]')) {
    if (node.closest('[data-radix-popper-content-wrapper]') === null) return true;
  }
  return false;
}

/**
 * The `+` at the start of the composer's tools row and its menu: Add files or photos, Add folder (no key), Commands (it
 * opens the `/` list; no key, since `/` outside a text field is the page search), then web search and the crawler,
 * each with its panel.
 */
export function ComposerMenu({
  providers,
  gmail = null,
  imessage = null,
  mode,
  attach,
  folder,
  onPicture,
  onCommands,
}: {
  providers: ChatHostState['providers'] | null;
  /** The live Gmail state; null or absent before the host's first state. */
  gmail?: GmailState | null;
  /** The live iMessage state; null or absent before the host's first state. */
  imessage?: IMessageState | null;
  mode: ChatMode;
  attach: AttachRow;
  folder?: FolderRow;
  /** Takes the typed words to the Images page. */
  onPicture?: () => void;
  /** Puts `/` in the message box and focuses it. */
  onCommands: () => void;
}): ReactElement {
  const [open, setOpen] = useState(false);
  const view = providers === null ? null : webRow(providers);
  const shown = open && view !== null;
  const providersRead = useProvidersRead(shown, providers);
  const web = useWebPanel(providersRead, shown, providers);
  const crawler = useCrawlerPanel(providersRead, shown, providers);
  const crawl = providers === null ? null : crawlerRow(providers, providersRead.body);
  const mail = gmail === null ? null : gmailRow(gmail, mode);
  const imsg = imessage === null || mode === 'personal' ? null : imessageComposerRow(imessage, mode);
  useHotkeys([
    {
      key: 'u',
      meta: true,
      allowInInput: true,
      run: () => {
        if (view === null || attach.full || modalOpen()) return;
        setOpen(false);
        attach.open();
      },
    },
  ]);
  return (
    <Menu
      label={CHAT.tools}
      open={shown}
      onOpenChange={setOpen}
      trigger={
        <ToolChip
          compact
          icon={<Plus size={14} strokeWidth={1.75} />}
          label={
            view !== null && view.problem !== null ? fill(CHAT.toolsProblem, { problem: view.problem }) : CHAT.tools
          }
          dot={view?.dot}
          disabled={view === null}
        />
      }
    >
      {view !== null && crawl !== null ? (
        <>
          <MenuItem
            icon={<Paperclip size={14} strokeWidth={1.75} />}
            label={CHAT.attach.row}
            end={CHAT.attach.keys}
            keys="Meta+U"
            note={attach.note}
            disabled={attach.full}
            onSelect={attach.open}
          />
          {folder !== undefined ? (
            <MenuItem
              icon={<Folder size={14} strokeWidth={1.75} />}
              label={CHAT.attach.folderRow}
              note={folder.note}
              disabled={folder.off}
              onSelect={folder.open}
            />
          ) : null}
          {onPicture === undefined ? null : (
            <MenuItem
              icon={<ImagePlus size={14} strokeWidth={1.75} />}
              label={IMAGES.chat.make}
              note={IMAGES.chat.makeNote}
              onSelect={onPicture}
            />
          )}
          <MenuItem
            icon={<SquareSlash size={14} strokeWidth={1.75} />}
            label={CHAT.slash.menuRow}
            note={CHAT.slash.menuNote}
            onSelect={() => {
              setOpen(false);
              onCommands();
            }}
          />
          <MenuSub
            icon={<Globe size={14} strokeWidth={1.75} />}
            label={CHAT.webSearch}
            end={view.end}
            endTone={view.dot}
            name={view.name}
          >
            {web.choices !== null ? <WebSearchPanel {...web} choices={web.choices} /> : null}
          </MenuSub>
          <MenuSub
            icon={<FileText size={14} strokeWidth={1.75} />}
            label={CHAT.crawler}
            end={crawl.end}
            endTone={crawl.dot}
            name={crawl.name}
          >
            {crawler.choices !== null ? <CrawlerPanelView {...crawler} choices={crawler.choices} /> : null}
          </MenuSub>
          {gmail !== null && mail !== null ? (
            <MenuSub
              icon={<Mail size={14} strokeWidth={1.75} />}
              label={GMAIL.row}
              end={mail.end}
              endTone={mail.endTone}
              name={mail.name}
            >
              <GmailPanel gmail={gmail} row={mail} mode={mode} open={shown} />
            </MenuSub>
          ) : null}
          {imessage !== null && imsg !== null ? (
            <MenuSub
              icon={<MessageCircle size={14} strokeWidth={1.75} />}
              label={imsg.label}
              end={imsg.statusText}
              endTone={imsg.needsAttention ? (imessage.status === 'error' ? 'danger' : 'warning') : undefined}
              name={imessageMenuName(imessage, imsg)}
            >
              <IMessagePanel imessage={imessage} row={imsg} mode={mode} open={shown} />
            </MenuSub>
          ) : null}
        </>
      ) : null}
    </Menu>
  );
}
