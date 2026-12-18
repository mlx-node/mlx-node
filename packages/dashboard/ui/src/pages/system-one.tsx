import { Code2, Download, FileDown, History, Play, Square } from 'lucide-react';
import { type ReactElement, useCallback, useEffect, useMemo, useRef, useState, useSyncExternalStore } from 'react';
import { Link, useSearchParams } from 'react-router-dom';

import { CodePanel } from '../components/arc-x/code-panel/code-panel';
import { Disclosure } from '../components/arc-x/disclosure/disclosure';
import { LiveDot } from '../components/arc-x/live-dot/live-dot';
import { ModelPicker } from '../components/arc-x/model-picker/model-picker';
import { useStaticMotion } from '../components/arc-x/motion/use-static-motion';
import { NoticeLine } from '../components/arc-x/notice-line/notice-line';
import { shownShare } from '../components/arc-x/number-value/number-value';
import { SourceLink } from '../components/arc-x/source-link/source-link';
import type { HighlightSpanEntry } from '../components/arc-x/span-highlighter/span-highlighter';
import { Alert } from '../components/arc/alert/alert';
import { Button } from '../components/arc/button/button';
import { CopyButton } from '../components/arc/copy-button/copy-button';
import { EmptyState } from '../components/arc/empty-state/empty-state';
import { Input } from '../components/arc/input/input';
import SegmentedControl from '../components/arc/segmented-control/segmented-control';
import { Switch } from '../components/arc/switch/switch';
import { Tooltip } from '../components/arc/tooltip/tooltip';
import { DashboardApiError, getJson, mutate, subscribeSystemOne, type Subscription } from '../lib/api';
import { cn } from '../lib/cn';
import { getConnectionGeneration, subscribeConnection } from '../lib/connection';
import { errMessage } from '../lib/errors';
import { storeText } from '../lib/gmail-view';
import { useHost } from '../lib/host';
import { useRuntimeLive } from '../lib/live';
import {
  type BatchRow,
  type BatchSampleDataset,
  buildAutoDetectPayload,
  buildClairicPayload,
  buildClefPayload,
  buildCurlCommand,
  buildNodeSdkSnippet,
  buildPythonSnippet,
  buildSuggestedFields,
  buildTypeScriptSnippet,
  type ClefAnswer,
  type ClefQuestionDraft,
  createBatchRow,
  createSpecId,
  type DecisionPolicy,
  DEFAULT_DECISION_POLICY,
  DEFAULT_SYSTEMONE_ENDPOINT,
  evaluateClefAnswerRoute,
  extractAnswerSpans,
  fieldAccentColor,
  type FieldDraft,
  generateSampleReceiptPng,
  isPlainObject,
  loadSavedSpecs,
  type MediaAttachment,
  normalizePolicy,
  parseClairicPayload,
  parseClefPayload,
  persistSavedSpecs,
  requestedModel,
  type SavedSpec,
  summarizeResult,
  summarizeRouting,
  SYSTEM_ONE_PRESETS,
  type SystemOneMode,
  type SystemOnePreset,
  validateClefQuestions,
  validateFieldDrafts,
} from '../lib/system-one';
import { toast } from '../lib/toast';
import type {
  CatalogResponse,
  CatalogUpdatesResponse,
  ModelsResponse,
  SystemOneHistoryEntry,
  SystemOneJobSnapshot,
  SystemOneModelInfo,
  SystemOneState,
} from '../lib/types';
import { useJson } from '../lib/use-api';
import { type AppCommand, useCommands } from '../shell/commands';
import { type Hotkey, useHotkeys } from '../shell/hotkeys';
import { Page, PageHeader } from '../shell/page';
import { useModelDownloads } from './models/use-model-downloads';
import { AnswerList, type AnswerRow, PolicyRow } from './system-one/answer-pane';
import { ApiGuideDrawer } from './system-one/api-guide-drawer';
import { BatchView } from './system-one/batch-view';
import { compactQuestionType } from './system-one/clef-builder';
import { HistoryDrawer } from './system-one/history-drawer';
import { kept, keptRef, useKept } from './system-one/kept-state';
import { restoreHistoryMedia, systemOneModelBases } from './system-one/model-options';
import { SystemOneModelsDrawer } from './system-one/models-drawer';
import { friendlyFieldType } from './system-one/results-view';
import { type FieldConfidence, RunStrip } from './system-one/run-strip';
import { compactTypeSummary } from './system-one/schema-builder';
import { type SourceEvidence, SourcePane, type SourceRead } from './system-one/source-pane';
import { SpecsPopover } from './system-one/specs-popover';
import styles from './system-one/system-one.module.css';

type WorkspaceMode = 'single' | 'batch';
type AnswerView = 'fields' | 'request' | 'code';
type CodeFormat = 'json' | 'ts' | 'python' | 'curl' | 'sdk';

/** Scroll `box` (when it scrolls) so `target` is in view, by the box's own scroll, never the page's. */
function scrollIntoBox(box: HTMLElement | null, target: Element | null, instant: boolean): void {
  if (box === null || target === null || box.scrollHeight <= box.clientHeight) return;
  const area = box.getBoundingClientRect();
  const rect = target.getBoundingClientRect();
  const margin = 12;
  if (rect.top >= area.top + margin && rect.bottom <= area.bottom - margin) return;
  const top = box.scrollTop + rect.top - area.top - Math.max(margin, (area.height - rect.height) / 2);
  box.scrollTo({ top: Math.max(0, top), behavior: instant ? 'auto' : 'smooth' });
}

/** The last failure of a run or of an auto-detect, shown in the run strip until the next one ends. */
interface RunFailure {
  seq: number;
  kind: 'run' | 'detect';
  title: string;
  text: string;
  mode: SystemOneMode;
}

function sameJson(a: unknown, b: unknown): boolean {
  if (typeof a === 'string' || typeof b === 'string') return a === b;
  return JSON.stringify(a ?? null) === JSON.stringify(b ?? null);
}

function sameMediaList(a: unknown, b: unknown): boolean {
  const left: unknown[] = Array.isArray(a) ? a : [];
  const right: unknown[] = Array.isArray(b) ? b : [];
  if (left.length !== right.length) return false;
  for (let i = 0; i < left.length; i += 1) {
    const x = left[i];
    const y = right[i];
    if (typeof x === 'string' || typeof y === 'string') {
      if (x !== y) return false;
      continue;
    }
    if (!isPlainObject(x) || !isPlainObject(y)) return false;
    if (x.base64 !== y.base64 || x.content_type !== y.content_type || (x.rotation ?? 0) !== (y.rotation ?? 0)) {
      return false;
    }
  }
  return true;
}

/** Both requests read the same input: the same state, images and documents. */
function sameSource(a: Record<string, unknown>, b: Record<string, unknown>): boolean {
  return sameJson(a.state, b.state) && sameMediaList(a.images, b.images) && sameMediaList(a.documents, b.documents);
}

function payloadText(payload: Record<string, unknown>): string {
  const state = payload.state;
  if (typeof state === 'string') return state;
  return state === undefined || state === null ? '' : JSON.stringify(state, null, 2);
}

function stripImagesFromRawJson(rawJson: string): string {
  try {
    const parsed: unknown = JSON.parse(rawJson);
    if (!isPlainObject(parsed) || !Object.hasOwn(parsed, 'images')) return rawJson;
    const { images: _removed, ...rest } = parsed;
    return JSON.stringify(rest, null, 2);
  } catch {
    return rawJson;
  }
}

function sameImageAttachments(a: readonly MediaAttachment[], b: readonly MediaAttachment[]): boolean {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i += 1) {
    const left = a[i]!;
    const right = b[i]!;
    if (
      left.kind !== right.kind ||
      left.contentType !== right.contentType ||
      left.base64 !== right.base64 ||
      left.rotation !== right.rotation
    ) {
      return false;
    }
  }
  return true;
}

/** The page's input, its run and its result, kept while you are on another page (see kept-state.ts). */
const KEPT = {
  mode: kept<SystemOneMode>('extract'),
  workspaceMode: kept<WorkspaceMode>('single'),
  selectedModelId: kept<string>(''),
  answerView: kept<AnswerView>('fields'),
  codeFormat: kept<CodeFormat>('json'),
  policy: kept<DecisionPolicy>(DEFAULT_DECISION_POLICY),
  extractStateText: kept<string>(''),
  decideStateText: kept<string>(''),
  referenceDate: kept<string>(''),
  includeQuantiles: kept<boolean>(false),
  returnStateText: kept<boolean>(true),
  fields: kept<FieldDraft[]>([]),
  decisionImages: kept<MediaAttachment[]>([]),
  attachments: kept<MediaAttachment[]>([]),
  clefQuestions: kept<ClefQuestionDraft[]>([]),
  extractBatchRows: kept<BatchRow[]>([]),
  decideBatchRows: kept<BatchRow[]>([]),
  extractPrimaryCol: kept<string>(''),
  decidePrimaryCol: kept<string>(''),
  batchRunning: kept(false),
  batchRunningRowId: kept<string | null>(null),
  rawJsonDraft: kept<string | null>(null),
  rawJsonError: kept<string | null>(null),
  activeJob: kept<SystemOneJobSnapshot | null>(null),
  result: kept<Record<string, unknown> | undefined>(undefined),
  resultMode: kept<SystemOneMode | null>(null),
  requestMode: kept<SystemOneMode | null>(null),
  lastElapsedMs: kept<number | null>(null),
  lastRequestPayload: kept<Record<string, unknown> | null>(null),
  runFailure: kept<RunFailure | null>(null),
  resultRun: kept<{ model: string; at: number } | null>(null),
  resultSeq: kept(0),
  submitting: kept(false),
  autoDetecting: kept(false),
  cancelling: kept(false),
  selectedKey: kept<string | null>(null),
};

/** An auto-detect in flight, and what to run with the fields it finds. */
const pendingAutoDetectRef = keptRef<{
  jobId: string;
  thenRun: boolean;
  modelId: string;
  stateText: string;
  referenceDate: string;
  includeQuantiles: boolean;
  returnStateText: boolean;
  attachments: MediaAttachment[];
} | null>(null);
// A batch keeps running while the page is away; a later visit stops it with these.
const batchCancelledRef = keptRef(false);
const batchActiveJobIdRef = keptRef<string | null>(null);
const batchActiveSubRef = keptRef<Subscription | null>(null);
/** The jobs a batch started. The page attaches to the engine's active job only when it is not one of them. */
const batchJobIdsRef = keptRef<readonly string[]>([]);
/** The mounted page's state reload, for a batch that ends after the page that started it left. */
const reloadStateRef = keptRef<() => void>(() => {});

export default function SystemOne(): ReactElement {
  const [searchParams, setSearchParams] = useSearchParams();
  const requestedModelParam = searchParams.get('model');
  const requestedBuildParam = searchParams.get('build');

  const connectionGen = useSyncExternalStore(subscribeConnection, getConnectionGeneration, getConnectionGeneration);
  const live = useRuntimeLive();
  const stateQuery = useJson<SystemOneState>('/systemone/state');
  const modelsQuery = useJson<ModelsResponse>('/models');
  const catalogQuery = useJson<CatalogResponse>('/catalog');
  const hostQuery = useHost();
  const updatesQuery = useJson<CatalogUpdatesResponse>('/catalog/updates');
  const downloads = useModelDownloads(modelsQuery, catalogQuery, updatesQuery, hostQuery);

  const liveRunning = live === undefined ? undefined : live.processes.some((p) => p.status === 'running');
  const liveResidentKey = useMemo(() => {
    if (live === undefined) return '';
    const names: string[] = [];
    for (const proc of live.processes) {
      if (proc.status !== 'running') continue;
      for (const m of proc.models) names.push(m.name);
    }
    return names.sort().join(',');
  }, [live]);

  // Reload System One state whenever the engine starts/stops or resident models change.
  const prevLiveKeyRef = useRef<string | null>(null);
  useEffect(() => {
    if (liveRunning === undefined) return;
    const key = `${String(liveRunning)}:${liveResidentKey}`;
    if (prevLiveKeyRef.current !== null && prevLiveKeyRef.current !== key) {
      stateQuery.reload();
    } else if (
      prevLiveKeyRef.current === null &&
      stateQuery.data !== undefined &&
      stateQuery.data.sidecarRunning !== liveRunning
    ) {
      stateQuery.reload();
    }
    prevLiveKeyRef.current = key;
  }, [liveRunning, liveResidentKey, stateQuery.data, stateQuery.reload]);

  const installedModels = stateQuery.data?.models ?? [];
  const history = stateQuery.data?.history ?? [];
  const residentModel = installedModels.find((m) => m.resident);
  const sidecarOffline =
    liveRunning !== undefined ? !liveRunning : stateQuery.data !== undefined && !stateQuery.data.sidecarRunning;

  const [mode, setMode] = useKept(KEPT.mode);
  const [workspaceMode, setWorkspaceMode] = useKept(KEPT.workspaceMode);
  const [selectedModelId, setSelectedModelId] = useKept(KEPT.selectedModelId);
  const [answerView, setAnswerView] = useKept(KEPT.answerView);
  const [codeFormat, setCodeFormat] = useKept(KEPT.codeFormat);
  const [focusInvalidNonce, setFocusInvalidNonce] = useState(0);
  const [mediaResetKey, setMediaResetKey] = useState(0);

  // Calibrated routing & confidence thresholds
  const [policy, setPolicy] = useKept(KEPT.policy);

  // Reusable local library of saved schemas & rubrics
  const [savedSpecs, setSavedSpecs] = useState<SavedSpec[]>(() => loadSavedSpecs());

  const [extractStateText, setExtractStateText] = useKept(KEPT.extractStateText);
  const [decideStateText, setDecideStateText] = useKept(KEPT.decideStateText);
  const [referenceDate, setReferenceDate] = useKept(KEPT.referenceDate);
  const [includeQuantiles, setIncludeQuantiles] = useKept(KEPT.includeQuantiles);
  const [returnStateText, setReturnStateText] = useKept(KEPT.returnStateText);
  const [fields, setFields] = useKept(KEPT.fields);
  const [decisionImages, setDecisionImages] = useKept(KEPT.decisionImages);
  const [attachments, setAttachments] = useKept(KEPT.attachments);

  // CLEF questions state
  const [clefQuestions, setClefQuestions] = useKept(KEPT.clefQuestions);

  // Batch evaluation state (separate per mode so switching Extract <-> Decide preserves datasets)
  const [extractBatchRows, setExtractBatchRows] = useKept(KEPT.extractBatchRows);
  const [decideBatchRows, setDecideBatchRows] = useKept(KEPT.decideBatchRows);
  const [extractPrimaryCol, setExtractPrimaryCol] = useKept(KEPT.extractPrimaryCol);
  const [decidePrimaryCol, setDecidePrimaryCol] = useKept(KEPT.decidePrimaryCol);
  const [batchRunning, setBatchRunning] = useKept(KEPT.batchRunning);
  const [batchRunningRowId, setBatchRunningRowId] = useKept(KEPT.batchRunningRowId);

  const batchRows = mode === 'decide' ? decideBatchRows : extractBatchRows;
  const setBatchRows = useCallback(
    (updater: BatchRow[] | ((prev: BatchRow[]) => BatchRow[]), targetMode: SystemOneMode = mode): void => {
      if (targetMode === 'decide') {
        setDecideBatchRows((prev) => (typeof updater === 'function' ? updater(prev) : updater));
      } else {
        setExtractBatchRows((prev) => (typeof updater === 'function' ? updater(prev) : updater));
      }
    },
    [mode],
  );

  const primaryColumn = mode === 'decide' ? decidePrimaryCol : extractPrimaryCol;
  const setPrimaryColumn = useCallback(
    (col: string, targetMode: SystemOneMode = mode): void => {
      if (targetMode === 'decide') setDecidePrimaryCol(col);
      else setExtractPrimaryCol(col);
    },
    [mode],
  );

  const stateText = mode === 'decide' ? decideStateText : extractStateText;
  const setStateText = useCallback(
    (next: string, targetMode: SystemOneMode = mode): void => {
      if (targetMode === 'decide') setDecideStateText(next);
      else setExtractStateText(next);
    },
    [mode],
  );

  // Keep primaryColumn synced to first valid field/question if unset or deleted
  const activeColumnNames = useMemo(
    () =>
      mode === 'decide'
        ? clefQuestions.map((q) => q.name.trim()).filter((n) => n !== '')
        : fields.map((f) => f.name.trim()).filter((n) => n !== ''),
    [mode, clefQuestions, fields],
  );

  useEffect(() => {
    if (activeColumnNames.length === 0) return;
    if (primaryColumn === '' || !activeColumnNames.includes(primaryColumn)) {
      setPrimaryColumn(activeColumnNames[0]!, mode);
    }
  }, [activeColumnNames, primaryColumn, mode, setPrimaryColumn]);

  // Bidirectional Raw JSON editor
  const [rawJsonDraft, setRawJsonDraft] = useKept(KEPT.rawJsonDraft);
  const [rawJsonError, setRawJsonError] = useKept(KEPT.rawJsonError);

  // Active single-run & output state
  const [activeJob, setActiveJob] = useKept(KEPT.activeJob);
  const [result, setResult] = useKept(KEPT.result);
  /** The mode `result` came from, and the mode of the last submitted request: the other mode must not show them. */
  const [resultMode, setResultMode] = useKept(KEPT.resultMode);
  const [requestMode, setRequestMode] = useKept(KEPT.requestMode);
  const [lastElapsedMs, setLastElapsedMs] = useKept(KEPT.lastElapsedMs);
  const [lastRequestPayload, setLastRequestPayload] = useKept(KEPT.lastRequestPayload);
  const [runFailure, setRunFailure] = useKept(KEPT.runFailure);
  const [resultRun, setResultRun] = useKept(KEPT.resultRun);
  /** Counts the results that landed: each new one draws its values and opens its evidence again. */
  const [resultSeq, setResultSeq] = useKept(KEPT.resultSeq);
  const runLineRef = useRef<HTMLDivElement | null>(null);

  const failRun = useCallback(
    (kind: RunFailure['kind'], title: string, text: string, failedMode: SystemOneMode): void => {
      setRunFailure((prev) => ({ seq: (prev?.seq ?? 0) + 1, kind, title, text, mode: failedMode }));
      if (kind === 'run') {
        // A failed run has no answers. The answers of an earlier input must not stay below its error.
        setResult(undefined);
        setResultMode(null);
        setResultRun(null);
        setLastElapsedMs(null);
      }
      const line = runLineRef.current;
      if (line === null || shownShare(line) < 1) toast.error(title, { id: 'system-one-run', description: text });
    },
    [],
  );
  const [submitting, setSubmitting] = useKept(KEPT.submitting);
  const [autoDetecting, setAutoDetecting] = useKept(KEPT.autoDetecting);
  const [cancelling, setCancelling] = useKept(KEPT.cancelling);
  const [unloading, setUnloading] = useState(false);
  const [clearingHistory, setClearingHistory] = useState(false);

  // Drawers & popovers
  const [modelsDrawerOpen, setModelsDrawerOpen] = useState(false);
  const [historyDrawerOpen, setHistoryDrawerOpen] = useState(false);
  const [apiGuideOpen, setApiGuideOpen] = useState(false);
  const [specsOpen, setSpecsOpen] = useState(false);
  const specsTriggerRef = useRef<HTMLButtonElement | null>(null);
  /** Save opens the Specs popover from below the list: the page scrolls back to its button first, so it opens on screen. */
  const openSpecsToSave = (): void => {
    specsTriggerRef.current?.scrollIntoView({ block: 'nearest' });
    setSpecsOpen(true);
  };
  /** The row linked to its source span: pinned by a press, or under the pointer. */
  const [selectedKey, setSelectedKey] = useKept(KEPT.selectedKey);
  const [hoverKey, setHoverKey] = useState<string | null>(null);

  const subRef = useRef<Subscription | null>(null);
  const subscribedJobIdRef = useRef<string | null>(null);
  const subscribedConnRef = useRef<number>(connectionGen);
  const lastReconciledKeyRef = useRef<string | null>(null);
  const launchRunRef = useRef<
    (modelId: string, payloadToSend: Record<string, unknown>, targetMode: SystemOneMode) => Promise<void>
  >(async () => {});

  // Reload System One models when a download finishes and refreshes `/models`.
  const prevModelCount = useRef<number | null>(null);
  useEffect(() => {
    const count = modelsQuery.data?.models.length;
    if (count === undefined) return;
    if (prevModelCount.current !== null && prevModelCount.current !== count) {
      stateQuery.reload();
    }
    prevModelCount.current = count;
  }, [modelsQuery.data?.models.length, stateQuery.reload]);

  // Compatible models for the active mode (never cross-wire a Clairic model to a CLEF request).
  const modelsForMode = useMemo(
    () => installedModels.filter((m) => (mode === 'decide' ? m.modelType === 'clef' : m.modelType === 'clairic')),
    [installedModels, mode],
  );

  useEffect(() => {
    if (installedModels.length === 0) return;

    if (requestedModelParam !== null && requestedModelParam !== '') {
      const match = requestedModel(installedModels, requestedModelParam, requestedBuildParam);
      if (match !== undefined) {
        setSelectedModelId(match.id);
        setMode(match.modelType === 'clef' ? 'decide' : 'extract');
        setSearchParams(
          (current) => {
            const next = new URLSearchParams(current);
            next.delete('model');
            next.delete('build');
            return next;
          },
          { replace: true },
        );
        return;
      }
    }

    const currentValid = modelsForMode.some((m) => m.id === selectedModelId);
    if (!currentValid) {
      const preferred = modelsForMode.find((m) => m.resident) ?? modelsForMode[0];
      if (preferred !== undefined) {
        setSelectedModelId(preferred.id);
      }
    }
  }, [installedModels, modelsForMode, requestedBuildParam, requestedModelParam, selectedModelId, setSearchParams]);

  const selectedModelForMode: SystemOneModelInfo | undefined =
    modelsForMode.find((m) => m.id === selectedModelId) ?? modelsForMode[0];
  const supportsDecisionImages = mode === 'decide' && selectedModelForMode?.supportsImages === true;
  const activeAttachments = useMemo(
    () => (mode === 'extract' ? attachments : supportsDecisionImages ? decisionImages : []),
    [mode, attachments, supportsDecisionImages, decisionImages],
  );
  const pickerDisplayModel: SystemOneModelInfo | undefined =
    selectedModelForMode ?? installedModels.find((m) => m.id === selectedModelId) ?? installedModels[0];

  const isRunning = activeJob?.status === 'running' || submitting || batchRunning;

  const catalogItems = catalogQuery.data?.items;
  const modelBases = useMemo(
    () => systemOneModelBases(installedModels, pickerDisplayModel?.id ?? null, isRunning, catalogItems),
    [installedModels, pickerDisplayModel?.id, isRunning, catalogItems],
  );

  // Computed structured payload from visual editors
  const structuredPayload = useMemo(() => {
    if (mode === 'decide') {
      return buildClefPayload({
        stateText,
        questions: clefQuestions,
        attachments: supportsDecisionImages ? decisionImages : [],
      });
    }
    return buildClairicPayload({
      stateText,
      referenceDate,
      includeQuantiles,
      returnStateText,
      fields,
      attachments,
    });
  }, [
    mode,
    stateText,
    referenceDate,
    includeQuantiles,
    returnStateText,
    fields,
    attachments,
    clefQuestions,
    decisionImages,
    supportsDecisionImages,
  ]);

  const formattedPayloadJson = useMemo(
    () =>
      workspaceMode === 'single' && answerView === 'request' && rawJsonDraft === null
        ? JSON.stringify(structuredPayload, null, 2)
        : '',
    [workspaceMode, answerView, rawJsonDraft, structuredPayload],
  );
  const rawJsonValue = rawJsonDraft ?? formattedPayloadJson;
  const rawJsonHasImages = useMemo(() => {
    if (mode !== 'decide' || supportsDecisionImages || rawJsonDraft === null) return false;
    try {
      const parsed: unknown = JSON.parse(rawJsonDraft);
      return isPlainObject(parsed) && Array.isArray(parsed.images) && parsed.images.length > 0;
    } catch {
      return false;
    }
  }, [mode, supportsDecisionImages, rawJsonDraft]);

  // Validation
  const fieldWarnings = useMemo(() => validateFieldDrafts(fields), [fields]);
  const clefWarnings = useMemo(() => validateClefQuestions(clefQuestions), [clefQuestions]);
  const hasValidationErrors =
    mode === 'decide'
      ? clefQuestions.length === 0 || Object.keys(clefWarnings).length > 0
      : fields.length === 0 || Object.keys(fieldWarnings).length > 0;

  const canSaveCurrentSpec =
    mode === 'decide'
      ? clefQuestions.length > 0 && Object.keys(clefWarnings).length === 0
      : fields.length > 0 && Object.keys(fieldWarnings).length === 0;

  const closeSubscription = useCallback((): void => {
    subRef.current?.close();
    subRef.current = null;
    subscribedJobIdRef.current = null;
  }, []);

  const applyJobSnapshot = useCallback(
    (snap: SystemOneJobSnapshot): void => {
      const pending = pendingAutoDetectRef.current;
      if (pending !== null && pending.jobId === snap.id) {
        setActiveJob(snap.status === 'running' ? snap : null);
        if (snap.status === 'running') return;
        pendingAutoDetectRef.current = null;
        setAutoDetecting(false);
        setCancelling(false);
        if (snap.status === 'done') {
          const suggested = buildSuggestedFields(snap.result, pending.stateText);
          setFields(suggested.fields);
          setRawJsonDraft(null);
          setRawJsonError(null);
          setRunFailure(null);
          if (pending.thenRun) {
            toast.info(`Detected ${suggested.categoryLabel}. Extracting ${String(suggested.fields.length)} fields…`);
            const nextPayload = buildClairicPayload({
              stateText: pending.stateText,
              referenceDate: pending.referenceDate,
              includeQuantiles: pending.includeQuantiles,
              returnStateText: pending.returnStateText,
              fields: suggested.fields,
              attachments: pending.attachments,
            });
            void launchRunRef.current(pending.modelId, nextPayload, 'extract');
          } else {
            toast.success(`Detected ${suggested.categoryLabel}: ${String(suggested.fields.length)} fields ready`);
          }
        } else if (snap.status === 'error') {
          failRun('detect', 'Auto-detect failed', snap.error ?? 'The engine gave no reason.', 'extract');
        } else if (snap.status === 'cancelled') {
          toast.info('Auto-detect cancelled');
        }
        return;
      }

      setActiveJob(snap.status === 'running' ? snap : null);
      if (snap.status === 'done') {
        setResult(snap.result);
        setResultSeq((n) => n + 1);
        setResultMode(snap.mode);
        setResultRun({ model: snap.model, at: snap.startedAt });
        setLastElapsedMs(snap.elapsedMs);
        setRunFailure(null);
        setCancelling(false);
        stateQuery.reload();
      } else if (snap.status === 'error') {
        failRun('run', 'Run failed', snap.error ?? 'The engine gave no reason.', snap.mode);
        setCancelling(false);
        stateQuery.reload();
      } else if (snap.status === 'cancelled') {
        setCancelling(false);
        toast.info('Run cancelled');
        stateQuery.reload();
      }
    },
    [stateQuery.reload, failRun],
  );

  // Subscribe to a running single job
  const attachJobSubscription = useCallback(
    (jobId: string): void => {
      if (subscribedJobIdRef.current === jobId && subscribedConnRef.current === connectionGen) return;
      subRef.current?.close();
      subscribedJobIdRef.current = jobId;
      subscribedConnRef.current = connectionGen;
      subRef.current = subscribeSystemOne(
        jobId,
        (snap) => {
          applyJobSnapshot(snap);
        },
        () => {
          if (subscribedJobIdRef.current === jobId) {
            subscribedJobIdRef.current = null;
          }
        },
      );
    },
    [applyJobSnapshot, connectionGen],
  );

  // Re-attach if backend already has an active job on mount or after RPC reconnect
  useEffect(() => {
    const jobId = stateQuery.data?.activeJobId;
    if (jobId != null && jobId !== '' && !batchJobIdsRef.current.includes(jobId)) {
      attachJobSubscription(jobId);
    }
  }, [stateQuery.data?.activeJobId, connectionGen, attachJobSubscription]);

  // Reconcile local running job against refreshed state or RPC reconnect so Run is never stranded
  useEffect(() => {
    if (activeJob === null || activeJob.status !== 'running') {
      lastReconciledKeyRef.current = null;
      return;
    }
    const serverActiveId = stateQuery.data?.activeJobId;
    const mismatch = stateQuery.data !== undefined && serverActiveId !== activeJob.id;
    const reconnected = subscribedConnRef.current !== connectionGen;
    if (!mismatch && !reconnected) return;

    const reconcileKey = `${activeJob.id}:${String(connectionGen)}:${String(serverActiveId ?? 'none')}`;
    if (lastReconciledKeyRef.current === reconcileKey) return;
    lastReconciledKeyRef.current = reconcileKey;

    let cancelled = false;
    void getJson<SystemOneJobSnapshot>(`/systemone/jobs/${encodeURIComponent(activeJob.id)}`)
      .then((snap) => {
        if (cancelled) return;
        if (snap.status === 'running') {
          attachJobSubscription(snap.id);
        } else {
          closeSubscription();
          applyJobSnapshot(snap);
        }
      })
      .catch((err: unknown) => {
        if (cancelled) return;
        if (err instanceof DashboardApiError && (err.status === 404 || err.code === 'E_NOT_FOUND')) {
          closeSubscription();
          pendingAutoDetectRef.current = null;
          setAutoDetecting(false);
          setActiveJob(null);
          setCancelling(false);
          failRun('run', 'Run interrupted', 'The engine no longer has this run. Run it again.', activeJob.mode);
          return;
        }
        if (mismatch) {
          closeSubscription();
          pendingAutoDetectRef.current = null;
          setAutoDetecting(false);
          setActiveJob(null);
          setCancelling(false);
          failRun('run', 'Run interrupted', 'The engine no longer has this run. Run it again.', activeJob.mode);
        }
      });

    return () => {
      cancelled = true;
    };
  }, [activeJob, stateQuery.data, connectionGen, attachJobSubscription, applyJobSnapshot, closeSubscription]);

  // Leaving the page drops this page's watch of a single run; the run and a batch go on, and a later visit
  // attaches again (above).
  useEffect(() => closeSubscription, [closeSubscription]);

  useEffect(() => {
    reloadStateRef.current = stateQuery.reload;
  }, [stateQuery.reload]);

  const applyRawJson = (text: string): void => {
    setRawJsonDraft(text);
    try {
      const parsed: unknown = JSON.parse(text);
      if (!isPlainObject(parsed)) {
        setRawJsonError('Payload must be a JSON object.');
        return;
      }
      setRawJsonError(null);
      if (Object.hasOwn(parsed, 'questions') && !Object.hasOwn(parsed, 'fields')) {
        const next = parseClefPayload(parsed);
        if (supportsDecisionImages || Object.hasOwn(parsed, 'images')) {
          const nextImages = restoreHistoryMedia(parsed, { allowPdf: false }).attachments;
          setDecisionImages((prev) => (sameImageAttachments(prev, nextImages) ? prev : nextImages));
        }
        setMode('decide');
        setDecideStateText(next.stateText);
        setClefQuestions(next.questions);
      } else {
        const next = parseClairicPayload(parsed);
        setMode('extract');
        setExtractStateText(next.stateText);
        setReferenceDate(next.referenceDate);
        setIncludeQuantiles(next.includeQuantiles);
        setReturnStateText(next.returnStateText);
        setFields(next.fields);
      }
    } catch (err) {
      setRawJsonError(err instanceof Error ? err.message : 'Invalid JSON');
    }
  };

  const applyPreset = useCallback((preset: SystemOnePreset): void => {
    pendingAutoDetectRef.current = null;
    setAutoDetecting(false);
    setMediaResetKey((n) => n + 1);
    setSpecsOpen(false);
    setRawJsonDraft(null);
    setRawJsonError(null);
    setRunFailure(null);
    setSelectedKey(null);
    setMode(preset.mode);
    setWorkspaceMode('single');
    if (preset.mode === 'decide') {
      const parsed = parseClefPayload(preset.payload);
      setDecideStateText(parsed.stateText);
      setClefQuestions(parsed.questions);
      setDecisionImages(restoreHistoryMedia(preset.payload, { allowPdf: false }).attachments);
    } else {
      const parsed = parseClairicPayload(preset.payload);
      setExtractStateText(parsed.stateText);
      setReferenceDate(parsed.referenceDate);
      setIncludeQuantiles(parsed.includeQuantiles);
      setReturnStateText(parsed.returnStateText);
      setFields(parsed.fields);
      if (preset.needsSampleReceipt === true) {
        const sample = generateSampleReceiptPng();
        setAttachments(sample === null ? [] : [sample]);
      } else {
        setAttachments([]);
      }
    }
    toast.success(`Loaded example: ${preset.label}`);
  }, []);

  const handleSaveCurrentSpec = useCallback(
    (name: string): void => {
      const trimmed = name.trim();
      if (trimmed === '') return;
      const spec: SavedSpec =
        mode === 'decide'
          ? {
              id: createSpecId(),
              name: trimmed,
              mode: 'decide',
              updatedAt: Date.now(),
              questions: (buildClefPayload({ stateText: '', questions: clefQuestions }).questions ?? {}) as Record<
                string,
                unknown
              >,
              policy,
            }
          : {
              id: createSpecId(),
              name: trimmed,
              mode: 'extract',
              updatedAt: Date.now(),
              fields: (buildClairicPayload({
                stateText: '',
                referenceDate,
                includeQuantiles,
                returnStateText,
                fields,
                attachments: [],
              }).fields ?? {}) as Record<string, unknown>,
              options: { referenceDate, includeQuantiles, returnStateText },
              policy,
            };
      const next = [spec, ...savedSpecs.filter((item) => item.name.toLowerCase() !== trimmed.toLowerCase())];
      const persisted = persistSavedSpecs(next);
      setSavedSpecs(next);
      if (persisted) {
        toast.success(`Saved ${mode === 'decide' ? 'rubric' : 'schema'}: ${trimmed}`);
      } else {
        toast.info(`Saved for this session only (browser storage unavailable)`);
      }
    },
    [mode, clefQuestions, fields, referenceDate, includeQuantiles, returnStateText, policy, savedSpecs],
  );

  const handleApplySavedSpec = useCallback((spec: SavedSpec): void => {
    pendingAutoDetectRef.current = null;
    setAutoDetecting(false);
    setSpecsOpen(false);
    setRawJsonDraft(null);
    setRawJsonError(null);
    setRunFailure(null);
    setMode(spec.mode);
    if (spec.mode === 'decide') {
      const parsed = parseClefPayload({ questions: spec.questions ?? {} });
      setClefQuestions(parsed.questions);
    } else {
      const parsed = parseClairicPayload({
        fields: spec.fields ?? {},
        reference_date: spec.options?.referenceDate ?? '',
        options: {
          include_quantiles: spec.options?.includeQuantiles === true,
          return_state_text: spec.options?.returnStateText !== false,
        },
      });
      setFields(parsed.fields);
      setReferenceDate(parsed.referenceDate);
      setIncludeQuantiles(parsed.includeQuantiles);
      setReturnStateText(parsed.returnStateText);
    }
    if (spec.policy !== undefined) {
      setPolicy(normalizePolicy(spec.policy));
    }
    toast.success(`Applied ${spec.name} (kept current input)`);
  }, []);

  const handleDeleteSavedSpec = useCallback((id: string): void => {
    setSavedSpecs((prev) => {
      const next = prev.filter((item) => item.id !== id);
      persistSavedSpecs(next);
      return next;
    });
  }, []);

  const handleLoadBatchSample = useCallback(
    (sample: BatchSampleDataset): void => {
      const preset = SYSTEM_ONE_PRESETS.find((p) => p.id === sample.presetId);
      setMode(sample.mode);
      setWorkspaceMode('batch');
      setRawJsonDraft(null);
      setRawJsonError(null);
      setRunFailure(null);
      if (preset !== undefined) {
        if (sample.mode === 'decide') {
          const parsed = parseClefPayload(preset.payload);
          setClefQuestions(parsed.questions);
        } else {
          const parsed = parseClairicPayload(preset.payload);
          setFields(parsed.fields);
          setReferenceDate(parsed.referenceDate);
          setIncludeQuantiles(parsed.includeQuantiles);
          setReturnStateText(parsed.returnStateText);
        }
      }
      const nextRows = sample.rows.map((r) =>
        createBatchRow({
          label: r.label,
          stateText: r.stateText,
          expected: r.expected,
        }),
      );
      setBatchRows(nextRows, sample.mode);
      setPrimaryColumn(sample.primaryField, sample.mode);
      toast.success(`Loaded batch: ${sample.label}`);
    },
    [setBatchRows, setPrimaryColumn],
  );

  const launchRun = useCallback(
    async (modelId: string, payloadToSend: Record<string, unknown>, targetMode: SystemOneMode): Promise<void> => {
      setSubmitting(true);
      setSelectedKey(null);
      setLastRequestPayload(payloadToSend);
      setRequestMode(targetMode);
      try {
        const res = await mutate<{ jobId: string }>('POST', '/systemone/run', {
          model: modelId,
          payload: payloadToSend,
          mode: targetMode,
        });
        setActiveJob({
          id: res.jobId,
          status: 'running',
          model: modelId,
          mode: targetMode,
          startedAt: Date.now(),
          elapsedMs: 0,
        });
        attachJobSubscription(res.jobId);
      } catch (err) {
        failRun('run', 'Run did not start', errMessage(err), targetMode);
      } finally {
        setSubmitting(false);
      }
    },
    [attachJobSubscription],
  );

  launchRunRef.current = launchRun;

  const startAutoDetect = useCallback(
    async (opts: { thenRun: boolean }): Promise<void> => {
      if (isRunning) return;
      if (selectedModelForMode === undefined || selectedModelForMode.modelType !== 'clairic') {
        setModelsDrawerOpen(true);
        toast.info('Install a Clairic model to auto-detect fields');
        return;
      }
      if (sidecarOffline) {
        toast.info('Inference engine is stopped', {
          description: 'Start it on the Engine page before running.',
        });
        return;
      }
      if (stateText.trim() === '' && attachments.length === 0) {
        toast.info('Paste text or attach an image/PDF first');
        return;
      }

      const detectPayload = buildAutoDetectPayload({ stateText, attachments });
      setSubmitting(true);
      setAutoDetecting(true);
      try {
        const res = await mutate<{ jobId: string }>('POST', '/systemone/run', {
          model: selectedModelForMode.id,
          payload: detectPayload,
          mode: 'extract',
          skipHistory: true,
        });
        pendingAutoDetectRef.current = {
          jobId: res.jobId,
          thenRun: opts.thenRun,
          modelId: selectedModelForMode.id,
          stateText,
          referenceDate,
          includeQuantiles,
          returnStateText,
          attachments,
        };
        setActiveJob({
          id: res.jobId,
          status: 'running',
          model: selectedModelForMode.id,
          mode: 'extract',
          startedAt: Date.now(),
          elapsedMs: 0,
        });
        attachJobSubscription(res.jobId);
      } catch (err) {
        pendingAutoDetectRef.current = null;
        setAutoDetecting(false);
        failRun('detect', 'Auto-detect did not start', errMessage(err), 'extract');
      } finally {
        setSubmitting(false);
      }
    },
    [
      isRunning,
      selectedModelForMode,
      sidecarOffline,
      stateText,
      attachments,
      referenceDate,
      includeQuantiles,
      returnStateText,
      attachJobSubscription,
    ],
  );

  // Execute one batch row over the existing async job channel (skipping single-run history).
  const runJobToCompletion = useCallback(
    async (
      modelId: string,
      payloadToSend: Record<string, unknown>,
      targetMode: SystemOneMode,
    ): Promise<SystemOneJobSnapshot> => {
      const { jobId } = await mutate<{ jobId: string }>('POST', '/systemone/run', {
        model: modelId,
        payload: payloadToSend,
        mode: targetMode,
        skipHistory: true,
      });
      batchJobIdsRef.current = [...batchJobIdsRef.current.slice(-31), jobId];
      if (batchCancelledRef.current) {
        void mutate<{ ok: true }>('POST', `/systemone/jobs/${encodeURIComponent(jobId)}/cancel`).catch(() => {});
        return {
          id: jobId,
          status: 'cancelled',
          model: modelId,
          mode: targetMode,
          startedAt: Date.now(),
          elapsedMs: 0,
        };
      }
      batchActiveJobIdRef.current = jobId;

      return new Promise<SystemOneJobSnapshot>((resolve) => {
        let settled = false;
        let pollTimer: ReturnType<typeof setTimeout> | null = null;
        const finish = (snap: SystemOneJobSnapshot): void => {
          if (settled) return;
          settled = true;
          if (pollTimer !== null) clearTimeout(pollTimer);
          batchActiveSubRef.current?.close();
          batchActiveSubRef.current = null;
          if (batchActiveJobIdRef.current === jobId) batchActiveJobIdRef.current = null;
          resolve(snap);
        };
        const pollUntilTerminal = (): void => {
          if (settled) return;
          void getJson<SystemOneJobSnapshot>(`/systemone/jobs/${encodeURIComponent(jobId)}`)
            .then((snap) => {
              if (settled) return;
              if (snap.status !== 'running') {
                finish(snap);
              } else {
                pollTimer = setTimeout(pollUntilTerminal, 400);
              }
            })
            .catch((err: unknown) => {
              finish({
                id: jobId,
                status: 'error',
                model: modelId,
                mode: targetMode,
                startedAt: Date.now(),
                elapsedMs: 0,
                error: errMessage(err),
              });
            });
        };
        batchActiveSubRef.current = subscribeSystemOne(
          jobId,
          (snap) => {
            if (snap.status !== 'running') finish(snap);
          },
          () => {
            if (settled) return;
            pollUntilTerminal();
          },
        );
      });
    },
    [],
  );

  const executeBatchQueue = useCallback(
    async (targetRowIds: readonly string[]): Promise<void> => {
      if (isRunning) return;
      if (selectedModelForMode === undefined) {
        setModelsDrawerOpen(true);
        toast.info(`Install a ${mode === 'decide' ? 'CLEF' : 'Clairic'} model first`);
        return;
      }
      if (sidecarOffline) {
        toast.info('Inference engine is stopped', {
          description: 'Start it on the Engine page before running.',
        });
        return;
      }
      if (hasValidationErrors) {
        toast.error(
          mode === 'decide'
            ? 'Add at least one valid question before running batch'
            : 'Add at least one valid field before running batch',
        );
        return;
      }

      const activeMode = mode;
      const snapshotRows = batchRows.filter(
        (r) => targetRowIds.includes(r.id) && (r.stateText.trim() !== '' || r.attachments.length > 0),
      );
      if (activeMode === 'decide' && !supportsDecisionImages && snapshotRows.some((r) => r.attachments.length > 0)) {
        toast.error('Select Clef-2 to run cases with images.');
        return;
      }
      if (snapshotRows.length === 0) {
        toast.info('Add at least one case with text or an attachment first');
        return;
      }

      batchCancelledRef.current = false;
      setBatchRunning(true);
      setCancelling(false);

      const idSet = new Set(snapshotRows.map((r) => r.id));
      setBatchRows(
        (prev) => prev.map((row) => (idSet.has(row.id) ? { ...row, status: 'queued', error: undefined } : row)),
        activeMode,
      );

      let completedCount = 0;
      let failedCount = 0;
      let stoppedEarly = false;
      try {
        for (const row of snapshotRows) {
          if (batchCancelledRef.current) {
            stoppedEarly = true;
            break;
          }
          setBatchRunningRowId(row.id);
          setBatchRows(
            (prev) =>
              prev.map((item) =>
                item.id === row.id
                  ? { ...item, status: 'running', result: undefined, elapsedMs: null, error: undefined }
                  : item,
              ),
            activeMode,
          );

          const payloadToSend =
            activeMode === 'decide'
              ? buildClefPayload({ stateText: row.stateText, questions: clefQuestions, attachments: row.attachments })
              : buildClairicPayload({
                  stateText: row.stateText,
                  referenceDate,
                  includeQuantiles,
                  returnStateText,
                  fields,
                  attachments: row.attachments,
                });

          try {
            const snap = await runJobToCompletion(selectedModelForMode.id, payloadToSend, activeMode);
            if (snap.status === 'done') {
              completedCount += 1;
              setBatchRows(
                (prev) =>
                  prev.map((item) =>
                    item.id === row.id
                      ? { ...item, status: 'done', elapsedMs: snap.elapsedMs, result: snap.result, error: undefined }
                      : item,
                  ),
                activeMode,
              );
            } else if (snap.status === 'cancelled') {
              stoppedEarly = true;
              setBatchRows(
                (prev) =>
                  prev.map((item) =>
                    item.id === row.id
                      ? { ...item, status: 'cancelled', result: undefined, elapsedMs: snap.elapsedMs }
                      : item,
                  ),
                activeMode,
              );
              break;
            } else {
              failedCount += 1;
              setBatchRows(
                (prev) =>
                  prev.map((item) =>
                    item.id === row.id
                      ? {
                          ...item,
                          status: 'error',
                          result: undefined,
                          elapsedMs: snap.elapsedMs,
                          error: snap.error ?? 'Run failed',
                        }
                      : item,
                  ),
                activeMode,
              );
            }
          } catch (err) {
            failedCount += 1;
            setBatchRows(
              (prev) =>
                prev.map((item) =>
                  item.id === row.id
                    ? { ...item, status: 'error', result: undefined, elapsedMs: null, error: errMessage(err) }
                    : item,
                ),
              activeMode,
            );
          }
        }

        if (stoppedEarly || batchCancelledRef.current) {
          setBatchRows(
            (prev) => prev.map((item) => (item.status === 'queued' ? { ...item, status: 'idle' } : item)),
            activeMode,
          );
          toast.info(`Batch stopped (${String(completedCount)} completed)`);
        } else if (snapshotRows.length > 1) {
          if (failedCount > 0) {
            toast.info(`Batch finished: ${String(completedCount)} done, ${String(failedCount)} failed`);
          } else {
            toast.success(`Batch complete: ${String(completedCount)} ${completedCount === 1 ? 'case' : 'cases'}`);
          }
        }
      } finally {
        setBatchRunning(false);
        setBatchRunningRowId(null);
        setCancelling(false);
        reloadStateRef.current();
      }
    },
    [
      isRunning,
      selectedModelForMode,
      mode,
      sidecarOffline,
      hasValidationErrors,
      batchRows,
      setBatchRows,
      supportsDecisionImages,
      clefQuestions,
      referenceDate,
      includeQuantiles,
      returnStateText,
      fields,
      runJobToCompletion,
    ],
  );

  const handleRunBatchAll = useCallback((): void => {
    void executeBatchQueue(batchRows.map((r) => r.id));
  }, [executeBatchQueue, batchRows]);

  const handleRunBatchRow = useCallback(
    (rowId: string): void => {
      void executeBatchQueue([rowId]);
    },
    [executeBatchQueue],
  );

  const handleRun = useCallback(async (): Promise<void> => {
    if (isRunning) return;
    if (workspaceMode === 'batch') {
      handleRunBatchAll();
      return;
    }
    if (selectedModelForMode === undefined) {
      setModelsDrawerOpen(true);
      toast.info(`Install a ${mode === 'decide' ? 'CLEF' : 'Clairic'} model first`);
      return;
    }
    if (sidecarOffline) {
      toast.info('Inference engine is stopped', {
        description: 'Start it on the Engine page before running.',
      });
      return;
    }
    if (rawJsonError !== null) {
      toast.error('Fix JSON syntax errors before running');
      return;
    }
    if (answerView !== 'request' && mode === 'extract' && fields.length === 0) {
      if (stateText.trim() === '' && attachments.length === 0) {
        toast.info('Paste text or attach an image/PDF first');
        return;
      }
      await startAutoDetect({ thenRun: true });
      return;
    }
    if (answerView !== 'request' && hasValidationErrors) {
      setFocusInvalidNonce((n) => n + 1);
      toast.error('Fix highlighted field warnings before running');
      return;
    }

    let payloadToSend: Record<string, unknown> = structuredPayload;
    if (rawJsonDraft !== null) {
      try {
        const parsed: unknown = JSON.parse(rawJsonDraft);
        if (isPlainObject(parsed)) payloadToSend = parsed;
      } catch {
        toast.error('Invalid JSON payload');
        return;
      }
    }
    const payloadHasImages = Array.isArray(payloadToSend.images) && payloadToSend.images.length > 0;
    if (
      mode === 'decide' &&
      !supportsDecisionImages &&
      (payloadHasImages || (rawJsonDraft === null && decisionImages.length > 0))
    ) {
      toast.error('Select Clef-2 to run with images or remove the attachments.');
      return;
    }

    await launchRun(selectedModelForMode.id, payloadToSend, mode);
  }, [
    isRunning,
    workspaceMode,
    handleRunBatchAll,
    selectedModelForMode,
    mode,
    sidecarOffline,
    rawJsonError,
    answerView,
    fields.length,
    stateText,
    supportsDecisionImages,
    decisionImages,
    attachments,
    startAutoDetect,
    hasValidationErrors,
    structuredPayload,
    rawJsonDraft,
    launchRun,
  ]);

  const handleCancel = useCallback(async (): Promise<void> => {
    if (cancelling) return;
    if (batchRunning) {
      batchCancelledRef.current = true;
      setCancelling(true);
      const activeId = batchActiveJobIdRef.current;
      if (activeId !== null) {
        try {
          await mutate<{ ok: true }>('POST', `/systemone/jobs/${encodeURIComponent(activeId)}/cancel`);
        } catch (err) {
          toast.error('Could not stop active case', { description: errMessage(err) });
          setCancelling(false);
        }
      }
      return;
    }
    if (activeJob === null) return;
    setCancelling(true);
    try {
      await mutate<{ ok: true }>('POST', `/systemone/jobs/${encodeURIComponent(activeJob.id)}/cancel`);
    } catch (err) {
      toast.error('Could not cancel run', { description: errMessage(err) });
      setCancelling(false);
    }
  }, [batchRunning, activeJob, cancelling]);

  const handleUnload = async (): Promise<void> => {
    if (unloading) return;
    setUnloading(true);
    try {
      const res = await mutate<{ unloaded: string[] }>('POST', '/systemone/unload');
      if (res.unloaded.length > 0) {
        toast.success('Unloaded System One models', { description: res.unloaded.join(', ') });
      } else {
        toast.info('No resident System One models to unload');
      }
      stateQuery.reload();
    } catch (err) {
      toast.error('Unload failed', { description: errMessage(err) });
    } finally {
      setUnloading(false);
    }
  };

  const handleClearHistory = async (): Promise<void> => {
    if (clearingHistory) return;
    setClearingHistory(true);
    try {
      await mutate<{ ok: true }>('DELETE', '/systemone/history');
      toast.success('History cleared');
      stateQuery.reload();
    } catch (err) {
      toast.error('Could not clear history', { description: errMessage(err) });
    } finally {
      setClearingHistory(false);
    }
  };

  const handleRestoreHistory = (entry: SystemOneHistoryEntry): void => {
    setMediaResetKey((n) => n + 1);
    setRawJsonDraft(null);
    setRawJsonError(null);
    setSelectedKey(null);
    setMode(entry.mode);
    setWorkspaceMode('single');
    const matching = installedModels.find((m) => m.id === entry.model || m.name === entry.model);
    if (matching !== undefined) setSelectedModelId(matching.id);

    let omittedCount = 0;
    if (entry.mode === 'decide') {
      const parsed = parseClefPayload(entry.request);
      setDecideStateText(parsed.stateText);
      setClefQuestions(parsed.questions);
      const restored = restoreHistoryMedia(entry.request, { allowPdf: false });
      omittedCount = restored.omittedCount;
      setDecisionImages(restored.attachments);
    } else {
      const parsed = parseClairicPayload(entry.request);
      const restored = restoreHistoryMedia(entry.request);
      omittedCount = restored.omittedCount;
      setExtractStateText(parsed.stateText);
      setReferenceDate(parsed.referenceDate);
      setIncludeQuantiles(parsed.includeQuantiles);
      setReturnStateText(parsed.returnStateText);
      setFields(parsed.fields);
      setAttachments(restored.attachments);
    }

    setLastRequestPayload(entry.request);
    setRequestMode(entry.mode);
    setResult(entry.result);
    setResultSeq((n) => n + 1);
    setResultMode(entry.mode);
    setResultRun({ model: entry.model, at: entry.createdAt });
    setLastElapsedMs(entry.elapsedMs);
    const restoredError = entry.error;
    setRunFailure((prev) =>
      restoredError !== undefined
        ? { seq: (prev?.seq ?? 0) + 1, kind: 'run', title: 'Run failed', text: restoredError, mode: entry.mode }
        : null,
    );

    if (omittedCount > 0) {
      toast.info('Restored run (media omitted)', {
        description: `${String(omittedCount)} large attachment${omittedCount === 1 ? ' was' : 's were'} not saved in history. Attach ${omittedCount === 1 ? 'it' : 'them'} again before the next run.`,
      });
    } else {
      toast.success('Restored run from history');
    }
  };

  const handleDownloadJson = (): void => {
    if (resultMode !== mode || result === undefined) return;
    const blob = new Blob([JSON.stringify(result, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `system-one-${selectedModelForMode?.name ?? 'result'}.json`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };

  // Hotkey: ⌘↵ to Run
  const hotkeys = useMemo<Hotkey[]>(
    () => [
      {
        key: 'Enter',
        meta: true,
        allowInInput: true,
        run: () => {
          if (!isRunning) void handleRun();
        },
      },
    ],
    [handleRun, isRunning],
  );
  useHotkeys(hotkeys);

  // Command palette actions
  const commands = useMemo<AppCommand[]>(
    () => [
      {
        id: 'systemone:run',
        label: workspaceMode === 'batch' ? 'Run System One batch' : 'Run System One',
        group: 'System One',
        shortcut: '⌘ ↵',
        run: () => void handleRun(),
      },
      {
        id: 'systemone:toggle-batch',
        label: workspaceMode === 'batch' ? 'Switch to Single mode' : 'Switch to Batch eval mode',
        group: 'System One',
        run: () => setWorkspaceMode((prev) => (prev === 'single' ? 'batch' : 'single')),
      },
      {
        id: 'systemone:api-guide',
        label: 'Open System One API guide',
        group: 'System One',
        run: () => setApiGuideOpen(true),
      },
      {
        id: 'systemone:models',
        label: 'Download System One models',
        group: 'System One',
        run: () => setModelsDrawerOpen(true),
      },
      {
        id: 'systemone:history',
        label: 'Open System One history & compare',
        group: 'System One',
        run: () => setHistoryDrawerOpen(true),
      },
      ...SYSTEM_ONE_PRESETS.map((preset) => ({
        id: `systemone:preset:${preset.id}`,
        label: `Example: ${preset.label}`,
        description: preset.description,
        group: 'System One',
        run: () => applyPreset(preset),
      })),
    ],
    [handleRun, applyPreset, workspaceMode],
  );
  useCommands(commands);

  // Derived result summaries, from the run of the mode on screen.
  const shownResult = resultMode === mode ? result : undefined;
  const shownRequestPayload = requestMode === mode ? lastRequestPayload : null;
  const summary = useMemo(() => summarizeResult(shownResult), [shownResult]);
  const routingSummary = useMemo(() => summarizeRouting(shownResult, policy), [shownResult, policy]);

  const requestFields = useMemo(() => {
    const src = shownRequestPayload ?? structuredPayload;
    return isPlainObject(src.fields) ? (src.fields as Record<string, unknown>) : {};
  }, [shownRequestPayload, structuredPayload]);

  /** The fields or questions of the request in flight: the list shows them while their answers load. */
  const pendingNames = useMemo(() => {
    const src = shownRequestPayload ?? structuredPayload;
    if (isPlainObject(src.fields)) return Object.keys(src.fields);
    return isPlainObject(src.questions) ? Object.keys(src.questions) : [];
  }, [shownRequestPayload, structuredPayload]);

  // A run started in one mode keeps its own wording and stays out of the other mode's list.
  const runMode = activeJob?.mode ?? mode;
  const runModelId = activeJob?.model ?? selectedModelForMode?.id ?? null;
  const runModelName =
    installedModels.find((m) => m.id === runModelId)?.name ?? runModelId ?? selectedModelForMode?.name ?? 'model';
  const engineLoading = live?.processes.some((p) => p.status === 'running' && p.loading.length > 0) ?? false;
  const runPending = isRunning && !batchRunning && !autoDetecting && runMode === mode;
  const shownFailure = runFailure?.mode === mode ? runFailure : null;

  /** The schema and the answers as one list: each draft, then answers and requested names no draft holds. */
  const answerRows = useMemo<AnswerRow[]>(() => {
    const answers = shownResult !== undefined && isPlainObject(shownResult.answers) ? shownResult.answers : null;
    const requested = new Set(pendingNames);
    const pendingRun = runPending && answers === null;
    const failedRun = !runPending && shownFailure?.kind === 'run' && answers === null;
    const warningsOf: Readonly<Record<string, string[]>> = mode === 'decide' ? clefWarnings : fieldWarnings;
    const rows: AnswerRow[] = [];
    const named = new Set<string>();
    const push = (row: Omit<AnswerRow, 'color' | 'pending' | 'failed' | 'answer' | 'spec'>): void => {
      const hasName = row.name !== '' && !row.key.startsWith('draft:');
      const answer = hasName && answers !== null && Object.hasOwn(answers, row.name) ? answers[row.name] : undefined;
      const spec = hasName && isPlainObject(requestFields[row.name]) ? requestFields[row.name] : null;
      rows.push({
        ...row,
        color: fieldAccentColor(rows.length),
        answer,
        spec: spec as Record<string, unknown> | null,
        pending: pendingRun && hasName && requested.has(row.name),
        failed: failedRun && hasName && requested.has(row.name),
      });
    };
    const drafts: ReadonlyArray<FieldDraft | ClefQuestionDraft> = mode === 'decide' ? clefQuestions : fields;
    drafts.forEach((draft, index) => {
      const name = draft.name.trim();
      const key = name === '' || named.has(name) ? `draft:${draft.id}` : name;
      if (name !== '') named.add(name);
      push({
        key,
        name,
        draftIndex: index,
        typeLabel:
          mode === 'decide' ? compactQuestionType(draft as ClefQuestionDraft) : compactTypeSummary(draft as FieldDraft),
        description: draft.instructions.trim(),
        warnings: warningsOf[draft.id] ?? [],
      });
    });
    const extraNames = [
      ...(answers !== null ? Object.keys(answers) : []),
      ...(pendingRun || failedRun ? pendingNames : []),
    ];
    for (const name of extraNames) {
      if (named.has(name)) continue;
      named.add(name);
      const raw = answers?.[name];
      const spec = isPlainObject(requestFields[name]) ? requestFields[name] : null;
      const clefType = isPlainObject(raw) && typeof raw.type === 'string' ? raw.type : null;
      push({
        key: name,
        name,
        draftIndex: null,
        typeLabel:
          clefType === 'noul'
            ? 'yes / no'
            : clefType === 'choice'
              ? 'choice'
              : clefType === 'score'
                ? 'rating'
                : friendlyFieldType(typeof spec?.type === 'string' ? spec.type : undefined),
        description: '',
        warnings: [],
      });
    }
    return rows;
  }, [
    shownResult,
    pendingNames,
    runPending,
    shownFailure?.kind,
    mode,
    clefWarnings,
    fieldWarnings,
    requestFields,
    clefQuestions,
    fields,
  ]);

  const spanEntries = useMemo<HighlightSpanEntry[]>(
    () =>
      answerRows
        .filter((row) => row.answer !== undefined)
        .map((row) => ({
          field: row.key,
          color: row.color,
          confidence:
            isPlainObject(row.answer) && typeof row.answer.confidence === 'number' ? row.answer.confidence : undefined,
          spans: extractAnswerSpans(row.answer),
        })),
    [answerRows],
  );

  const fieldConfidence = useMemo<FieldConfidence[]>(() => {
    const out: FieldConfidence[] = [];
    for (const row of answerRows) {
      if (row.answer === undefined) continue;
      const raw = row.answer;
      const confidence =
        mode === 'decide' && isPlainObject(raw) && typeof raw.type === 'string'
          ? evaluateClefAnswerRoute(raw as unknown as ClefAnswer, policy).confidence
          : isPlainObject(raw) && typeof raw.confidence === 'number'
            ? raw.confidence
            : null;
      if (confidence !== null && Number.isFinite(confidence))
        out.push({ name: row.name, color: row.color, confidence });
    }
    return out;
  }, [answerRows, mode, policy]);

  /** The text of the shown run with its cited spans, while the input still holds that text. */
  const evidence = useMemo<SourceEvidence | null>(() => {
    if (mode !== 'extract' || shownResult === undefined || shownRequestPayload === null) return null;
    const requestText = typeof shownRequestPayload.state === 'string' ? shownRequestPayload.state : '';
    const options = isPlainObject(shownRequestPayload.options) ? shownRequestPayload.options : null;
    if (requestText.trim() === '' || options?.return_state_text !== true || requestText !== stateText) return null;
    const text = typeof shownResult.state_text === 'string' ? shownResult.state_text : requestText;
    return { key: String(resultSeq), text, entries: spanEntries };
  }, [mode, shownResult, shownRequestPayload, stateText, resultSeq, spanEntries]);

  /** What the running run reads, or the shown run while the input still holds what it read. */
  const scanning = isRunning && !batchRunning && runMode === mode;
  const read = useMemo<SourceRead | null>(() => {
    let key: string;
    let payload: Record<string, unknown> | null;
    if (scanning) {
      key = 'scan';
      payload = autoDetecting ? null : lastRequestPayload;
    } else if (
      shownResult !== undefined &&
      shownRequestPayload !== null &&
      sameSource(shownRequestPayload, structuredPayload)
    ) {
      key = String(resultSeq);
      payload = shownRequestPayload;
    } else {
      return null;
    }
    let text = stateText;
    let media: readonly MediaAttachment[] = activeAttachments;
    // A run sent from an edited Request JSON reads that JSON, not the input.
    if (rawJsonDraft !== null && payload !== null) {
      text = payloadText(payload);
      media = restoreHistoryMedia(payload, { allowPdf: mode === 'extract' }).attachments;
    }
    if (text.trim() === '' && media.length === 0) return null;
    return { key, text, media };
  }, [
    scanning,
    autoDetecting,
    lastRequestPayload,
    shownResult,
    shownRequestPayload,
    structuredPayload,
    resultSeq,
    stateText,
    activeAttachments,
    rawJsonDraft,
    mode,
  ]);

  const liveServeProcess = useMemo(
    () => live?.processes.find((p) => p.status === 'running' && p.host !== 'desktop') ?? null,
    [live],
  );
  const liveServePort = liveServeProcess !== null ? liveServeProcess.port : null;
  const apiEndpointUrl =
    liveServePort !== null ? `http://127.0.0.1:${String(liveServePort)}/v1/systemone` : DEFAULT_SYSTEMONE_ENDPOINT;

  const resultJson = useMemo(
    () => (shownResult === undefined ? '' : JSON.stringify(shownResult, null, 2)),
    [shownResult],
  );
  const activeModelSlug = selectedModelForMode?.id ?? (mode === 'decide' ? 'clef-flash' : 'clairic-flash');
  const activeModelPath =
    selectedModelForMode?.path ??
    (mode === 'decide'
      ? '~/.mlx-node/models/clef-flash'
      : '~/.mlx-node/models/clairic-flash-gguf-ud-q6_k/Clairic-Flash-UD-Q6_K.gguf');
  const needRequestSnippets = workspaceMode === 'single' && answerView === 'request';
  const needCodePanel = workspaceMode === 'single' && answerView === 'code';
  const needCurlSnippet = apiGuideOpen || needRequestSnippets || (needCodePanel && codeFormat === 'curl');
  const needTsSnippet = apiGuideOpen || needRequestSnippets || (needCodePanel && codeFormat === 'ts');
  const needPythonSnippet = apiGuideOpen || (needCodePanel && codeFormat === 'python');
  const needSdkSnippet = apiGuideOpen || (needCodePanel && codeFormat === 'sdk');
  const curlSnippet = useMemo(
    () => (needCurlSnippet ? buildCurlCommand(activeModelSlug, structuredPayload, apiEndpointUrl) : ''),
    [needCurlSnippet, activeModelSlug, structuredPayload, apiEndpointUrl],
  );
  const tsSnippet = useMemo(
    () =>
      needTsSnippet
        ? buildTypeScriptSnippet({
            model: activeModelSlug,
            mode,
            payload: structuredPayload,
            policy,
            endpointUrl: apiEndpointUrl,
          })
        : '',
    [needTsSnippet, activeModelSlug, mode, structuredPayload, policy, apiEndpointUrl],
  );
  const pythonSnippet = useMemo(
    () =>
      needPythonSnippet
        ? buildPythonSnippet({
            model: activeModelSlug,
            mode,
            payload: structuredPayload,
            policy,
            endpointUrl: apiEndpointUrl,
          })
        : '',
    [needPythonSnippet, activeModelSlug, mode, structuredPayload, policy, apiEndpointUrl],
  );
  const sdkSnippet = useMemo(
    () =>
      needSdkSnippet
        ? buildNodeSdkSnippet({
            modelPath: activeModelPath,
            mode,
            payload: structuredPayload,
            policy,
          })
        : '',
    [needSdkSnippet, activeModelPath, mode, structuredPayload, policy],
  );

  // Linking a row and its span. Each side scrolls only its own pane.
  const staticMotion = useStaticMotion();
  const frameRef = useRef<HTMLDivElement | null>(null);
  const sourceScrollRef = useRef<HTMLDivElement | null>(null);
  const answerScrollRef = useRef<HTMLDivElement | null>(null);
  const activeKey = hoverKey ?? selectedKey;
  const activeRow = activeKey === null ? undefined : answerRows.find((row) => row.key === activeKey);
  const sourceLink =
    activeRow !== undefined && evidence !== null ? { key: activeRow.key, color: activeRow.color } : null;
  const markOf = (key: string): Element | null =>
    sourceScrollRef.current?.querySelector(`[data-link-to~="${CSS.escape(key)}"]`) ?? null;
  const rowOf = (key: string): Element | null =>
    answerScrollRef.current?.querySelector(`[data-link-from="${CSS.escape(key)}"]`) ?? null;
  const selectRow = (key: string | null): void => {
    setSelectedKey(key);
    if (key !== null) scrollIntoBox(sourceScrollRef.current, markOf(key), staticMotion);
  };
  const hoverSpan = (key: string | null): void => {
    setHoverKey(key);
    if (key !== null) scrollIntoBox(answerScrollRef.current, rowOf(key), staticMotion);
  };
  const selectSpan = (key: string): void => {
    setSelectedKey(key);
    scrollIntoBox(answerScrollRef.current, rowOf(key), staticMotion);
  };

  const noModelsAtAll = stateQuery.data !== undefined && installedModels.length === 0;
  const missingModelForMode = stateQuery.data !== undefined && modelsForMode.length === 0;
  const runnableBatchCount = batchRows.filter((r) => r.stateText.trim() !== '' || r.attachments.length > 0).length;
  const runDisabled =
    selectedModelForMode === undefined || sidecarOffline || (workspaceMode === 'batch' && runnableBatchCount === 0);
  const runTooltip = noModelsAtAll
    ? 'Install a System One model first'
    : sidecarOffline
      ? 'The engine is stopped. Start it on the Engine page.'
      : missingModelForMode
        ? storeText('No {model} model on {device} yet', { model: mode === 'decide' ? 'CLEF' : 'Clairic' })
        : workspaceMode === 'batch' && runnableBatchCount === 0
          ? 'Add at least one case to run batch'
          : 'Run (⌘↵)';

  const optionsMeta = [
    referenceDate.trim() !== '' ? referenceDate.trim() : null,
    includeQuantiles ? 'Uncertainty curve' : null,
    returnStateText ? 'Highlights' : null,
  ]
    .filter((part): part is string => part !== null)
    .join(' · ');

  const decisionImagesWarning =
    mode === 'decide' && !supportsDecisionImages && (decisionImages.length > 0 || rawJsonHasImages) ? (
      <Alert tone="warning" title="Images require Clef-2">
        Switch to Clef-2 or{' '}
        <Button
          type="button"
          variant="secondary"
          size="sm"
          disabled={isRunning}
          onClick={() => {
            setMediaResetKey((n) => n + 1);
            setDecisionImages([]);
            setRawJsonDraft((prev) => (prev === null ? null : stripImagesFromRawJson(prev)));
          }}
        >
          Remove images
        </Button>
      </Alert>
    ) : null;

  const notice =
    stateQuery.error !== undefined ? (
      <NoticeLine
        wrap
        tone="warning"
        text={`Could not reach System One. ${stateQuery.error.message}`}
        action={
          <Button type="button" variant="ghost" size="sm" onClick={stateQuery.reload}>
            Try again
          </Button>
        }
      />
    ) : sidecarOffline && installedModels.length > 0 ? (
      <NoticeLine
        wrap
        tone="neutral"
        text="The engine is stopped. Start it to run."
        action={
          <Link className="link" to="/engine">
            Open Engine
          </Link>
        }
      />
    ) : missingModelForMode ? (
      <NoticeLine
        wrap
        tone="neutral"
        text={
          mode === 'decide'
            ? storeText('No CLEF model on {device} yet. You can still write questions and set thresholds.')
            : storeText('No Clairic model on {device} yet. Install one to run.')
        }
        action={
          <Button type="button" variant="ghost" size="sm" onClick={() => setModelsDrawerOpen(true)}>
            Get models
          </Button>
        }
      />
    ) : null;

  const listEmpty = (mode === 'decide' ? clefQuestions.length : fields.length) === 0;
  const examples =
    listEmpty && stateText.trim() === '' && activeAttachments.length === 0
      ? SYSTEM_ONE_PRESETS.filter((preset) => preset.mode === mode).slice(0, 4)
      : [];
  const decideHasYesNo = clefQuestions.length === 0 || clefQuestions.some((q) => q.type === 'noul');
  const decideHasChoice = clefQuestions.length === 0 || clefQuestions.some((q) => q.type !== 'noul');

  const extractOptions =
    mode === 'extract' ? (
      <Disclosure
        title="Options"
        meta={optionsMeta || undefined}
        defaultOpen={false}
        className={styles.optionsDisclosure}
      >
        <div className={styles.optionsBody}>
          <Input
            label="Reference date"
            placeholder="YYYY-MM-DD"
            description="Anchor date used to resolve relative phrases like 'next Tuesday'."
            value={referenceDate}
            disabled={isRunning}
            onChange={(event) => {
              setRawJsonDraft(null);
              setReferenceDate(event.target.value);
            }}
          />
          <div className={styles.switchRow}>
            <Switch
              label="Include uncertainty curve (P10–P90)"
              checked={includeQuantiles}
              disabled={isRunning}
              onCheckedChange={(checked) => {
                setRawJsonDraft(null);
                setIncludeQuantiles(checked);
              }}
            />
            <Switch
              label="Keep text for highlights"
              checked={returnStateText}
              disabled={isRunning}
              onCheckedChange={(checked) => {
                setRawJsonDraft(null);
                setReturnStateText(checked);
              }}
            />
          </div>
        </div>
      </Disclosure>
    ) : null;

  return (
    <Page busy={stateQuery.refreshing}>
      <PageHeader
        title="System One"
        description={
          mode === 'decide'
            ? 'Score a case with calibrated yes/no, choice and rating answers.'
            : 'Pull typed fields from text, images and PDFs.'
        }
        controls={
          <SegmentedControl
            label="System One mode"
            options={[
              { value: 'extract', label: 'Extract' },
              { value: 'decide', label: 'Decide' },
            ]}
            value={mode}
            onValueChange={(next) => {
              setMode(next as SystemOneMode);
              setRawJsonDraft(null);
              setRawJsonError(null);
            }}
          />
        }
        actions={
          <div className={styles.headerActions}>
            <ModelPicker
              value={pickerDisplayModel?.id ?? null}
              bases={modelBases}
              side="bottom"
              align="end"
              onValueChange={(id) => {
                setSelectedModelId(id);
                const picked = installedModels.find((m) => m.id === id);
                if (picked !== undefined) {
                  setMode(picked.modelType === 'clef' ? 'decide' : 'extract');
                }
                setRawJsonDraft(null);
                setRawJsonError(null);
              }}
              disabled={installedModels.length === 0}
              working={isRunning}
              memory={
                residentModel !== undefined
                  ? {
                      text: `${residentModel.name} loaded`,
                      action: (
                        <Button
                          type="button"
                          variant="ghost"
                          size="sm"
                          loading={unloading}
                          onClick={() => void handleUnload()}
                        >
                          Unload
                        </Button>
                      ),
                    }
                  : undefined
              }
            />

            <SpecsPopover
              open={specsOpen}
              onOpenChange={setSpecsOpen}
              triggerRef={specsTriggerRef}
              mode={mode}
              presets={SYSTEM_ONE_PRESETS}
              savedSpecs={savedSpecs}
              canSaveCurrent={canSaveCurrentSpec}
              onPickPreset={applyPreset}
              onApplySavedSpec={handleApplySavedSpec}
              onSaveCurrent={handleSaveCurrentSpec}
              onDeleteSavedSpec={handleDeleteSavedSpec}
            />

            <Tooltip content="History & compare">
              <Button
                type="button"
                variant="ghost"
                size="sm"
                aria-label={
                  history.length > 0 ? `History & compare, ${String(history.length)} runs` : 'History & compare'
                }
                onClick={() => setHistoryDrawerOpen(true)}
              >
                <History size={14} strokeWidth={1.75} aria-hidden="true" />
                {history.length > 0 ? (
                  <span className={styles.historyCount}>{history.length > 99 ? '99+' : history.length}</span>
                ) : null}
              </Button>
            </Tooltip>

            {isRunning ? (
              <span className={styles.runSlot}>
                <Button
                  type="button"
                  variant="danger"
                  size="sm"
                  loading={cancelling}
                  onClick={() => void handleCancel()}
                >
                  <Square size={12} strokeWidth={2} aria-hidden="true" />
                  {batchRunning ? 'Stop' : 'Cancel'}
                </Button>
              </span>
            ) : (
              <Tooltip content={runTooltip}>
                <span className={styles.runSlot}>
                  <Button
                    type="button"
                    variant="primary"
                    size="sm"
                    disabled={runDisabled}
                    onClick={() => void handleRun()}
                  >
                    <Play size={12} strokeWidth={2} aria-hidden="true" />
                    {workspaceMode === 'batch' && runnableBatchCount > 0 ? `Run ${String(runnableBatchCount)}` : 'Run'}
                  </Button>
                </span>
              </Tooltip>
            )}
          </div>
        }
      />

      <div className={styles.workspaceBar}>
        <SegmentedControl
          label="Workspace mode"
          options={[
            { value: 'single', label: 'Single' },
            { value: 'batch', label: 'Batch' },
          ]}
          value={workspaceMode}
          onValueChange={(next) => setWorkspaceMode(next as WorkspaceMode)}
        />
        <div className={styles.workspaceBarEnd}>
          <Button type="button" variant="ghost" size="sm" onClick={() => setModelsDrawerOpen(true)}>
            <Download size={14} strokeWidth={1.75} aria-hidden="true" />
            Get models
          </Button>
          <Button
            type="button"
            variant="ghost"
            size="sm"
            aria-label={liveServePort !== null ? `API, mlx serve live on port ${String(liveServePort)}` : undefined}
            onClick={() => setApiGuideOpen(true)}
          >
            <Code2 size={14} strokeWidth={1.75} aria-hidden="true" />
            API
            {liveServePort !== null ? (
              <span className={styles.apiLive} aria-hidden="true">
                <LiveDot tone="success" size={6} label="Live" />
                <span className={styles.apiLivePort}>{`:${String(liveServePort)}`}</span>
              </span>
            ) : null}
          </Button>
        </div>
      </div>

      {notice}

      {workspaceMode === 'batch' ? (
        <BatchView
          mode={mode}
          supportsDecisionImages={supportsDecisionImages}
          modelName={selectedModelForMode?.name ?? null}
          fields={fields}
          clefQuestions={clefQuestions}
          fieldWarnings={fieldWarnings}
          clefWarnings={clefWarnings}
          policy={policy}
          onPolicyChange={setPolicy}
          rows={batchRows}
          onRowsChange={(next) => setBatchRows(next, mode)}
          primaryColumn={primaryColumn}
          onPrimaryColumnChange={(col) => setPrimaryColumn(col, mode)}
          running={batchRunning}
          runningRowId={batchRunningRowId}
          canRun={!runDisabled && !isRunning}
          runTooltip={runTooltip}
          onRunAll={handleRunBatchAll}
          onRunRow={handleRunBatchRow}
          onCancel={() => void handleCancel()}
          onLoadSample={handleLoadBatchSample}
          onFieldsChange={(next) => {
            setRawJsonDraft(null);
            setFields(next);
          }}
          onClefQuestionsChange={(next) => {
            setRawJsonDraft(null);
            setClefQuestions(next);
          }}
          onSaveSpec={openSpecsToSave}
        />
      ) : (
        <div ref={frameRef} className={styles.frame} data-notice={notice !== null ? '' : undefined}>
          <div className={styles.frameBody}>
            <div className={styles.frameGrid}>
              <SourcePane
                mode={mode}
                supportsDecisionImages={supportsDecisionImages}
                text={stateText}
                onTextChange={(next) => {
                  setRawJsonDraft(null);
                  setStateText(next);
                }}
                attachments={activeAttachments}
                onAttachmentsChange={(next) => {
                  setRawJsonDraft(null);
                  if (mode === 'extract') setAttachments(next);
                  else setDecisionImages(next);
                }}
                mediaResetKey={mediaResetKey}
                onClear={() => {
                  setMediaResetKey((n) => n + 1);
                  setRawJsonDraft(null);
                  setStateText('');
                  if (mode === 'extract') setAttachments([]);
                  else setDecisionImages([]);
                }}
                disabled={isRunning}
                notice={decisionImagesWarning}
                options={extractOptions}
                evidence={evidence}
                read={read}
                activeField={activeKey}
                onHoverField={hoverSpan}
                onSelectField={selectSpan}
                onClearSelection={() => setSelectedKey(null)}
                examples={examples}
                onPickExample={applyPreset}
                scanning={scanning}
                scrollRef={sourceScrollRef}
              />

              <section className={styles.answerPane} aria-labelledby="system-one-answer-title">
                <header className={styles.paneHead}>
                  <h2 id="system-one-answer-title" className={styles.paneTitle}>
                    {mode === 'decide' ? 'Questions' : 'Fields'}
                  </h2>
                  <SegmentedControl
                    label="Answer view"
                    options={[
                      { value: 'fields', label: mode === 'decide' ? 'Questions' : 'Fields' },
                      { value: 'request', label: 'Request' },
                      { value: 'code', label: 'Code' },
                    ]}
                    value={answerView}
                    onValueChange={(next) => {
                      if (next !== 'request' && rawJsonError === null) setRawJsonDraft(null);
                      setAnswerView(next as AnswerView);
                    }}
                  />
                </header>

                {answerView === 'fields' ? (
                  <PolicyRow
                    mode={mode}
                    policy={policy}
                    onPolicyChange={setPolicy}
                    yesNo={decideHasYesNo}
                    choice={decideHasChoice}
                    counts={shownResult !== undefined ? routingSummary : null}
                  />
                ) : null}

                <div ref={answerScrollRef} className={styles.paneScroll} data-link-clip="">
                  {answerView === 'fields' ? (
                    <AnswerList
                      mode={mode}
                      rows={answerRows}
                      fields={fields}
                      clefQuestions={clefQuestions}
                      fieldWarnings={fieldWarnings}
                      clefWarnings={clefWarnings}
                      onFieldsChange={(next) => {
                        setRawJsonDraft(null);
                        setFields(next);
                      }}
                      onClefQuestionsChange={(next) => {
                        setRawJsonDraft(null);
                        setClefQuestions(next);
                      }}
                      disabled={isRunning}
                      policy={policy}
                      held={runPending && shownResult !== undefined}
                      landKey={String(resultSeq)}
                      activeKey={activeKey}
                      selectedKey={selectedKey}
                      onHoverKey={setHoverKey}
                      onSelectKey={selectRow}
                      focusInvalidNonce={focusInvalidNonce}
                      onAutoDetect={() => void startAutoDetect({ thenRun: false })}
                      canAutoDetect={
                        !isRunning &&
                        !sidecarOffline &&
                        selectedModelForMode?.modelType === 'clairic' &&
                        (stateText.trim() !== '' || attachments.length > 0)
                      }
                      autoDetecting={autoDetecting}
                      onSaveSpec={openSpecsToSave}
                    />
                  ) : answerView === 'request' ? (
                    <div className={styles.jsonStack}>
                      <div className={styles.subToolbar}>
                        <span className={styles.subToolbarHint}>Synced with the list</span>
                        <div className={styles.subToolbarActions}>
                          <CopyButton value={tsSnippet} label="Copy TypeScript" />
                          <CopyButton value={curlSnippet} label="Copy cURL" />
                        </div>
                      </div>
                      {rawJsonError !== null ? (
                        <div className={styles.rawErrorStrip} role="alert">
                          {`Invalid JSON: ${rawJsonError}`}
                        </div>
                      ) : null}
                      <textarea
                        aria-label="Raw JSON request payload"
                        className={styles.rawJsonFill}
                        value={rawJsonValue}
                        disabled={isRunning}
                        spellCheck={false}
                        onChange={(event) => applyRawJson(event.target.value)}
                      />
                    </div>
                  ) : (
                    <div className={styles.jsonStack}>
                      <div className={cn(styles.subToolbar, styles.codeToolbar)}>
                        <SegmentedControl
                          label="Code format"
                          options={[
                            { value: 'json', label: 'Response' },
                            { value: 'ts', label: 'TypeScript' },
                            { value: 'python', label: 'Python' },
                            { value: 'curl', label: 'cURL' },
                            { value: 'sdk', label: 'Node SDK' },
                          ]}
                          value={codeFormat}
                          onValueChange={(next) => setCodeFormat(next as CodeFormat)}
                        />
                        <div className={styles.subToolbarActions}>
                          {codeFormat === 'json' ? (
                            shownResult !== undefined ? (
                              <>
                                <CopyButton value={resultJson} label="Copy JSON" />
                                <Button type="button" variant="secondary" size="sm" onClick={handleDownloadJson}>
                                  <FileDown size={14} strokeWidth={1.75} aria-hidden="true" />
                                  Download
                                </Button>
                              </>
                            ) : null
                          ) : codeFormat === 'ts' ? (
                            <CopyButton value={tsSnippet} label="Copy TypeScript" />
                          ) : codeFormat === 'python' ? (
                            <CopyButton value={pythonSnippet} label="Copy Python" />
                          ) : codeFormat === 'curl' ? (
                            <CopyButton value={curlSnippet} label="Copy cURL" />
                          ) : (
                            <CopyButton value={sdkSnippet} label="Copy SDK" />
                          )}
                        </div>
                      </div>

                      {codeFormat === 'json' ? (
                        shownResult === undefined ? (
                          <div className={styles.emptyCenter}>
                            <EmptyState title="No response yet" description="Run once to see it." />
                          </div>
                        ) : (
                          <CodePanel code={resultJson} label="System One JSON response" language="json" ownText wrap />
                        )
                      ) : codeFormat === 'ts' ? (
                        <CodePanel
                          code={tsSnippet}
                          label="TypeScript threshold routing snippet"
                          language="typescript"
                          ownText
                          wrap
                        />
                      ) : codeFormat === 'python' ? (
                        <CodePanel
                          code={pythonSnippet}
                          label="Python threshold routing snippet"
                          language="python"
                          ownText
                          wrap
                        />
                      ) : codeFormat === 'curl' ? (
                        <CodePanel code={curlSnippet} label="cURL request snippet" language="shell" ownText wrap />
                      ) : (
                        <CodePanel
                          code={sdkSnippet}
                          label="@mlx-node/lm in-process SDK snippet"
                          language="typescript"
                          ownText
                          wrap
                        />
                      )}
                    </div>
                  )}
                </div>
              </section>
            </div>

            <RunStrip
              headRef={runLineRef}
              mode={mode}
              modelId={isRunning ? runModelId : (resultRun?.model ?? selectedModelForMode?.id ?? null)}
              modelName={
                isRunning
                  ? runModelName
                  : (installedModels.find((m) => m.id === resultRun?.model)?.name ??
                    resultRun?.model ??
                    selectedModelForMode?.name ??
                    'No model')
              }
              running={isRunning && !batchRunning}
              runningText={
                engineLoading
                  ? `Loading ${runModelName}…`
                  : autoDetecting
                    ? `Detecting fields with ${runModelName}…`
                    : `Running ${runMode === 'decide' ? 'decision' : 'extraction'} on ${runModelName}…`
              }
              runningOrb={engineLoading ? 'load' : 'think'}
              runningSince={activeJob?.startedAt ?? null}
              failure={shownFailure}
              done={shownResult !== undefined ? { elapsedMs: lastElapsedMs, at: resultRun?.at ?? null } : null}
              routing={shownResult !== undefined ? routingSummary : null}
              tokens={
                shownResult !== undefined
                  ? { input: summary.inputTokens, output: summary.outputTokens, image: summary.imageTokens }
                  : null
              }
              meanConfidence={summary.meanConfidence}
              truncated={summary.truncated}
              fieldConfidence={fieldConfidence}
            />
          </div>
          <SourceLink root={frameRef} link={sourceLink} />
        </div>
      )}

      <SystemOneModelsDrawer
        open={modelsDrawerOpen}
        onOpenChange={setModelsDrawerOpen}
        catalog={catalogQuery}
        host={hostQuery}
        updates={updatesQuery}
        downloads={downloads}
      />

      <HistoryDrawer
        open={historyDrawerOpen}
        onOpenChange={setHistoryDrawerOpen}
        history={history}
        clearing={clearingHistory}
        onClear={() => void handleClearHistory()}
        onRestore={handleRestoreHistory}
      />

      <ApiGuideDrawer
        open={apiGuideOpen}
        onOpenChange={setApiGuideOpen}
        mode={mode}
        modelId={activeModelSlug}
        endpointUrl={apiEndpointUrl}
        liveServePort={liveServePort}
        policy={policy}
        tsSnippet={tsSnippet}
        pythonSnippet={pythonSnippet}
        curlSnippet={curlSnippet}
        sdkSnippet={sdkSnippet}
      />
    </Page>
  );
}
