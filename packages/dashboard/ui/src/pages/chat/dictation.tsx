import { AudioLines, Check, Mic, Settings2, Square, X } from 'lucide-react';
import { useEffect, useLayoutEffect, useRef, useState, type RefObject } from 'react';

import { IconButton } from '../../components/arc-x/icon-button/icon-button';
import { Button } from '../../components/arc/button/button';
import { Popover, PopoverContent, PopoverTrigger } from '../../components/arc/popover/popover';
import SegmentedControl from '../../components/arc/segmented-control/segmented-control';
import { Select } from '../../components/arc/select/select';
import { Switch } from '../../components/arc/switch/switch';
import { Textarea } from '../../components/arc/textarea/textarea';
import { DashboardApiError, getJson, mutate } from '../../lib/api';
import { CHAT, fill } from '../../lib/chat-strings';
import { CLIP_SECONDS, recordClip } from './dictation-audio';
import styles from './dictation.module.css';

const copy = CHAT.voice;
const modes = [
  { value: 'transcribe', label: copy.dictate },
  { value: 'translate', label: copy.translate },
  { value: 'rewrite', label: copy.rewrite },
];
type Task = 'transcribe' | 'translate' | 'rewrite';
type Phase = 'ready' | 'permission' | 'recording' | 'working';
interface Draft {
  value: string;
  start: number;
  end: number;
}
interface Result {
  text: string;
  warnings: string[];
  start: number;
  end: number;
}
interface Props {
  area: RefObject<HTMLTextAreaElement | null>;
  model: string | null;
  value: string;
  read: () => string;
  onChange: (text: string) => void;
}

const names = new Intl.DisplayNames('en', { type: 'language' });
const languages = [
  'en',
  'zh-Hans',
  'zh-Hant',
  'yue',
  'ja',
  'ko',
  'es',
  'fr',
  'de',
  'it',
  'pt',
  'ru',
  'nl',
  'tr',
  'pl',
  'uk',
  'ar',
  'he',
  'hi',
  'th',
  'vi',
  'id',
  'ms',
].map((value) => ({ value, label: names.of(value) ?? value }));

function initialPreferences() {
  const language = navigator.language?.split('-')[0];
  const mainLanguage = language === 'zh' ? 'zh-Hans' : (languages.find((l) => l.value === language)?.value ?? 'en');
  return {
    mainLanguage,
    targetLanguage: mainLanguage === 'en' ? 'es' : 'en',
    asr: '',
    structure: false,
    terms: '',
    rules: { transcribe: '', translate: '', rewrite: '' },
  };
}
type Preferences = ReturnType<typeof initialPreferences>;

/** Freeze the target before focus moves into the popover. A review is never a send. */
export function DictationButton(props: Props) {
  const [draft, setDraft] = useState<Draft | null>(null);
  const [prefs, setPrefs] = useState(initialPreferences);
  const caret = useRef<number | null>(null);
  function open(show: boolean) {
    const area = props.area.current;
    if (!show || !area) return setDraft(null);
    caret.current = null;
    setDraft({ value: props.read(), start: area.selectionStart, end: area.selectionEnd });
  }
  function apply(result: Result) {
    if (!draft || props.read() !== draft.value) return;
    const { start, end, text } = result;
    const prefix = draft.value.slice(0, start);
    const suffix = draft.value.slice(end);
    const space = (a: string, b: string) =>
      /[\p{Script=Latin}\d.!?]$/u.test(a) && /^[\p{Script=Latin}\d]/u.test(b) ? ' ' : '';
    const inserted = prefix + (start === end ? space(prefix, text) : '') + text;
    props.onChange(inserted + (start === end ? space(text, suffix) : '') + suffix);
    caret.current = inserted.length;
    setDraft(null);
  }
  return (
    <Popover open={draft !== null} onOpenChange={open}>
      <PopoverTrigger asChild>
        <IconButton label={copy.label} size="md" icon={<Mic size={17} aria-hidden="true" />} />
      </PopoverTrigger>
      <PopoverContent
        side="top"
        align="end"
        aria-label={copy.label}
        className={styles.panel}
        onCloseAutoFocus={(event) => {
          if (caret.current === null) return;
          event.preventDefault();
          props.area.current?.focus({ preventScroll: true });
          props.area.current?.setSelectionRange(caret.current, caret.current);
          caret.current = null;
        }}
      >
        {draft && (
          <VoicePanel
            draft={draft}
            changed={draft.value !== props.value}
            model={props.model}
            prefs={prefs}
            update={(patch) => setPrefs((prev) => ({ ...prev, ...patch }))}
            close={() => setDraft(null)}
            apply={apply}
          />
        )}
      </PopoverContent>
    </Popover>
  );
}

function VoicePanel({
  draft,
  changed,
  model,
  prefs,
  update,
  close,
  apply,
}: {
  draft: Draft;
  changed: boolean;
  model: string | null;
  prefs: Preferences;
  update: (patch: Partial<Preferences>) => void;
  close: () => void;
  apply: (result: Result) => void;
}) {
  const [task, setTask] = useState<Task>('transcribe');
  const [settings, setSettings] = useState(false);
  const [models, setModels] = useState<string[] | null>(null);
  const [phase, setPhase] = useState<Phase>('ready');
  const [seconds, setSeconds] = useState(0);
  const [instruction, setInstruction] = useState('');
  const [result, setResult] = useState<Result | null>(null);
  const [error, setError] = useState('');
  const operation = useRef<AbortController | null>(null);
  const finish = useRef<(() => void) | null>(null);
  const hasSelection = draft.start !== draft.end;
  const source = hasSelection ? draft.value.slice(draft.start, draft.end) : draft.value;
  const asr = models?.includes(prefs.asr) ? prefs.asr : models?.[0];
  const busy = phase !== 'ready';

  useLayoutEffect(() => () => operation.current?.abort(), []);
  useEffect(() => {
    const controller = new AbortController();
    void getJson<{ models: string[] }>('/dictation/models', { signal: controller.signal }).then(
      (data) => {
        if (!controller.signal.aborted) setModels(data.models);
      },
      () => {
        if (!controller.signal.aborted) setError(copy.noEngine);
      },
    );
    return () => controller.abort();
  }, []);
  useEffect(() => {
    if (phase !== 'recording') return;
    const start = Date.now();
    const timer = setInterval(() => setSeconds(Math.floor((Date.now() - start) / 1000)), 500);
    return () => clearInterval(timer);
  }, [phase]);

  async function run(record: boolean) {
    if (operation.current || changed) return;
    const controller = new AbortController();
    const { signal } = controller;
    operation.current = controller;
    setError('');
    let capturing = record;
    try {
      let wav: string | undefined;
      if (record) {
        setPhase('permission');
        wav = await recordClip(signal, (stop) => {
          finish.current = stop;
          setSeconds(0);
          setPhase('recording');
        });
        signal.throwIfAborted();
        capturing = false;
      }
      setPhase('working');
      const response = await mutate<{ text: string; warnings: string[] }>(
        'POST',
        '/dictation',
        {
          task,
          model,
          asr,
          wav,
          text: record ? undefined : task === 'rewrite' ? instruction : source,
          selection: task === 'rewrite' ? source : undefined,
          targetLanguage: prefs.targetLanguage,
          mainLanguage: prefs.mainLanguage,
          structure: prefs.structure,
          terms: prefs.terms,
          rules: prefs.rules[task],
        },
        { signal, timeoutMs: 300_000, keepsCache: true },
      );
      signal.throwIfAborted();
      const full = !hasSelection && (!record || task === 'rewrite');
      setResult({ ...response, start: full ? 0 : draft.start, end: full ? draft.value.length : draft.end });
    } catch (err) {
      if (!signal.aborted)
        setError(capturing ? copy.micError : err instanceof DashboardApiError ? err.message : copy.failure);
    } finally {
      finish.current = null;
      operation.current = null;
      if (!signal.aborted) setPhase('ready');
    }
  }

  const current = modes.find((m) => m.value === task)!;
  const label = task === 'transcribe' ? copy.clean : current.label;
  const canType = !!model && (task === 'rewrite' ? !!instruction.trim() : !!source.trim());
  return (
    <>
      <div className={styles.row}>
        <strong className={styles.heading}>
          <AudioLines size={17} aria-hidden="true" />
          {settings ? copy.settings : copy.label}
        </strong>
        {!busy && !result && !settings && (
          <IconButton label={copy.settings} icon={<Settings2 size={16} />} onClick={() => setSettings(true)} />
        )}
        <IconButton label={copy.close} icon={<X size={16} />} onClick={close} />
      </div>
      {settings ? (
        <>
          <Select
            label={copy.mainLanguage}
            value={prefs.mainLanguage}
            options={languages}
            onValueChange={(mainLanguage) => update({ mainLanguage })}
          />
          <Textarea
            label={copy.terms}
            placeholder={copy.termHint}
            rows={2}
            maxLength={4000}
            value={prefs.terms}
            onChange={(event) => update({ terms: event.target.value })}
          />
          <Textarea
            label={fill(copy.prompt, { task: current.label })}
            placeholder={copy.promptHint}
            rows={3}
            maxLength={8000}
            value={prefs.rules[task]}
            onChange={(event) => update({ rules: { ...prefs.rules, [task]: event.target.value } })}
          />
          {task === 'transcribe' && (
            <div className={styles.row}>
              <span>{copy.structure}</span>
              <Switch
                label={copy.structure}
                checked={prefs.structure}
                onCheckedChange={(structure) => update({ structure })}
              />
            </div>
          )}
          <Button type="button" size="sm" onClick={() => setSettings(false)}>
            {copy.done}
          </Button>
        </>
      ) : result ? (
        <>
          <Textarea
            label={copy.result}
            rows={5}
            value={result.text}
            onChange={(event) => setResult({ ...result, text: event.target.value })}
          />
          {result.warnings.map((warning) => (
            <span key={warning} role="status" className={styles.note}>
              {warning}
            </span>
          ))}
          <div className={styles.actions}>
            <Button type="button" size="sm" variant="ghost" onClick={() => setResult(null)}>
              {copy.back}
            </Button>
            <Button type="button" size="sm" disabled={changed || !result.text.trim()} onClick={() => apply(result)}>
              <Check size={14} />
              {result.start === result.end ? copy.insert : hasSelection ? copy.replace : copy.replaceDraft}
            </Button>
          </div>
        </>
      ) : busy ? (
        <>
          <div role="status" className={styles.status}>
            {phase === 'recording' ? (
              <>
                <span className={styles.dot} />
                {copy.recording} · {clock(seconds)} / {clock(CLIP_SECONDS)}
              </>
            ) : phase === 'permission' ? (
              copy.permission
            ) : (
              copy.working
            )}
          </div>
          <div className={styles.actions}>
            <Button type="button" size="sm" variant="ghost" onClick={close}>
              {copy.cancel}
            </Button>
            {phase === 'recording' && (
              <Button type="button" size="sm" onClick={() => finish.current?.()}>
                <Square size={12} fill="currentColor" />
                {copy.finish}
              </Button>
            )}
          </div>
        </>
      ) : (
        <>
          {model && (
            <SegmentedControl
              label={copy.task}
              options={modes}
              value={task}
              onValueChange={(value) => {
                setTask(value as Task);
                setError('');
              }}
            />
          )}
          {source.trim() && (
            <div className={styles.excerpt}>
              <span>{hasSelection ? copy.source : copy.draft}</span>
              <span>{source}</span>
            </div>
          )}
          {task === 'translate' && (
            <Select
              label={copy.language}
              options={languages}
              value={prefs.targetLanguage}
              onValueChange={(targetLanguage) => update({ targetLanguage })}
            />
          )}
          {task === 'rewrite' && (
            <Textarea
              label={copy.instruction}
              value={instruction}
              rows={2}
              placeholder={source ? copy.instructionHint : copy.generateHint}
              onChange={(event) => setInstruction(event.target.value)}
            />
          )}
          {models && models.length > 1 && (
            <Select
              label={copy.model}
              options={models.map((value) => ({ value, label: value }))}
              value={asr}
              onValueChange={(asr) => update({ asr })}
            />
          )}
          {!model && <span className={styles.note}>{copy.speechOnly}</span>}
          {models?.length === 0 && <span className={styles.note}>{copy.missing}</span>}
          <div className={styles.actions}>
            {asr && (
              <Button
                type="button"
                size="sm"
                variant={canType ? 'secondary' : 'primary'}
                disabled={changed}
                onClick={() => void run(true)}
              >
                <Mic size={15} />
                {copy.record}
              </Button>
            )}
            {canType && (
              <Button type="button" size="sm" disabled={changed} onClick={() => void run(false)}>
                {label}
              </Button>
            )}
          </div>
          <span className={styles.note}>{models === null && !error ? copy.loading : copy.local}</span>
        </>
      )}
      {(changed || error) && (
        <span role="alert" className={styles.error}>
          {changed ? copy.changed : error}
        </span>
      )}
    </>
  );
}

function clock(seconds: number) {
  return Math.floor(seconds / 60) + ':' + String(seconds % 60).padStart(2, '0');
}
