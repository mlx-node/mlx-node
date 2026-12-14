import { Highlighter, Pencil } from 'lucide-react';
import {
  type DragEvent,
  type KeyboardEvent,
  type ReactElement,
  type ReactNode,
  type Ref,
  useId,
  useState,
} from 'react';
import { flushSync } from 'react-dom';

import { MediaDropzone } from '../../components/arc-x/media-dropzone/media-dropzone';
import { type HighlightSpanEntry, SpanHighlighter } from '../../components/arc-x/span-highlighter/span-highlighter';
import { Button } from '../../components/arc/button/button';
import type { MediaAttachment, SystemOneMode, SystemOnePreset } from '../../lib/system-one';
import { MediaSheets, SheetFrame } from './source-sheets';
import styles from './system-one.module.css';

const TEXT_ID = 'system-one-state';

export interface SourceEvidence {
  /** Changes with each new result: a new result opens the evidence again. */
  key: string;
  text: string;
  entries: readonly HighlightSpanEntry[];
}

/** What a run reads: shown while it runs, and after it until the input changes. */
export interface SourceRead {
  /** `scan` while a run reads; the result's sequence after it, so a new result opens the view again. */
  key: string;
  text: string;
  media: readonly MediaAttachment[];
}

export interface SourcePaneProps {
  mode: SystemOneMode;
  supportsDecisionImages: boolean;
  text: string;
  onTextChange: (next: string) => void;
  attachments: readonly MediaAttachment[];
  onAttachmentsChange: (next: MediaAttachment[]) => void;
  onClear: () => void;
  /** Changes when the input is replaced (preset, restore, clear): the dropzone drops file reads still in flight. */
  mediaResetKey: number;
  disabled: boolean;
  /** Above the input: the alert for images on a model that cannot read them. */
  notice: ReactNode;
  /** Below the input: the Extract options. */
  options: ReactNode;
  /** The shown run's text with its cited spans, or null when it has none for this input. */
  evidence: SourceEvidence | null;
  /** What the running or shown run reads, or null when the input is not that run's. */
  read: SourceRead | null;
  activeField: string | null;
  onHoverField: (field: string | null) => void;
  onSelectField: (field: string) => void;
  onClearSelection: () => void;
  /** Examples to offer while the source and the list are empty; empty for none. */
  examples: readonly SystemOnePreset[];
  onPickExample: (preset: SystemOnePreset) => void;
  /** A run of this mode is in flight: a band sweeps each sheet of {@link read}. */
  scanning: boolean;
  scrollRef: Ref<HTMLDivElement>;
}

function focusTextEnd(): void {
  const area = document.getElementById(TEXT_ID);
  if (!(area instanceof HTMLTextAreaElement)) return;
  area.focus();
  const end = area.value.length;
  area.setSelectionRange(end, end);
}

function countOf(n: number, one: string, many: string): string {
  return `${String(n)} ${n === 1 ? one : many}`;
}

/** "the text, 2 images and 1 PDF". */
function describeRead(read: SourceRead): string {
  const parts: string[] = [];
  if (read.text.trim() !== '') parts.push('the text');
  const images = read.media.filter((m) => m.kind === 'image').length;
  const pdfs = read.media.length - images;
  if (images > 0) parts.push(countOf(images, 'image', 'images'));
  if (pdfs > 0) parts.push(countOf(pdfs, 'PDF', 'PDFs'));
  if (parts.length <= 1) return parts[0] ?? '';
  return `${parts.slice(0, -1).join(', ')} and ${parts[parts.length - 1]!}`;
}

/** The left pane: the input to edit, or the sheets a run reads (with the cited spans once its answers are in). */
export function SourcePane(props: SourcePaneProps): ReactElement {
  const titleId = useId();
  const [editingKey, setEditingKey] = useState<string | null>(null);
  const read = props.read;
  const showRead = read !== null && (props.scanning || editingKey !== read.key);
  // With images or PDFs in the run, text with no cited span is shown plainly: its answers came from the files.
  const spans =
    !props.scanning &&
    props.evidence !== null &&
    (read === null || read.media.length === 0 || props.evidence.entries.some((e) => e.spans.length > 0))
      ? props.evidence
      : null;

  const edit = (): void => {
    if (read === null) return;
    const key = read.key;
    flushSync(() => setEditingKey(key));
  };

  const onEvidenceKeyDown = (event: KeyboardEvent<HTMLDivElement>): void => {
    if (event.key === 'Escape') {
      props.onClearSelection();
      return;
    }
    if (props.disabled) return;
    const paste = (event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'v';
    const printable = event.key.length === 1 && !event.metaKey && !event.ctrlKey && !event.altKey;
    if (!paste && !printable) return;
    // Focus moves before the key lands, so the typed or pasted text goes into the input.
    edit();
    focusTextEnd();
  };

  const onEvidenceDragEnter = (event: DragEvent<HTMLDivElement>): void => {
    if (props.disabled || !event.dataTransfer.types.includes('Files')) return;
    edit();
  };

  const decide = props.mode === 'decide';
  const hint = decide
    ? props.supportsDecisionImages
      ? 'Paste text or JSON, or add up to four images.'
      : 'Paste text or JSON that describes the case.'
    : 'Type or paste text, or drop an image or PDF. Both are optional.';

  return (
    <section className={styles.sourcePane} aria-labelledby={titleId}>
      <header className={styles.paneHead}>
        <div className={styles.paneTitleGroup}>
          {showRead ? (
            <h2 id={titleId} className={styles.paneTitle}>
              {decide ? 'Case' : 'Source'}
            </h2>
          ) : (
            <label id={titleId} htmlFor={TEXT_ID} className={styles.paneTitle}>
              {decide ? 'Case' : 'Source'}
            </label>
          )}
          <span className={styles.paneHint}>
            {read === null || !showRead
              ? hint
              : props.scanning
                ? `Reading ${describeRead(read)}.`
                : spans !== null
                  ? 'Select a span or a row to link them.'
                  : `Read ${describeRead(read)}. Type, paste or drop to edit.`}
          </span>
        </div>
        {showRead && !props.scanning ? (
          <Button
            type="button"
            variant="ghost"
            size="sm"
            disabled={props.disabled}
            onClick={() => {
              edit();
              focusTextEnd();
            }}
          >
            <Pencil size={13} strokeWidth={1.75} aria-hidden="true" />
            Edit
          </Button>
        ) : read !== null && !showRead ? (
          <Button type="button" variant="ghost" size="sm" onClick={() => setEditingKey(null)}>
            <Highlighter size={13} strokeWidth={1.75} aria-hidden="true" />
            {props.evidence !== null ? 'Show highlights' : 'Show what was read'}
          </Button>
        ) : null}
      </header>

      <div className={styles.paneBody}>
        <div ref={props.scrollRef} className={styles.paneScroll} data-link-clip="">
          {showRead && read !== null ? (
            <div
              className={styles.evidenceCanvas}
              tabIndex={0}
              aria-label={decide ? 'Case. Type, paste or drop to edit it.' : 'Source. Type, paste or drop to edit it.'}
              aria-busy={props.scanning ? true : undefined}
              onKeyDown={onEvidenceKeyDown}
              onDragEnter={onEvidenceDragEnter}
            >
              {spans !== null ? (
                <SpanHighlighter
                  key={spans.key}
                  text={spans.text}
                  entries={spans.entries}
                  activeField={props.activeField}
                  onHoverField={props.onHoverField}
                  onSelectField={props.onSelectField}
                />
              ) : read.text.trim() !== '' ? (
                <SheetFrame scanning={props.scanning} index={0}>
                  <pre className={styles.textSheet}>{read.text}</pre>
                </SheetFrame>
              ) : null}
              <MediaSheets media={read.media} firstIndex={read.text.trim() !== '' ? 1 : 0} scanning={props.scanning} />
            </div>
          ) : (
            <div className={styles.sourceEdit}>
              {props.notice}
              <MediaDropzone
                className={styles.sourceInput}
                textId={TEXT_ID}
                resetKey={props.mediaResetKey}
                text={props.text}
                onTextChange={props.onTextChange}
                attachments={props.attachments}
                allowMedia={!decide || props.supportsDecisionImages}
                allowPdf={!decide}
                disabled={props.disabled}
                placeholder={
                  props.supportsDecisionImages
                    ? 'Paste text or JSON, or drop an image…'
                    : decide
                      ? 'Paste JSON or plain text that describes the case…'
                      : 'Paste text, or drop or paste an image or PDF here…'
                }
                onChange={props.onAttachmentsChange}
                onClear={props.onClear}
              />
              {props.options}
              {props.examples.length > 0 ? (
                <div className={styles.examples} role="group" aria-labelledby="system-one-examples">
                  <span id="system-one-examples" className={styles.examplesTitle}>
                    Try an example
                  </span>
                  <div className={styles.examplesGrid}>
                    {props.examples.map((preset) => (
                      <button
                        key={preset.id}
                        type="button"
                        className={styles.exampleCard}
                        disabled={props.disabled}
                        onClick={() => props.onPickExample(preset)}
                      >
                        <span className={styles.exampleLabel}>{preset.label}</span>
                        <span className={styles.exampleDesc}>{preset.description}</span>
                      </button>
                    ))}
                  </div>
                </div>
              ) : null}
            </div>
          )}
        </div>
      </div>
    </section>
  );
}
