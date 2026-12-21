import { ArrowUp, Info, ImagePlus, Plus, Sparkles, X } from 'lucide-react';
import {
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  type KeyboardEvent,
  type ReactElement,
  type ReactNode,
} from 'react';

import { IconButton } from '../../components/arc-x/icon-button/icon-button';
import { Tooltip } from '../../components/arc/tooltip/tooltip';
import { fill } from '../../lib/chat-strings';
import { optionalParts, partsProgress, type PartDownloads } from '../../lib/images/downloads';
import { imageModelLicense } from '../../lib/images/families';
import { useImageFile } from '../../lib/images/files';
import { IMAGES } from '../../lib/images/strings';
import type { ImageFailure, ImageJob, ImagesState } from '../../lib/images/types';
import { useKept } from '../system-one/kept-state';
import { AdjustChoice, estimateText, ShapeChoice, SpeedChoice } from './choices';
import {
  dismissRewriterHint,
  EngineNotice,
  FailureNotice,
  LicenseComposerNotice,
  ModelNotice,
  Notice,
  RewriterHintNotice,
  StoppedNotice,
  useRewriterHintDismissed,
} from './composer-notice';
import styles from './composer.module.css';
import {
  addPictures,
  AUTO_SHAPE,
  choicesCell,
  composerRequestCell,
  dismissStopped,
  draftOf,
  draftsCell,
  drawAgain,
  drawWhenReadyCell,
  effectiveRewritePrompt,
  heldCell,
  holdDraft,
  MAX_RUNS,
  patchDraft,
  removePicture,
  sendDraft,
  sendErrorCell,
  stoppedAt,
  stoppedCell,
  stopRun,
  wantedSize,
  type DraftPicture,
  type WordsBack,
} from './draft';
import { markImageLicenseSeen, useImageLicenseSeen } from './license-notice';
import { usePictureDrop } from './use-picture-drop';

const W = IMAGES.composer;

function Thumb({
  url,
  name,
  number,
  onRemove,
}: {
  url: string | null;
  name: string;
  number: number | null;
  onRemove: ReactNode;
}) {
  return (
    <span className={styles.thumb}>
      {url === null ? <span className={styles.thumbWait} /> : <img src={url} alt={name} draggable={false} />}
      {number === null ? null : (
        <span className={styles.number} aria-hidden="true">
          {number}
        </span>
      )}
      {onRemove}
    </span>
  );
}

function SavedThumb({ id, ...rest }: { id: string; name: string; number: number | null; onRemove: ReactNode }) {
  return <Thumb url={useImageFile(id, 'thumb').url} {...rest} />;
}

function GivenThumb({ blob, ...rest }: { blob: Blob; name: string; number: number | null; onRemove: ReactNode }) {
  const [url, setUrl] = useState<string | null>(null);
  useLayoutEffect(() => {
    const made = URL.createObjectURL(blob);
    setUrl(made);
    return () => URL.revokeObjectURL(made);
  }, [blob]);
  return <Thumb url={url} {...rest} />;
}

function RemoveButton({ label, onClick }: { label: string; onClick: () => void }): ReactElement {
  return (
    <button type="button" className={styles.remove} aria-label={label} onClick={onClick}>
      <X size={11} strokeWidth={2} aria-hidden="true" />
    </button>
  );
}

export interface ImageComposerProps {
  state: ImagesState;
  downloads: PartDownloads;
  /** Which box this is: see `NEW_DRAFT` and `runDraft`. */
  draftKey: string;
  /** The saved picture that is open with the box; its thumb is the first one. */
  openId: string | null;
  openSeed: number | null;
  /** The run the view shows: what is written now changes its picture when it is done. */
  follows: ImageJob | null;
  /** The run Stop ends, and the box its words go back to. Null: Stop is not offered here. */
  stops: { job: ImageJob; back: WordsBack } | null;
  /** A failed run of the open picture's family. */
  failure: ImageFailure | null;
  /** A new run: `jobId` draws or waits. */
  onRun: (jobId: string) => void;
  /** Opens the Picture models drawer. */
  onModels?: () => void;
}

/** The prompt box. Words alone make a picture; with a picture in the box they change it. */
export function ImageComposer(props: ImageComposerProps): ReactElement {
  const { state, downloads, draftKey, openId, follows, stops, failure, onRun } = props;
  const [drafts] = useKept(draftsCell);
  const [choices, setChoices] = useKept(choicesCell);
  const [held] = useKept(heldCell);
  const [stopped] = useKept(stoppedCell);
  const [sendError, setSendError] = useKept(sendErrorCell);
  const [drawWhenReady, setDrawWhenReady] = useKept(drawWhenReadyCell);
  const [request, setRequest] = useKept(composerRequestCell);
  const field = useRef<HTMLTextAreaElement>(null);
  const picker = useRef<HTMLInputElement>(null);

  const draft = draftOf(drafts, draftKey);
  const shown = openId !== null && !draft.detached ? openId : null;
  const before = shown !== null || follows !== null ? 1 : 0;
  const count = before + draft.pictures.length;
  const editing = count > 0;
  const task = editing ? 'edit' : 'create';
  const promptRewriterReady = state.models[task].promptRewriterReady === true;
  const rewriteActive = effectiveRewritePrompt(choices, promptRewriterReady);
  const size = wantedSize(choices, editing, rewriteActive);
  const isAutoShape = rewriteActive && (editing ? choices.editShape : choices.shape) === AUTO_SHAPE;
  const estimateSize =
    size ?? (isAutoShape ? { width: choices.large ? 2048 : 1024, height: choices.large ? 2048 : 1024 } : null);
  const hasWords = draft.text.trim() !== '';
  // Changes can also wait for a run of a device that is not connected now.
  const waiting = held.filter((change) => state.jobs.some((job) => job.id === change.afterJobId));
  const runs = state.jobs.length + waiting.length;
  const full = runs >= MAX_RUNS;
  const modelReady = state.models[task].ready;
  const anyModelReady = modelReady || state.models.create.ready || state.models.edit.ready;
  const activeModelName =
    imageModelLicense(state.models[task].name) !== null
      ? state.models[task].name
      : state.models.create.ready
        ? state.models.create.name
        : state.models.edit.name;
  const license = imageModelLicense(activeModelName);
  const licenseSeen = useImageLicenseSeen(license?.url ?? null);
  const rewriterHintDismissed = useRewriterHintDismissed();
  const rewriterParts = optionalParts(state);
  const anyRewriterInstalled =
    state.models.create.promptRewriterReady === true ||
    state.models.edit.promptRewriterReady === true ||
    rewriterParts.some((part) => part.present);
  const rewriterDownloading = rewriterParts.length > 0 && partsProgress(rewriterParts, downloads).active;
  const estimate = estimateText(choices.speed, count, state.timings, estimateSize, rewriteActive);
  const canSend = hasWords && !full && modelReady && (follows !== null || state.engineRunning);
  const canStop = !hasWords && draft.pictures.length === 0 && stops !== null;

  const send = async (): Promise<void> => {
    if (!canSend) return;
    if (follows !== null) {
      holdDraft(draftKey, follows.id);
      if (license !== null) markImageLicenseSeen(license.url);
      return;
    }
    const jobId = await sendDraft(draftKey, shown);
    if (jobId !== null) {
      if (license !== null) markImageLicenseSeen(license.url);
      onRun(jobId);
    }
  };
  const latestSend = useRef(send);
  latestSend.current = send;

  const take = (files: File[]): void => {
    void addPictures(draftKey, files, before);
    field.current?.focus({ preventScroll: true });
  };
  const over = usePictureDrop(true, take);

  useEffect(() => {
    if (drawWhenReady !== draftKey || !canSend) return;
    setDrawWhenReady(null);
    void latestSend.current();
  }, [drawWhenReady, draftKey, canSend, setDrawWhenReady]);

  useEffect(() => {
    if (request === null) return;
    setRequest(null);
    field.current?.focus({ preventScroll: true });
    if (request === 'pick') picker.current?.click();
  }, [request, setRequest]);

  // The field grows with its text up to the height its style allows.
  useLayoutEffect(() => {
    const node = field.current;
    if (node === null) return;
    node.style.height = 'auto';
    node.style.height = `${node.scrollHeight}px`;
  }, [draft.text, count, over]);

  const onKeyDown = (event: KeyboardEvent<HTMLTextAreaElement>): void => {
    const native = event.nativeEvent;
    if (event.key !== 'Enter' || event.shiftKey || native.isComposing || native.keyCode === 229) return;
    event.preventDefault();
    void send();
  };

  const placeholder =
    follows !== null ? W.nextChange : editing ? W.edit : state.jobs.length > 0 ? W.nextPicture : W.create;

  const again = (): void => {
    void drawAgain().then((jobId) => {
      if (jobId !== null) onRun(jobId);
    });
  };

  const here = stoppedAt(stopped, draftKey);
  const showsModelNotice = sendError === null && failure === null && here === null && !modelReady;
  const notice = ((): ReactElement | null => {
    if (sendError !== null) {
      return (
        <Notice
          icon={Info}
          tone="danger"
          text={fill(IMAGES.notice.sendFailed, { message: sendError })}
          onClose={() => setSendError(null)}
        />
      );
    }
    if (failure !== null) return <FailureNotice failure={failure} onRetried={onRun} />;
    if (here !== null) {
      return <StoppedNotice run={here} onAgain={again} onClose={dismissStopped} />;
    }
    if (!modelReady) return <ModelNotice state={state} task={task} downloads={downloads} />;
    if (!state.engineRunning) return <EngineNotice draftKey={draftKey} hasWords={hasWords} />;
    if (full && hasWords) return <Notice icon={Info} text={IMAGES.notice.full} />;
    return null;
  })();

  const removeLabel = (index: number): string =>
    count > 1 ? fill(W.removePicture, { n: index }) : openId !== null && index === 1 ? W.detach : W.removeOnly;
  const thumbOf = (picture: DraftPicture, index: number): ReactElement => {
    const n = before + index + 1;
    const shared = {
      name: fill(W.picture, { n }),
      number: count > 1 ? n : null,
      onRemove: <RemoveButton label={removeLabel(n)} onClick={() => removePicture(draftKey, picture.key)} />,
    };
    return picture.kind === 'saved' ? (
      <SavedThumb key={picture.key} id={picture.imageId} {...shared} />
    ) : (
      <GivenThumb key={picture.key} blob={picture.blob} {...shared} />
    );
  };

  const showsLicenseNotice = !showsModelNotice && anyModelReady && license !== null && !licenseSeen;
  const showsRewriterHint =
    notice === null &&
    !showsLicenseNotice &&
    anyModelReady &&
    rewriterParts.length > 0 &&
    !anyRewriterInstalled &&
    !rewriterDownloading &&
    !rewriterHintDismissed &&
    props.onModels !== undefined;

  return (
    <div className={styles.box} data-over={over ? '' : undefined}>
      {notice}
      {showsLicenseNotice ? (
        <LicenseComposerNotice
          model={activeModelName}
          license={license}
          onDismiss={() => markImageLicenseSeen(license.url)}
        />
      ) : null}
      {showsRewriterHint ? <RewriterHintNotice onModels={props.onModels!} onDismiss={dismissRewriterHint} /> : null}
      <div className={styles.row} data-tall={openId !== null || follows !== null ? '' : undefined}>
        {shown !== null ? (
          <SavedThumb
            id={shown}
            name={W.pictureToChange}
            number={count > 1 ? 1 : null}
            onRemove={<RemoveButton label={removeLabel(1)} onClick={() => patchDraft(draftKey, { detached: true })} />}
          />
        ) : null}
        {draft.pictures.map(thumbOf)}
        <textarea
          ref={field}
          rows={1}
          className={styles.field}
          aria-label={placeholder}
          placeholder={placeholder}
          value={draft.text}
          onChange={(event) => patchDraft(draftKey, { text: event.target.value })}
          onKeyDown={onKeyDown}
        />
        {over ? (
          <span className={styles.drop}>
            <ImagePlus size={16} strokeWidth={1.75} aria-hidden="true" />
            {count === 0 ? W.drop : W.dropMore}
          </span>
        ) : null}
      </div>
      <div className={styles.tools}>
        <IconButton
          label={W.add}
          className={styles.round}
          icon={<Plus size={16} strokeWidth={1.75} />}
          onClick={() => picker.current?.click()}
        />
        <ShapeChoice
          choices={choices}
          onChange={(patch) => setChoices((prev) => ({ ...prev, ...patch }))}
          editing={editing}
          timings={state.timings}
          pictures={count}
          size={estimateSize}
          rewriteActive={rewriteActive}
        />
        <SpeedChoice
          choices={choices}
          onChange={(patch) => setChoices((prev) => ({ ...prev, ...patch }))}
          editing={editing}
          timings={state.timings}
          pictures={count}
          size={estimateSize}
          rewriteActive={rewriteActive}
        />
        {promptRewriterReady ? (
          <Tooltip content={W.rewritePromptNote}>
            <button
              type="button"
              className={styles.rewriteChip}
              aria-pressed={choices.rewritePrompt}
              aria-label={`${W.rewritePrompt}: ${choices.rewritePrompt ? W.rewritePromptOn : W.rewritePromptOff}`}
              onClick={() => setChoices((prev) => ({ ...prev, rewritePrompt: !prev.rewritePrompt }))}
            >
              <Sparkles size={12} strokeWidth={1.75} aria-hidden="true" />
              <span>{W.rewriteShort}</span>
            </button>
          </Tooltip>
        ) : null}
        <AdjustChoice
          choices={choices}
          onChange={(patch) => setChoices((prev) => ({ ...prev, ...patch }))}
          lastSeed={props.openSeed}
          promptRewriterReady={promptRewriterReady}
          onModels={props.onModels}
        />
        <span className={styles.estimate}>
          {estimate === '' || (state.jobs.length > 0 && !hasWords)
            ? ''
            : state.models[task].loaded || state.jobs.length > 0
              ? estimate
              : fill(W.afterLoading, { time: estimate })}
        </span>
        <Tooltip content={canStop ? W.stop : W.send}>
          <button
            type="button"
            className={styles.send}
            aria-label={canStop ? W.stop : W.send}
            aria-disabled={canStop || canSend ? undefined : true}
            onClick={() => {
              if (canStop && stops !== null) void stopRun(stops.job, stops.back);
              else void send();
            }}
          >
            {canStop ? (
              <span className={styles.stopMark} aria-hidden="true" />
            ) : (
              <ArrowUp size={16} strokeWidth={1.75} aria-hidden="true" />
            )}
          </button>
        </Tooltip>
      </div>
      <input
        ref={picker}
        type="file"
        accept="image/*"
        multiple
        hidden
        tabIndex={-1}
        onChange={(event) => {
          const files = [...(event.target.files ?? [])];
          event.target.value = '';
          if (files.length > 0) take(files);
        }}
      />
    </div>
  );
}
