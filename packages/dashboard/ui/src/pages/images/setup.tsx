import { Check } from 'lucide-react';
import { useState, type ReactElement } from 'react';

import { Button } from '../../components/arc/button/button';
import { fill } from '../../lib/chat-strings';
import { storeText } from '../../lib/gmail-view';
import {
  partsByModel,
  partsProgress,
  pausePartDownloads,
  requiredParts,
  sizeOf,
  startPartDownloads,
  type PartDownloads,
} from '../../lib/images/downloads';
import { imageModelLicense, modelTitle } from '../../lib/images/families';
import { IMAGES } from '../../lib/images/strings';
import type { ImagesState, ImageTask } from '../../lib/images/types';
import { useCrumbs } from '../../shell/crumbs';
import { kept, useKept } from '../system-one/kept-state';
import { Coast } from './art';
import { bytesText } from './bytes';
import { LicenseNotice, markImageLicenseSeen } from './license-notice';
import { PartsBar } from './parts-bar';
import styles from './setup.module.css';

const W = IMAGES.setup;
const TASKS: readonly ImageTask[] = ['create', 'edit'];

const wantedCell = kept<Readonly<Record<ImageTask, boolean>>>({ create: true, edit: true });

function Option({
  title,
  note,
  size,
  checked,
  onChange,
}: {
  title: string;
  note: string;
  size: string;
  checked: boolean;
  onChange: (checked: boolean) => void;
}): ReactElement {
  return (
    <label className={styles.option}>
      <input
        type="checkbox"
        className={styles.input}
        checked={checked}
        onChange={(event) => onChange(event.target.checked)}
      />
      <span className={styles.mark} aria-hidden="true">
        <Check size={12} strokeWidth={2.5} />
      </span>
      <span className={styles.optionText}>
        <span className={styles.optionTitle}>{title}</span>
        <span className={styles.optionNote}>{note}</span>
      </span>
      <span className={styles.size}>{size}</span>
    </label>
  );
}

/** The first visit, with no picture model here: what to download, then its progress. */
export function Setup({ state, downloads }: { state: ImagesState; downloads: PartDownloads }): ReactElement {
  useCrumbs([{ label: IMAGES.title }]);
  const [wanted, setWanted] = useKept(wantedCell);
  const [starting, setStarting] = useState(false);
  const unified = state.models.create.name === state.models.edit.name;
  const required = requiredParts(state);
  const running = TASKS.filter((task) =>
    partsByModel(state, [task])[0]!.parts.some((part) => downloads.parts.get(part.slug)?.active === true),
  );
  const started = running.length > 0 || downloads.paused || downloads.error !== null;
  // After a reload the ticks are gone, and a model's own parts tell what was asked for.
  const asked = TASKS.filter((task) =>
    required.some(
      (part) => part.tasks.length === 1 && part.tasks[0] === task && (part.present || downloads.parts.has(part.slug)),
    ),
  );
  const chosen = unified
    ? TASKS
    : started && !starting && asked.length > 0
      ? asked
      : TASKS.filter((task) => wanted[task]);
  const groups = unified ? [{ task: 'create' as ImageTask, parts: required }] : partsByModel(state, chosen);
  const missing = groups.map(({ parts }) => parts.filter((part) => !part.present));
  const total = missing.reduce((sum, parts) => sum + sizeOf(parts), 0);
  const both = partsByModel(state, TASKS);
  const addsToCreate = sizeOf(both[1]!.parts.filter((part) => !part.present));
  const alone = (task: ImageTask): number =>
    sizeOf(required.filter((part) => part.tasks.includes(task) && !part.present));
  const shared = sizeOf(required.filter((part) => part.tasks.length > 1));
  const licenses = [
    ...new Map(
      (unified ? [state.models.create.name] : TASKS.map((task) => state.models[task].name))
        .map((name) => imageModelLicense(name))
        .filter((item): item is NonNullable<typeof item> => item !== null)
        .map((item) => [item.url, item] as const),
    ).values(),
  ];

  const start = (): void => {
    for (const license of licenses) markImageLicenseSeen(license.url);
    setStarting(true);
    void startPartDownloads(missing.flatMap((parts) => parts.map((part) => part.slug))).finally(() =>
      setStarting(false),
    );
  };

  return (
    <div className={styles.root}>
      <div className={styles.column}>
        <div className={styles.hero} aria-hidden="true">
          <Coast time="day" />
          <span className={styles.heroBefore}>
            <Coast time="night" />
          </span>
          <span className={styles.heroLine} />
        </div>
        <div className={styles.head}>
          <h1 className={styles.title}>{storeText(W.title)}</h1>
          <p className={styles.text}>{storeText(W.text)}</p>
        </div>
        {started ? (
          <div className={styles.part}>
            <div className={styles.bars}>
              {groups.map(({ task, parts }, index) => {
                const progress = partsProgress(parts, downloads);
                const before = groups
                  .slice(0, index)
                  .some((group) => partsProgress(group.parts, downloads).missing.length > 0);
                const note =
                  progress.missing.length === 0
                    ? W.ready
                    : progress.received === 0 && (before || downloads.paused)
                      ? W.next
                      : fill(W.progress, {
                          done: bytesText(progress.received, progress.total),
                          total: bytesText(progress.total),
                        });
                return (
                  <PartsBar
                    key={unified ? 'unified' : task}
                    title={unified ? W.bothBar : task === 'create' ? W.createBar : W.editBar}
                    note={note}
                    value={progress.received}
                    total={progress.total}
                  />
                );
              })}
            </div>
            <div className={styles.actions}>
              {running.length > 0 ? (
                <Button type="button" variant="secondary" size="md" onClick={() => void pausePartDownloads()}>
                  {IMAGES.notice.pause}
                </Button>
              ) : (
                <Button type="button" size="md" disabled={starting} onClick={start}>
                  {downloads.error === null ? IMAGES.notice.resume : IMAGES.notice.again}
                </Button>
              )}
              <p className={styles.note} role="status">
                {running.length > 0
                  ? W.leave
                  : downloads.error !== null
                    ? fill(IMAGES.notice.downloadFailed, { message: downloads.error })
                    : W.pausedNote}
              </p>
            </div>
            {licenses.map((license) => (
              <LicenseNotice key={license.url} license={license} variant="compact" />
            ))}
          </div>
        ) : (
          <div className={styles.part}>
            <div className={styles.options} role="group" aria-label={W.choose}>
              {unified ? (
                <div className={styles.option} style={{ cursor: 'default' }}>
                  <span className={styles.optionText}>
                    <span className={styles.optionTitle}>{W.both}</span>
                    <span className={styles.optionNote}>{modelTitle(state.models.create.name)}</span>
                  </span>
                  <span className={styles.size}>{bytesText(total)}</span>
                </div>
              ) : (
                <>
                  <Option
                    title={W.create}
                    note={modelTitle(state.models.create.name)}
                    size={bytesText(alone('create'))}
                    checked={wanted.create}
                    onChange={(create) => setWanted((prev) => ({ ...prev, create }))}
                  />
                  <Option
                    title={W.edit}
                    note={fill(W.shares, { model: modelTitle(state.models.edit.name), size: bytesText(shared) })}
                    size={wanted.create ? fill(W.adds, { size: bytesText(addsToCreate) }) : bytesText(alone('edit'))}
                    checked={wanted.edit}
                    onChange={(edit) => setWanted((prev) => ({ ...prev, edit }))}
                  />
                </>
              )}
            </div>
            {licenses.map((license) => (
              <LicenseNotice key={license.url} license={license} variant="panel" />
            ))}
            <div className={styles.actions}>
              <Button type="button" size="lg" disabled={chosen.length === 0 || starting} onClick={start}>
                {fill(W.download, { size: bytesText(total) })}
              </Button>
              <p className={styles.note}>{storeText(W.memory, { gb: state.memoryGb })}</p>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
