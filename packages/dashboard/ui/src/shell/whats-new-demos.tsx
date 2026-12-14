// The newest version's demos. Older versions' demos live on the website (website/src/portato/past-demos.tsx), built
// from the parts this file exports.
import { Play, Plus, Sparkles, Square, X } from 'lucide-react';
import { AnimatePresence, motion } from 'motion/react';
import { type CSSProperties, type ReactElement, type ReactNode, useRef } from 'react';

import { LiveLabel } from '../components/arc-x/live-label/live-label';
import { ModelPicker } from '../components/arc-x/model-picker/model-picker';
import { MorphLoader } from '../components/arc-x/morph-loader/morph-loader';
import { motionX } from '../components/arc-x/motion/motion';
import { useStaticMotion } from '../components/arc-x/motion/use-static-motion';
import { SourceLink } from '../components/arc-x/source-link/source-link';
import type { HighlightSpanEntry } from '../components/arc-x/span-highlighter/span-highlighter';
import { Button } from '../components/arc/button/button';
import dialogStyles from '../components/arc/dialog/dialog.module.css';
import { Input } from '../components/arc/input/input';
import { motionTokens } from '../components/arc/motion-tokens';
import SegmentedControl from '../components/arc/segmented-control/segmented-control';
import { Tabs, TabsContent, TabsList, TabsTrigger } from '../components/arc/tabs/tabs';
import type { DemoKey } from '../lib/changelog';
import { fill } from '../lib/chat-strings';
import { SKILLS } from '../lib/skills-strings';
import type { PlannedSkill, SkillListItem } from '../lib/skills-types';
import {
  type ClefAnswer,
  DEFAULT_DECISION_POLICY,
  type MediaAttachment,
  fieldAccentColor,
  type SystemOneMode,
} from '../lib/system-one';
import type { TranscriptEntry } from '../lib/types';
import { WHATS_NEW } from '../lib/whats-new-strings';
import { PlanSummary, PlannedSkillCard } from '../pages/settings/install-skill-dialog';
import settingsStyles from '../pages/settings/settings.module.css';
import { SkillRow } from '../pages/settings/skills-section';
import skillStyles from '../pages/settings/skills.module.css';
import { AnswerList, type AnswerRow } from '../pages/system-one/answer-pane';
import { systemOneModelBases } from '../pages/system-one/model-options';
import { SourcePane } from '../pages/system-one/source-pane';
import s1Styles from '../pages/system-one/system-one.module.css';
import { PageSection } from './page';
import styles from './whats-new-demos.module.css';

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

/**
 * ms: Install skill is pressed and the dialog opens, the repository is typed and checked, the review lists its skills
 * and scrolls to them, Install is pressed, and the dialog closes on the longer list.
 */
const SKILLS_AT = {
  press: 500,
  open: 660,
  type: 1000,
  typed: 1800,
  check: 2050,
  checking: 2210,
  review: 2900,
  scroll: 3450,
  scrolled: 3950,
  install: 4500,
  close: 4700,
} as const;

function skillItem(name: string, description: string): SkillListItem {
  return {
    name,
    description,
    scope: 'user',
    origin: 'github',
    path: `${DEMO.skillsTarget}/${name}`,
    managed: true,
    canRemove: true,
    modifiedLocally: false,
    userInvocable: true,
    disabled: false,
  };
}

const SKILL_HAVE = skillItem(DEMO.skillHave.name, DEMO.skillHave.description);

const PLANNED: readonly PlannedSkill[] = DEMO.skillsNew.map((skill) => {
  const files = skill.files.map(([path, bytes, isScript]) => ({ path, bytes, isScript }));
  return {
    name: skill.name,
    description: skill.description,
    userInvocable: true,
    files,
    totalBytes: files.reduce((sum, file) => sum + file.bytes, 0),
    hasScripts: files.some((file) => file.isScript),
    relDir: skill.name,
    conflict: false,
    conflictManaged: false,
  };
});

/** After the install: every skill by name, as the list sorts them. */
const SKILLS_AFTER: readonly SkillListItem[] = [
  SKILL_HAVE,
  ...DEMO.skillsNew.map((skill) => skillItem(skill.name, skill.description)),
].sort((a, b) => a.name.localeCompare(b.name));

const PLAN = { sourceLabel: DEMO.skillsRepo, resolvedSha: DEMO.skillsSha, targetDir: DEMO.skillsTarget };

/** The dialog fades in over its scrim and rises into place, as Arc's dialog does. */
const DIALOG_LAYER = { hidden: { opacity: 0 }, shown: { opacity: 1 } } as const;
const DIALOG = { hidden: { y: 8, scale: 0.96 }, shown: { y: 0, scale: 1 } } as const;

function DemoSkillRow({ skill }: { skill: SkillListItem }): ReactElement {
  return (
    <SkillRow
      skill={skill}
      managedKey={skill.name}
      scope="user"
      project={null}
      updating={false}
      forceConfirmOpen={false}
      needsForceConfirm={false}
      onOpenDetails={NOOP}
      onDirectUpdate={NOOP}
      onForceConfirmOpenChange={NOOP}
      onForceUpdate={() => new Promise(() => {})}
      onForceUpdateDone={NOOP}
      onRemoved={NOOP}
    />
  );
}

/** Settings › Coding › Skills: a repository's skills are checked, reviewed and installed. */
function WorkSkills({ time }: { time: number }): ReactElement {
  const still = useStaticMotion();
  const open = time >= SKILLS_AT.open && time < SKILLS_AT.close;
  const installed = time >= SKILLS_AT.close;
  const review = time >= SKILLS_AT.review;
  const planning = time >= SKILLS_AT.checking && !review;
  const typed = DEMO.skillsRepo.slice(
    0,
    Math.ceil(part(time, SKILLS_AT.type, SKILLS_AT.typed) * DEMO.skillsRepo.length),
  );
  const shown = installed ? SKILLS_AFTER : [SKILL_HAVE];
  const installLabel = fill(SKILLS.install.installMany, { n: PLANNED.length });

  return (
    <div className={styles.fit}>
      <div className={`${styles.stretch} ${styles.window} ${styles.skills}`} inert>
        <div className={styles.skillsPage}>
          <PageSection
            title={SKILLS.section.title}
            actions={
              <Press down={pressedAt(time, SKILLS_AT.press)}>
                <Button type="button" variant="primary" size="sm">
                  <Plus size={14} strokeWidth={1.75} aria-hidden="true" />
                  {SKILLS.section.install}
                </Button>
              </Press>
            }
          >
            <div className={settingsStyles.group}>
              <ul className={`${skillStyles.list} ${styles.skillsList}`}>
                <AnimatePresence initial={false}>
                  {shown.map((skill) => (
                    <motion.div
                      key={skill.name}
                      className={styles.skillsRow}
                      initial={{ height: 0, opacity: 0 }}
                      animate={{ height: 'auto', opacity: 1 }}
                      transition={still ? INSTANT : motionX.spring.expand}
                    >
                      <DemoSkillRow skill={skill} />
                    </motion.div>
                  ))}
                </AnimatePresence>
              </ul>
            </div>
          </PageSection>
        </div>

        {/* A frame that starts with the dialog open (a still) draws it open, with no entrance. */}
        <AnimatePresence initial={false}>
          {open ? (
            <motion.div
              key="dialog"
              className={styles.skillsLayer}
              variants={DIALOG_LAYER}
              initial="hidden"
              animate="shown"
              exit="hidden"
              transition={still ? INSTANT : { duration: motionTokens.duration.fast }}
            >
              <motion.div
                className={styles.skillsDialog}
                variants={DIALOG}
                transition={still ? INSTANT : motionTokens.spring.smooth}
              >
                <div className={dialogStyles.header}>
                  <p className={dialogStyles.title}>{review ? SKILLS.install.titleStep2 : SKILLS.install.titleStep1}</p>
                  <span className={dialogStyles.close}>
                    <X size={16} strokeWidth={1.75} aria-hidden="true" />
                  </span>
                </div>
                <div className={styles.skillsScroll}>
                  <div
                    className={`${dialogStyles.body} ${styles.skillsBody}`}
                    style={
                      {
                        '--scroll': review
                          ? part(time, SKILLS_AT.scroll, SKILLS_AT.scrolled)
                          : part(time, SKILLS_AT.checking, SKILLS_AT.checking + 240),
                      } as CSSProperties
                    }
                  >
                    {review ? (
                      <div className={skillStyles.dialogBody}>
                        <PlanSummary plan={PLAN} />
                        <p className={skillStyles.drawerNote}>{SKILLS.install.scriptsPreviewNote}</p>
                        <div className={skillStyles.selectBar}>
                          <span className={skillStyles.metaText}>
                            {fill(SKILLS.install.selectedCount, { selected: PLANNED.length, total: PLANNED.length })}
                          </span>
                          <Button type="button" variant="ghost" size="sm">
                            {SKILLS.install.clearSelection}
                          </Button>
                        </div>
                        <div className={skillStyles.previewList}>
                          {PLANNED.map((skill) => (
                            <PlannedSkillCard key={skill.name} skill={skill} checked disabled={false} onToggle={NOOP} />
                          ))}
                        </div>
                        <div className={skillStyles.dialogFooter}>
                          <Button type="button" variant="ghost">
                            {SKILLS.install.back}
                          </Button>
                          <div className={skillStyles.footerEnd}>
                            <Press down={pressedAt(time, SKILLS_AT.install)}>
                              <Button type="button" variant="primary">
                                {installLabel}
                              </Button>
                            </Press>
                          </div>
                        </div>
                      </div>
                    ) : (
                      <div className={skillStyles.dialogBody}>
                        <Tabs value="git">
                          <TabsList aria-label={SKILLS.install.tabsLabel}>
                            <TabsTrigger value="git">{SKILLS.install.tabs.git}</TabsTrigger>
                            <TabsTrigger value="local">{SKILLS.install.tabs.local}</TabsTrigger>
                            <TabsTrigger value="marketplace">{SKILLS.install.tabs.marketplace}</TabsTrigger>
                          </TabsList>
                          <TabsContent value="git">
                            <div className={skillStyles.tabPanel}>
                              <Input
                                label={SKILLS.install.gitLabel}
                                placeholder={SKILLS.install.gitPlaceholder}
                                value={typed}
                                disabled={planning}
                                readOnly
                              />
                              <div className={skillStyles.dialogFooter}>
                                <div className={skillStyles.footerEnd}>
                                  <Press down={pressedAt(time, SKILLS_AT.check)}>
                                    <Button type="button" variant="primary" disabled={planning || typed === ''}>
                                      {SKILLS.install.inspectSource}
                                    </Button>
                                  </Press>
                                </div>
                              </div>
                            </div>
                          </TabsContent>
                        </Tabs>
                        {planning ? (
                          <div className={skillStyles.planningBar} role="status">
                            <span className={skillStyles.planningStatus}>
                              <MorphLoader status="loading" size={16} />
                              <LiveLabel active>{SKILLS.install.checkingLabel}</LiveLabel>
                            </span>
                            <Button type="button" variant="ghost" size="sm">
                              {SKILLS.install.cancelCheck}
                            </Button>
                          </div>
                        ) : null}
                      </div>
                    )}
                  </div>
                </div>
              </motion.div>
            </motion.div>
          ) : null}
        </AnimatePresence>
      </div>
    </div>
  );
}

/** The span of `from` in `text`, as a run cites it. */
function spanOf(text: string, from: string): [number, number] {
  const at = text.indexOf(from);
  return [at, at + from.length];
}

/** ms: the run reads the invoice, its answers land with their spans, and a row is picked and linked to its words. */
const SOURCE_AT = {
  land: 2500,
  hover: 3500,
  select: 3700,
} as const;

const INVOICE_ROWS = DEMO.invoiceFields.map((field, index) => ({
  key: field.name,
  name: field.name,
  color: fieldAccentColor(index),
  typeLabel: field.type,
  answer: {
    value: field.value,
    confidence: field.confidence,
    span: spanOf(DEMO.invoiceText, field.from),
    ...('unit' in field ? { unit: field.unit } : {}),
  },
}));

const SELECTED = INVOICE_ROWS[1]!;

const INVOICE_SPANS: readonly HighlightSpanEntry[] = INVOICE_ROWS.map((row) => ({
  field: row.key,
  color: row.color,
  confidence: row.answer.confidence,
  spans: [row.answer.span],
}));

function answerRows(
  rows: ReadonlyArray<{ key: string; name: string; color: string; typeLabel: string; answer: unknown }>,
  landed: boolean,
  description: (index: number) => string,
): AnswerRow[] {
  return rows.map((row, index) => ({
    key: row.key,
    name: row.name,
    draftIndex: null,
    color: row.color,
    typeLabel: row.typeLabel,
    description: description(index),
    warnings: [],
    answer: landed ? row.answer : undefined,
    pending: !landed,
    failed: false,
    spec: null,
  }));
}

/** The list of fields or questions as System One's right pane holds it. */
function DemoAnswers(props: {
  mode: SystemOneMode;
  rows: readonly AnswerRow[];
  landKey: string;
  active: string | null;
  selected: string | null;
}): ReactElement {
  return (
    <section className={`${s1Styles.answerPane} ${styles.s1Answers}`}>
      <header className={s1Styles.paneHead}>
        <h2 className={s1Styles.paneTitle}>{props.mode === 'decide' ? 'Questions' : 'Fields'}</h2>
      </header>
      <div className={s1Styles.paneScroll} data-link-clip="">
        <AnswerList
          mode={props.mode}
          rows={props.rows}
          fields={[]}
          clefQuestions={[]}
          fieldWarnings={{}}
          clefWarnings={{}}
          onFieldsChange={NOOP}
          onClefQuestionsChange={NOOP}
          disabled={false}
          policy={DEFAULT_DECISION_POLICY}
          held={false}
          landKey={props.landKey}
          activeKey={props.active}
          selectedKey={props.selected}
          onHoverKey={NOOP}
          onSelectKey={NOOP}
          focusInvalidNonce={0}
          onAutoDetect={NOOP}
          canAutoDetect={false}
          autoDetecting={false}
          onSaveSpec={NOOP}
        />
      </div>
    </section>
  );
}

/** System One reads an invoice beside its fields, and a picked field links to the words it came from. */
function SystemOneSource({ time }: { time: number }): ReactElement {
  const root = useRef<HTMLDivElement>(null);
  const scroll = useRef<HTMLDivElement>(null);
  const landed = time >= SOURCE_AT.land;
  const selected = time >= SOURCE_AT.select ? SELECTED.key : null;
  const active = time >= SOURCE_AT.hover ? SELECTED.key : null;
  const rows = answerRows(INVOICE_ROWS, landed, () => '');
  const front = landed && selected === null ? 1 : 0;

  return (
    <div className={styles.fit}>
      <div ref={root} className={styles.linkRoot}>
        <div
          className={`${styles.stretch} ${styles.window} ${styles.s1} ${styles.s1Source}`}
          style={{ '--front': front } as CSSProperties}
          inert
        >
          <SourcePane
            mode="extract"
            supportsDecisionImages={false}
            text={DEMO.invoiceText}
            onTextChange={NOOP}
            attachments={[]}
            onAttachmentsChange={NOOP}
            onClear={NOOP}
            mediaResetKey={0}
            disabled={false}
            notice={null}
            options={null}
            evidence={landed ? { key: 'run', text: DEMO.invoiceText, entries: INVOICE_SPANS } : null}
            read={{ key: landed ? 'run' : 'scan', text: DEMO.invoiceText, media: [] }}
            activeField={active}
            onHoverField={NOOP}
            onSelectField={NOOP}
            onClearSelection={NOOP}
            examples={[]}
            onPickExample={NOOP}
            scanning={!landed}
            scrollRef={scroll}
          />
          <DemoAnswers
            mode="extract"
            rows={rows}
            landKey={landed ? 'run' : 'scan'}
            active={active}
            selected={selected}
          />
        </div>
        <SourceLink root={root} link={selected === null ? null : { key: selected, color: SELECTED.color }} />
      </div>
    </div>
  );
}

/** A photo of a crushed parcel, drawn. */
const PARCEL_SVG = `<svg xmlns="http://www.w3.org/2000/svg" width="320" height="240" viewBox="0 0 320 240"><rect width="320" height="240" fill="#d9dde3"/><rect y="178" width="320" height="62" fill="#b9bfc8"/><path d="M70 92 L196 70 L262 96 L262 186 L136 206 L70 182 Z" fill="#b98a55"/><path d="M70 92 L196 70 L262 96 L136 118 Z" fill="#d2a26a"/><path d="M136 118 L262 96 L262 186 L136 206 Z" fill="#a8783f"/><path d="M136 118 L168 132 L150 150 L176 168 L136 206" fill="none" stroke="#7a5228" stroke-width="3" stroke-linejoin="round"/><path d="M196 70 L206 104 L226 98 L236 120 L262 112" fill="#8f6230"/><path d="M103 86 L229 64 L236 67 L110 89 Z" fill="#e8d3a8"/><path d="M98 102 L122 110 L120 196 L96 188 Z" fill="#c69a63"/></svg>`;

const PARCEL: MediaAttachment = {
  id: 'parcel',
  name: DEMO.claimImage,
  contentType: 'image/svg+xml',
  sizeBytes: 184_320,
  base64: '',
  dataUrl: `data:image/svg+xml,${encodeURIComponent(PARCEL_SVG)}`,
  rotation: 0,
  kind: 'image',
};

/** ms: the photo is added to the case, Run is pressed, Clef-2 reads the photo, and the answers land. */
const CLEF_AT = {
  attach: 700,
  run: 1500,
  read: 1660,
  land: 3500,
} as const;

const CLEF_MODEL = {
  id: 'clef-2',
  name: DEMO.clefModel,
  modelType: 'clef',
  format: 'gguf',
  variant: DEMO.clefVariant,
  supportsImages: true,
  contextWindow: 262_144,
  resident: true,
  path: '',
} as const;

const CLEF_ROWS = DEMO.claimQuestions.map((question, index) => ({
  key: question.name,
  name: question.name,
  color: fieldAccentColor(index),
  typeLabel: 'yes / no',
  answer: { type: 'noul', noul: question.yes } satisfies ClefAnswer,
}));

/** Decide with Clef-2: a case photo is read and its questions answered. */
function ClefDecide({ time }: { time: number }): ReactElement {
  const running = time >= CLEF_AT.read && time < CLEF_AT.land;
  const read = time >= CLEF_AT.read;
  const landed = time >= CLEF_AT.land;
  const media = time >= CLEF_AT.attach ? [PARCEL] : [];
  const rows = answerRows(CLEF_ROWS, landed, (index) => DEMO.claimQuestions[index]!.question).map((row) =>
    read ? row : { ...row, pending: false },
  );
  const scroll = useRef<HTMLDivElement>(null);
  const bases = systemOneModelBases([CLEF_MODEL], CLEF_MODEL.id, running);

  return (
    <div className={styles.fit}>
      <div
        className={`${styles.stretch} ${styles.window} ${styles.s1} ${styles.clef}`}
        style={{ '--front': landed ? 1 : 0 } as CSSProperties}
        inert
      >
        <div className={styles.clefBar}>
          <SegmentedControl
            label="System One mode"
            options={[
              { value: 'extract', label: 'Extract' },
              { value: 'decide', label: 'Decide' },
            ]}
            value="decide"
            onValueChange={NOOP}
          />
          <span className={styles.clefActions}>
            <ModelPicker value={CLEF_MODEL.id} bases={bases} onValueChange={NOOP} working={running} />
            {running ? (
              <Button type="button" variant="danger" size="sm">
                <Square size={12} strokeWidth={2} aria-hidden="true" />
                Cancel
              </Button>
            ) : (
              <Press down={pressedAt(time, CLEF_AT.run)}>
                <Button type="button" variant="primary" size="sm">
                  <Play size={12} strokeWidth={2} aria-hidden="true" />
                  Run
                </Button>
              </Press>
            )}
          </span>
        </div>
        <div className={styles.clefPanes}>
          <SourcePane
            mode="decide"
            supportsDecisionImages
            text=""
            onTextChange={NOOP}
            attachments={media}
            onAttachmentsChange={NOOP}
            onClear={NOOP}
            mediaResetKey={0}
            disabled={false}
            notice={null}
            options={null}
            evidence={null}
            read={read ? { key: landed ? 'run' : 'scan', text: '', media } : null}
            activeField={null}
            onHoverField={NOOP}
            onSelectField={NOOP}
            onClearSelection={NOOP}
            examples={[]}
            onPickExample={NOOP}
            scanning={running}
            scrollRef={scroll}
          />
          <DemoAnswers mode="decide" rows={rows} landKey={landed ? 'run' : 'scan'} active={null} selected={null} />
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
    case 'work-skills':
      return (time: number) => <WorkSkills time={time} />;
    case 'system-one-source':
      return (time: number) => <SystemOneSource time={time} />;
    case 'clef-decide':
      return (time: number) => <ClefDecide time={time} />;
    case undefined:
      return <IconTile />;
  }
}

/** The still frame of each demo under reduced motion: the moment that shows the change. */
export function posterFor(key: DemoKey | undefined): number | undefined {
  switch (key) {
    case 'work-skills':
      // The list after the install: a frame in the review cuts the dialog's skill list at the stage edge.
      return 5200;
    case 'system-one-source':
      return 5200;
    case 'clef-decide':
      return 5200;
    case undefined:
      return undefined;
  }
}
