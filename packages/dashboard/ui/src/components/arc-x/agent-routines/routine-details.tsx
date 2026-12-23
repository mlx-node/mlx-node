// Adapted from the Arc Pro component agent-routines (uiarc.dev). Arc Pro source, not MIT; see components/arc/PROVENANCE.md.
import { CircleAlert } from 'lucide-react';
import { useId, useState, type ReactElement, type ReactNode } from 'react';

import { formatDuration } from '../../../lib/format';
import { tildePath } from '../../../lib/paths';
import { Button } from '../../arc/button/button';
import { ExpandableText } from '../../arc/expandable-text/expandable-text';
import { LiveLabel } from '../live-label/live-label';
import { Placeholder } from '../placeholder/placeholder';
import styles from './agent-routines.module.css';
import { wayBack } from './routine-row';
import { RESULT_ICONS } from './routine-ticks';
import type { RoutineAnswer, RoutineItem, RoutineRun } from './routine-types';
import { capital, pastText, placeOf, readsText, ROUTINES, stopsText, targetText, tellsText } from './routine-words';

/** Runs shown before "Show more runs". */
const RUNS_SHOWN = 5;

/** The start of what the last look at a page read, so the user sees if it is their page. */
interface RoutineRead {
  title: string | null;
  text: string;
  /** The page does not have the words to look for. */
  lacksWords: boolean;
}

type ReadItem = RoutineItem & { lastRead?: RoutineRead };

const READ = {
  label: 'It reads',
  text: ({ title, text }: RoutineRead) => (title === null ? text : `“${title}”: ${text}`),
  lacksWords: (words: string) => `“${words}”. Not on the page now, so all of it is compared.`,
};

function factsOf(
  item: ReadItem,
  now: number,
  home: string | null,
  isBriefOff: boolean,
): Array<{ key: string; label: string; text: string }> {
  const { facts } = ROUTINES;
  const rows: Array<{ key: string; label: string; text: string }> = [];
  const add = (key: keyof typeof facts, text: string): void => void rows.push({ key, label: facts[key], text });
  const { lastRead } = item;
  if (item.quote !== null && item.quote !== '') add('quote', `“${item.quote}”`);
  const { target } = item;
  if (target !== null) {
    add('target', target.type === 'folder' ? tildePath(target.path, home) : targetText(target));
    if (target.type === 'page') {
      const { lookFor } = target;
      add(
        'lookFor',
        lookFor === null ? ROUTINES.allPage : lastRead?.lacksWords === true ? READ.lacksWords(lookFor) : lookFor,
      );
    }
  }
  if (item.kind !== 'reminder') {
    add('reads', readsText(item));
    add('tells', tellsText(item));
    add('goes', ROUTINES.goes[placeOf(item, isBriefOff)]);
    // A task tells at night too, always.
    if (item.atNight && item.delivery === 'message' && item.kind !== 'task') add('night', ROUTINES.nightAlso);
  }
  if (item.checkedAt != null && item.kind === 'monitor') {
    const looks = item.looksToday ?? 0;
    const words = [capital(pastText(item.checkedAt, now)), ...(looks > 0 ? [ROUTINES.looksToday(looks)] : [])];
    add('looked', words.join(', '));
  }
  if (lastRead !== undefined) rows.push({ key: 'read', label: READ.label, text: READ.text(lastRead) });
  if (item.changedAt !== undefined && item.kind === 'monitor') {
    add('changed', item.changedAt === null ? ROUTINES.noChangeYet : capital(pastText(item.changedAt, now)));
  }
  if (item.plan.type !== 'once') add('stops', stopsText(item));
  return rows;
}

function RunRow(props: {
  run: RoutineRun;
  isMonitor: boolean;
  now: number;
  onOpen?: (run: RoutineRun) => void;
}): ReactElement {
  const { run, now, onOpen } = props;
  const isLive = run.state === 'waiting' || run.state === 'running';
  const result = run.result ?? (isLive ? 'live' : run.state === 'cancelled' ? 'cancelled' : 'failed');
  const Icon = RESULT_ICONS[result];
  const word =
    result === 'live' ? (run.state === 'running' ? ROUTINES.live : ROUTINES.liveWaits) : ROUTINES.results[result];
  const time = pastText(run.startedAt ?? run.createdAt, now);
  const meta = [time];
  if (run.startedAt !== null && run.endedAt !== null) meta.push(formatDuration(run.endedAt - run.startedAt));
  if (run.cause !== 'time' && !(run.cause === 'change' && props.isMonitor)) meta.push(ROUTINES.causes[run.cause]);
  return (
    <li className={styles.run}>
      <Icon size={14} strokeWidth={1.75} className={styles.resultIcon} data-result={result} aria-hidden="true" />
      <div className={styles.runText}>
        <p className={styles.runLine}>
          <LiveLabel active={run.state === 'running'} className={styles.runWord}>
            {word}
          </LiveLabel>
          <span className={styles.runMeta}>{meta.join(' · ')}</span>
        </p>
        {run.why !== '' ? <p className={styles.runWhy}>{run.why}</p> : null}
      </div>
      {onOpen !== undefined && run.sessionId !== null ? (
        <Button
          type="button"
          size="sm"
          variant="ghost"
          className={styles.runOpen}
          aria-label={ROUTINES.runOpenName(time)}
          onClick={() => onOpen(run)}
        >
          {ROUTINES.runOpen}
        </Button>
      ) : null}
    </li>
  );
}

function Answers({ answers, now }: { answers: readonly RoutineAnswer[]; now: number }): ReactElement {
  return (
    <dl className={styles.answers}>
      {answers.map((answer) => (
        <div key={answer.at} className={styles.answer}>
          <dt>{answer.question}</dt>
          <dd>
            {answer.reply} <span className={styles.runMeta}>{pastText(answer.at, now)}</span>
          </dd>
        </div>
      ))}
    </dl>
  );
}

export interface RoutineDetailsProps {
  item: ReadItem;
  now: number;
  home: string | null;
  isBriefOff: boolean;
  /** Newest first; undefined while they load. */
  runs: readonly RoutineRun[] | undefined;
  /** In the place of the runs that did not load. */
  runsProblem?: ReactNode;
  report?: ReactNode;
  notice?: ReactNode;
  onEdit?: () => void;
  /** Turns on again one that ended. */
  onAgain?: () => void;
  onOpenRun?: (run: RoutineRun) => void;
}

/** The open row: a fault, the last report, what it does and by which rules, and the last runs with their reasons. */
export function RoutineDetails(props: RoutineDetailsProps): ReactElement {
  const { item, now, runs, report } = props;
  const id = useId();
  const [isAll, setAll] = useState(false);
  const live = item.live;
  const all = runs === undefined ? [] : runs.filter((run) => run.id !== live?.id);
  const listed = live === null ? all : [live, ...all];
  const shown = isAll ? listed : listed.slice(0, RUNS_SHOWN);
  const more = listed.length - RUNS_SHOWN;
  const answers = item.answers ?? [];
  const back = wayBack(item);

  return (
    <div className={styles.details}>
      {props.notice}
      {item.problem !== null ? (
        <p className={styles.fault}>
          <CircleAlert
            size={14}
            strokeWidth={1.75}
            className={styles.resultIcon}
            data-result="failed"
            aria-hidden="true"
          />
          <span>{item.problem}</span>
        </p>
      ) : null}

      {report !== undefined && report !== null ? (
        <section className={styles.section} aria-labelledby={`${id}-result`}>
          <h4 id={`${id}-result`} className={styles.sectionTitle}>
            {ROUTINES.result}
          </h4>
          <div className={styles.report}>{report}</div>
        </section>
      ) : null}

      <section className={styles.section} aria-labelledby={`${id}-task`}>
        <div className={styles.sectionHead}>
          <h4 id={`${id}-task`} className={styles.sectionTitle}>
            {ROUTINES.task}
          </h4>
          <div className={styles.sectionActions}>
            {back === 'on' && props.onAgain !== undefined ? (
              <Button type="button" size="sm" variant="ghost" className={styles.quietButton} onClick={props.onAgain}>
                {item.neverOn === true ? ROUTINES.turnOn : ROUTINES.again}
              </Button>
            ) : null}
            {props.onEdit !== undefined ? (
              <Button
                type="button"
                size="sm"
                variant="ghost"
                className={styles.quietButton}
                aria-label={back === 'set' ? undefined : ROUTINES.changeName(item.title)}
                onClick={props.onEdit}
              >
                {back === 'set' ? ROUTINES.setAgain : ROUTINES.change}
              </Button>
            ) : null}
          </div>
        </div>
        {item.task === '' ? (
          <p className={styles.text}>{item.kind === 'reminder' ? ROUTINES.reminds(item.title) : capital(item.when)}</p>
        ) : (
          <div className={styles.text}>
            <ExpandableText lines={4} moreLabel={ROUTINES.readMore} lessLabel={ROUTINES.readLess}>
              {item.task}
            </ExpandableText>
          </div>
        )}
        <dl className={styles.facts}>
          {factsOf(item, now, props.home, props.isBriefOff).map((fact) => (
            <div key={fact.key} className={styles.fact}>
              <dt>{fact.label}</dt>
              <dd>{fact.text}</dd>
            </div>
          ))}
        </dl>
      </section>

      {answers.length > 0 ? (
        <section className={styles.section} aria-labelledby={`${id}-answers`}>
          <h4 id={`${id}-answers`} className={styles.sectionTitle}>
            {ROUTINES.answers}
          </h4>
          <Answers answers={answers} now={now} />
        </section>
      ) : null}

      <section className={styles.section} aria-labelledby={`${id}-runs`}>
        <h4 id={`${id}-runs`} className={styles.sectionTitle}>
          {ROUTINES.runs}
        </h4>
        {shown.length > 0 ? (
          <ol className={styles.runs}>
            {shown.map((run) => (
              <RunRow key={run.id} run={run} isMonitor={item.kind === 'monitor'} now={now} onOpen={props.onOpenRun} />
            ))}
          </ol>
        ) : null}
        {props.runsProblem !== undefined && props.runsProblem !== null ? (
          props.runsProblem
        ) : runs === undefined ? (
          <div className={styles.runsLoading} role="status" aria-label={ROUTINES.runsLoading}>
            <Placeholder width="62%" />
            <Placeholder width="48%" />
            <Placeholder width="55%" />
          </div>
        ) : listed.length === 0 ? (
          <p className={styles.none}>{ROUTINES.runsNone}</p>
        ) : null}
        {runs !== undefined && more > 0 ? (
          <Button
            type="button"
            size="sm"
            variant="ghost"
            className={styles.quietButton}
            aria-expanded={isAll}
            onClick={() => setAll(!isAll)}
          >
            {isAll ? ROUTINES.runsLess : ROUTINES.runsMore(more)}
          </Button>
        ) : null}
      </section>
    </div>
  );
}
