import { type ReactElement, type ReactNode, useEffect, useRef, useState } from 'react';

import { ROUTINES } from '../../../components/arc-x/agent-routines/agent-routines';
import { placeOf, readsText, stopsText, tellsText } from '../../../components/arc-x/agent-routines/routine-words';
import { NoticeLine } from '../../../components/arc-x/notice-line/notice-line';
import { Button } from '../../../components/arc/button/button';
import { THREAD } from '../../../components/personal/thread-strings';
import { tildePath } from '../../../lib/paths';
import { problemWords } from '../../../lib/personal/problem-words';
import { useTimes } from '../../../lib/personal/times';
import type { JobInput, PersonalJob } from '../../../lib/personal/types';
import { answerProposal } from '../../../lib/personal/writes';
import styles from './job-notice.module.css';
import { ROUTINES_PAGE } from './routines-strings';

const WORDS = ROUTINES_PAGE.proposal;

interface Line {
  label: string;
  now: string;
  next: string;
}

function targetWords(input: JobInput, home: string | null): string {
  const { target } = input;
  if (target === null) return '';
  if (target.type === 'search') return target.query;
  return target.type === 'folder' ? tildePath(target.path, home) : target.url;
}

/** Each thing the proposal changes, as it is and as it would be. */
export function changesOf(job: PersonalJob, home: string | null, isBriefOff = false): Line[] {
  const { proposal } = job;
  if (proposal === null) return [];
  const { facts, goes, allPage } = ROUTINES;
  // A task and a reminder tell in the quiet hours too, always.
  const night = ({ kind, atNight }: JobInput): string =>
    kind === 'task' || kind === 'reminder' ? '' : atNight ? WORDS.night.on : WORDS.night.off;
  const wordsOf = (input: JobInput, when: string): string[] => [
    input.title,
    when,
    targetWords(input, home),
    input.target?.type === 'page' ? (input.target.lookFor ?? allPage) : '',
    input.task,
    readsText(input),
    tellsText(input),
    goes[placeOf(input, isBriefOff)],
    night(input),
    stopsText(input),
  ];
  const labels = [
    WORDS.name,
    WORDS.when,
    facts.target,
    facts.lookFor,
    WORDS.task,
    facts.reads,
    facts.tells,
    facts.goes,
    facts.night,
    facts.stops,
  ];
  const now = wordsOf(job, job.when);
  const next = wordsOf(proposal.input, proposal.when);
  return labels.map((label, i) => ({ label, now: now[i]!, next: next[i]! })).filter((line) => line.now !== line.next);
}

/** Runs one answer at a time. What it rejects with stays under the buttons until the next press. */
function useAnswer(job: PersonalJob, onAnswered: () => void) {
  const [pressed, setPressed] = useState<'yes' | 'no' | null>(null);
  const [problem, setProblem] = useState<string | null>(null);
  const isShown = useRef(true);
  useEffect(() => {
    isShown.current = true;
    return () => {
      isShown.current = false;
    };
  }, []);
  const answer = async (accept: boolean): Promise<void> => {
    if (pressed !== null) return;
    setPressed(accept ? 'yes' : 'no');
    setProblem(null);
    try {
      await answerProposal(job, accept);
      onAnswered();
    } catch (error) {
      if (isShown.current) setProblem(problemWords(error));
    } finally {
      if (isShown.current) setPressed(null);
    }
  };
  return { pressed, problem, answer };
}

function Buttons(props: {
  yes: string;
  no: string;
  pressed: 'yes' | 'no' | null;
  onAnswer: (accept: boolean) => void;
}): ReactElement {
  const { pressed, onAnswer } = props;
  return (
    <span className={styles.buttons}>
      <Button
        type="button"
        size="sm"
        loading={pressed === 'yes'}
        disabled={pressed === 'no'}
        onClick={() => onAnswer(true)}
      >
        {props.yes}
      </Button>
      <Button
        type="button"
        size="sm"
        variant="ghost"
        loading={pressed === 'no'}
        disabled={pressed === 'yes'}
        onClick={() => onAnswer(false)}
      >
        {props.no}
      </Button>
    </span>
  );
}

function Problem({ text }: { text: string | null }): ReactNode {
  return text === null ? null : (
    <p className={styles.problem} role="alert">
      {text}
    </p>
  );
}

export interface JobNoticeProps {
  job: PersonalJob;
  home: string | null;
  isBriefOff: boolean;
  /** The buttons are gone: the page gives the focus a place. */
  onAnswered: () => void;
}

/** What the open row of a job asks first: turn on a draft, or decide about a change that Personal proposes. */
export function JobNotice({ job, home, isBriefOff, onAnswered }: JobNoticeProps): ReactNode {
  const { pressed, problem, answer } = useAnswer(job, onAnswered);
  const times = useTimes();
  if (job.state === 'draft') {
    const { text, on, not } = ROUTINES_PAGE.draft;
    return (
      <div className={styles.draft}>
        <NoticeLine
          tone="neutral"
          wrap
          text={job.fromPage === true ? `${text} ${THREAD.plan.fromPage}` : text}
          action={<Buttons yes={on} no={not} pressed={pressed} onAnswer={(accept) => void answer(accept)} />}
        />
        <Problem text={problem} />
      </div>
    );
  }
  if (job.proposal === null) return null;
  const lines = changesOf(job, home, isBriefOff);
  return (
    <section className={styles.proposal} aria-label={WORDS.title}>
      <header>
        <h4 className={styles.title}>{WORDS.title}</h4>
        <p className={styles.quiet}>
          {WORDS.text} <span className={styles.time}>{times.ago(job.proposal.at)}</span>
        </p>
      </header>
      {lines.length === 0 ? null : (
        <dl className={styles.lines}>
          {lines.map((line) => (
            <div key={line.label} className={styles.line}>
              <dt>{line.label}</dt>
              <dd>
                <p className={styles.now}>
                  <span className="sr-only">{`${WORDS.now}: `}</span>
                  {line.now}
                </p>
                <p>
                  <span className="sr-only">{`${WORDS.next}: `}</span>
                  {line.next}
                </p>
              </dd>
            </div>
          ))}
        </dl>
      )}
      {job.fromPage === true ? <p className={styles.quiet}>{THREAD.plan.fromPage}</p> : null}
      <Buttons yes={WORDS.use} no={WORDS.keep} pressed={pressed} onAnswer={(accept) => void answer(accept)} />
      <Problem text={problem} />
    </section>
  );
}
