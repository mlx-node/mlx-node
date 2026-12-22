import { type ReactElement, useEffect, useRef, useState, useSyncExternalStore } from 'react';

import {
  ONBOARDING_SURVEY_WORDS,
  type OnboardingAnswers,
  OnboardingSurvey,
} from '../../components/arc-x/onboarding-survey/onboarding-survey';
import { fill } from '../../lib/chat-strings';
import { useHomeDir } from '../../lib/home-dir';
import { setOpenAtLogin, useBackground } from '../../lib/personal/background';
import { LANGUAGES } from '../../lib/personal/languages';
import { PERSONAL } from '../../lib/personal/personal-strings';
import { problemDetail } from '../../lib/personal/problem-words';
import { PERSONAL_LIMITS } from '../../lib/personal/types';
import { startPersonal } from '../../lib/personal/writes';
import { activeHostName, useRemoteSnapshot } from '../../lib/remote';
import { useScrollRoot } from '../../shell/scroll-root';
import { getDraftHostScope, subscribeHostScope } from '../chat/drafts';
import { forgetAnswers, keepAnswers, keptAnswers } from './first-run-kept';
import styles from './first-run.module.css';

const DEFAULTS: OnboardingAnswers = {
  userName: '',
  language: null,
  wants: [],
  style: 'short',
  brief: { on: true, time: '08:00' },
  quiet: { on: true, from: '22:00', to: '07:30' },
  learn: true,
};

const words = PERSONAL.firstRun;

/** The four questions before Personal starts. */
export function FirstRun(): ReactElement {
  const root = useRef<HTMLDivElement>(null);
  const page = useScrollRoot();
  const home = useHomeDir();
  const remote = useRemoteSnapshot();
  const host = remote?.isRemoteSession === true ? activeHostName(remote) : null;
  const [isBusy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const scope = useSyncExternalStore(subscribeHostScope, getDraftHostScope);
  const background = useBackground();
  const startsAtLogin = host === null ? (background?.openAtLogin?.on ?? null) : null;
  const start = async (answers: OnboardingAnswers): Promise<void> => {
    const { userName, language, style, brief, quiet, learn, login } = answers;
    setBusy(true);
    setError(null);
    try {
      await startPersonal({ userName, language, style, brief: { ...brief, days: 'daily', wishes: '' }, quiet, learn });
      forgetAnswers(scope);
      if (startsAtLogin !== null && login !== undefined && login !== startsAtLogin) setOpenAtLogin(login);
    } catch (failure) {
      setError(problemDetail(failure) ?? words.failed);
    }
    setBusy(false);
  };
  // The card says that Enter goes on, so the first field has the keyboard when nothing else on the page wants it.
  useEffect(() => {
    const frame = requestAnimationFrame(() => {
      const active = document.activeElement;
      if (active !== null && active !== document.body && active !== page) return;
      root.current
        ?.querySelector<HTMLElement>('input, [role="radio"][tabindex="0"], [role="switch"]')
        ?.focus({ preventScroll: true });
    });
    return () => cancelAnimationFrame(frame);
  }, [page]);
  const survey = ONBOARDING_SURVEY_WORDS;
  return (
    <div ref={root} className={styles.root}>
      <div className={styles.head}>
        <p className={styles.title}>{words.title}</p>
        <p className={styles.description}>{words.description}</p>
      </div>
      <OnboardingSurvey
        key={scope}
        start={keptAnswers(scope, DEFAULTS)}
        onProgress={(progress) => keepAnswers(scope, progress)}
        steps={['name', 'style', 'times', 'consent']}
        languages={LANGUAGES}
        startsAtLogin={startsAtLogin}
        defaults={DEFAULTS}
        notesPlace={home?.includes('\\') === true ? '~\\.mlx-node\\chat\\personal' : '~/.mlx-node/chat/personal'}
        words={
          host === null
            ? undefined
            : {
                name: { ...survey.name, computerLanguage: fill(words.hostLanguage, { host }) },
                consent: {
                  ...survey.consent,
                  points: [fill(words.staysOn, { host }), ...survey.consent.points.slice(1)],
                },
              }
        }
        nameLimit={PERSONAL_LIMITS.name}
        busy={isBusy}
        error={error}
        onFinish={(answers) => void start(answers)}
      />
    </div>
  );
}
