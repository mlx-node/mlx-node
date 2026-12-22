import { type ReactElement, useState } from 'react';

import { type OnboardingAnswers, OnboardingSurvey } from '../../components/arc-x/onboarding-survey/onboarding-survey';
import { personalProblem } from '../../lib/personal/api';
import { LANGUAGES } from '../../lib/personal/languages';
import { PERSONAL } from '../../lib/personal/personal-strings';
import { problemWords } from '../../lib/personal/problem-words';
import { PERSONAL_LIMITS } from '../../lib/personal/types';
import { startPersonal } from '../../lib/personal/writes';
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

/** The four questions before Personal starts. */
export function FirstRun(): ReactElement {
  const [isBusy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const start = async ({ userName, language, style, brief, quiet, learn }: OnboardingAnswers): Promise<void> => {
    setBusy(true);
    setError(null);
    try {
      await startPersonal({ userName, language, style, brief: { ...brief, days: 'daily', wishes: '' }, quiet, learn });
    } catch (failure) {
      setError(personalProblem(failure) === 'other' ? PERSONAL.firstRun.failed : problemWords(failure));
    }
    setBusy(false);
  };
  return (
    <div className={styles.root}>
      <div className={styles.head}>
        <p className={styles.title}>{PERSONAL.firstRun.title}</p>
        <p className={styles.description}>{PERSONAL.firstRun.description}</p>
      </div>
      <OnboardingSurvey
        steps={['name', 'style', 'times', 'consent']}
        languages={LANGUAGES}
        defaults={DEFAULTS}
        notesPlace="~/.mlx-node/chat/personal"
        nameLimit={PERSONAL_LIMITS.name}
        busy={isBusy}
        error={error}
        onFinish={(answers) => void start(answers)}
      />
    </div>
  );
}
