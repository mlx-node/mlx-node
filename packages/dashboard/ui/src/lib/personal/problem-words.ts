import { personalProblem } from './api';
import { PERSONAL } from './personal-strings';

/** A refusal in one sentence for the user. A plan or an address that cannot work comes with the host's own sentence. */
export function problemWords(error: unknown): string {
  const problem = personalProblem(error);
  return problem === 'unworkable' ? (error as Error).message : PERSONAL.problems[problem];
}

/** The line under "… did not work": nothing when there is no more to say than that. */
export function problemDetail(error: unknown): string | undefined {
  return personalProblem(error) === 'other' ? undefined : problemWords(error);
}

/** `sentence` says what did not work; the reason follows where one is known. */
export function withDetail(sentence: string, error: unknown): string {
  const detail = problemDetail(error);
  return detail === undefined ? sentence : `${sentence} ${detail}`;
}
