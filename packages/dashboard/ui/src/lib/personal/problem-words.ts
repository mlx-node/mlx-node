import { personalProblem } from './api';
import { PERSONAL } from './personal-strings';

/** A refusal in one sentence for the user. A plan or an address that cannot work comes with the host's own sentence. */
export function problemWords(error: unknown): string {
  const problem = personalProblem(error);
  return problem === 'unworkable' ? (error as Error).message : PERSONAL.problems[problem];
}
