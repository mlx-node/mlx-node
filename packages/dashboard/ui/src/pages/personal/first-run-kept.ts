/** The answers of the first run while it is not over: they outlive a reload and a look at another page. */

import type { OnboardingAnswers, OnboardingProgress } from '../../components/arc-x/onboarding-survey/onboarding-survey';
import { onForget } from '../../lib/personal/resource';
import { getDraftHostScope } from '../chat/drafts';

/** By host, as the drafts of the conversation are. */
const keyOf = (scope: string): string => `mlx-node:personal-first-run:${scope}`;

export function keptAnswers(scope: string, defaults: OnboardingAnswers): OnboardingProgress | null {
  try {
    const text = globalThis.sessionStorage?.getItem(keyOf(scope)) ?? null;
    if (text === null) return null;
    const { step, answers } = JSON.parse(text) as OnboardingProgress;
    // An older Portato may have kept less.
    return { step, answers: { ...defaults, ...answers } };
  } catch {
    return null;
  }
}

export function keepAnswers(scope: string, progress: OnboardingProgress): void {
  try {
    globalThis.sessionStorage?.setItem(keyOf(scope), JSON.stringify(progress));
  } catch {
    // No storage: the questions start again after a reload.
  }
}

export function forgetAnswers(scope: string): void {
  try {
    globalThis.sessionStorage?.removeItem(keyOf(scope));
  } catch {
    // As above: there is nothing to forget.
  }
}

onForget(() => forgetAnswers(getDraftHostScope()));
