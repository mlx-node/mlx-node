import { useState, useSyncExternalStore } from 'react';

import { emptyRoutineDraft, type RoutineDraft } from '../../../components/arc-x/agent-routines/routine-form';
import { onForget } from '../../../lib/personal/resource';
import type { JobKind } from '../../../lib/personal/types';
import { getDraftHostScope, subscribeHostScope } from '../../chat/drafts';
import { type Template, type TemplateId, TEMPLATES } from './templates';

export interface NewJob {
  template: Template | null;
  /** Where its form starts, on this window's clock. */
  start: RoutineDraft;
  /** It starts with what was typed before. */
  isTyped: boolean;
}

/** What outlives a look at another tab. */
interface Kept {
  /** The open form, with what was typed in it. */
  form: NewJob | null;
  /** What was typed before another template was picked. */
  typed: Map<TemplateId | null, RoutineDraft>;
}

/** By host, as the drafts of the conversation are. */
const hosts = new Map<string, Kept>();

onForget(() => hosts.clear());

function keptOf(host: string): Kept {
  const known = hosts.get(host);
  if (known !== undefined) return known;
  const kept: Kept = { form: null, typed: new Map() };
  hosts.set(host, kept);
  return kept;
}

export interface NewJobForm {
  /** The host this is for: with another one the form starts again. */
  host: string;
  form: NewJob | null;
  open: (template: TemplateId | null, kind: JobKind, now: number) => void;
  onDraft: (draft: RoutineDraft) => void;
  close: () => void;
  /** What was typed in the form of this template is saved. Another form that is open by then stays. */
  saved: (template: TemplateId | null) => void;
}

export function useNewJob(): NewJobForm {
  const host = useSyncExternalStore(subscribeHostScope, getDraftHostScope);
  const [shown, setShown] = useState({ host, form: keptOf(host).form });
  // Another computer: the form that was open for that one.
  const form = shown.host === host ? shown.form : keptOf(host).form;
  if (shown.host !== host) setShown({ host, form });
  const show = (next: NewJob | null): void => {
    keptOf(host).form = next;
    setShown({ host, form: next });
  };
  const id = form?.template?.id ?? null;
  return {
    host,
    form,
    open: (next, kind, now) => {
      const template = TEMPLATES.find((item) => item.id === next) ?? null;
      const before = keptOf(host).typed.get(next);
      const start = before ?? template?.draft(now) ?? emptyRoutineDraft(kind, now);
      show({ template, start, isTyped: before !== undefined });
    },
    onDraft: (draft) => {
      const kept = keptOf(host);
      kept.typed.set(id, draft);
      if (kept.form !== null) kept.form = { ...kept.form, start: draft, isTyped: true };
    },
    close: () => {
      keptOf(host).typed.clear();
      show(null);
    },
    saved: (template) => {
      const kept = keptOf(host);
      kept.typed.delete(template);
      show((kept.form?.template?.id ?? null) === template ? null : kept.form);
    },
  };
}
