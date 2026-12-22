import { useState } from 'react';

import { emptyRoutineDraft, type RoutineDraft } from '../../../components/arc-x/agent-routines/routine-form';
import type { JobKind } from '../../../lib/personal/types';
import { type Template, type TemplateId, TEMPLATES } from './templates';

export interface NewJob {
  template: Template | null;
  /** Where its form starts, on this window's clock. */
  start: RoutineDraft;
  /** It starts with what was typed before. */
  isTyped: boolean;
}

/** The open form and what was typed in it. It outlives a look at another tab. */
let kept: NewJob | null = null;
/** What was typed before another template was picked. */
const typed = new Map<TemplateId | null, RoutineDraft>();

export interface NewJobForm {
  form: NewJob | null;
  open: (template: TemplateId | null, kind: JobKind, now: number) => void;
  onDraft: (draft: RoutineDraft) => void;
  close: () => void;
  /** What was typed in the form of this template is saved. Another form that is open by then stays. */
  saved: (template: TemplateId | null) => void;
}

export function useNewJob(): NewJobForm {
  const [form, setForm] = useState(kept);
  const id = form?.template?.id ?? null;
  return {
    form,
    open: (next, kind, now) => {
      const template = TEMPLATES.find((item) => item.id === next) ?? null;
      const before = typed.get(next);
      const start = before ?? template?.draft(now) ?? emptyRoutineDraft(kind, now);
      kept = { template, start, isTyped: before !== undefined };
      setForm(kept);
    },
    onDraft: (draft) => {
      typed.set(id, draft);
      if (kept !== null) kept = { ...kept, start: draft, isTyped: true };
    },
    close: () => {
      kept = null;
      typed.clear();
      setForm(null);
    },
    saved: (template) => {
      typed.delete(template);
      if (kept !== null && (kept.template?.id ?? null) === template) kept = null;
      setForm(kept);
    },
  };
}
