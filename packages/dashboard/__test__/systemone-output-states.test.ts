/**
 * The states of the System One list that have no answers to show: a run in flight, a failed run, no fields at all,
 * and a text run with no highlight. Each one must say what it is, not show an empty box or old answers.
 */

import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it } from 'vite-plus/test';

import {
  type HighlightSpanEntry,
  SpanHighlighter,
} from '../ui/src/components/arc-x/span-highlighter/span-highlighter.js';
import { NO_VALUE } from '../ui/src/lib/format.js';
import { DEFAULT_DECISION_POLICY } from '../ui/src/lib/system-one.js';
import { AnswerList, type AnswerRow } from '../ui/src/pages/system-one/answer-pane.js';

function row(name: string, state: { pending?: boolean; failed?: boolean }): AnswerRow {
  return {
    key: name,
    name,
    draftIndex: null,
    color: 'var(--model-1)',
    typeLabel: 'text',
    description: '',
    warnings: [],
    answer: undefined,
    pending: state.pending === true,
    failed: state.failed === true,
    spec: null,
  };
}

function list(rows: readonly AnswerRow[]): string {
  const noop = (): void => {};
  return renderToStaticMarkup(
    createElement(AnswerList, {
      mode: 'extract',
      rows,
      fields: [],
      clefQuestions: [],
      fieldWarnings: {},
      clefWarnings: {},
      onFieldsChange: noop,
      onClefQuestionsChange: noop,
      disabled: false,
      policy: DEFAULT_DECISION_POLICY,
      held: false,
      landKey: '0',
      activeKey: null,
      selectedKey: null,
      onHoverKey: noop,
      onSelectKey: noop,
      focusInvalidNonce: 0,
      onAutoDetect: noop,
      canAutoDetect: true,
      autoDetecting: false,
      onSaveSpec: noop,
    }),
  );
}

function count(haystack: string, needle: string): number {
  return haystack.split(needle).length - 1;
}

describe('AnswerList with no answers', () => {
  it('says how to start when there are no fields', () => {
    const html = list([]);
    expect(html).toContain('No fields yet');
    expect(html).toContain('Run with no fields and the model picks them.');
  });

  it('lists the requested fields as loading rows while a run is in flight', () => {
    const html = list([row('vendor', { pending: true }), row('total', { pending: true })]);
    expect(html).toContain('aria-busy="true"');
    expect(html).toContain('vendor');
    expect(html).toContain('total');
    expect(html).not.toContain(NO_VALUE);
  });

  it('keeps the rows with no value after a failed run', () => {
    const html = list([row('vendor', { failed: true }), row('total', { failed: true })]);
    expect(html).toContain('vendor');
    expect(html).toContain('total');
    expect(count(html, `>${NO_VALUE}<`)).toBe(2);
    expect(html).not.toContain('aria-busy');
  });
});

describe('SpanHighlighter', () => {
  it('says why a text run has no highlight', () => {
    const entries: HighlightSpanEntry[] = [{ field: 'vendor', color: 'var(--model-1)', spans: [] }];
    const html = renderToStaticMarkup(
      createElement(SpanHighlighter, { text: 'INVOICE 42', entries, activeField: null }),
    );
    expect(html).toContain('No answer has a highlight.');
    expect(html).toContain('INVOICE 42');
  });
});
