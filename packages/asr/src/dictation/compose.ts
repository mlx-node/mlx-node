// Adapted from Voxt internal/compose (Apache-2.0, see ../../NOTICE).
import { byteLength, isSpace } from './characters.js';
import { canonicalLanguage, languageName, targetLanguageName } from './language.js';
import { chinese, english } from './templates.js';

export interface DictationMessage {
  role: 'system' | 'user' | 'assistant';
  content: string;
}

export interface DictationTerm {
  term: string;
  aliases?: readonly string[];
}

export interface RewriteTurn {
  instruction: string;
  selection?: string;
  typed?: string;
  answer: string;
}

export interface DictationSettings {
  mainLanguage?: string;
  otherLanguages?: readonly string[];
  /** Full replacement for the built-in task prompt, in Voxt template syntax. */
  taskPrompt?: string;
  dictionary?: string;
  glossary?: readonly DictationTerm[];
  scene?: { appName: string; prompt?: string };
}

export type DictationInput = DictationSettings &
  (
    | { task: 'transcribe'; text: string; cleanup?: boolean; structure?: boolean; before?: string; pieceWords?: number }
    | {
        task: 'translate';
        text: string;
        targetLanguage: string;
        backLanguage?: string;
        selected?: boolean;
        cleanup?: boolean;
      }
    | {
        task: 'rewrite';
        instruction: string;
        selection?: string;
        typed?: string;
        previous?: readonly RewriteTurn[];
        polishInstruction?: boolean;
      }
  );

type Variables = Record<string, string>;

/** The variable name at `at` when "}}" closes it, else ''. */
function nameAt(template: string, at: number): string {
  let end = at;
  while (end < template.length && (template[end] === '_' || (template[end] >= 'A' && template[end] <= 'Z'))) end++;
  return template.startsWith('}}', end) ? template.slice(at, end) : '';
}

/** Keep the text of "{{#if NAME}}…{{/if}}" only when NAME has a value. Blocks do not nest. */
function renderBlocks(template: string, variables: Variables): string {
  const [open, close] = ['{{#if ', '{{/if}}'];
  let result = '';
  let at = 0;
  for (;;) {
    const start = template.indexOf(open, at);
    if (start < 0) break;
    const name = nameAt(template, start + open.length);
    if (!name) {
      result += template.slice(at, start + open.length);
      at = start + open.length;
      continue;
    }
    const body = start + open.length + name.length + 2;
    const end = template.indexOf(close, body);
    if (end < 0) break;
    result += template.slice(at, start) + (variables[name]?.trim() ? template.slice(body, end) : '');
    at = end + close.length;
  }
  return result + template.slice(at);
}

/** Fill a template once: a value is never expanded again, and an unknown name stays as written. */
function render(template: string, variables: Variables): string {
  const text = renderBlocks(template, variables);
  let result = '';
  let at = 0;
  while (at < text.length) {
    const start = text.indexOf('{{', at);
    if (start < 0) break;
    const name = nameAt(text, start + 2);
    const value = name ? variables[name] : undefined;
    const end = value === undefined ? start + 1 : start + name.length + 4;
    result += text.slice(at, start) + (value ?? text[start]);
    at = end;
  }
  return (result + text.slice(at)).trim();
}

function wrap(tag: string, text: string): string {
  return '<' + tag + '>\n' + text.trim().replaceAll('</' + tag + '>', '<\\/' + tag + '>') + '\n</' + tag + '>';
}

function rewriteMessage({ instruction, selection, typed }: Omit<RewriteTurn, 'answer'>): string {
  const source = selection?.trim() || typed?.trim();
  return [
    source && wrap('selected_text', source),
    selection?.trim() && typed?.trim() && wrap('typed_text', typed),
    wrap('instruction', instruction),
  ]
    .filter(Boolean)
    .join('\n\n');
}

function glossary(input: DictationInput, zh: boolean) {
  const normalize = (s: string) =>
    Array.from(s.toLowerCase())
      .filter((ch) => !isSpace(ch) && ch !== '_' && ch !== '-')
      .join('');
  const text = normalize(
    input.task === 'rewrite' ? [input.instruction, input.selection, input.typed].join('\n') : input.text,
  );
  const generating =
    input.task === 'rewrite' && !input.selection?.trim() && !input.typed?.trim() && !input.previous?.length;
  const seen = new Set<string>();
  const terms = [];
  for (const entry of input.glossary ?? []) {
    const term = entry.term.trim();
    if (!term || seen.has(term.toLowerCase())) continue;
    const aliases = (entry.aliases ?? [])
      .map((a) => a.trim())
      .filter((a) => a && a.toLowerCase() !== term.toLowerCase());
    const mentioned = [term, ...aliases].map(normalize).some((s) => s && text.includes(s));
    if (generating && !mentioned) continue;
    seen.add(term.toLowerCase());
    terms.push({ term, aliases, mentioned });
  }
  const large = terms.length > 30;
  const lines: string[] = [];
  let bytes = 0;
  for (const { term, aliases, mentioned } of terms) {
    if (large && !mentioned) continue;
    let line = '- ' + term;
    if (aliases.length)
      line += zh ? '（可能被听成：' + aliases.join('、') + '）' : ' (heard as: ' + aliases.join(', ') + ')';
    bytes += byteLength(line);
    if (lines.length >= 60 || bytes > 2000) break;
    lines.push(line);
    bytes++;
  }
  return { large, content: lines.join('\n') };
}

/** Equal for two spellings of one language, also of one we do not know. */
function languageKey(tag: string): string {
  return canonicalLanguage(tag) ?? tag.trim().toLowerCase();
}

/** Compose one chat request. No model, filesystem or network access. */
export function composeDictation(
  input: DictationInput,
  { strict, piece }: { strict?: boolean; piece?: string } = {},
): DictationMessage[] {
  const mainLanguage = input.mainLanguage?.trim() || 'en';
  const main = languageKey(mainLanguage);
  const zh = main === 'zh' || main === 'yue';
  const templates = zh ? chinese : english;
  const target = input.task === 'translate' ? input.targetLanguage.trim() : '';
  if (input.task === 'translate' && !target) throw new Error('Translation needs a target language');
  if (input.task === 'rewrite' && !input.instruction.trim()) throw new Error('Rewrite needs an instruction');
  const selected =
    input.task === 'rewrite'
      ? !!(input.selection?.trim() || input.typed?.trim())
      : input.task === 'translate' && input.selected;
  const history: DictationMessage[] = [];
  const variables = {
    USER_MAIN_LANGUAGE: languageName(mainLanguage, zh),
    USER_OTHER_LANGUAGES: (input.otherLanguages ?? [])
      .filter((code) => code.trim() && languageKey(code) !== main)
      .map((code) => languageName(code, zh))
      .join(zh ? '、' : ', '),
    TARGET_LANGUAGE: targetLanguageName(target, zh),
    APP_NAME: input.scene?.appName.trim() ?? '',
  };
  const flags = {
    ...variables,
    FOR_TRANSCRIBE: input.task === 'transcribe' ? '1' : '',
    FOR_TRANSLATE: input.task === 'translate' ? '1' : '',
    SELECTED: selected ? '1' : '',
    TYPED: input.task === 'rewrite' && input.selection?.trim() && input.typed?.trim() ? '1' : '',
  };
  const layers: string[] = [];
  const add = (key: keyof typeof english, extra?: Variables) =>
    layers.push(render(templates[key], { ...flags, ...extra }));
  const custom = input.taskPrompt?.trim();
  if (custom) layers.push(render(custom, flags));
  else add(`role-${input.task}`);

  const blocks: string[] = [];
  const glossaryLayer = glossary(input, zh);
  if (glossaryLayer.large && glossaryLayer.content) blocks.push(wrap('glossary', glossaryLayer.content));
  let output: 'output-answer' | 'output-rewrite' | 'output-translate' | 'output-transcribe';
  switch (input.task) {
    case 'transcribe': {
      if (!custom) add('input-speech');
      if (input.before?.trim()) {
        add('before');
        blocks.push(wrap('before', input.before));
      }
      if (input.cleanup !== false && !custom?.includes(templates.cleanup.split('\n')[0])) add('cleanup');
      if (!custom) {
        add(input.structure ? 'structure' : 'form');
        add('task-transcribe');
      }
      output = 'output-transcribe';
      blocks.push(wrap('input', piece ?? input.text));
      break;
    }
    case 'translate': {
      if (!custom) {
        add(selected ? 'input-selection' : 'input-speech');
        if (!selected) add('form');
        const back = input.backLanguage?.trim();
        add('task-translate', {
          BACK_LANGUAGE: back && languageKey(back) !== languageKey(target) ? targetLanguageName(back, zh) : '',
        });
        if (strict) add('strict');
      }
      if (!selected && input.cleanup !== false) {
        const simplified = ['zh', 'zh-hans', 'zh-cn', 'zh-sg'].includes(target.toLowerCase().replace('_', '-'));
        const example = languageKey(target) === 'en' ? chinese : simplified ? english : undefined;
        if (example)
          history.push(
            { role: 'user', content: wrap('input', example['example-input']) },
            { role: 'assistant', content: example['example-translated'] },
          );
      }
      output = 'output-translate';
      blocks.push(wrap('input', input.text));
      break;
    }
    case 'rewrite': {
      if (!custom) {
        add('input-rewrite');
        add(selected ? 'task-rewrite' : 'task-generate');
        if (input.previous?.length) add('followup');
      }
      for (const turn of input.previous ?? []) {
        history.push({ role: 'user', content: rewriteMessage(turn) }, { role: 'assistant', content: turn.answer });
      }
      output = selected || history.length ? 'output-rewrite' : 'output-answer';
      blocks.push(rewriteMessage(input));
      break;
    }
  }

  if (input.dictionary?.trim()) layers.push(input.dictionary.trim());
  if (glossaryLayer.large) add('glossary-user');
  else if (glossaryLayer.content) add('glossary', { GLOSSARY: glossaryLayer.content });
  if (variables.APP_NAME) add('scene', { SCENE_PROMPT: render(input.scene?.prompt ?? '', variables) });
  if (!custom) add(output);
  if (input.task === 'transcribe' && input.cleanup !== false) {
    const example = templates['example-transcribe'];
    if (!custom?.includes(example.split('\n')[0]) && !custom?.includes(example.slice(example.indexOf('\n') + 1)))
      add('example-transcribe');
    if (custom) add('cleanup-custom');
  }
  return [
    { role: 'system', content: layers.filter(Boolean).join('\n\n') },
    ...history,
    { role: 'user', content: blocks.join('\n\n') },
  ];
}
