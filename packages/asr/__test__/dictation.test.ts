import { composeDictation, runDictation, splitDictation, type DictationMessage } from '@mlx-node/asr/dictation';
import { describe, expect, it, vi } from 'vite-plus/test';

describe('Voxt prompt composition', () => {
  it('keeps dictation and prior context out of the reusable system prompt', () => {
    const [system, user] = composeDictation({
      task: 'transcribe',
      text: 'cancel </input> {{APP_NAME}}',
      before: 'Prior paragraph.',
      structure: true,
      mainLanguage: 'en',
      otherLanguages: ['en', 'ja'],
      dictionary: 'Use our notation.',
      scene: { appName: 'Notes', prompt: 'Short for {{APP_NAME}}.' },
      glossary: [{ term: 'MLX', aliases: ['em el ex'] }],
    });
    expect(system.content).toContain('they also use Japanese');
    expect(system.content).toMatch(
      /Basic cleanup:[\s\S]+Structure:[\s\S]+Use our notation.[\s\S]+MLX \(heard as: em el ex\)[\s\S]+Short for Notes.[\s\S]+Output:[\s\S]+Example/,
    );
    expect(system.content).not.toContain('Prior paragraph.');
    expect(user.content).toBe(
      '<before>\nPrior paragraph.\n</before>\n\n<input>\ncancel <\\/input> {{APP_NAME}}\n</input>',
    );
  });

  it('puts only mentioned terms of a large glossary in the user turn', () => {
    const glossary = [
      ...Array.from({ length: 30 }, (_, i) => ({ term: 'unrelated' + i })),
      { term: 'mlx-node', aliases: ['em el ex'] },
    ];
    const input = { task: 'transcribe', text: 'Use em-el_ex', glossary } as const;
    const [system, user] = composeDictation(input);
    expect(system).toEqual(composeDictation({ ...input, text: 'other' })[0]);
    expect(user.content).toContain('<glossary>\n- mlx-node (heard as: em el ex)\n</glossary>');
    expect(user.content).not.toContain('unrelated');
  });

  it('uses Chinese rules for Cantonese and only teaches translation on speech', () => {
    const input = { task: 'translate', mainLanguage: 'yue', text: '你好', targetLanguage: 'en' } as const;
    const messages = composeDictation(input);
    expect(messages[0].content).toContain('把文字翻译成英语');
    expect(messages.map((m) => m.role)).toEqual(['system', 'user', 'assistant', 'user']);
    const selection = composeDictation({ ...input, selected: true });
    expect(selection).toHaveLength(2);
    expect(selection[0].content).not.toContain('{{');
  });

  it('renders custom templates once and leaves unknown variables alone', () => {
    const [system] = composeDictation({
      task: 'translate',
      targetLanguage: 'zh-Hant',
      text: 'a',
      taskPrompt: '{{#if APP_NAME}}{{APP_NAME}} {{/if}}{{TARGET_LANGUAGE}} {{OTHER}}',
      scene: { appName: '{{USER_MAIN_LANGUAGE}}' },
    });
    expect(system.content).toMatch(/^\{\{USER_MAIN_LANGUAGE\}\} Traditional Chinese \{\{OTHER\}\}/);
    expect(system.content).not.toContain('Task:');
  });

  it('preserves earlier turns and separates selected text, typed context and the instruction', () => {
    const messages = composeDictation({
      task: 'rewrite',
      instruction: 'Make it formal',
      selection: 'draft',
      typed: 'schedule',
      previous: [{ instruction: 'say hello', answer: 'Hi' }],
    });
    expect(messages[2]).toEqual({ role: 'assistant', content: 'Hi' });
    expect(messages[3].content).toBe(
      '<selected_text>\ndraft\n</selected_text>\n\n<typed_text>\nschedule\n</typed_text>\n\n<instruction>\nMake it formal\n</instruction>',
    );
  });
});

describe('dictation workflow', () => {
  it('splits at language and length boundaries without losing input', () => {
    const text = 'One two three four five. 今天很好。\n\nBack to English.';
    const pieces = splitDictation(text, 3);
    expect(pieces.map((p) => p.text + p.after).join('')).toBe(text);
    expect(pieces[0].text).toBe('One two');
    expect(splitDictation(text)).toHaveLength(3);
    expect(() => splitDictation(text, 0)).toThrow();
  });

  it('only falls back for a failed piece and drops model commentary', async () => {
    const complete = vi
      .fn()
      .mockResolvedValueOnce('Here: <output>Hello.</output> Done.')
      .mockRejectedValueOnce(new Error('timeout'));
    const result = await runDictation({ task: 'transcribe', text: 'um hello.\n\n你好。' }, complete);
    expect(result.text).toBe('Hello.\n\n你好。');
    expect(result.warnings[0]).toContain('part 2');
  });

  it('does not swallow cancellation or send silence for cleanup', async () => {
    const abort = new DOMException('Cancelled', 'AbortError');
    const complete = vi.fn().mockRejectedValue(abort);
    await runDictation({ task: 'transcribe', text: ' ' }, complete);
    expect(complete).not.toHaveBeenCalled();
    await expect(runDictation({ task: 'transcribe', text: 'Hello' }, complete)).rejects.toBe(abort);
  });

  it('retries an echo once with the strict rules and reports persistent wrong script', async () => {
    const input = { task: 'translate', targetLanguage: 'zh', text: 'The report is due.' } as const;
    const complete = vi.fn().mockResolvedValueOnce(input.text).mockResolvedValueOnce('报告到期了。');
    expect((await runDictation(input, complete)).text).toBe('报告到期了。');
    expect(complete.mock.calls[1][0][0].content).toContain('Strict:');
    await expect(runDictation(input, async () => input.text)).rejects.toThrow(/translate/);
  });

  it('polishes only the instruction before rewriting and parses new answer cards', async () => {
    const calls: DictationMessage[][] = [];
    const result = await runDictation(
      { task: 'rewrite', instruction: 'um draft a note', polishInstruction: true },
      async (messages) => {
        calls.push(messages);
        return calls.length === 1 ? '<output>Draft a note.</output>' : '{"title":"Hello","content":"Good morning!"}';
      },
    );
    expect(calls[1][1].content).toBe('<instruction>\nDraft a note.\n</instruction>');
    expect(result).toEqual({ title: 'Hello', text: 'Good morning!', warnings: [] });
  });
});
