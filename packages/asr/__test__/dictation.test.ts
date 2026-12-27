import { readFileSync } from 'node:fs';

import {
  composeDictation,
  hasSpeech,
  recognizerPrompt,
  replaceAliases,
  runDictation,
  splitDictation,
  transcriptionForm,
  writeHeard,
  type DictationCompletion,
  type DictationInput,
  type DictationMessage,
} from '@mlx-node/asr/dictation';
import { describe, expect, it, vi } from 'vite-plus/test';

/** A model that gives these replies in turn; an Error is thrown. */
function replies(...answers: (string | Error)[]) {
  return vi.fn<DictationCompletion>(async () => {
    const answer = answers.shift();
    if (answer === undefined) throw new Error('unexpected call');
    if (answer instanceof Error) throw answer;
    return answer;
  });
}

/** A model that cleans nothing: every request gets its own text back. */
const echo: DictationCompletion = async (messages) =>
  '<output>' + messages[messages.length - 1].content.slice('<input>\n'.length, -'\n</input>'.length) + '</output>';

const translate = (text: string, targetLanguage: string) => ({ task: 'translate', text, targetLanguage }) as const;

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
    const layers = [
      'Basic cleanup:',
      'Structure:',
      'Use our notation.',
      'MLX (heard as: em el ex)',
      'Short for Notes.',
      'Output:',
      'Example',
    ].map((layer) => system.content.indexOf(layer));
    expect(layers).not.toContain(-1);
    expect(layers).toEqual(layers.toSorted((a, b) => a - b));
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
      taskPrompt:
        '{{#if APP_NAME}}{{APP_NAME}} {{/if}}{{#if TYPED}}typed{{/if}}{{TARGET_LANGUAGE}} {{{OTHER}} {{#if x}}',
      scene: { appName: '{{USER_MAIN_LANGUAGE}}' },
    });
    expect(system.content.split('\n')[0]).toBe('{{USER_MAIN_LANGUAGE}} Traditional Chinese {{{OTHER}} {{#if x}}');
    expect(system.content).not.toContain('Task:');
  });

  it('reads a language by its English name or an old code', () => {
    const compose = (mainLanguage: string, targetLanguage: string) =>
      composeDictation({ task: 'translate', text: 'x', mainLanguage, targetLanguage });
    for (const name of ['Chinese', 'chinese', 'cmn', 'zh_CN']) expect(compose(name, 'ja')).toEqual(compose('zh', 'ja'));
    // English as the target also brings the worked example.
    for (const name of ['English', 'eng']) expect(compose('en', name)).toEqual(compose('en', 'en'));
    expect(compose('en', 'Elvish')[0].content).toContain('Task: translate the text into Elvish.');
    expect(compose('en', 'zh-Hans')[0].content).toContain('Task: translate the text into Simplified Chinese.');
    expect(compose('en', 'zh-TW')[0].content).toContain('Task: translate the text into Traditional Chinese.');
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

describe('splitting and joining', () => {
  it('splits at language and length boundaries without losing input', () => {
    const text = 'One two three four five. 今天很好。\n\nBack to English.';
    const pieces = splitDictation(text, 3);
    expect(pieces.map((p) => p.text + p.after).join('')).toBe(text);
    expect(pieces[0].text).toBe('One two');
    expect(splitDictation(text)).toHaveLength(3);
    expect(() => splitDictation(text, 0)).toThrow('positive integer');
  });

  it('cuts after a sentence with its quotes, not inside a number or an address', () => {
    const text = 'He paid 3.50 at mlx.dev (“yes.”) Then she left.';
    expect(splitDictation(text, 8).map((p) => p.text)).toEqual(['He paid 3.50 at mlx.dev (“yes.”)', 'Then she left.']);
  });

  it('keeps a short text with blank lines in one request', async () => {
    const complete = replies('<output>x</output>');
    await runDictation({ task: 'transcribe', text: 'Hi Anna,\n\nthe report is ready.\n\nThanks.' }, complete);
    expect(complete).toHaveBeenCalledOnce();
  });

  it('sends Thai apart from Chinese', () => {
    expect(splitDictation('ครับ สวัสดี。今天很好。').map((p) => p.text)).toEqual(['ครับ สวัสดี。', '今天很好。']);
  });

  it.each([
    ['Arabic', 'مرحبا ', 301],
    ['Russian', 'отправь отчёт Анне ', 101],
    ['accented French', 'café ', 301],
    ['Hindi', 'कृपया रिपोर्ट भेज दें। ', 80],
    ['Korean', '회의 자료 ', 80],
    ['Thai', 'ประชุมบ่าย ', 40],
    ['closing quotes', 'She said “send it.” ', 80],
    ['numbers', '3,000 ', 301],
    ['Chinese', '今天的会议三点开始，请提前发资料。', 20],
    ['an indented list', '- Ship it tomorrow.\n  - 请勿提前发布。\n', 3],
    ['two languages on a line', 'First line.\nIt is done. 谢谢大家。 ', 3],
  ])('gives %s back with the white space it had', async (_, words, count) => {
    const text = words.repeat(count).trim();
    expect(splitDictation(text).length).toBeGreaterThan(1);
    expect((await runDictation({ task: 'transcribe', text }, echo)).text).toBe(text);
  });

  it('puts an answer that became a list on lines of its own', async () => {
    const complete = replies('<output>- One\n- two three</output>', '<output>四五六。</output>');
    const { text } = await runDictation({ task: 'transcribe', text: 'One two three. 四五六。' }, complete);
    expect(text).toBe('- One\n- two three\n四五六。');
  });

  it.each(['One two three. 嗯。\n\nFour five six.', 'One two three.\n\n嗯。Four five six.'])(
    'keeps the paragraph break around a part that only held fillers: %j',
    async (text) => {
      const complete = replies(
        '<output>One two three.</output>',
        '<output></output>',
        '<output>Four five six.</output>',
      );
      const result = await runDictation({ task: 'transcribe', text }, complete);
      expect(result.text).toBe('One two three.\n\nFour five six.');
    },
  );
});

describe('dictation clean-up', () => {
  const said = 'um so the weekly report is ready, please send it to Anna before five';
  const clean = 'The weekly report is ready. Please send it to Anna before 5.';
  const cleanUp = async (text: string, reply: string, settings?: Partial<DictationInput>) =>
    (await runDictation({ task: 'transcribe', text, ...settings } as DictationInput, async () => reply)).text;

  it.each([
    ['tags with a comment around them', 'Here it is:\n<output>\n' + clean + '\n</output>\nI removed "um".'],
    ['a missing closing tag', '<output>\n' + clean],
    ['a preamble without tags', 'Here is the cleaned up text:\n\n' + clean],
    ['a preamble and a note without tags', 'Sure! I removed the filler words.\n' + clean + '\nNote: "five" is now 5.'],
    ['thoughts that name the tags', '<think>I use <output> tags.</think>\n\n<output>' + clean + '</output>'],
    ['the input tags again', '<output><input>\n' + clean + '\n</input></output>'],
    ['quotes around everything', '"' + clean + '"'],
  ])('reads the text out of %s', async (_, reply) => {
    expect(await cleanUp(said, reply)).toBe(clean);
  });

  it('keeps a last or first sentence of spoken numbers, which shares nothing with its digits', async () => {
    const phone = '我刚才跟他确认过了，他说没有问题。他的电话是13800138000。';
    expect(await cleanUp('我刚才跟他确认过了，他说没有问题。他的电话是一三八零零一三八零零零。', phone)).toBe(phone);
    const price = '3580元。我刚才跟他确认过了，他说没有问题。';
    expect(await cleanUp('三千五百八十元。我刚才跟他确认过了，他说没有问题。', price)).toBe(price);
    // The other sentences have most pairs of letters of "zero one two three".
    const talk =
      'I looked at the budget with Mark this morning. We think the travel part is too high for this quarter. Can you check the hotel prices again and send me a new version?';
    const spoken = 'Call me at four one five five five five zero one two three.';
    const call = 'Call me at 415-555-0123.';
    expect(await cleanUp('So ' + talk + ' ' + spoken, talk + ' ' + call)).toBe(talk + ' ' + call);
    expect(await cleanUp(spoken + ' ' + talk, call + ' ' + talk)).toBe(call + ' ' + talk);
  });

  it('takes an answer in other words whole', async () => {
    expect(await cleanUp(said, 'Bonjour à tous.')).toBe('Bonjour à tous.');
  });

  it('keeps the tags and quotes that the speaker wrote', async () => {
    expect(await cleanUp('wrap it in <output> tags', '<output>Wrap it in <output> tags.</output>')).toBe(
      'Wrap it in <output> tags.',
    );
    expect(await cleanUp('the </output> tag is broken', '<output>The </output> tag is broken.</output>')).toBe(
      'The </output> tag is broken.',
    );
    const two = '<output>one two</output> and <output>three four</output>';
    expect(await cleanUp(two, two)).toBe(two);
    expect(await cleanUp('“send it today”', '<output>“Send it today.”</output>')).toBe('“Send it today.”');
    expect(await cleanUp('say hello then say goodbye', '"Hello" then "goodbye"')).toBe('"Hello" then "goodbye"');
  });

  it('keeps every sentence that a custom prompt asked for', async () => {
    const reply = 'Bonjour à tous.\n' + clean;
    expect(await cleanUp(said, reply, { taskPrompt: 'Start with a greeting.' })).toBe(reply);
    expect(await cleanUp(said, reply)).toBe(clean);
  });

  it('keeps the words of a failed part and says so', async () => {
    const complete = replies('<output>Hello.</output>', new Error('timeout'));
    const result = await runDictation({ task: 'transcribe', text: 'um hello.\n\n你好。' }, complete);
    expect(result.text).toBe('Hello.\n\n你好。');
    expect(result.warnings).toEqual([
      { code: 'kept-original', message: 'Part 2 of 2 was not cleaned up and keeps your original words: timeout' },
    ]);
  });

  it('throws the last model error when no part could be cleaned', async () => {
    const last = new Error('model unloaded');
    const complete = replies(new Error('timeout'), last);
    await expect(runDictation({ task: 'transcribe', text: 'um hello.\n\n你好。' }, complete)).rejects.toBe(last);
    expect(complete).toHaveBeenCalledTimes(2);
  });

  it('does not lose words to an empty answer, but lets fillers go', async () => {
    const run = (text: string, reply: string) => runDictation({ task: 'transcribe', text }, async () => reply);
    for (const reply of ['<output></output>', '', '<think>cut off'])
      expect(await run(said, reply)).toMatchObject({ text: said, warnings: [{ code: 'kept-original' }] });
    expect(await run('um, you know', '<output></output>')).toEqual({ text: '', warnings: [] });
    expect(await run('yes please', '')).toMatchObject({ text: 'yes please', warnings: [{ code: 'kept-original' }] });
    for (const fillers of ['Um, uh... umm', '嗯，那个，啊', 'えーと、あの']) {
      expect(await run(fillers, '<output></output>')).toEqual({ text: '', warnings: [] });
    }
    const [short, chinese] = ['Do not ship.', '明天见。'];
    const both = replies('<output></output>', '<output>' + chinese + '</output>');
    expect(await runDictation({ task: 'transcribe', text: short + ' ' + chinese }, both)).toMatchObject({
      text: short + ' ' + chinese,
      warnings: [{ code: 'kept-original' }],
    });
  });

  it('does not swallow cancellation or send silence for cleanup', async () => {
    const abort = new DOMException('Cancelled', 'AbortError');
    const complete = vi.fn<DictationCompletion>().mockRejectedValue(abort);
    expect(await runDictation({ task: 'transcribe', text: ' ' }, complete)).toEqual({ text: '', warnings: [] });
    expect(complete).not.toHaveBeenCalled();
    await expect(runDictation({ task: 'transcribe', text: 'Hello' }, complete)).rejects.toBe(abort);
    const inPartTwo = vi.fn(complete).mockResolvedValueOnce('<output>Hello.</output>');
    await expect(runDictation({ task: 'transcribe', text: 'um hello.\n\n你好。' }, inPartTwo)).rejects.toBe(abort);
    const polishing = vi.fn<DictationCompletion>(async () => 'Short.').mockRejectedValueOnce(abort);
    await expect(
      runDictation({ task: 'rewrite', instruction: 'um shorter', polishInstruction: true }, polishing),
    ).rejects.toBe(abort);
    const retrying = vi.fn(complete).mockResolvedValueOnce('Hello');
    await expect(runDictation(translate('Hello', 'zh'), retrying)).rejects.toBe(abort);
  });
});

describe('translation', () => {
  it.each([
    ['zh-Hans', 'Deploy Kubernetes and PostgreSQL', '部署 Kubernetes 和 PostgreSQL'],
    [
      'zh',
      'Please review https://github.com/mlx-node/mlx-node/pull/621',
      '请审查 https://github.com/mlx-node/mlx-node/pull/621',
    ],
    ['Chinese', 'Run npm install and restart Docker Desktop', '运行 npm install 并重启 Docker Desktop'],
    ['ko', 'Install Visual Studio Code', 'Visual Studio Code 설치'],
    ['hi', 'Open Google Chrome', 'Google Chrome खोलें'],
    ['zh', 'Doubao', '豆包（Doubao）'],
    ['ja', '人工智能', '人工知能'],
    ['de', 'so', 'also'],
    ['zh', '打开 Chrome 设置', '打开 Chrome 设置'],
  ])('accepts a correct translation into %s at once: %s', async (target, text, answer) => {
    const complete = replies(answer);
    expect(await runDictation(translate(text, target), complete)).toEqual({ text: answer, warnings: [] });
    expect(complete).toHaveBeenCalledOnce();
  });

  it.each([
    ['an echo', 'The report is due.', 'The report is due!'],
    ['the source beside its translation', 'The report is due.', 'The report is due. 报告到期了。'],
    ['other words of the source language', 'The report is due.', 'The report is almost due.'],
    ['Russian', 'Встреча в три часа', 'Встреча в три часа'],
  ])('asks once more with the strict rules after %s, and throws when that stays', async (_, text, reply) => {
    const complete = replies(reply, '报告到期了。');
    expect((await runDictation(translate(text, 'zh'), complete)).text).toBe('报告到期了。');
    expect(complete.mock.calls[1][0][0].content).toContain('Strict:');
    const stubborn = replies(reply, reply);
    await expect(runDictation(translate(text, 'zh'), stubborn)).rejects.toThrow('did not translate');
    expect(stubborn).toHaveBeenCalledTimes(2);
  });

  it('returns an echo it cannot judge with a warning', async () => {
    const echoed = async (text: string, target: string) => {
      const result = await runDictation(translate(text, target), async () => text);
      expect(result.text).toBe(text);
      return result.warnings.map((warning) => warning.code);
    };
    expect(await echoed('The report is due on Friday.', 'es')).toEqual(['maybe-not-translated']);
    // Nothing to translate: a name, a number, a link, or text already in the target language.
    expect(await echoed('OpenAI', 'zh')).toEqual([]);
    expect(await echoed('12:30', 'es')).toEqual([]);
    expect(await echoed('https://github.com/mlx-node', 'zh')).toEqual([]);
    expect(await echoed('The meeting is at three.', 'en')).toEqual([]);
    expect(await echoed('Meet 李雷 at the station.', 'en')).toEqual([]);
    const half = 'Please tell him 明天上午开会 at the office, thank you.';
    expect(await echoed(half, 'en')).toEqual(['maybe-not-translated']);
    await expect(echoed('Hello', 'zh')).rejects.toThrow('did not translate');
    // "No" is Spanish too.
    expect(await echoed('No, no funciona.', 'en')).toEqual(['maybe-not-translated']);
    // Japanese, though most of it is kanji; Chinese with one kana may be right.
    expect(await echoed('東京駅に集合。', 'zh')).toEqual(['maybe-not-translated']);
    expect(await echoed('我用 Visual Studio Code。', 'zh')).toEqual(['maybe-not-translated']);
    for (const target of ['ja', 'ko']) {
      expect(await echoed('请尽快确认会议时间。', target)).toEqual(['maybe-not-translated']);
    }
    expect(await echoed('会議室', 'ja')).toEqual([]);
    // Russian and Ukrainian share a script, not all letters.
    expect(await echoed('Мы встретимся в четверг.', 'uk')).toEqual(['maybe-not-translated']);
    expect(await echoed('Ми зустрінемося в четвер.', 'uk')).toEqual([]);
    expect(await echoed('请尽快确认会议时间。', 'zh-Hant')).toEqual(['maybe-not-translated']);
    expect(await echoed('請盡快確認會議時間。', 'zh-Hans')).toEqual(['maybe-not-translated']);
    expect(await echoed('請盡快確認會議時間。', 'zh-Hant')).toEqual([]);
    expect(await echoed('打开 Chrome 设置', 'zh')).toEqual([]);
    // Names of more words, and a command.
    expect(await echoed('Visual Studio Code', 'zh')).toEqual(['maybe-not-translated']);
    expect(await echoed('npm install', 'ja')).toEqual(['maybe-not-translated']);
  });

  it('returns a brand name in its Latin form with a warning', async () => {
    const run = (text: string, answer: string) => runDictation(translate(text, 'zh-Hans'), async () => answer);
    expect(await run('유튜브', 'YouTube')).toMatchObject({
      text: 'YouTube',
      warnings: [{ code: 'maybe-not-translated' }],
    });
    await expect(run('안녕', 'Hello')).rejects.toThrow('did not translate');
    await expect(run('이 회의는 내일 열립니다.', 'Okay.')).rejects.toThrow('did not translate');
  });

  it('keeps the quotes and the closing tags of the user', async () => {
    const run = async (text: string, reply: string) =>
      (await runDictation(translate(text, 'en'), async () => reply)).text;
    for (const text of [
      '„Guten Morgen, Anna“',
      '»Guten Morgen, Anna«',
      '„Dzień dobry”',
      '«Bonjour Anna»',
      '『おはよう』',
      '《早安》',
    ]) {
      expect(await run(text, '"Good morning, Anna"')).toBe('"Good morning, Anna"');
    }
    expect(await run('<b>名前</b><input></input>', '<b>Name</b><input><\\/input>')).toBe('<b>Name</b><input></input>');
  });

  it('does not refuse a translation because a link has many words', async () => {
    const answer = 'Откройте https://github.com/mlx-node/mlx-node/pull/621';
    const text = 'Open https://github.com/mlx-node/mlx-node/pull/621';
    expect(await runDictation(translate(text, 'ru'), async () => answer)).toEqual({ text: answer, warnings: [] });
  });

  it('keeps a usable first answer when the strict retry fails', async () => {
    const text = 'Restaurant Bristol, Paris';
    for (const second of [new Error('busy'), '']) {
      const result = await runDictation(translate(text, 'fr'), replies(text, second));
      expect(result).toMatchObject({ text, warnings: [{ code: 'maybe-not-translated' }] });
    }
    const wrong = replies('The report is due.', new Error('busy'));
    await expect(runDictation(translate('The report is due.', 'zh'), wrong)).rejects.toThrow('did not translate');
  });

  it('cleans the reply before it judges it', async () => {
    for (const reply of [
      '<think>\nEasy.\n</think>\n\n报告到期了。',
      '<input>\n报告到期了。\n</input>',
      '<output>报告到期了。</output>',
      '“报告到期了。”',
    ])
      expect((await runDictation(translate('The report is due.', 'zh'), replies(reply))).text).toBe('报告到期了。');
  });
});

describe('rewriting', () => {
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

  it('polishes with the vocabulary and passes on what went wrong', async () => {
    const instruction = 'um write to em el ex.\n\n然后结束。';
    const glossary = [{ term: 'MLX', aliases: ['em el ex'] }];
    const complete = replies('<output>Write to MLX.</output>', new Error('busy'), 'Dear MLX');
    const input = { task: 'rewrite', instruction, polishInstruction: true, glossary, mainLanguage: 'zh' } as const;
    expect((await runDictation(input, complete)).warnings.map(({ code }) => code)).toEqual(['kept-original']);
    expect(complete.mock.calls[0][0][0].content).toContain('MLX');
    expect(complete.mock.calls[0][0][0].content).toContain('中文');
    expect(complete.mock.calls[2][0][1].content).toContain('Write to MLX.\n\n然后结束。');
  });

  it('follows the instruction as heard when polishing fails', async () => {
    const complete = replies(new Error('busy'), 'Draft.');
    const input = { task: 'rewrite', instruction: 'um draft a note', polishInstruction: true } as const;
    expect(await runDictation(input, complete)).toMatchObject({
      text: 'Draft.',
      warnings: [{ code: 'kept-original' }],
    });
    expect(complete.mock.calls[1][0][1].content).toContain('um draft a note');
  });

  it.each([
    ['words with braces around it', 'Use {name}: {"title":"Hi","content":"See {name}."} Hope it helps :-}'],
    ['a code fence', '```json\n{\n  "title": "\\"Hi\\"",\n  "content": "See {name}."\n}\n```'],
    ['a second object after it', '{"title":"Hi","content":"See {name}."}\n{"title":"B","content":"Two."}'],
    ['an echoed tag', '{"title":"# Hi","content":"<instruction>\\nSee {name}.\\n</instruction>"}'],
  ])('reads an answer card from %s', async (_, reply) => {
    const result = await runDictation({ task: 'rewrite', instruction: 'write a note' }, async () => reply);
    expect(result).toEqual({ title: 'Hi', text: 'See {name}.', warnings: [] });
  });

  it('accepts raw line breaks and escaped quotes in an answer card', async () => {
    const reply = '{"title":"Note","content":"Hi \\"Anna\\",\n\n\tthe docs are {ready}."}';
    const uneven = await runDictation({ task: 'rewrite', instruction: 'write' }, async () => '{"content":"5\\" }"}');
    expect(uneven.text).toBe('5" }');
    const result = await runDictation({ task: 'rewrite', instruction: 'write a note' }, async () => reply);
    expect(result.text).toBe('Hi "Anna",\n\n\tthe docs are {ready}.');
  });

  it.each([
    [
      'quotes without a backslash',
      '{"title":"引用小明的话","content":"小明说："我明天来。"我很期待。"}',
      '小明说："我明天来。"我很期待。',
    ],
    [
      'a fence and escaped line breaks',
      '```json\n{"title":"对话","content":"客服："您好？"\\n客户："再见。""}```',
      '客服："您好？"\n客户："再见。"',
    ],
    ['a missing last brace', '{"title":"Q","content":"Bye."', 'Bye.'],
  ])('reads a card that is not valid JSON: %s', async (_, reply, text) => {
    const result = await runDictation({ task: 'rewrite', instruction: 'write' }, async () => reply);
    expect(result).toEqual({ text, warnings: [] });
  });

  it('takes an answer that is no card as text', async () => {
    const run = async (reply: string) =>
      (await runDictation({ task: 'rewrite', instruction: 'write a config' }, async () => reply)).text;
    for (const reply of [
      'Set {"user":{"name":"anna"}} in the file.',
      '{"title":"Hi","content":"cut',
      '{"content":"Say "hi" and',
    ]) {
      expect(await run(reply)).toBe(reply);
    }
    await expect(run('{"title":"Hi","content":""}')).rejects.toThrow('Empty rewrite');
  });

  it('drops the tags of the request from a rewrite, unless the user wrote them', async () => {
    const run = async (selection: string, reply: string) =>
      (await runDictation({ task: 'rewrite', instruction: 'make it formal', selection }, async () => reply)).text;
    const formal = 'Dear team, the documents are ready.';
    expect(await run('hey team', '<selected_text>\n' + formal + '\n</selected_text>')).toBe(formal);
    expect(await run('hey team', '<selected_text>\n' + formal)).toBe(formal);
    // "Put it in quotes" is an instruction too.
    expect(await run('hey team', '“' + formal + '”')).toBe('“' + formal + '”');
    const template = '<instruction>Be formal.</instruction> Then answer.';
    expect(await run('hey team', template)).toBe(template);
    const own = '<instruction>Be brief.</instruction>';
    expect(await run('<instruction>be brief</instruction>', own)).toBe(own);
    for (const element of ['<output id="total"></output>', '<output>42</output>']) {
      expect(await run('an HTML output element', element)).toBe(element);
      const card = JSON.stringify({ title: 'Total', content: element });
      const made = await runDictation({ task: 'rewrite', instruction: 'write HTML' }, async () => card);
      expect(made.text).toBe(element);
    }
    // Not an answer card: the user is editing JSON.
    const json = '{"title": "Hi", "content": "Dear team"}';
    expect(await run('{"title": "Hi", "content": "hey team"}', json)).toBe(json);
  });
});

describe('answer limit', () => {
  it('grows with the bytes of the text of each request', async () => {
    const limits = async (input: DictationInput, reply: string) => {
      const complete = vi.fn<DictationCompletion>(async () => reply);
      await runDictation(input, complete);
      return complete.mock.calls.map(([, options]) => options.maxTokens);
    };
    const long = '报告到期。'.repeat(1000); // 15,000 bytes
    expect(await limits({ task: 'transcribe', text: 'Hello there.' }, 'Hello there.')).toEqual([4096]);
    expect(await limits({ task: 'transcribe', text: long, pieceWords: 5000 }, long)).toEqual([45_000]);
    expect(await limits(translate(long, 'en'), 'The report is due.')).toEqual([45_000]);
    expect(await limits({ task: 'rewrite', instruction: 'write a long story' }, 'Once.')).toEqual([32_768]);
    const rewrite = { task: 'rewrite', instruction: 'shorter', selection: long, typed: 'note' } as const;
    expect(await limits(rewrite, 'Short.')).toEqual([45_033]);
    const previous = [{ instruction: 'write', answer: long }];
    expect(await limits({ task: 'rewrite', instruction: 'longer', previous }, 'Long.')).toEqual([45_033]);
  });
});

describe('vocabulary', () => {
  it('writes the term for what the speech model heard', () => {
    const glossary = [
      { term: 'Auralink', aliases: ['Or Link', 'aura link', '奥拉', '奥拉林克'] },
      { term: 'VoxtNew', aliases: ['Vox Tunew', 'Vox New', 'Vox'] },
      { term: 'Pixcall', aliases: ['pixcall', ''] },
      { term: 'ActNow', aliases: ['Or Link'] },
      { term: 'New Vox', aliases: ['nv'] },
      { term: 'Ram', aliases: ['राम'] },
      { term: ' ', aliases: ['the'] },
    ];
    for (const [heard, written] of [
      ['discuss the or  link launch', 'discuss the Auralink launch'],
      ['OR LINK, then Vox Tunew.', 'Auralink, then VoxtNew.'],
      ['Vox New和Vox都是', 'VoxtNew和VoxtNew都是'],
      ['Voxel and Door Link stay, Or Linked too', 'Voxel and Door Link stay, Or Linked too'],
      ['奥拉林克和奥拉的版本', 'Auralink和Auralink的版本'],
      // A vowel sign goes on with the word.
      ['राम ने रामायण पढ़ी।', 'Ram ने रामायण पढ़ी।'],
      // A term that is right already stays, also when it holds an alias.
      ['a New Vox, pixcall and voxtnew', 'a New Vox, pixcall and voxtnew'],
    ]) {
      expect(replaceAliases(heard, glossary)).toBe(written);
      expect(replaceAliases(written, glossary)).toBe(written);
    }
    expect(replaceAliases('Or Link')).toBe('Or Link');
  });

  it('leaves contractions alone and finds words in Thai', () => {
    const glossary = [
      { term: 'Dawn', aliases: ['Don'] },
      { term: 'Voxt', aliases: ['วอกซ์'] },
      { term: 'Ka', aliases: ['ก'] },
    ];
    expect(replaceAliases("I don't know if Don's plan works, they don’t. Don'll see.", glossary)).toBe(
      "I don't know if Dawn's plan works, they don’t. Dawn'll see.",
    );
    expect(replaceAliases('เปิดแอปวอกซ์ครับ', glossary)).toBe('เปิดแอปVoxtครับ');
    // A vowel sign belongs to the letter before it.
    expect(replaceAliases('กิน', glossary)).toBe('กิน');
  });

  it('gives the speech model the terms without aliases, up to its limit', () => {
    const term = (value: string) => ({ term: value, aliases: ['wrong'] });
    expect(recognizerPrompt(['VoxtNew', 'Kubernetes', 'voxtnew', '  火山 \n引擎 ', ' '].map(term))).toBe(
      'VoxtNew\nKubernetes\n火山 引擎',
    );
    expect(recognizerPrompt([])).toBeUndefined();
    expect(recognizerPrompt()).toBeUndefined();
    // 42 characters with the line break, which a form sends as two; characters outside the BMP count once.
    const many = Array.from({ length: 200 }, (_, i) => term('𠀀'.repeat(37) + String(i).padStart(3, '0')));
    const prompt = recognizerPrompt(many) ?? '';
    expect(Array.from(prompt).length).toBe(3976);
    expect(prompt.split('\n')).toHaveLength(97);
  });
});

describe('the request to the speech model', () => {
  const clip = (seconds: number) => new Uint8Array(seconds * 32_000);
  const form = (mainLanguage?: string, capabilities = {}, seconds = 1) =>
    transcriptionForm(clip(seconds), { id: 'speech', capabilities }, { mainLanguage, glossary: [{ term: 'MLX' }] });

  it('names the main language only where the model takes speech for English', () => {
    for (const [main, language] of [
      ['zh-Hant', 'zh'],
      ['Cantonese', 'yue'],
      ['ja', 'ja'],
      ['ko-KR', 'ko'],
      ['en', null],
      ['de', null],
      ['uk', null],
      [undefined, null],
    ] as const) {
      expect(form(main).get('language')).toBe(language);
    }
  });

  it('asks a model only for what it can take', () => {
    const cohere = { family: 'cohere_asr_v2', languages: ['en', 'zh'] };
    expect(form('zh', cohere).get('language')).toBe('zh');
    expect(form('yue', cohere).get('language')).toBeNull();
    expect(form('zh', cohere).get('prompt')).toBeNull();
    expect(form('zh').get('prompt')).toBe('MLX');
  });

  it('leaves room for scripts that need many tokens', () => {
    const limit = (seconds: number) => JSON.parse(form('hi', {}, seconds).get('sampling') as string).max_tokens;
    expect([1, 60, 600].map(limit)).toEqual([256, 60 * 28 + 64, 16_384]);
  });
});

describe('what the speech model heard', () => {
  it('is written in the Chinese script of the user, before the vocabulary', async () => {
    const glossary = [{ term: 'Voxt', aliases: ['軟體'] }];
    const heard = '这个软体的设定在里面。';
    expect(await writeHeard(heard, { mainLanguage: 'zh-Hant' })).toBe('這個軟體的設定在裡面。');
    expect(await writeHeard(heard, { mainLanguage: 'zh-Hant', glossary })).toBe('這個Voxt的設定在裡面。');
    expect(await writeHeard('我哋喺里面开会。', { mainLanguage: 'yue' })).toBe('我哋喺裏面開會。');
    for (const mainLanguage of ['zh-Hans', 'zh', 'en', undefined]) {
      expect(await writeHeard(heard, { mainLanguage })).toBe(heard);
    }
    // Japanese has characters of its own.
    expect(await writeHeard('会議室は国の中です。', { mainLanguage: 'zh-Hant' })).toBe('会議室は国の中です。');
  });
});

describe('a recording without speech', () => {
  const RATE = 16_000;
  const speech = readFileSync(new URL('../../../examples/audio-ask-16k.wav', import.meta.url));

  /** A PCM16 WAV of `at`, a sample from -1 to 1 for each moment in seconds. */
  function wav(seconds: number, at: (time: number) => number, channels = 1, bits = 16): Uint8Array {
    const count = Math.floor(seconds * RATE) * channels;
    const out = Buffer.alloc(44 + count * 2);
    out.write('RIFF', 0);
    out.writeUInt32LE(out.length - 8, 4);
    out.write('WAVEfmt ', 8);
    out.writeUInt32LE(16, 16);
    out.writeUInt16LE(1, 20);
    out.writeUInt16LE(channels, 22);
    out.writeUInt32LE(RATE, 24);
    out.writeUInt16LE(bits, 34);
    out.write('data', 36);
    out.writeUInt32LE(count * 2, 40);
    for (let i = 0; i < count; i++) {
      // All of it is in the last channel.
      const sample = i % channels === channels - 1 ? at(Math.floor(i / channels) / RATE) : 0;
      out.writeInt16LE(Math.round(sample * 32767), 44 + i * 2);
    }
    return out;
  }
  /** The same sound after a `LIST` part, in the middle of a larger buffer. */
  const withNote = (clip: Uint8Array) =>
    new Uint8Array(
      Buffer.concat([Buffer.alloc(5), clip.subarray(0, 12), Buffer.from('LIST\x03\0\0\0abc\0'), clip.subarray(12)]),
    ).subarray(5);
  let seed = 1;
  const noise = () => ((seed = (seed * 48_271) % 2_147_483_647) / 2_147_483_647) * 2 - 1;
  const hum = (time: number) => 0.04 * Math.sin(2 * Math.PI * 50 * time);
  /** Four syllables a second. */
  const voice = (time: number) => Math.sin(2 * Math.PI * 300 * time) * Math.max(0, Math.sin(8 * Math.PI * time));

  it.each<[string, Uint8Array]>([
    ['digital silence', wav(2, () => 0)],
    ['a clip shorter than a frame', wav(0.01, () => 0.5)],
    ['the noise of a room', wav(2, () => 0.003 * noise())],
    ['a steady fan', wav(2, () => 0.03 * noise())],
    ['hum', wav(2, hum)],
    ['a microphone that is off zero', wav(2, () => 0.03 + 0.002 * noise())],
    ['a file with another part of odd size, read at an offset', withNote(wav(2, () => 0.003 * noise()))],
    ['a key click', wav(2, (time) => (time > 1 && time < 1.02 ? 0.5 : 0.002) * noise())],
  ])('hears no speech in %s', (_name, clip) => {
    expect(hasSpeech(clip)).toBe(false);
  });

  it.each<[string, Uint8Array]>([
    ['a person', speech],
    ['a sound that the hum filter takes out', wav(2, (time) => 0.02 * voice(time / 10))],
    ['a quiet voice', wav(2, (time) => 0.02 * voice(time) + 0.002 * noise())],
    ['a voice under hum', wav(2, (time) => 0.02 * voice(time) + hum(time))],
    ['a voice on the second channel', wav(2, (time) => 0.02 * voice(time), 2)],
    ['a WAV that is not PCM16', wav(2, () => 0, 1, 24)],
    ['another file', Buffer.from('OggS')],
  ])('hears speech in %s', (_name, clip) => {
    expect(hasSpeech(clip)).toBe(true);
  });
});
