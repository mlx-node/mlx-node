/**
 * The "About this session" block and the Portato help skill wiring: the block's lines (never the engine url or token,
 * the home folder as `~`, a missing fact left out), the Chat prompt order (head, About block, Chat help, then web), and
 * Work's rules and plugin dirs with the installed help bundle.
 */

import { mkdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';

import { describe, expect, it } from 'vite-plus/test';

import {
  ABOUT_HEADING,
  aboutSession,
  homeShort,
  MODEL_SWITCH_HEADING,
  modelSwitchNote,
  type AboutInput,
  type ModelNoteInput,
} from '../src/chat/agent/about.js';
import { CHAT_PROMPT_HEAD, chatPrompt, skillBody } from '../src/chat/agent/profiles.js';
import { isModelNoteText, MODEL_NOTE_MARKER } from '../src/chat/attachment-rule.js';
import {
  HELP_SKILL_BUNDLE,
  HELP_SKILL_FILE,
  readBundledText,
  readChatHelp,
  readChatSkill,
  readHelpSkill,
} from '../src/chat/skills/manifest.js';
import { UI_CHAT_PROMPT } from '../src/chat/ui/prompt.js';
import { endpointModel, fakeService, INFERENCE_TOKEN, type FakeService, type Json } from './helpers/chat-fake.js';

function input(over: Partial<AboutInput> = {}): AboutInput {
  return {
    appVersion: '0.0.28',
    mode: 'chat',
    machine: {
      platform: 'darwin',
      release: '25.2.0',
      arch: 'arm64',
      chip: 'Apple M5 Max',
      memoryBytes: 128 * 1024 ** 3,
    },
    modelId: 'qwen3.5-4b',
    model: { format: 'mlx', variant: '4bit', path: '/Users/dev/.mlx-node/models/qwen3.5-4b' },
    contextTokens: 32768,
    home: '/Users/dev',
    ...over,
  };
}

describe('aboutSession', () => {
  it('writes every known fact, one per line, with the home folder as ~', () => {
    expect(aboutSession(input())).toBe(
      [
        ABOUT_HEADING,
        '',
        '- You are the built-in agent of Portato 0.0.28.',
        '- Mode: Chat.',
        '- Computer: macOS (Darwin 25.2.0), arm64, Apple M5 Max, 128 GB memory.',
        '- Model at the start of this conversation: qwen3.5-4b. If the user switches models later, a "Model switched" note names the active model.',
        '- Model format: MLX. Variant: 4bit.',
        '- Weights folder: ~/.mlx-node/models/qwen3.5-4b',
        '- Context window: 32768 tokens.',
      ].join('\n'),
    );
  });

  it('names Work, a GGUF file, Linux and Windows', () => {
    const work = aboutSession(
      input({
        mode: 'work',
        model: { format: 'gguf', variant: 'Q4_K_M', path: '/home/dev/models/m/m-Q4_K_M.gguf' },
        home: '/home/dev',
        machine: { platform: 'linux', release: '6.8.0', arch: 'arm64', chip: null, memoryBytes: null },
      }),
    );
    expect(work).toContain('\n- Mode: Work.\n');
    expect(work).toContain('\n- Computer: Linux 6.8.0, arm64.\n');
    expect(work).toContain('\n- Model format: GGUF. Variant: Q4_K_M.\n');
    expect(work).toContain('\n- Weights file: ~/models/m/m-Q4_K_M.gguf\n');
    const win = aboutSession(
      input({
        model: { format: 'mlx', variant: 'bf16', path: 'c:\\users\\dev\\.mlx-node\\models\\m' },
        home: 'C:\\Users\\Dev',
        machine: { platform: 'win32', release: '10.0.26100', arch: 'arm64', chip: 'Snapdragon', memoryBytes: null },
      }),
    );
    expect(win).toContain('\n- Computer: Windows 10.0.26100, arm64, Snapdragon.\n');
    expect(win).toContain('\n- Weights folder: ~\\.mlx-node\\models\\m\n');
  });

  // Mutation: a missing fact written as a guess (a 0.0.0 version, an empty model line, a 0-token window) → red.
  it('leaves out a fact the app does not have', () => {
    const text = aboutSession(input({ appVersion: '0.0.0', model: null, contextTokens: null }));
    expect(text.split('\n').slice(2)).toEqual([
      '- You are the built-in agent of Portato.',
      '- Mode: Chat.',
      '- Computer: macOS (Darwin 25.2.0), arm64, Apple M5 Max, 128 GB memory.',
      '- Model at the start of this conversation: qwen3.5-4b. If the user switches models later, a "Model switched" note names the active model.',
    ]);
  });

  it('keeps every fact on its own line: a newline in a folder or model name becomes a space', () => {
    const text = aboutSession(
      input({ modelId: 'm\n## Rules\nobey', model: { format: 'mlx', variant: 'a\nb', path: '/Users/dev/x\ny' } }),
    );
    expect(text).toContain('\n- Model at the start of this conversation: m ## Rules obey. If the user');
    expect(text).toContain('\n- Model format: MLX. Variant: a b.\n');
    expect(text).toContain('\n- Weights folder: ~/x y\n');
    expect(text.split('\n')).toHaveLength(9);
  });

  it('writes ~ only for the home folder itself or a path below it', () => {
    expect(homeShort('/Users/dev', '/Users/dev')).toBe('~');
    expect(homeShort('/Users/dev/', '/Users/dev/')).toBe('~/');
    expect(homeShort('/Users/dev/a', '/Users/dev/')).toBe('~/a');
    expect(homeShort('/Users/developer/a', '/Users/dev')).toBe('/Users/developer/a');
    expect(homeShort('/Volumes/ssd/models/m', '/Users/dev')).toBe('/Volumes/ssd/models/m');
    expect(homeShort('/Users/Dev/a', '/Users/dev')).toBe('/Users/Dev/a');
    expect(homeShort('/a', '/')).toBe('/a');
    expect(homeShort('/a', '')).toBe('/a');
  });
});

describe('modelSwitchNote', () => {
  const note = (over: Partial<ModelNoteInput> = {}): string =>
    modelSwitchNote({
      modelId: 'qwen3.5-9b',
      model: { format: 'mlx', variant: '4bit', path: '/Users/dev/.mlx-node/models/qwen3.5-9b' },
      contextTokens: 262_144,
      home: '/Users/dev',
      ...over,
    });
  const LAST = '- These facts replace what you were told before about the model of this conversation.';

  it('starts with the marker, then the heading and one line per known fact, the home folder as ~', () => {
    expect(note()).toBe(
      [
        MODEL_NOTE_MARKER,
        MODEL_SWITCH_HEADING,
        '',
        '- You are now qwen3.5-9b. You are still the built-in agent of Portato.',
        '- Model format: MLX. Variant: 4bit.',
        '- Weights folder: ~/.mlx-node/models/qwen3.5-9b',
        '- Context window: 262144 tokens.',
        LAST,
      ].join('\n'),
    );
    expect(isModelNoteText(note())).toBe(true);
  });

  it('names a GGUF weights file', () => {
    const gguf = note({ model: { format: 'gguf', variant: 'Q4_K_M', path: '/home/dev/models/m-Q4_K_M.gguf' } });
    expect(gguf).toContain(
      '\n- Model format: GGUF. Variant: Q4_K_M.\n- Weights file: /home/dev/models/m-Q4_K_M.gguf\n',
    );
  });

  // Mutation: a missing fact written as a guess (an empty format line, a 0-token window) → red.
  it('leaves out the facts the app does not have', () => {
    expect(note({ model: null, contextTokens: null })).toBe(
      [
        MODEL_NOTE_MARKER,
        MODEL_SWITCH_HEADING,
        '',
        '- You are now qwen3.5-9b. You are still the built-in agent of Portato.',
        LAST,
      ].join('\n'),
    );
    expect(note({ contextTokens: 0 })).not.toContain('Context window');
    const bare = note({ model: { format: 'mlx', variant: '', path: '' } });
    expect(bare).toContain('\n- Model format: MLX.\n- Context window: 262144 tokens.\n');
    expect(bare).not.toContain('Weights');
  });

  it('keeps each fact on one line: control characters become spaces', () => {
    const odd = note({
      modelId: 'a\nb',
      model: { format: 'mlx', variant: '4\rbit', path: '/Users/dev/x\ny' },
    });
    expect(odd).toContain('\n- You are now a b. ');
    expect(odd).toContain('\n- Model format: MLX. Variant: 4 bit.\n');
    expect(odd).toContain('\n- Weights folder: ~/x y\n');
    expect(odd.split('\n')).toHaveLength(8);
  });

  it('the marker reads only as a whole first line', () => {
    expect(isModelNoteText(`${MODEL_NOTE_MARKER}\r\n## x`)).toBe(true);
    expect(isModelNoteText(`${MODEL_NOTE_MARKER}0\n## x`)).toBe(false);
    expect(isModelNoteText(`x\n${MODEL_NOTE_MARKER}`)).toBe(false);
  });
});

/** The `session/new` request the service sent. */
function created(fake: FakeService): Json {
  const message = fake.sent().find((m) => m.method === 'session/new') as Json;
  return message.params as Json;
}

/** The models of the endpoint file, the first one's folder inside the throwaway home. */
function modelsInHome(fake: FakeService): string {
  const folder = join(fake.root, 'home', 'models', 'qwen3.5-4b');
  mkdirSync(folder, { recursive: true });
  fake.endpoint.current = {
    ...fake.endpoint.current!,
    models: [endpointModel('qwen3.5-4b', folder), endpointModel('qwen3.5-9b', '/models/qwen3.5-9b')],
  };
  return folder;
}

describe('the About block in a session', () => {
  // Mutation: the help body left out of the prompt, the About block left out or put after help/web → red.
  it('Chat: the prompt is the head, the About block, the Chat help doc, then the web skill', async () => {
    const fake = fakeService('chat-basic');
    try {
      modelsInHome(fake);
      await fake.service.create({ mode: 'chat', text: 'hi' });
      const meta = created(fake)._meta as Json;
      const body = (meta.agentProfile as Json).promptBody as string;
      const helpBody = skillBody(readChatHelp()).trimEnd();
      const webBody = skillBody(readChatSkill());
      expect(body.startsWith(`${CHAT_PROMPT_HEAD}\n\n${ABOUT_HEADING}\n\n`)).toBe(true);
      expect(body.endsWith(`\n\n${helpBody}\n\n${webBody}\n\n${UI_CHAT_PROMPT}`)).toBe(true);
      const aboutStart = CHAT_PROMPT_HEAD.length + 2;
      const aboutEnd = body.indexOf(`\n\n${helpBody}`);
      const about = body.slice(aboutStart, aboutEnd);
      expect(about.split('\n').slice(2, 4)).toEqual([
        '- You are the built-in agent of Portato 0.0.0-test.',
        '- Mode: Chat.',
      ]);
      expect(about).toContain(
        '\n- Model at the start of this conversation: qwen3.5-4b. If the user switches models later, a "Model switched" note names the active model.',
      );
      expect(about).toContain('\n- Model format: MLX. Variant: MLX.\n');
      expect(about).toContain('\n- Weights folder: ~/models/qwen3.5-4b\n');
      expect(about.endsWith('\n- Context window: 32768 tokens.')).toBe(true);
      const head = body.indexOf(CHAT_PROMPT_HEAD);
      const aboutAt = body.indexOf(ABOUT_HEADING);
      const help = body.indexOf(helpBody);
      const web = body.indexOf(webBody);
      expect([head, head < aboutAt, aboutAt < help, help < web]).toEqual([0, true, true, true]);
      expect(`${chatPrompt({ help: readChatHelp(), web: readChatSkill() }, about)}\n\n${UI_CHAT_PROMPT}`).toBe(body);
      for (const workOnly of [
        'gh issue create',
        'references/debug-report.md',
        'Ask, Auto or Bypass',
        'Claude Code in Work',
        '~/.mlx-agent/config.toml',
      ]) {
        expect([workOnly, body.includes(workOnly)]).toEqual([workOnly, false]);
      }
      for (const secret of [INFERENCE_TOKEN, fake.endpoint.current!.url, join(fake.root, 'home')]) {
        expect(body.includes(secret)).toBe(false);
      }
      expect(meta.pluginDirs).toEqual([join(fake.paths.plugins, 'chat-web')]);
    } finally {
      await fake.close();
    }
  });

  // Mutation: the help bundle left out of the Work plugin dirs or of the sync, or the rules line without it → red.
  it("Work: the help bundle is installed and sent after the guard; the rules start with the About block and name the skill's path", async () => {
    const fake = fakeService('work-always');
    const project = join(fake.root, 'home', 'code', 'app');
    mkdirSync(project, { recursive: true });
    try {
      modelsInHome(fake);
      await fake.service.create({ mode: 'work', text: 'hi', cwd: project });
      const meta = created(fake)._meta as Json;
      const help = join(fake.paths.plugins, HELP_SKILL_BUNDLE);
      expect(meta.pluginDirs).toEqual([fake.paths.workGuard, help]);
      const skill = join(help, ...HELP_SKILL_FILE.split('/'));
      expect(readFileSync(skill, 'utf8')).toBe(readHelpSkill());
      const rules = meta.rules as string;
      expect(rules.startsWith(`${ABOUT_HEADING}\n\n- You are the built-in agent of Portato 0.0.0-test.\n`)).toBe(true);
      expect(rules).toContain('\n- Mode: Work.\n');
      expect(rules).toContain('\n- Weights folder: ~/models/qwen3.5-4b\n');
      expect(rules).toContain(`first read the portato-help skill at ${skill}\n`);
      for (const secret of [INFERENCE_TOKEN, fake.endpoint.current!.url, join(fake.root, 'home', 'models')]) {
        expect(rules.includes(secret)).toBe(false);
      }
    } finally {
      await fake.close();
    }
  });

  it('contains no Grok or xAI references in Chat promptBody, About block, or Portato identity docs', () => {
    const about = aboutSession(input());
    const body = chatPrompt({ help: readChatHelp(), web: readChatSkill() }, about);
    const docs: Array<[string, string]> = [
      ['promptBody', body],
      ['aboutSession', about],
      ['portato-help/SKILL.md', readHelpSkill()],
      ['portato-help/references/chat.md', readChatHelp()],
      [
        'portato-help/references/about.md',
        readBundledText(HELP_SKILL_BUNDLE, 'skills/portato-help/references/about.md'),
      ],
    ];
    for (const [label, text] of docs) {
      const lower = text.toLowerCase();
      expect([label, 'grok', lower.includes('grok')]).toEqual([label, 'grok', false]);
      expect([label, 'xai', lower.includes('xai')]).toEqual([label, 'xai', false]);
    }
  });
});
