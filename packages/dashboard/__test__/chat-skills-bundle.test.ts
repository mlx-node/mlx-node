/**
 * The skills bundle as shipped: every file on disk is in the manifest with its hash and size and nothing else is;
 * only allowed paths, no links, size and count caps; each SKILL.md has its folder's name and a description, no
 * `allowed-tools`, no pointer to an install file and no install or login step.
 */

import { createHash } from 'node:crypto';
import { lstatSync, readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';

import { describe, expect, it } from 'vite-plus/test';

import { chatPrompt, skillBody } from '../src/chat/agent/profiles.js';
import { SENT_CODES } from '../src/chat/browser/result-text.js';
import { PERSONAL_TOOL_NAMES } from '../src/chat/personal/args.js';
import {
  BUNDLED_SKILL_NAMES,
  bundlePathSegments,
  defaultSkillsDir,
  loadManifest,
  MAX_BUNDLE_FILES,
  MAX_SKILL_FILE_BYTES,
  readChatHelp,
  readChatSkill,
  readHelpSkill,
} from '../src/chat/skills/manifest.js';
import { readPersonalSkills } from '../src/personal/skills.js';

const SKILLS = defaultSkillsDir();
const manifest = loadManifest(SKILLS);
const FORBIDDEN = ['firecrawl login', '--api-key', 'npm install -g', 'npm i -g', '@latest'];

function walk(dir: string, prefix = ''): string[] {
  const out: string[] = [];
  for (const entry of readdirSync(dir, { withFileTypes: true })) {
    const rel = prefix === '' ? entry.name : `${prefix}/${entry.name}`;
    if (entry.isDirectory()) out.push(...walk(join(dir, entry.name), rel));
    else out.push(rel);
  }
  return out;
}

/** The frontmatter lines between the first two `---` lines. */
function frontmatter(text: string): string[] {
  const lines = text.split('\n');
  if (lines[0] !== '---') return [];
  const end = lines.indexOf('---', 1);
  return end === -1 ? [] : lines.slice(1, end);
}

function fieldOf(lines: string[], name: string): string | null {
  const at = lines.findIndex((l) => l.startsWith(`${name}:`));
  if (at === -1) return null;
  const value = lines[at]!.slice(name.length + 1).trim();
  if (value !== '|' && value !== '>') return value;
  const block: string[] = [];
  for (const line of lines.slice(at + 1)) {
    if (!line.startsWith('  ')) break;
    block.push(line.trim());
  }
  return block.join(' ');
}

describe('skills bundle', () => {
  it('ships the app bundles: chat-web, portato, portato-browser and portato-personal', () => {
    expect(Object.keys(manifest.bundles).sort()).toEqual([
      'chat-web',
      'portato',
      'portato-browser',
      'portato-personal',
    ]);
    expect(manifest.bundles['chat-web']!.skills).toEqual(['web-tools']);
    expect(manifest.bundles['chat-web']!.upstream).toBeNull();
    expect(manifest.bundles.portato!.skills).toEqual(['portato-help']);
    expect(manifest.bundles.portato!.upstream).toBeNull();
    expect(manifest.bundles['portato-browser']!.skills).toEqual(['browser-tools']);
    expect(manifest.bundles['portato-browser']!.upstream).toBeNull();
    expect(manifest.bundles['portato-personal']!.upstream).toBeNull();
    // The skills of Personal are in no agent's plugin folder, so a user's own skill may have the same name.
    const { 'portato-personal': _personal, ...plugins } = manifest.bundles;
    const allSkills = Object.values(plugins).flatMap((b) => b.skills);
    expect([...new Set(allSkills)].sort()).toEqual([...BUNDLED_SKILL_NAMES].sort());
    expect(allSkills.length).toBe(BUNDLED_SKILL_NAMES.length);
  });

  for (const [id, bundle] of Object.entries(manifest.bundles)) {
    describe(id, () => {
      const root = join(SKILLS, bundle.root);

      it('holds exactly the manifest files, each with its hash and size, no link, within the caps', () => {
        const onDisk = walk(root).sort();
        expect(onDisk).toEqual(bundle.files.map((f) => f.path).sort());
        expect(bundle.files.length).toBeLessThanOrEqual(MAX_BUNDLE_FILES);
        for (const file of bundle.files) {
          expect([file.path, bundlePathSegments(file.path) !== null]).toEqual([file.path, true]);
          const path = join(root, file.path);
          expect(lstatSync(path).isFile()).toBe(true);
          const data = readFileSync(path);
          expect([file.path, data.length, createHash('sha256').update(data).digest('hex')]).toEqual([
            file.path,
            file.bytes,
            file.sha256,
          ]);
          expect(data.length).toBeLessThanOrEqual(MAX_SKILL_FILE_BYTES);
        }
      });

      it('lists one SKILL.md per skill, named as its folder, with a description and no allowed-tools', () => {
        const skillFiles = bundle.files.filter((f) => f.path.endsWith('/SKILL.md')).map((f) => f.path);
        expect(skillFiles.sort()).toEqual(bundle.skills.map((s) => `skills/${s}/SKILL.md`).sort());
        for (const path of skillFiles) {
          const text = readFileSync(join(root, path), 'utf8');
          const front = frontmatter(text);
          expect([path, fieldOf(front, 'name')]).toEqual([path, path.split('/')[1]]);
          expect((fieldOf(front, 'description') ?? '').length).toBeGreaterThan(20);
          expect([path, front.some((l) => l.startsWith('allowed-tools'))]).toEqual([path, false]);
        }
      });

      it('names no install file and no install or login step', () => {
        for (const file of bundle.files.filter((f) => f.path.endsWith('.md'))) {
          const text = readFileSync(join(root, file.path), 'utf8');
          expect([file.path, text.includes('rules/')]).toEqual([file.path, false]);
          for (const word of FORBIDDEN)
            expect([file.path, word, text.includes(word)]).toEqual([file.path, word, false]);
        }
      });
    });
  }

  it('browser-tools: the Errors table has a row for each code of a step that may have gone through', () => {
    const text = readFileSync(join(SKILLS, 'own/portato-browser/skills/browser-tools/SKILL.md'), 'utf8');
    const lines = text.split('\n');
    const codes = lines
      .slice(lines.indexOf('## Errors'))
      .filter((line) => line.startsWith('| ') && !line.startsWith('| Code ') && !line.startsWith('| ---'))
      .flatMap((line) => line.split(' | ')[0]!.slice(2).split(', '));
    for (const code of SENT_CODES) expect([code, codes.includes(code)]).toEqual([code, true]);
  });

  it('browser-tools: R8 page-changed wording: the row does not say another site, since a reload also answers it', () => {
    const text = readFileSync(join(SKILLS, 'own/portato-browser/skills/browser-tools/SKILL.md'), 'utf8');
    const row = text.split('\n').find((line) => line.startsWith('| page-changed | '));
    expect(row).toBeDefined();
    expect(row).not.toContain('another site');
  });

  it('browser-tools: R18 H-2 "changed: nothing" is no change seen, not a failed step; a step that sends is checked before it is repeated', () => {
    const text = readFileSync(join(SKILLS, 'own/portato-browser/skills/browser-tools/SKILL.md'), 'utf8');
    const flat = text
      .split('\n')
      .map((line) => line.trim())
      .join(' ');
    expect(flat).not.toContain('did not work');
    expect(flat).toContain('"nothing" means no change was seen in the address, title, items or messages.');
    expect(flat).toContain('It does not mean the step failed');
    expect(flat).toContain('Before you repeat a step that sends, buys, books, posts or deletes, check whether it went');
  });

  it('browser-tools: R19 B-3 a Tab goes only while the page has the focus; else a press answers not-clickable and a type leaves it out', () => {
    const text = readFileSync(join(SKILLS, 'own/portato-browser/skills/browser-tools/SKILL.md'), 'utf8');
    const flat = text
      .split('\n')
      .map((line) => line.trim())
      .join(' ');
    expect(flat).toContain('Tab and Shift+Tab go only while the page has the focus.');
    expect(flat).toContain('a press answers not-clickable');
    expect(flat).toContain('a type leaves the key out (no "and pressed Tab")');
  });

  it('browser-tools: R22 T-1 a Tab is declined whenever the app cannot give the tab the keyboard, not only while the user types', () => {
    const text = readFileSync(join(SKILLS, 'own/portato-browser/skills/browser-tools/SKILL.md'), 'utf8');
    const flat = text
      .split('\n')
      .map((line) => line.trim())
      .join(' ');
    expect(flat).not.toContain('While the user is typing in Portato, a press');
    expect(flat).toContain(
      'When Portato cannot give the tab the keyboard (the user is typing in the app, or the tab is not in front), a press answers not-clickable',
    );
  });

  it('browser-tools: R22 A-1 a ref from an older page answers page-changed or stale-ref, and the item is picked again from the fresh list', () => {
    const text = readFileSync(join(SKILLS, 'own/portato-browser/skills/browser-tools/SKILL.md'), 'utf8');
    const lines = text.split('\n');
    expect(lines).toContain(
      '- [eN] is a ref. Pass it as "ref": "eN". Refs from an older page fail with BROWSER_ERROR page-changed or stale-ref;',
    );
    expect(lines).toContain('  pick the item again from the fresh list in that result.');
    const row = lines.find((line) => line.startsWith('| page-changed | '));
    expect(row).toBe('| page-changed | The page changed. Read the new list and pick the item again from it. |');
  });

  it('portato-help: R28 H-1 the help names the browser tab in Peek, its first ask, mail-read ask, Take over, Hand back and Stop', () => {
    const chat = readChatHelp(SKILLS).split('\n');
    expect(chat.some((line) => line.includes('sees only attachments'))).toBe(false);
    expect(chat).toContain(
      "- Browser tab (Portato desktop app): Chat can open, click, type and read web pages in a tab the user watches in Peek, the side pane. The first click, typing or key on a site in a turn asks the user first; after a mail read with Ask before web search on, every browser_open and browser_type asks too. The bar under the tab's toolbar has Take over (the user uses the page and the agent waits), Hand back (the agent goes on from that page) and Stop (the agent stops browsing for this turn).",
    );
    const help = readHelpSkill(SKILLS).split('\n');
    expect(help.some((line) => line.includes('You see only what the user attaches'))).toBe(false);
    expect(help).toContain(
      '- Chat: no shell, no file access. You see what the user attaches and, in the Portato desktop app, the pages you open in a browser tab. You can search the web only when the user turned on a provider, and read mail only when Gmail is connected for Chat.',
    );
    expect(help).toContain(
      '- Work: you run in a folder the user chose. You can read and edit files, run commands, use MCP servers and, in the Portato desktop app, use a browser tab, as the permission mode allows.',
    );
    expect(help).toContain(
      "- Browser tab, in Chat and Work (Portato desktop app): you open, click, type and read web pages in a tab the user watches in Peek, the side pane. The first click, typing or key on a site in a turn asks the user first; in Work's Bypass mode it does not ask, except after a mail read with Ask before web search on, when every browser_open and browser_type asks in every mode including Bypass. The bar under the tab's toolbar has Take over (the user uses the page and you wait), Hand back (you go on from that page) and Stop (you stop browsing for this turn).",
    );
  });

  it('portato-personal: a tool stands there with the full name, the only one that a call finds', () => {
    const short = new RegExp(`\\b(?:${[...PERSONAL_TOOL_NAMES, 'web_search', 'web_fetch'].join('|')})\\b`, 'g');
    for (const { name, body } of readPersonalSkills(SKILLS)) expect([name, body.match(short)]).toEqual([name, null]);
  });

  it('portato-personal: a routine is proposed at once, and its card is the only question', () => {
    const { body } = readPersonalSkills(SKILLS).find(({ name }) => name === 'make-a-routine')!;
    const steps = body.split('\n').filter((line) => /^\d\. /.test(line));
    expect(steps[1]).toMatch(/^2\. Propose it at once/);
    expect(steps[3]).toMatch(/^4\. .*offer to do it once now/);
    expect(body).not.toContain('Ask if they want it');
  });

  it('portato-personal: a page is opened only by a session that can', () => {
    const { body } = readPersonalSkills(SKILLS).find(({ name }) => name === 'watch-something')!;
    expect(body).toContain('if you have mlx_web__web_fetch,');
    expect(body).toContain('If you do not have it, go to step 3');
  });

  it('the Chat prompt ends with the web-tools skill body, byte for byte', () => {
    const help = readChatHelp(SKILLS);
    const web = readChatSkill(SKILLS);
    expect(chatPrompt({ help, web }).endsWith(skillBody(web))).toBe(true);
    expect(chatPrompt({ help, web }, '## About this session\n\n- Mode: Chat.').endsWith(skillBody(web))).toBe(true);
  });
});
