/**
 * The skills of Personal: short instructions the agent opens with `skill_open` when a request fits. They ship in the
 * app's own skill bundle and are used only when every file matches the manifest. They are not in the agent's plugin
 * folders and take no names from the user's own skills.
 */

import { defaultSkillsDir, loadManifest, readBundleFile, SkillBundleError } from '../chat/skills/manifest.js';
import type { SkillLine } from './prompts.js';

export const PERSONAL_SKILL_BUNDLE = 'portato-personal';

export interface PersonalSkill extends SkillLine {
  /** The instructions, without the block with the name. */
  body: string;
}

const FENCE = '---\n';

/** One `SKILL.md`: a block with `name` and `description`, each on one line, then the instructions. */
function readSkill(text: string, name: string): PersonalSkill {
  const end = text.indexOf(`\n${FENCE}`, FENCE.length - 1);
  if (!text.startsWith(FENCE) || end === -1) throw new SkillBundleError();
  const fields = new Map<string, string>();
  for (const line of text.slice(FENCE.length, end).split('\n')) {
    const at = line.indexOf(':');
    if (at !== -1) fields.set(line.slice(0, at).trim(), line.slice(at + 1).trim());
  }
  const description = fields.get('description') ?? '';
  const body = text.slice(end + 1 + FENCE.length).trim();
  if (fields.get('name') !== name || description === '' || body === '') throw new SkillBundleError();
  return { name, description, body };
}

/** The shipped skills, in the order of the manifest; throws `SkillBundleError` when a file is not as shipped. */
export function readPersonalSkills(skillsDir: string = defaultSkillsDir()): PersonalSkill[] {
  const bundle = loadManifest(skillsDir).bundles[PERSONAL_SKILL_BUNDLE];
  if (bundle === undefined) throw new SkillBundleError();
  return bundle.skills.map((name) => {
    const file = bundle.files.find((entry) => entry.path === `skills/${name}/SKILL.md`);
    if (file === undefined) throw new SkillBundleError();
    return readSkill(readBundleFile(skillsDir, bundle, file).toString('utf8'), name);
  });
}

/** One line for each skill, for the system prompt. */
export function skillLines(skills: readonly PersonalSkill[]): SkillLine[] {
  return skills.map(({ name, description }) => ({ name, description }));
}
