import { mkdirSync, mkdtempSync, rmSync, symlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';

import { describe, expect, it } from 'vite-plus/test';

import {
  findGgufDraftConflicts,
  findPostDownloadGgufDraftConflicts,
  globSetLacksDraft,
  listExistingGgufDrafts,
  planGgufDrafts,
} from '../src/commands/download-model-helpers.js';

/** Build a minimal valid GGUF v3 header declaring `general.architecture`. */
function makeMinimalGgufHeader(architecture: string): Buffer {
  const key = Buffer.from('general.architecture', 'utf8');
  const val = Buffer.from(architecture, 'utf8');
  const buf = Buffer.alloc(4 + 4 + 8 + 8 + 8 + key.length + 4 + 8 + val.length);
  let off = 0;
  buf.write('GGUF', off, 'ascii');
  off += 4;
  buf.writeUInt32LE(3, off);
  off += 4;
  buf.writeBigUInt64LE(0n, off); // tensor_count
  off += 8;
  buf.writeBigUInt64LE(1n, off); // kv_count
  off += 8;
  buf.writeBigUInt64LE(BigInt(key.length), off);
  off += 8;
  key.copy(buf, off);
  off += key.length;
  buf.writeUInt32LE(8, off); // GGUF_TYPE_STRING
  off += 4;
  buf.writeBigUInt64LE(BigInt(val.length), off);
  off += 8;
  val.copy(buf, off);
  return buf;
}

describe('planGgufDrafts — muse-glimmer', () => {
  const unslothRepo = [
    'README.md',
    'Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf',
    'Muse-Glimmer-1.5-30B-NVFP4.gguf',
    'Muse-Glimmer-1.5-30B-Q4_K_M.gguf',
    'dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf',
    'dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf',
    'dflash/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf',
    'dflash/dflash-Muse-Glimmer-1.5-30B-BF16.gguf',
  ];

  it('adds dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf by default over root Q4_K_M and sibling Q8_0/BF16', () => {
    const target = ['Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf'];
    expect(planGgufDrafts([target], ['muse-glimmer'], unslothRepo, target)).toEqual({
      add: [{ path: 'dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf', weight: target[0] }],
      without: [],
      conflicts: [],
    });
  });

  it('does not add a second draft when the selection already includes one (e.g. -g "*NVFP4*" or explicit Q8_0)', () => {
    const nvfp4Target = ['Muse-Glimmer-1.5-30B-NVFP4.gguf'];
    expect(
      planGgufDrafts([nvfp4Target], ['muse-glimmer'], unslothRepo, [
        ...nvfp4Target,
        'dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf',
      ]),
    ).toEqual({ add: [], without: [], conflicts: [] });

    const xlTarget = ['Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf'];
    expect(
      planGgufDrafts([xlTarget], ['muse-glimmer'], unslothRepo, [
        ...xlTarget,
        'dflash/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf',
      ]),
    ).toEqual({ add: [], without: [], conflicts: [] });
  });

  it('deduplicates a shared draft across multiple selected targets and handles subfolder targets', () => {
    const t1 = ['Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf'];
    const t2 = ['Muse-Glimmer-1.5-30B-NVFP4.gguf'];
    expect(planGgufDrafts([t1, t2], ['muse-glimmer', 'muse-glimmer'], unslothRepo, [...t1, ...t2])).toEqual({
      add: [{ path: 'dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf', weight: t1[0] }],
      without: [],
      conflicts: [],
    });

    const subTarget = ['sub/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf'];
    const subRepo = [
      ...subTarget,
      'sub/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf',
      'sub/dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf',
    ];
    expect(planGgufDrafts([subTarget], ['muse-glimmer'], subRepo, subTarget)).toEqual({
      add: [{ path: 'sub/dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf', weight: subTarget[0] }],
      without: [],
      conflicts: [],
    });
  });

  it('reports conflicts when the selection contains tied best-tier drafts and fails closed on tied repo drafts', () => {
    const target = ['Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf'];
    const tiedRepo = [
      ...target,
      'dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf',
      'dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf',
    ];
    expect(planGgufDrafts([target], ['muse-glimmer'], tiedRepo, tiedRepo)).toEqual({
      add: [],
      without: [],
      conflicts: [
        {
          weight: target[0],
          tied: ['dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf', 'dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf'],
        },
      ],
    });
    expect(planGgufDrafts([target], ['muse-glimmer'], tiedRepo, target)).toEqual({
      add: [],
      without: [
        {
          weight: target[0],
          tied: ['dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf', 'dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf'],
        },
      ],
      conflicts: [],
    });
  });

  it('ignores non-muse-glimmer architectures', () => {
    const target = ['Qwen3.5-9B-UD-Q4_K_XL.gguf'];
    expect(
      planGgufDrafts([target], ['qwen35'], [...target, 'dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf'], target),
    ).toEqual({ add: [], without: [], conflicts: [] });
  });
});

describe('globSetLacksDraft', () => {
  it('detects when a locally downloaded Muse-Glimmer weight is missing its NVFP4 draft companion', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'mlx-download-draft-'));
    try {
      const weight = 'Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf';
      writeFileSync(join(dir, weight), makeMinimalGgufHeader('muse-glimmer'));
      const remotePaths = [
        weight,
        'dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf',
        'dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf',
      ];
      expect(await globSetLacksDraft(dir, [weight], remotePaths, ['*UD-Q4_K_XL*'])).toBe(true);

      mkdirSync(join(dir, 'dflash'), { recursive: true });
      writeFileSync(join(dir, 'dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf'), makeMinimalGgufHeader('dflash'));
      expect(await globSetLacksDraft(dir, [weight], remotePaths, ['*UD-Q4_K_XL*'])).toBe(false);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});

describe('post-download DFlash draft conflict check across runs', () => {
  it('flags a two-run glob conflict when an earlier NVFP4 draft survives alongside a newly selected NVFP4 draft', () => {
    const dir = mkdtempSync(join(tmpdir(), 'mlx-download-draft-two-run-'));
    try {
      const weight = 'Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf';
      const firstDraft = 'dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf';
      const secondDraft = 'dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf';
      const repoPaths = [weight, firstDraft, secondDraft];

      // Run 1: ordinary glob run downloads target + root NVFP4 draft.
      const run1Selected = [weight, firstDraft];
      expect(planGgufDrafts([[weight]], ['muse-glimmer'], repoPaths, run1Selected).conflicts).toEqual([]);
      writeFileSync(join(dir, weight), makeMinimalGgufHeader('muse-glimmer'));
      writeFileSync(join(dir, firstDraft), makeMinimalGgufHeader('dflash'));

      // Run 2: ordinary glob run selects target + dflash/ NVFP4 draft (no pruning).
      const run2Selected = [weight, secondDraft];
      // Single-run plan sees no conflict in run2Selected alone...
      expect(planGgufDrafts([[weight]], ['muse-glimmer'], repoPaths, run2Selected).conflicts).toEqual([]);
      // ...but combining with surviving on-disk drafts detects the same-tier tie before copying.
      const existingDrafts = listExistingGgufDrafts(dir, [[weight]]);
      expect(existingDrafts).toEqual([firstDraft]);
      expect(findGgufDraftConflicts([[weight]], ['muse-glimmer'], [...run2Selected, ...existingDrafts])).toEqual([
        {
          weight,
          tied: [firstDraft, secondDraft],
        },
      ]);

      // If Run 2 prunes the earlier draft (e.g. --complete), no conflict remains.
      const pruned = new Set([firstDraft]);
      const survivingAfterPrune = existingDrafts.filter((path) => !pruned.has(path));
      expect(findGgufDraftConflicts([[weight]], ['muse-glimmer'], [...run2Selected, ...survivingAfterPrune])).toEqual(
        [],
      );
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it('catches auto-planned draft conflicts against a surviving draft while allowing identical or lower-tier drafts', () => {
    const dir = mkdtempSync(join(tmpdir(), 'mlx-download-draft-surviving-'));
    try {
      const weight = 'sub/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf';
      const existingLower = 'sub/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf';
      const existingNvfp4 = 'sub/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf';
      const repoNvfp4 = 'sub/dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf';
      const repoPaths = [weight, repoNvfp4];

      mkdirSync(join(dir, 'sub'), { recursive: true });
      writeFileSync(join(dir, weight), makeMinimalGgufHeader('muse-glimmer'));
      writeFileSync(join(dir, existingLower), makeMinimalGgufHeader('dflash'));

      // Surviving lower-tier Q4_K_M does not conflict with newly added NVFP4.
      const plan = planGgufDrafts([[weight]], ['muse-glimmer'], repoPaths, [weight]);
      expect(plan.add).toEqual([{ path: repoNvfp4, weight }]);
      const afterAdd = [weight, ...plan.add.map(({ path }) => path)];
      expect(
        findGgufDraftConflicts([[weight]], ['muse-glimmer'], [...afterAdd, ...listExistingGgufDrafts(dir, [[weight]])]),
      ).toEqual([]);

      // Adding a same-tier root NVFP4 draft on disk causes a tie with auto-added sub/dflash/ NVFP4.
      writeFileSync(join(dir, existingNvfp4), makeMinimalGgufHeader('dflash'));
      expect(
        findGgufDraftConflicts([[weight]], ['muse-glimmer'], [...afterAdd, ...listExistingGgufDrafts(dir, [[weight]])]),
      ).toEqual([
        {
          weight,
          tied: [existingNvfp4, repoNvfp4],
        },
      ]);

      // Selecting the exact same NVFP4 draft already on disk is never a conflict.
      expect(findGgufDraftConflicts([[weight]], ['muse-glimmer'], [weight, existingNvfp4, existingNvfp4])).toEqual([]);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it('detects ambiguity on a draft-only glob selecting a second same-tier NVFP4 draft beside an installed target', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'mlx-download-draft-only-glob-'));
    try {
      const weight = 'Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf';
      const firstDraft = 'dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf';
      const secondDraft = 'dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf';
      const lowerDraft = 'dflash/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf';
      const remotePaths = [weight, firstDraft, secondDraft, lowerDraft];

      writeFileSync(join(dir, weight), makeMinimalGgufHeader('muse-glimmer'));
      writeFileSync(join(dir, firstDraft), makeMinimalGgufHeader('dflash'));

      // Draft-only selection (`selectedTargets: []`): selecting a second same-tier NVFP4 draft in `dflash/`
      // must discover the installed `muse-glimmer` target from disk and report the tie before copying.
      expect(
        await findPostDownloadGgufDraftConflicts({
          outputDir: dir,
          selectedTargets: [],
          selectedArchitectures: [],
          plannedPaths: [secondDraft],
        }),
      ).toEqual([
        {
          weight,
          tied: [firstDraft, secondDraft],
        },
      ]);

      // Legacy short-circuit check (`globSetLacksDraft`) must also refuse to short-circuit on a conflicting draft-only glob.
      expect(await globSetLacksDraft(dir, [weight, firstDraft], remotePaths, ['*dflash*NVFP4*'])).toBe(true);
      expect(await globSetLacksDraft(dir, [weight, firstDraft], remotePaths, ['dflash/*NVFP4*'])).toBe(true);

      // A lower-tier Q8_0 draft or re-selecting the exact already-installed NVFP4 draft is unambiguous.
      expect(
        await findPostDownloadGgufDraftConflicts({
          outputDir: dir,
          selectedTargets: [],
          selectedArchitectures: [],
          plannedPaths: [lowerDraft],
        }),
      ).toEqual([]);
      expect(
        await findPostDownloadGgufDraftConflicts({
          outputDir: dir,
          selectedTargets: [],
          selectedArchitectures: [],
          plannedPaths: [firstDraft],
        }),
      ).toEqual([]);
      expect(await globSetLacksDraft(dir, [weight, firstDraft], [weight, firstDraft], ['*dflash*NVFP4*'])).toBe(false);

      // Pruning the existing draft (e.g. --complete) or pruning the installed target resolves the conflict.
      expect(
        await findPostDownloadGgufDraftConflicts({
          outputDir: dir,
          selectedTargets: [],
          selectedArchitectures: [],
          plannedPaths: [secondDraft],
          pruneList: [firstDraft],
        }),
      ).toEqual([]);
      expect(
        await findPostDownloadGgufDraftConflicts({
          outputDir: dir,
          selectedTargets: [],
          selectedArchitectures: [],
          plannedPaths: [secondDraft],
          pruneList: [weight],
        }),
      ).toEqual([]);

      // Subfolder layout: `sub/Muse-Glimmer-...` + `sub/dflash-...NVFP4.gguf` vs `sub/dflash/dflash-...NVFP4.gguf`.
      const subWeight = 'sub/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf';
      const subFirstDraft = 'sub/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf';
      const subSecondDraft = 'sub/dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf';
      mkdirSync(join(dir, 'sub'), { recursive: true });
      writeFileSync(join(dir, subWeight), makeMinimalGgufHeader('muse-glimmer'));
      writeFileSync(join(dir, subFirstDraft), makeMinimalGgufHeader('dflash'));
      expect(
        await findPostDownloadGgufDraftConflicts({
          outputDir: dir,
          selectedTargets: [],
          selectedArchitectures: [],
          plannedPaths: [subSecondDraft],
        }),
      ).toEqual([
        {
          weight: subWeight,
          tied: [subFirstDraft, subSecondDraft],
        },
      ]);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it('skips corrupt or non-DFlash local drafts and deduplicates symlink aliases while rejecting valid ties', async () => {
    const dir = mkdtempSync(join(tmpdir(), 'mlx-download-draft-eligibility-'));
    try {
      const weight = 'Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf';
      const rootNvfp4 = 'dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf';
      const nestedNvfp4 = 'dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf';

      writeFileSync(join(dir, weight), makeMinimalGgufHeader('muse-glimmer'));

      // 1. Corrupt/unreadable same-tier root NVFP4 draft alongside a newly selected valid nested NVFP4 draft:
      // must be skipped (matching native discovery), so no false conflict is raised.
      writeFileSync(join(dir, rootNvfp4), Buffer.from('not-a-valid-gguf'));
      expect(listExistingGgufDrafts(dir, [[weight]])).toEqual([]);
      expect(
        await findPostDownloadGgufDraftConflicts({
          outputDir: dir,
          selectedTargets: [[weight]],
          selectedArchitectures: ['muse-glimmer'],
          plannedPaths: [weight, nestedNvfp4],
        }),
      ).toEqual([]);

      // Truncated GGUF magic/version header is also skipped.
      writeFileSync(join(dir, rootNvfp4), Buffer.from('GGUF\x03\x00'));
      expect(listExistingGgufDrafts(dir, [[weight]])).toEqual([]);
      expect(
        await findPostDownloadGgufDraftConflicts({
          outputDir: dir,
          selectedTargets: [[weight]],
          selectedArchitectures: ['muse-glimmer'],
          plannedPaths: [weight, nestedNvfp4],
        }),
      ).toEqual([]);

      // Valid GGUF header with a non-DFlash architecture (e.g. muse-glimmer) is also skipped.
      writeFileSync(join(dir, rootNvfp4), makeMinimalGgufHeader('muse-glimmer'));
      expect(listExistingGgufDrafts(dir, [[weight]])).toEqual([]);
      expect(
        await findPostDownloadGgufDraftConflicts({
          outputDir: dir,
          selectedTargets: [[weight]],
          selectedArchitectures: ['muse-glimmer'],
          plannedPaths: [weight, nestedNvfp4],
        }),
      ).toEqual([]);

      // 2. Valid same-tier root NVFP4 draft (valid DFlash GGUF header) alongside a newly selected nested NVFP4 draft:
      // must still be rejected as ambiguous.
      writeFileSync(join(dir, rootNvfp4), makeMinimalGgufHeader('dflash'));
      expect(listExistingGgufDrafts(dir, [[weight]])).toEqual([rootNvfp4]);
      expect(
        await findPostDownloadGgufDraftConflicts({
          outputDir: dir,
          selectedTargets: [[weight]],
          selectedArchitectures: ['muse-glimmer'],
          plannedPaths: [weight, nestedNvfp4],
        }),
      ).toEqual([
        {
          weight,
          tied: [rootNvfp4, nestedNvfp4],
        },
      ]);

      // 3. Symlink alias pointing to the same canonical valid NVFP4 draft must deduplicate to one draft.
      mkdirSync(join(dir, 'dflash'), { recursive: true });
      let symlinkCreated = false;
      try {
        symlinkSync(join(dir, rootNvfp4), join(dir, nestedNvfp4));
        symlinkCreated = true;
      } catch {
        // Windows without Developer Mode / SeCreateSymbolicLinkPrivilege may refuse file symlinks.
      }
      if (symlinkCreated) {
        expect(listExistingGgufDrafts(dir, [[weight]])).toEqual([rootNvfp4]);
        expect(
          await findPostDownloadGgufDraftConflicts({
            outputDir: dir,
            selectedTargets: [[weight]],
            selectedArchitectures: ['muse-glimmer'],
            plannedPaths: [weight, nestedNvfp4],
          }),
        ).toEqual([]);
      }
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});
