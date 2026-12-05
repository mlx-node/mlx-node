import { mkdir, mkdtemp, rm, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { basename, dirname, join } from 'node:path';

import { downloadFile } from '@huggingface/hub';
import { readGgufHeader, readGgufSourceArchitecture } from '@mlx-node/lm/gguf-metadata';
import { ggufSplitPart, isGgufCompanionName, isGgufEngramName } from '@mlx-node/lm/model-discovery';

interface PlannedGgufTarget {
  parts: string[];
  siblingEngrams: string[];
  parentEngrams: string[];
  usesEngram: boolean;
  stem: string;
  total: number;
  numbers: number[];
}

/**
 * Splash `install/upstream.py` `gguf_target` + `model-check`: before any
 * weight byte is fetched, range-read the header of every selected target GGUF
 * (a split GGUF is one target of all its parts), write the headers to a
 * scratch target directory and run the native header check over it. Throws a
 * refusal naming the target; the native addon is loaded only when a GGUF
 * target is selected.
 */
export async function checkGgufTargets(opts: {
  repo: string;
  revision?: string;
  paths: readonly string[];
  accessToken?: string;
}): Promise<{ targets: string[][]; architectures: string[]; headerBytes: number }> {
  const groups = new Map<string, { stem: string; parts: Map<number, string>; totals: Set<number> }>();
  const engramsByDir = new Map<string, string[]>();
  for (const path of opts.paths) {
    const name = basename(path);
    if (isGgufEngramName(name)) {
      const dir = dirname(path);
      const list = engramsByDir.get(dir) ?? [];
      if (!list.includes(path)) list.push(path);
      engramsByDir.set(dir, list);
      continue;
    }
    if (!name.toLowerCase().endsWith('.gguf') || isGgufCompanionName(name)) continue;
    const split = ggufSplitPart(name);
    const key = `${dirname(path)}\0${split ? `split\0${split.stem}` : `file\0${name}`}`;
    const group = groups.get(key) ?? { stem: split?.stem ?? name, parts: new Map(), totals: new Set() };
    group.parts.set(split?.part ?? 1, path);
    group.totals.add(split?.total ?? 1);
    groups.set(key, group);
  }
  const collectEngramsFor = (folder: string): { sibling: string[]; parent: string[] } => {
    const siblingDir = folder === '.' ? 'engram' : `${folder}/engram`;
    const sibling = [...(engramsByDir.get(siblingDir) ?? [])];
    let parent: string[] = [];
    if (folder !== '.') {
      const parentFolder = dirname(folder);
      const parentDir = parentFolder === '.' ? 'engram' : `${parentFolder}/engram`;
      if (parentDir !== siblingDir) {
        parent = [...(engramsByDir.get(parentDir) ?? [])];
      }
    }
    return { sibling, parent };
  };
  const planned: PlannedGgufTarget[] = [];
  for (const { stem, parts, totals } of groups.values()) {
    const total = Math.max(...totals);
    const numbers = [...parts.keys()].sort((a, b) => a - b);
    const sequentialPrefix = numbers.every((n, i) => n === i + 1);
    if (totals.size === 1 && numbers.length === total && sequentialPrefix) {
      planned.push({
        parts: numbers.map((n) => parts.get(n) as string),
        siblingEngrams: [],
        parentEngrams: [],
        usesEngram: false,
        stem,
        total,
        numbers,
      });
      continue;
    }
    if (totals.size === 1 && total >= 2 && numbers.length === total - 1 && sequentialPrefix) {
      const orderedParts = numbers.map((n) => parts.get(n) as string);
      const { sibling, parent } = collectEngramsFor(dirname(orderedParts[0]!));
      if (sibling.length + parent.length > 0) {
        planned.push({
          parts: orderedParts,
          siblingEngrams: sibling,
          parentEngrams: parent,
          usesEngram: true,
          stem,
          total,
          numbers,
        });
        continue;
      }
    }
    throw new Error(
      `split GGUF ${stem}: the selection holds parts ${numbers.join(', ')} of ${total}; select every part`,
    );
  }
  if (planned.length === 0) return { targets: [], architectures: [], headerBytes: 0 };

  const { checkGgufHeaders } = await import('@mlx-node/core');
  const repo = { type: 'model' as const, name: opts.repo };
  const fetch = async (path: string): Promise<Blob> => {
    const blob = await downloadFile({ repo, path, revision: opts.revision, accessToken: opts.accessToken });
    if (!blob) throw new Error(`${path} disappeared from ${opts.repo}`);
    return blob;
  };
  let headerBytes = 0;
  const targets: string[][] = [];
  const architectures: string[] = [];
  for (const plan of planned) {
    const target = [...plan.parts, ...plan.siblingEngrams, ...plan.parentEngrams];
    const scratch = await mkdtemp(join(tmpdir(), 'mlx-gguf-check-'));
    try {
      const dir = join(scratch, 'target');
      await mkdir(dir);
      const fetchHeader = async (path: string): Promise<Uint8Array> => {
        const blob = await fetch(path);
        const header = await readGgufHeader(
          async (position, length) => new Uint8Array(await blob.slice(position, position + length).arrayBuffer()),
          blob.size,
        );
        headerBytes += header.length;
        return header;
      };
      for (const path of plan.parts) {
        const header = await fetchHeader(path);
        if (path === plan.parts[0]) {
          const arch = await readGgufSourceArchitecture(
            async (position, length) => header.subarray(position, position + length),
            header.length,
          );
          if (plan.usesEngram && arch !== 'qwen4exp') {
            throw new Error(
              `split GGUF ${plan.stem}: the selection holds parts ${plan.numbers.join(', ')} of ${plan.total}; select every part`,
            );
          }
          architectures.push(arch);
        }
        await writeFile(join(dir, basename(path)), header);
      }
      if (plan.siblingEngrams.length > 0) {
        const siblingEngramDir = join(dir, 'engram');
        await mkdir(siblingEngramDir, { recursive: true });
        for (const path of plan.siblingEngrams) {
          await writeFile(join(siblingEngramDir, basename(path)), await fetchHeader(path));
        }
      }
      if (plan.parentEngrams.length > 0) {
        const parentEngramDir = join(scratch, 'engram');
        await mkdir(parentEngramDir, { recursive: true });
        for (const path of plan.parentEngrams) {
          await writeFile(join(parentEngramDir, basename(path)), await fetchHeader(path));
        }
      }
      const folder = dirname(plan.parts[0]!);
      const config = folder === '.' ? 'config.json' : `${folder}/config.json`;
      if (opts.paths.includes(config)) {
        await writeFile(join(dir, 'config.json'), new Uint8Array(await (await fetch(config)).arrayBuffer()));
      }
      try {
        checkGgufHeaders(dir);
      } catch (error) {
        throw new Error(
          `Refusing to download ${target.join(', ')}: ${error instanceof Error ? error.message : String(error)}. No weight was fetched.`,
        );
      }
      targets.push(target);
    } finally {
      await rm(scratch, { recursive: true, force: true });
    }
  }
  return { targets, architectures, headerBytes };
}
