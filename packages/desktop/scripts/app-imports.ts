/**
 * Proof, from the packaged files alone, that the app bundle is whole. Chunk names are content hashes that no fixed
 * file list can carry, so a chunk lost between staging and an installer shows up only as an import that leads
 * nowhere: this walks every script under `app/dist` and follows its relative imports.
 */

import { existsSync, readdirSync, readFileSync, statSync } from 'node:fs';
import { dirname, extname, isAbsolute, join, relative, resolve, sep } from 'node:path';

// Rolldown's parser, from the same native binding `vite-plus/pack` bundles the app with.
import { parseAst } from 'vite-plus';

const SCRIPT_EXTENSIONS = new Set(['.js', '.mjs', '.cjs']);

const IMPORT_NODES = new Set([
  'ImportDeclaration',
  'ExportNamedDeclaration',
  'ExportAllDeclaration',
  'ImportExpression',
]);

/** Specifiers of static imports, re-exports and string-literal `import()` calls. A `require()` is none of these. */
export function importSpecifiers(program: unknown): string[] {
  const found: string[] = [];
  const stack: unknown[] = [program];
  for (let node = stack.pop(); node !== undefined; node = stack.pop()) {
    if (node === null || typeof node !== 'object') continue;
    if (Array.isArray(node)) {
      for (const item of node) stack.push(item);
      continue;
    }
    const record = node as Record<string, unknown>;
    if (typeof record.type === 'string' && IMPORT_NODES.has(record.type)) {
      const source = record.source as { type?: unknown; value?: unknown } | null | undefined;
      const value = source?.type === 'Literal' ? source.value : undefined;
      if (typeof value === 'string') found.push(value);
    }
    for (const value of Object.values(record)) {
      if (value !== null && typeof value === 'object') stack.push(value);
    }
  }
  return found;
}

const FUNCTION_NODES = new Set(['FunctionDeclaration', 'FunctionExpression', 'ArrowFunctionExpression']);

/** Whether a callee is what rolldown writes for a `require` it leaves external: `__require` or `(__require())`. */
function isExternalRequire(callee: unknown): boolean {
  const node = callee as { type?: unknown; name?: unknown; expression?: unknown; callee?: unknown };
  if (node.type === 'ParenthesizedExpression') return isExternalRequire(node.expression);
  if (node.type === 'CallExpression') return isExternalRequire(node.callee);
  return node.type === 'Identifier' && node.name === '__require';
}

/**
 * Packages a chunk only probes for: every external `require()` of one runs directly inside a `try` that has a `catch`. A `try` around a function does not count for the calls in
 * its body, because the function can run after the `try` is left.
 */
export function probedPackages(program: unknown): Set<string> {
  const probed = new Set<string>();
  const needed = new Set<string>();
  const stack: Array<[node: unknown, caught: boolean]> = [[program, false]];
  for (let next = stack.pop(); next !== undefined; next = stack.pop()) {
    const [node, caught] = next;
    if (node === null || typeof node !== 'object') continue;
    if (Array.isArray(node)) {
      for (const item of node) stack.push([item, caught]);
      continue;
    }
    const record = node as Record<string, unknown>;
    if (record.type === 'CallExpression') {
      const [argument] = record.arguments as Array<{ type?: unknown; value?: unknown }>;
      if (typeof argument?.value === 'string' && isExternalRequire(record.callee)) {
        (caught ? probed : needed).add(argument.value);
      }
    }
    const inherited = caught && !FUNCTION_NODES.has(record.type as string);
    for (const [key, value] of Object.entries(record)) {
      const catches = record.type === 'TryStatement' && key === 'block' && record.handler != null;
      stack.push([value, catches || inherited]);
    }
  }
  return new Set([...probed].filter((name) => !needed.has(name)));
}

/**
 * One message per script under `appDir/dist` that does not parse, and per relative import in one that names no
 * file inside `appDir`.
 */
export function brokenAppImports(appDir: string): string[] {
  const dist = join(appDir, 'dist');
  if (!existsSync(dist)) return [];
  const appRelative = (path: string): string => relative(appDir, path).split(sep).join('/');
  const files = readdirSync(dist, { recursive: true, withFileTypes: true })
    .filter((entry) => entry.isFile() && SCRIPT_EXTENSIONS.has(extname(entry.name)))
    .map((entry) => join(entry.parentPath, entry.name))
    .sort();
  const problems: string[] = [];
  for (const file of files) {
    let program: unknown;
    try {
      program = parseAst(
        readFileSync(file, 'utf8'),
        { lang: 'js', sourceType: file.endsWith('.cjs') ? 'commonjs' : 'module' },
        file,
      );
    } catch (error) {
      const reason = (error instanceof Error ? error.message : String(error)).split('\n').slice(0, 2).join(' ');
      problems.push(`${appRelative(file)} does not parse: ${reason}`);
      continue;
    }
    for (const specifier of importSpecifiers(program)) {
      if (!specifier.startsWith('./') && !specifier.startsWith('../')) continue;
      const target = resolve(dirname(file), specifier);
      const inside = relative(appDir, target);
      const escapes = inside === '..' || inside.startsWith(`..${sep}`) || isAbsolute(inside);
      if (escapes || !existsSync(target) || !statSync(target).isFile()) {
        problems.push(`${appRelative(file)} imports ${specifier}, which is not a file in the app`);
      }
    }
  }
  return problems;
}
