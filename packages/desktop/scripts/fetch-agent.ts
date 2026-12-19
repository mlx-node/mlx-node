/**
 * Download the prebuilt `mlx-agent` release binary into `out/agent/mlx-agent`
 * (`mlx-agent.exe` on Windows), where the package scripts take it from.
 *
 *   yarn oxnode packages/desktop/scripts/fetch-agent.ts
 *
 * The release workflow runs this BEFORE `package.ts --sign` so a fetch failure
 * costs seconds, not a signed-then-broken bundle. The downloader is the same
 * one `mlx agent` uses at runtime (R2 mirror first, GitHub release fallback,
 * latest-tag resolution + SHA256 verification), so the bundled binary is
 * bit-identical to what a standalone CLI would fetch.
 */

import { chmodSync, mkdirSync, renameSync, writeFileSync } from 'node:fs';
import { dirname, join, resolve } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const HERE = dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = resolve(HERE, '..', '..', '..');
// `dist` — this script runs after `yarn build`, and the source condition does
// not apply to the release scripts' oxnode invocation. A file URL, because
// Windows refuses to import a `D:\` path.
const { downloadAgentBinary } = await import(
  pathToFileURL(join(REPO_ROOT, 'packages', 'cli', 'dist', 'commands', 'agent', 'grok-build.js')).href
);
const { agentBinName, agentTagFromBinPath } = await import(
  pathToFileURL(join(REPO_ROOT, 'packages', 'agent', 'dist', 'binary.js')).href
);

const dest = join(HERE, '..', 'out', 'agent', agentBinName());
mkdirSync(dirname(dest), { recursive: true });
// dest is the managed base path: the binary lands at the sibling
// `mlx-agent-v<tag>` file the `.tag` pointer names. No explicit tag — the
// downloader walks its verified-candidate list, so a latest that verifies
// but cannot be fetched still yields an older complete release instead of
// failing the packaging run. The tag is read back from the installed path
// rather than assumed: the pin (or a fallback) may name another release.
const path = await downloadAgentBinary(dest);
const tag = agentTagFromBinPath(path);
if (tag === undefined) throw new Error(`cannot determine the release tag for ${path}`);
renameSync(path, dest);
writeFileSync(`${dest}.tag`, tag, { mode: 0o644 });
chmodSync(dest, 0o755);
console.log(`mlx-agent staged at ${dest} (${tag})`);
