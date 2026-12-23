/**
 * Put signed copies from an earlier release over the unsigned PE files they were made from, so eSigner does not sign
 * (and bill) a file again that has not changed: the Electron DLLs, OpenBLAS, the npm addons and the bundled agent.
 *
 *   usage: yarn oxnode packages/desktop/scripts/reuse-signed.ts --app <appPath> --signed <dir>
 *
 * A copy replaces a file only when both hold the same program byte for byte. Authenticode signing changes three things
 * in a PE file: it pads the file to 8 bytes, writes the header checksum, and appends the certificate table that the
 * security directory points at. `unsignedContentDigest` leaves out exactly those, so the digest of a signed copy equals
 * the digest of its original, and names or an earlier release's word do not matter.
 *
 * This proves the content only. The workflow checks the signature itself (signtool, timestamp, revocation) before it
 * calls this script, and checks every PE file in the app again afterwards.
 */

import { createHash } from 'node:crypto';
import { copyFileSync, existsSync, readdirSync, readFileSync } from 'node:fs';
import { extname, join, relative } from 'node:path';
import { fileURLToPath } from 'node:url';
import { parseArgs } from 'node:util';

const PE_EXTENSIONS = new Set(['.exe', '.dll', '.node']);

const DOS_HEADER_BYTES = 64;
const PE_SIGNATURE = 0x00004550;
const PE32 = 0x10b;
const PE32_PLUS = 0x20b;
const SECURITY_DIRECTORY = 4;
const SIGNATURE_ALIGNMENT = 8;

export interface PeContent {
  /** SHA-256 of the file without what Authenticode signing adds or changes. */
  digest: string;
  /** Whether the file has a certificate table, valid or not. */
  signed: boolean;
}

/** The unsigned content of a PE file, or `null` when the bytes are not a PE file this can take apart. */
export function unsignedContentDigest(bytes: Buffer): PeContent | null {
  if (bytes.length < DOS_HEADER_BYTES || bytes.toString('latin1', 0, 2) !== 'MZ') return null;
  const pe = bytes.readUInt32LE(0x3c);
  const optional = pe + 24;
  if (optional + 2 > bytes.length || bytes.readUInt32LE(pe) !== PE_SIGNATURE) return null;
  const magic = bytes.readUInt16LE(optional);
  if (magic !== PE32 && magic !== PE32_PLUS) return null;

  const directories = optional + (magic === PE32 ? 96 : 112);
  const checksum = optional + 64;
  const security = directories + SECURITY_DIRECTORY * 8;
  if (security + 8 > bytes.length || bytes.readUInt32LE(directories - 4) <= SECURITY_DIRECTORY) return null;

  const tableOffset = bytes.readUInt32LE(security);
  const tableSize = bytes.readUInt32LE(security + 4);
  const signed = tableOffset !== 0 || tableSize !== 0;
  // The certificate table must be the aligned tail of the file: bytes after or inside it would escape the digest.
  if (
    signed &&
    (tableOffset < security + 8 ||
      tableSize === 0 ||
      tableOffset % SIGNATURE_ALIGNMENT !== 0 ||
      tableOffset + tableSize !== bytes.length)
  ) {
    return null;
  }

  const end = signed ? tableOffset : bytes.length;
  const hash = createHash('sha256')
    .update(bytes.subarray(0, checksum))
    .update(Buffer.alloc(4))
    .update(bytes.subarray(checksum + 4, security))
    .update(Buffer.alloc(8))
    .update(bytes.subarray(security + 8, end))
    .update(Buffer.alloc((SIGNATURE_ALIGNMENT - (end % SIGNATURE_ALIGNMENT)) % SIGNATURE_ALIGNMENT));
  return { digest: hash.digest('hex'), signed };
}

function peFiles(dir: string): string[] {
  return readdirSync(dir, { recursive: true, withFileTypes: true })
    .filter((entry) => entry.isFile() && PE_EXTENSIONS.has(extname(entry.name).toLowerCase()))
    .map((entry) => join(entry.parentPath, entry.name))
    .sort();
}

/**
 * Replace each unsigned PE file under `appDir` by the signed copy in `signedDir` with the same content, if there is
 * one. Files that already carry a signature are left alone. Returns the replaced paths, relative to `appDir`.
 */
export function reuseSignedBinaries(appDir: string, signedDir: string): string[] {
  const signedCopies = new Map<string, string>();
  for (const path of peFiles(signedDir)) {
    const content = unsignedContentDigest(readFileSync(path));
    if (content?.signed) signedCopies.set(content.digest, path);
  }
  const reused: string[] = [];
  if (signedCopies.size === 0) return reused;
  for (const path of peFiles(appDir)) {
    const content = unsignedContentDigest(readFileSync(path));
    if (content === null || content.signed) continue;
    const copy = signedCopies.get(content.digest);
    if (copy === undefined) continue;
    copyFileSync(copy, path);
    reused.push(relative(appDir, path));
  }
  return reused;
}

function main(): void {
  const { values } = parseArgs({ options: { app: { type: 'string' }, signed: { type: 'string' } } });
  if (!values.app || !values.signed) throw new Error('usage: reuse-signed.ts --app <appPath> --signed <dir>');
  for (const dir of [values.app, values.signed]) {
    if (!existsSync(dir)) throw new Error(`No such directory: ${dir}`);
  }
  const reused = reuseSignedBinaries(values.app, values.signed);
  for (const path of reused) console.log(`reused the signed copy of ${path}`);
  console.log(`Reused ${reused.length} signed file(s); eSigner signs the rest`);
}

if (process.argv[1] === fileURLToPath(import.meta.url)) main();
