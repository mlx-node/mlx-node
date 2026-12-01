/**
 * Gallery section for syntax colors: one settled answer with a fence per language of the look check plus an untagged
 * and an unknown-language fence (both stay plain), the same kind of answer streaming, and a 2,000-line block.
 */

import { type ReactElement, useEffect, useState } from 'react';

import { ChatMarkdown } from '../../../ui/src/components/arc-x/chat-markdown/chat-markdown';
import { CodePanel } from '../../../ui/src/components/arc-x/code-panel/code-panel';

const WORK_LINKS = { mode: 'work' } as const;
const FENCE = '```';

function fence(info: string, code: string): string {
  return `${FENCE}${info}\n${code}\n${FENCE}`;
}

const PYTHON = `def two_sum(nums: list[int], target: int) -> list[int]:
    """Return the indices of the two numbers that add up to target."""
    seen = {}  # value -> index
    for i, n in enumerate(nums):
        if target - n in seen:
            return [seen[target - n], i]
        seen[n] = i
    return []


print(two_sum([2, 7, 11, 15], 9))  # [0, 1]`;

const TYPESCRIPT = `export interface User<T extends object = {}> {
  id: number;
  name?: string;
  tags: readonly T[];
}

/** Loads a user. */
export async function load<T>(url: string, init: RequestInit = {}): Promise<User<T>> {
  const res = await fetch(\`\${url}?q=\${encodeURIComponent('a b')}\`, init);
  if (!res.ok) throw new Error('bad status ' + res.status);
  return (await res.json()) as User<T>;
}`;

const SHELL = `#!/usr/bin/env bash
set -euo pipefail
NAME="world"
for f in *.txt; do
  echo "hello $NAME: \${f%.txt}" | tee -a out.log
done
curl -sS -X POST http://127.0.0.1:8080/v1/chat/completions \\
  -H 'Content-Type: application/json' \\
  -d '{"model": "qwen3.6", "stream": true}'`;

const JSON_TEXT = `{
  "model": "qwen3.6",
  "max_tokens": 512,
  "stream": true,
  "stop": null,
  "messages": [{ "role": "user", "content": "hi\\n" }]
}`;

const DIFF = `diff --git a/planner.ts b/planner.ts
--- a/planner.ts
+++ b/planner.ts
@@ -1,4 +1,4 @@ export function plan() {
   const steps = [];
-  const budget = 1;
+  const budget = 2;
   return steps;`;

const SETTLED = [
  'Two sum in Python:',
  fence('python', PYTHON),
  'A typed fetch in TypeScript:',
  fence('ts title="load.ts"', TYPESCRIPT),
  'A shell script:',
  fence('bash', SHELL),
  'A request body:',
  fence('json', JSON_TEXT),
  'A patch:',
  fence('diff', DIFF),
  'No language, so plain:',
  fence('', 'tokens  12.9K\nspeed   93.5 tok/s'),
  'A language without a grammar, so plain:',
  fence('ruby', 'puts "hello #{name}"'),
].join('\n\n');

const STREAMED = [
  'The same function, arriving 7 characters every 10 ms:',
  fence('python', PYTHON),
  fence(
    'tsx',
    `export function Count({ start }: { start: number }) {\n  const [n, setN] = useState(start);\n  return <button onClick={() => setN(n + 1)}>Count: {n}</button>;\n}`,
  ),
  'Done.',
].join('\n\n');

const LONG = Array.from(
  { length: 2000 },
  (_, i) => `export const row${i}: Row = { id: ${i}, label: 'row ${i}', done: ${i % 2 === 0} }; // line ${i + 1}`,
).join('\n');

/** `text` from its start, `chars` more every `everyMs`. */
function useTyped(text: string, chars: number, everyMs: number): { shown: string; streaming: boolean } {
  const [length, setLength] = useState(0);
  useEffect(() => {
    if (length >= text.length) return undefined;
    const timer = setTimeout(() => setLength((value) => Math.min(text.length, value + chars)), everyMs);
    return () => clearTimeout(timer);
  }, [length, text, chars, everyMs]);
  return { shown: text.slice(0, length), streaming: length < text.length };
}

export function CodeHighlightSection(): ReactElement {
  const live = useTyped(STREAMED, 7, 10);
  return (
    <div className="gallery-stage">
      <ChatMarkdown text={SETTLED} links={WORK_LINKS} />
      <ChatMarkdown text={live.shown} streaming={live.streaming} links={WORK_LINKS} />
      <div style={{ maxHeight: 320, overflow: 'auto' }}>
        <CodePanel code={LONG} label="2,000 lines of TypeScript" language="typescript" />
      </div>
    </div>
  );
}
