import { conversations } from '@/data/portato-run';
import { CodePanel } from '@dashboard/components/arc-x/code-panel/code-panel';
import { codeLabel, codeLanguage } from '@dashboard/lib/code-lang';

import { fencedBlocks } from './fences';
import { Fit } from './Fit';
import { PortatoScope } from './PortatoScope';

/**
 * The sheet's smallest good width, the code panel's paddings and the sheet's included: the block's widest row (51
 * characters) holds on one line in wrap mode down to 440 px in Chromium, Firefox and WebKit (432 wraps it), so 8 px
 * are spare.
 */
const MIN = 448;
/** The widest: the app's message column (42.5rem) and the sheet's padding. */
const MAX = 704;

function firstFence(): { code: string; info: string } {
  for (const entry of conversations.python.entries) {
    if (entry.kind !== 'assistant') continue;
    const fence = fencedBlocks(entry.text)[0];
    if (fence !== undefined) return fence;
  }
  throw new Error('portato: the Python answer has no code block');
}

/**
 * Bento, chat: the code block of the recorded Python answer, drawn as the app's Markdown draws a fence. The landing's
 * hero above shows the TypeScript answer, so the two pictures show two languages.
 */
export function CodeBlock() {
  const fence = firstFence();
  const language = codeLanguage(fence.info);
  // md-nodes.tsx drops one trailing line feed; the fence reader never keeps one.
  const code = fence.code.endsWith('\n') ? fence.code.slice(0, -1) : fence.code;
  return (
    <Fit min={MIN} max={MAX}>
      <PortatoScope sheet>
        <CodePanel code={code} label={codeLabel(language)} language={language} wrap />
      </PortatoScope>
    </Fit>
  );
}
