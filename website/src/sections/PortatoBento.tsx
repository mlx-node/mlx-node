import { FeatureBento, type BentoFeature } from '@/components/arc/blocks/feature-bento/feature-bento';
import { AcceptanceChart } from '@/portato/AcceptanceChart';
import { CatalogCard } from '@/portato/CatalogCard';
import { DraftTile } from '@/portato/DraftTile';
import { LetterChat } from '@/portato/LetterChat';
import { MemoryCard } from '@/portato/MemoryCard';
import { SpeedTiles } from '@/portato/SpeedTiles';
import { Stage } from '@/portato/Stage';
import { WorkEdit } from '@/portato/WorkEdit';
import type { ReactNode } from 'react';

import styles from './PortatoBento.module.css';

/**
 * C3. Arc Pro feature-bento with six cells, static HTML (`animateIn` off). Each cell's picture is Portato's own UI,
 * drawn at build time with data recorded from one run (src/portato, design D4), in its final state. The page's bento
 * island (portato/BentoPlay.tsx) plays each picture once as its cell scrolls into view and ends on this HTML. On a wide page the cells make two
 * groups: a pane (Chat, Work) two rows tall beside two cards. A pane's message box sits at the bottom of its cell, so
 * the pane takes whatever height the two cards beside it need and no picture floats in an empty band. The order here
 * is the reading order of that layout; PortatoBento.module.css places the cells by their position in this list.
 * `visual` is a required key; it is not drawn when a replacement is set.
 */
const FEATURES: BentoFeature[] = [
  {
    id: 'chat',
    size: 'tall',
    title: 'Chat with a local model',
    description: 'Attach text files, pictures and PDFs. Here the model reads a photo of a letter in Japanese.',
    href: '/portato',
    visual: 'flow',
  },
  {
    id: 'metrics',
    size: 'regular',
    title: 'Every turn is measured',
    description: 'Speed, token use and failures, by model and time range.',
    href: '/portato#control-panel',
    visual: 'flow',
  },
  {
    id: 'local',
    size: 'regular',
    title: 'It runs on your machine',
    description: 'The engine listens on 127.0.0.1 and asks for a token. The Control Panel opens no port.',
    href: '/portato#local',
    visual: 'flow',
  },
  {
    id: 'models',
    size: 'regular',
    title: 'Install models from a catalog',
    description: 'Or point Portato at model files you already have on disk.',
    href: '/docs/models',
    visual: 'flow',
  },
  {
    id: 'speculation',
    size: 'regular',
    title: 'Watch speculative decoding',
    description: 'See how many drafted tokens each step keeps.',
    href: '/docs/models#speculative-decoding',
    visual: 'flow',
  },
  {
    id: 'work',
    size: 'tall',
    title: 'Let an agent work in a folder',
    description: 'It reads, edits and runs commands in the folder you point it at. Each command shows its output.',
    href: '/docs/portato#work',
    visual: 'flow',
  },
];

/**
 * The cell's picture box is one panel of the page background, concentric with the cell. The picture starts at the
 * panel's top edge with the same inset in every cell, so the pictures of one row share their top edge. A pane fills
 * the panel to its bottom edge.
 */
function panel(visual: ReactNode, pane = false): ReactNode {
  return (
    <div className={styles.panel} data-pane={pane ? '' : undefined}>
      {visual}
    </div>
  );
}

const VISUALS = {
  chat: panel(<LetterChat />, true),
  metrics: panel(<SpeedTiles />),
  local: panel(<MemoryCard />),
  models: panel(<CatalogCard />),
  speculation: panel(
    <Stage name="speculation">
      <div className={styles.spec}>
        <div className={styles.chart}>
          <AcceptanceChart />
        </div>
        <div className={styles.tile}>
          <DraftTile />
        </div>
      </div>
    </Stage>,
  ),
  work: panel(<WorkEdit />, true),
};

export default function PortatoBento() {
  return (
    <FeatureBento
      title="Chat, coding work and a control panel in one app"
      description="Portato bundles the engine, the mlx command and a coding agent. You need no Node.js and no terminal to start. Connect Gmail, and the local model can search, read and draft your mail; only you can send it. Each picture is Portato's own interface replaying data recorded from real sessions, not a benchmark. The answer arrives at its recorded speed; the thinking time and the download are shortened."
      features={FEATURES}
      visuals={VISUALS}
      animateIn={false}
      className={styles.bento}
    />
  );
}
