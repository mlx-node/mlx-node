import { FeatureBento, type BentoFeature } from '@/components/arc/blocks/feature-bento/feature-bento';
import { AcceptanceChart } from '@/portato/AcceptanceChart';
import { CatalogCard } from '@/portato/CatalogCard';
import { DraftTile } from '@/portato/DraftTile';
import { LetterChat } from '@/portato/LetterChat';
import { MemoryCard } from '@/portato/MemoryCard';
import { SpeedTiles } from '@/portato/SpeedTiles';
import { WorkEdit } from '@/portato/WorkEdit';
import type { ReactNode } from 'react';

import styles from './PortatoBento.module.css';

/**
 * C3. Arc Pro feature-bento with six cells, static HTML (no island, `animateIn` off; the picture island of the page
 * makes the chat picture's photo tile live). Each cell's picture is one whole
 * component of Portato's own UI, drawn at build time with data recorded from one run (src/portato, design D4). The
 * chat turn with its table, the diff and the chart get the wide cells. `visual` is a required key; it is not drawn when
 * a replacement is set.
 */
const FEATURES: BentoFeature[] = [
  {
    id: 'chat',
    size: 'wide',
    title: 'Chat with a local model',
    description: 'Attach text files, pictures and PDFs. Here the model reads a photo of a letter in Japanese.',
    href: '/portato',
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
    id: 'metrics',
    size: 'regular',
    title: 'Every turn is measured',
    description: 'Speed, token use and failures, by model and time range.',
    href: '/portato#control-panel',
    visual: 'flow',
  },
  {
    id: 'work',
    size: 'wide',
    title: 'Let an agent work in a folder',
    description: 'It reads, edits and runs commands in the folder you point it at. Each command shows its output.',
    href: '/docs/portato#work',
    visual: 'flow',
  },
  {
    id: 'speculation',
    size: 'wide',
    title: 'Watch speculative decoding',
    description: 'See how many drafted tokens each step keeps.',
    href: '/docs/models#speculative-decoding',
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
];

/**
 * The cell's picture box is one panel of the page background, concentric with the cell, and the component sits
 * centered on it. Every cell has the same panel edges, so the pictures of one row share their top edge.
 */
function panel(visual: ReactNode): ReactNode {
  return <div className={styles.panel}>{visual}</div>;
}

const VISUALS = {
  chat: panel(<LetterChat />),
  models: panel(<CatalogCard />),
  metrics: panel(<SpeedTiles />),
  work: panel(<WorkEdit />),
  speculation: panel(
    <div className={styles.spec}>
      <div className={styles.chart}>
        <AcceptanceChart />
      </div>
      <div className={styles.tile}>
        <DraftTile />
      </div>
    </div>,
  ),
  local: panel(<MemoryCard />),
};

export default function PortatoBento() {
  return (
    <FeatureBento
      title="Chat, coding work and a control panel in one app"
      description="Portato bundles the engine, the mlx command and a coding agent. You need no Node.js and no terminal to start. Each picture is one of Portato's own components, showing data recorded from real sessions, not a benchmark."
      features={FEATURES}
      visuals={VISUALS}
      animateIn={false}
      className={styles.bento}
    />
  );
}
