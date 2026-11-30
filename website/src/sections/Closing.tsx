import { CtaSection } from '@/components/arc/blocks/cta-section/cta-section';
import { RELEASE } from '@/data/links';

/** C9. Arc cta-section, centered. The note must be set (the block's default is about credit cards) and faces hidden. */
export default function Closing() {
  return (
    <CtaSection
      className="site-closing"
      variant="centered"
      title="Download Portato, or start from the terminal"
      description="The app needs no setup. The mlx command takes one npm install."
      primaryAction={{ label: 'Download for Mac', href: RELEASE }}
      secondaryAction={{ label: 'Read the quickstart', href: '/docs' }}
      note="Free and open source. Apple Silicon first, CUDA in preview."
      faces={[]}
    />
  );
}
