import { CtaSection } from '@/components/arc/blocks/cta-section/cta-section';
import { DOWNLOAD } from '@/data/links';

/** C'9. Arc cta-section, centered. The note must be set (the block's default is about credit cards) and faces hidden. */
export default function Closing() {
  return (
    <CtaSection
      className="site-closing"
      variant="centered"
      title="Run a model without opening a terminal"
      description="Download Portato, pick a model on the first run, and start a chat."
      primaryAction={{ label: 'Download for Mac', href: DOWNLOAD }}
      secondaryAction={{ label: 'Read the Portato guide', href: '/docs/portato' }}
      note="Free and open source."
      faces={[]}
    />
  );
}
