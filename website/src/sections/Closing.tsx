import { CtaSection } from '@/components/arc/blocks/cta-section/cta-section';
import { DOWNLOAD } from '@/data/links';
import { IslandIds } from '@/ui/IslandIds';
import { storeAction } from '@/ui/StoreAction';
import { useEffect, useState } from 'react';

/**
 * The OS whose build /download gives, as the label script in void.config.ts reads it. This section is an island, so
 * that script's change would be undone on hydration; the island sets its own label after it loads instead.
 */
function visitorOs(): string {
  const data = (navigator as Navigator & { userAgentData?: { platform?: string } }).userAgentData;
  const platform = data?.platform;
  if (platform) return platform === 'Windows' || platform === 'Linux' ? platform : 'Mac';
  const ua = navigator.userAgent;
  if (ua.includes('Android') || ua.includes('CrOS')) return 'Mac';
  if (ua.includes('Windows')) return 'Windows';
  if (ua.includes('Linux')) return 'Linux';
  return 'Mac';
}

/** C9. Arc cta-section, centered. The note must be set (the block's default is about credit cards) and faces hidden. */
export default function Closing() {
  const [os, setOs] = useState('Mac');
  useEffect(() => setOs(visitorOs()), []);
  return (
    <IslandIds name="closing">
      <CtaSection
        className="site-closing"
        variant="centered"
        title="Download Portato, or start from the terminal"
        description="The app needs no setup. The mlx command takes one npm install."
        primaryAction={os === 'Windows' ? storeAction : { label: `Download for ${os}`, href: DOWNLOAD }}
        secondaryAction={{ label: 'Read the quickstart', href: '/docs' }}
        note="Free and open source. Apple Silicon first, CUDA in preview."
        faces={[]}
      />
    </IslandIds>
  );
}
