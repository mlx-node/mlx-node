import BentoPlay from '../src/portato/BentoPlay' with { island: 'idle' };
import LivePictures from '../src/portato/LivePictures' with { island: 'idle' };
import RemotePlay from '../src/portato/RemotePlay' with { island: 'idle' };
import Closing from '../src/sections/Closing' with { island: 'visible' };
import EngineIntro from '../src/sections/EngineIntro' with { island: 'visible' };
import Faq from '../src/sections/Faq' with { island: 'visible' };
import Hero from '../src/sections/Hero';
import HeroBackdrop from '../src/sections/HeroBackdrop' with { island: 'idle' };
import Measured from '../src/sections/Measured' with { island: 'visible' };
import Models from '../src/sections/Models' with { island: 'visible' };
import PortatoBento from '../src/sections/PortatoBento';
import Remote from '../src/sections/Remote';
import Repository from '../src/sections/Repository' with { island: 'visible' };
import SiteBottom from '../src/sections/SiteBottom' with { island: 'idle' };
import SiteTop from '../src/sections/SiteTop' with { island: 'load' };

/**
 * The landing page (C0): Portato first, then the engine, the repository and the proof. One island per section, each
 * with its content baked in and no props, so nothing but plain data crosses an island boundary. The hero and the
 * bento are static HTML: their pictures are Portato's own components rendered at build time. Two islands touch them
 * once the page is idle: the picture island draws the photo tile of the bento's chat picture again, live, and the
 * bento island plays each bento picture once as it scrolls into view. The Remote section is static HTML too; its island
 * plays its two pictures once in the same way.
 */
export default function Landing() {
  return (
    <>
      <SiteTop />
      <main id="content">
        <div className="hero-band">
          <HeroBackdrop />
          <Hero />
        </div>
        <PortatoBento />
        <Remote />
        <EngineIntro />
        <Repository />
        <Measured />
        <Models />
        <Faq />
        <Closing />
      </main>
      <SiteBottom variant="columns" />
      <LivePictures />
      <BentoPlay />
      <RemotePlay />
    </>
  );
}
