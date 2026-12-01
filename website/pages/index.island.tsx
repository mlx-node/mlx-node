import Closing from '../src/sections/Closing' with { island: 'visible' };
import EngineIntro from '../src/sections/EngineIntro' with { island: 'visible' };
import Faq from '../src/sections/Faq' with { island: 'visible' };
import Hero from '../src/sections/Hero';
import Measured from '../src/sections/Measured' with { island: 'visible' };
import Models from '../src/sections/Models' with { island: 'visible' };
import PortatoBento from '../src/sections/PortatoBento';
import Repository from '../src/sections/Repository' with { island: 'visible' };
import SiteBottom from '../src/sections/SiteBottom' with { island: 'idle' };
import SiteTop from '../src/sections/SiteTop' with { island: 'load' };

/**
 * The landing page (C0): Portato first, then the engine, the repository and the proof. One island per section, each
 * with its content baked in and no props, so nothing but plain data crosses an island boundary. The hero and the
 * bento are static HTML: their pictures are Portato's own components rendered at build time, with no script.
 */
export default function Landing() {
  return (
    <>
      <SiteTop />
      <main id="content">
        <Hero />
        <PortatoBento />
        <EngineIntro />
        <Repository />
        <Measured />
        <Models />
        <Faq />
        <Closing />
      </main>
      <SiteBottom variant="columns" />
    </>
  );
}
