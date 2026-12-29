import { legatoFaq, legatoFaqTitle } from '../src/data/legato-faq';
import DeskDemo from '../src/legato/DeskDemo' with { island: 'load' };
import { LEGATO_STEPS } from '../src/legato/steps';
import Faq from '../src/sections/Faq' with { island: 'visible' };
import Actions from '../src/sections/legato/Actions';
import Backdrop from '../src/sections/legato/Backdrop' with { island: 'idle' };
import Get from '../src/sections/legato/Get';
import Hero from '../src/sections/legato/Hero';
import IPhone from '../src/sections/legato/IPhone';
import Mac from '../src/sections/legato/Mac';
import Model from '../src/sections/legato/Model';
import Privacy from '../src/sections/legato/Privacy';
import PhoneSteps from '../src/sections/PhoneSteps' with { island: 'visible' };
import SiteBottom from '../src/sections/SiteBottom' with { island: 'idle' };
import SiteTop from '../src/sections/SiteTop' with { island: 'load' };

/** Legato: the live demo first, then each device, what it can do, which model answers, and where the text goes. */
export default function LegatoPage() {
  return (
    <>
      <SiteTop />
      <main id="content">
        <div className="hero-band">
          <Backdrop />
          <Hero demo={<DeskDemo />} />
        </div>
        <Mac />
        <IPhone steps={<PhoneSteps steps={LEGATO_STEPS} />} />
        <Actions />
        <Model />
        <Privacy />
        <div id="faq">
          <Faq title={legatoFaqTitle} items={legatoFaq} />
        </div>
        <Get />
      </main>
      <SiteBottom variant="columns" />
    </>
  );
}
