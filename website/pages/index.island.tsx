import { faq, faqTitle } from '../src/data/faq';
import BentoPlay from '../src/portato/BentoPlay' with { island: 'idle' };
import LivePictures from '../src/portato/LivePictures' with { island: 'idle' };
import { PHONE_STEPS } from '../src/portato/phone/steps';
import RemotePlay from '../src/portato/RemotePlay' with { island: 'idle' };
import ScorePlay from '../src/score/ScorePlay' with { island: 'idle' };
import Closing from '../src/sections/Closing' with { island: 'visible' };
import Faq from '../src/sections/Faq' with { island: 'visible' };
import Hero from '../src/sections/Hero';
import HeroBackdrop from '../src/sections/HeroBackdrop' with { island: 'idle' };
import Legato from '../src/sections/Legato';
import Libraries from '../src/sections/Libraries' with { island: 'visible' };
import Measured from '../src/sections/Measured' with { island: 'visible' };
import Models from '../src/sections/Models' with { island: 'visible' };
import Phone from '../src/sections/Phone';
import PhoneSteps from '../src/sections/PhoneSteps' with { island: 'visible' };
import ChatWork from '../src/sections/portato/ChatWork';
import ControlPanel from '../src/sections/portato/ControlPanel' with { island: 'idle' };
import Download from '../src/sections/portato/Download';
import EngineCommand from '../src/sections/portato/EngineCommand' with { island: 'visible' };
import ModePicker from '../src/sections/portato/ModePicker' with { island: 'visible' };
import ModesSwitch from '../src/sections/portato/ModesSwitch' with { island: 'idle' };
import Privacy from '../src/sections/portato/Privacy';
import WhatsNew from '../src/sections/portato/WhatsNew';
import WhatsNewTour from '../src/sections/portato/WhatsNewTour' with { island: 'visible' };
import PortatoBento from '../src/sections/PortatoBento';
import Remote from '../src/sections/Remote';
import SiteBottom from '../src/sections/SiteBottom' with { island: 'idle' };
import SiteTop from '../src/sections/SiteTop' with { island: 'load' };

/**
 * The Portato page: the app first, on the computer and on the phone, then mlx-node, the engine inside it, and the
 * proof. Islands carry only plain data across their boundary; the hero's score, the Chat and Work switch, the
 * mode picker, the phone's steps, the What's new tour and the Claude Code command are islands placed inside static sections. The hero, the bento and most sections are static HTML: their pictures are
 * Portato's own components rendered at build time.
 * Three islands touch them once the page is idle: the picture island draws the photo tile of the bento's chat picture
 * again, live, the bento island plays each bento picture once as it scrolls into view, and the Remote island plays its
 * two pictures once. The Control Panel tour hydrates when the browser is idle, so its frame is sized before a reader
 * scrolls to it.
 */
export default function Landing() {
  return (
    <>
      <SiteTop />
      <main id="content">
        <div className="hero-band">
          <HeroBackdrop />
          <Hero play={<ScorePlay />} />
        </div>
        <ChatWork modes={<ModesSwitch />} picker={<ModePicker />} />
        <PortatoBento />
        <Phone steps={<PhoneSteps steps={PHONE_STEPS} />} />
        <Legato />
        <Remote />
        <WhatsNew tour={<WhatsNewTour />} />
        <ControlPanel />
        <Privacy />
        <Download command={<EngineCommand />} />
        <Libraries />
        <Measured />
        <Models />
        <div id="faq">
          <Faq title={faqTitle} items={faq} />
        </div>
        <Closing />
      </main>
      <SiteBottom variant="columns" />
      <LivePictures />
      <BentoPlay />
      <RemotePlay />
    </>
  );
}
