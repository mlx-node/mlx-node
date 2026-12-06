import LivePictures from '../src/portato/LivePictures' with { island: 'idle' };
import ChatWork from '../src/sections/portato/ChatWork';
import Closing from '../src/sections/portato/Closing';
import ControlPanel from '../src/sections/portato/ControlPanel' with { island: 'idle' };
import Download from '../src/sections/portato/Download';
import Hero from '../src/sections/portato/Hero';
import InTheBox from '../src/sections/portato/InTheBox';
import Local from '../src/sections/portato/Local';
import MenuBar from '../src/sections/portato/MenuBar' with { island: 'visible' };
import Places from '../src/sections/portato/Places';
import Remote from '../src/sections/portato/Remote';
import SiteBottom from '../src/sections/SiteBottom' with { island: 'idle' };
import SiteTop from '../src/sections/SiteTop' with { island: 'load' };

/**
 * The Portato page (C'). Only the sections with behavior are islands: the header, the Control Panel tour, the copy
 * button of the menu bar command, the theme switch, and the picture island that makes the hero's photo tile live. The
 * rest is static HTML. The tour hydrates when the browser is idle, so its frame is sized before a reader scrolls to it.
 */
export default function Portato() {
  return (
    <>
      <SiteTop current="portato" />
      <main id="content">
        <Hero />
        <ChatWork />
        <ControlPanel />
        <Remote />
        <InTheBox />
        <MenuBar />
        <Local />
        <Download />
        <Places />
        <Closing />
      </main>
      <SiteBottom variant="columns" />
      <LivePictures />
    </>
  );
}
