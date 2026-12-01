import NotFound from '../src/sections/NotFound';
import SiteBottom from '../src/sections/SiteBottom' with { island: 'idle' };
import SiteTop from '../src/sections/SiteTop' with { island: 'load' };

/**
 * The not-found page (C''). It prerenders to 404.html, which Void then keeps in place of its default page, and the
 * static host serves it for unknown paths.
 */
export default function Missing() {
  return (
    <>
      <SiteTop />
      <main id="content">
        <NotFound />
      </main>
      <SiteBottom variant="minimal" />
    </>
  );
}
