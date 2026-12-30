import '@fontsource-variable/geist';
import '@fontsource-variable/geist-mono';
import '@fontsource-variable/inter';
import '@/components/arc/foundation.css';
import '@void/md/theme-content.css';
import '@/styles/font-fallbacks.css';
import './style.css';
import type { ReactNode } from 'react';

// Without JavaScript, show what a script would have revealed: entrance styles, every tab panel, and no script-only block.
// The entrance rule stops at a Portato picture: the app's parts draw their final state there, and an inline opacity
// inside one is the app's own. Controls that only a script can run are hidden too, so nothing on the page is dead: the
// header menu buttons (every page they open is in the footer and the docs nav), the package tab strip (the ten panels
// stack, each under its own name, with a rule between two), the copy buttons and the theme switch, whose room at the end
// of the footer bar goes back to the bar.
const NO_SCRIPT = `<style>
[style*="opacity:0"]:not([data-portato-mock] *),[style*="opacity: 0"]:not([data-portato-mock] *){opacity:1!important;transform:none!important}
.panel[data-state="inactive"]{display:block!important}
.panel~.panel{margin-top:40px!important;padding-top:40px;border-top:1px solid var(--border)}
[data-js-only],#libraries [data-overflow],.site-top nav button,.theme-row,button[aria-label^="Copy"]:not([data-portato-mock] *),.void-md div[class*="language-"]>.copy{display:none!important}
[data-nojs-only]{display:block!important}
@media(max-width:899.98px){[data-phone-steps],[data-phone-steps] li{display:block!important}[data-phone-steps] li{margin-bottom:20px}[data-phone-steps] button{height:auto!important;text-align:left!important}[data-phone-steps] button>:first-child{display:inline!important}[data-phone-steps] button>:not(:first-child){display:none!important}[data-phone-steps] p{visibility:visible!important;text-align:left!important}}
.site-bottom footer [class*="_bottom_"]{padding-right:0!important}
</style>`;

export default function Layout({ children }: { children: ReactNode }) {
  return (
    <>
      <a className="skip-link" href="#content">
        Skip to content
      </a>
      {children}
      <noscript dangerouslySetInnerHTML={{ __html: NO_SCRIPT }} />
    </>
  );
}
