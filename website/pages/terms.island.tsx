import { LICENSE, NOTICES, REPO } from '../src/data/links';
import c from '../src/sections/Changelog.module.css';
import s from '../src/sections/Legal.module.css';
import p from '../src/sections/portato/portato.module.css';
import SiteBottom from '../src/sections/SiteBottom' with { island: 'idle' };
import SiteTop from '../src/sections/SiteTop' with { island: 'load' };

const GOOGLE_TERMS = 'https://policies.google.com/terms';
const CONTACT = 'feedback@portato.si';

/**
 * The terms of service. Static HTML, no island but the header and footer. They name no company, address or governing
 * law: the owner has not set those. The warranty paragraph is quoted from the repository's LICENSE file.
 */
export default function TermsPage() {
  return (
    <>
      <SiteTop current="product" />
      <main id="content" className={c.page}>
        <div className={`${c.column} ${s.column}`}>
          <header className={c.header}>
            <h1 className={c.heading}>Terms of service</h1>
            <p className={c.lead}>Last updated: December 13, 2026</p>
          </header>
          <div className={s.body}>
            <section className={s.section}>
              <p className={p.prose}>
                These terms cover your use of Portato, the desktop app, and this website, portato.si. When you use them,
                you agree to these terms. The{' '}
                <a className={c.link} href="/privacy">
                  privacy policy
                </a>{' '}
                tells what data Portato uses and where it goes.
              </p>
            </section>

            <section className={s.section} aria-labelledby="what">
              <h2 id="what" className={s.heading}>
                What Portato is
              </h2>
              <p className={p.prose}>
                Portato is a desktop app that runs AI models on your own computer. You can chat with a model, let an
                agent work in a folder, browse web pages in Peek, and connect optional integrations such as Gmail and
                1Password. Portato is free. There is no Portato account.
              </p>
            </section>

            <section className={s.section} aria-labelledby="license">
              <h2 id="license" className={s.heading}>
                The license
              </h2>
              <p className={p.prose}>
                The code of Portato and mlx-node is open source under the{' '}
                <a className={c.link} href={LICENSE}>
                  MIT license
                </a>
                . You can use, copy, change and share it as that license allows. Third-party code that Portato includes
                keeps its own license, as the{' '}
                <a className={c.link} href={NOTICES}>
                  third-party notices
                </a>{' '}
                tell. The source code is on{' '}
                <a className={c.link} href={REPO}>
                  GitHub
                </a>
                . The software is provided "as is", without warranty. The license says:
              </p>
              <blockquote className={s.quote}>
                <p>
                  THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT
                  LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN
                  NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY,
                  WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE
                  SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
                </p>
              </blockquote>
            </section>

            <section className={s.section} aria-labelledby="yours">
              <h2 id="yours" className={s.heading}>
                Your responsibility
              </h2>
              <ul className={p.list}>
                <li>You are responsible for how you use Portato and for what you do with its output.</li>
                <li>
                  You are responsible for the content that you send to other services through Portato, such as a web
                  search, a page read, actions you allow in a Peek or agent browser tab, or an email that you send.
                </li>
                <li>
                  In Work, the agent can change files and run commands in the folder that you pick. Read each command
                  before you allow it.
                </li>
                <li>Use Portato in line with the law and with the terms of the services that you connect.</li>
              </ul>
            </section>

            <section className={s.section} aria-labelledby="services">
              <h2 id="services" className={s.heading}>
                Other services
              </h2>
              <p className={p.prose}>
                Portato can connect to services that other companies run: Google (Gmail), Hugging Face, GitHub,
                Cloudflare (if you set up away-from-home Remote), 1Password (through your local 1Password app), the web
                search providers DuckDuckGo, Brave, Exa, DeepSeek and Firecrawl, and any websites you or the agent open
                in Peek. Each one has its own terms and privacy policy, and those apply when you use it. Your use of
                Gmail through Portato must follow the{' '}
                <a className={c.link} href={GOOGLE_TERMS}>
                  Google Terms of Service
                </a>
                .
              </p>
            </section>

            <section className={s.section} aria-labelledby="models">
              <h2 id="models" className={s.heading}>
                Models and their output
              </h2>
              <ul className={p.list}>
                <li>
                  Other people and companies make the models. Each model has its own license, and you must follow it.
                </li>
                <li>
                  A model's output can be wrong, incomplete or harmful. Check it before you rely on it, and read each
                  draft before you send it.
                </li>
              </ul>
            </section>

            <section className={s.section} aria-labelledby="changes">
              <h2 id="changes" className={s.heading}>
                Changes to these terms
              </h2>
              <p className={p.prose}>
                If these terms change, we post the new text on this page and change the date at the top.
              </p>
            </section>

            <section className={s.section} aria-labelledby="contact">
              <h2 id="contact" className={s.heading}>
                Who makes Portato
              </h2>
              <p className={p.prose}>
                Portato is made by one independent developer, not a company. In these terms, “we” means that developer.
              </p>
              <p className={p.prose}>
                Write to{' '}
                <a className={c.link} href={`mailto:${CONTACT}`}>
                  {CONTACT}
                </a>
                .
              </p>
            </section>
          </div>
        </div>
      </main>
      <SiteBottom variant="columns" />
    </>
  );
}
