import { REPO } from '../src/data/links';
import c from '../src/sections/Changelog.module.css';
import s from '../src/sections/Legal.module.css';
import p from '../src/sections/portato/portato.module.css';
import SiteBottom from '../src/sections/SiteBottom' with { island: 'idle' };
import SiteTop from '../src/sections/SiteTop' with { island: 'load' };

const USER_DATA_POLICY = 'https://developers.google.com/terms/api-services-user-data-policy';
const GOOGLE_PERMISSIONS = 'https://myaccount.google.com/permissions';
const CONTACT = 'feedback@portato.si';

/**
 * The privacy policy. Static HTML, no island but the header and footer. Every line states only what the code does
 * (packages/dashboard/src/chat, docs/gmail.md, docs/notifications.md, website/routes/download.ts, website/src/push);
 * the Gmail part is what Google's OAuth review reads, and its Limited Use sentence is Google's wording, word for word.
 */
export default function PrivacyPage() {
  return (
    <>
      <SiteTop current="product" />
      <main id="content" className={c.page}>
        <div className={`${c.column} ${s.column}`}>
          <header className={c.header}>
            <h1 className={c.heading}>Privacy policy</h1>
            <p className={c.lead}>Last updated: December 27, 2026</p>
          </header>
          <div className={s.body}>
            <section className={s.section}>
              <p className={p.prose}>
                This policy covers Portato, the desktop app, the notifications of Portato for iPhone, and this website,
                portato.si. Portato runs AI models on your own computer. It runs on Apple Silicon Macs, with preview
                builds for Windows ARM64 and Linux arm64. Portato is free, and its code is open source under the MIT
                license. Its source code is on{' '}
                <a className={c.link} href={REPO}>
                  GitHub
                </a>
                .
              </p>
            </section>

            <section className={s.section} aria-labelledby="short">
              <h2 id="short" className={s.heading}>
                In short
              </h2>
              <ul className={p.list}>
                <li>
                  The models run on your computer. Your prompts, files and conversations are kept on your computer. If
                  you use the engine of your other Mac or of an mlx serve server you add, your prompts and the replies
                  go to that machine.
                </li>
                <li>There is no Portato account. No Portato server can read your content.</li>
                <li>The app has no analytics and no crash reporting.</li>
                <li>
                  Notifications on your iPhone are off until you turn them on. Then your computer sends them, encrypted
                  for that phone, through Portato's push service and Apple.
                </li>
                <li>
                  Gmail is optional. If you connect it, your mail goes between your computer and Google. It goes to
                  another service only in a web search, page read, browser action or command that you allow, as this
                  policy tells below.
                </li>
                <li>We do not sell your data, show you ads or use your data to train models.</li>
              </ul>
            </section>

            <section className={s.section} aria-labelledby="stays">
              <h2 id="stays" className={s.heading}>
                What stays on your computer
              </h2>
              <ul className={p.list}>
                <li>
                  The models, and every prompt, file and answer. The model runs on your computer, unless you use the
                  engine of another machine, as the next section tells.
                </li>
                <li>
                  Your conversations and settings. Portato keeps them in folders on your computer, most of them in the{' '}
                  <code className={s.code}>.mlx-node</code> folder of your home folder.
                </li>
                <li>
                  What you say with voice input. Portato uses the microphone only while you record in the voice panel,
                  which opens when you click the microphone in Chat or Work. The recording is turned into text on your
                  computer, and Portato does not keep it. The panel drops it at the latest when you insert the text or
                  close the panel. The speech model reads it from a temporary file, which is deleted when the model is
                  done. If Portato crashes before that, the file can stay in the temporary folder of your system.
                </li>
                <li>
                  The inference server listens on 127.0.0.1 only, and every inference request needs a token. The Control
                  Panel opens no port.
                </li>
                <li>
                  Sharing with your other Macs is off until you turn it on in Settings › Remote. Then only Macs you pair
                  can connect, over TLS 1.3.
                </li>
                <li>
                  On a Mac, the keys you enter for web search are stored in the Keychain. If you connect 1Password, your
                  passwords stay in the 1Password app on your computer; Portato stores only the titles, usernames and
                  websites in your Password book.
                </li>
                <li>
                  Agent browser tabs run in an isolated in-memory session per conversation. Its cookies and site data
                  are cleared when the tab closes or the conversation is deleted, and 1Password never fills an agent
                  tab.
                </li>
                <li>
                  Export for debug makes a zip file in your Downloads folder. Portato does not send it anywhere. You
                  read it and decide if you share it.
                </li>
              </ul>
            </section>

            <section className={s.section} aria-labelledby="leaves">
              <h2 id="leaves" className={s.heading}>
                What leaves your computer
              </h2>
              <p className={p.prose}>
                Portato connects to these services. Each one receives your IP address and the request, and handles them
                under its own privacy policy.
              </p>
              <ul className={p.list}>
                <li>Hugging Face, when you download a model.</li>
                <li>GitHub Releases, when the app checks for updates on macOS and Linux.</li>
                <li>The agent's update check, at launch and every 6 hours.</li>
                <li>
                  A web search provider (DuckDuckGo, Brave, Exa, DeepSeek or Firecrawl), only if you pick one.
                  DuckDuckGo needs no key; the other providers use a key you enter. The search words and page addresses
                  go to that provider. With DuckDuckGo and Firecrawl off, the app connects directly to a result page's
                  website to read it. Web search is off until you pick one.
                </li>
                <li>
                  Websites you or the agent open in Peek. Pages opened in Peek or in an agent browser tab connect
                  directly to those websites from your computer. Agent tabs use an isolated in-memory session cleared
                  when closed, cannot use 1Password fills, block file uploads and downloads, and wait for your approval
                  before the first click, typing or key on a site (unless Work is in Bypass).
                </li>
                <li>
                  1Password, if you connect it in Settings › Integrations. Portato talks only to the local 1Password app
                  on your computer; passwords stay in 1Password and fill only Peek tabs you opened, after you approve.
                </li>
                <li>
                  GitHub, for link previews. A preview sends only the repository and the issue, pull request, commit or
                  advisory id, never message text.
                </li>
                <li>Google, if you connect Gmail. The next section tells what Portato does with Gmail.</li>
                <li>
                  Your other Macs. Portato looks for Macs that share on your local network with Bonjour. If you pair two
                  Macs, prompts and replies go between them with no server of ours between.
                </li>
                <li>
                  Cloudflare, only if you set it up in Settings › Remote. The relay runs in your own Cloudflare account;
                  Portato runs no server for it. Cloudflare carries your Macs' encrypted connection and sees their IP
                  addresses, the timing and the byte counts, never the content.
                </li>
                <li>
                  Portato's push service and Apple, only if you turn on notifications on your iPhone. The section{' '}
                  <a className={c.link} href="#notifications">
                    Notifications on your iPhone
                  </a>{' '}
                  tells what they see.
                </li>
                <li>
                  An mlx serve server, only if you add one and use its engine. Your prompts, the replies and the token
                  you enter go to that server. They are encrypted on the way only if its address starts with https.
                </li>
              </ul>
              <p className={p.prose}>
                In Work, the agent runs commands in a folder that you pick. Work starts in Ask mode, where commands wait
                for you. A command that you allow, or that your allow rules let run, can send data to other places.
              </p>
              <p className={p.prose}>
                The app has no analytics and no crash reporting of its own, and it starts its agent with telemetry
                turned off.
              </p>
            </section>

            <section className={s.section} aria-labelledby="notifications">
              <h2 id="notifications" className={s.heading}>
                Notifications on your iPhone
              </h2>
              <p className={p.prose}>
                They are off until you turn them on in the settings of Portato on your iPhone. Notifications on your
                computer stay on that computer.
              </p>
              <ul className={p.list}>
                <li>
                  An iPhone app gets notifications only through Apple, and Apple takes them only from the maker of the
                  app. So your computer sends them to Portato's push service, a part of this website. The service passes
                  them on to Apple, and Apple to your phone.
                </li>
                <li>
                  Your computer encrypts the words for that phone: the title of the conversation, a short line of fixed
                  words and the name of your computer. Only your computer and your phone have the key. The push service
                  and Apple cannot read the words.
                </li>
                <li>
                  For each notification, and when you turn notifications on or off, the push service sees the push token
                  that Apple gave your phone, the time and the IP address of the device that calls it. It also sees
                  whether your computer needs you or has finished, and a code that shows which notifications belong to
                  the same conversation. The code does not tell which conversation it is.
                </li>
                <li>
                  It does not store the push token, the words or the IP address. Against abuse, it counts the calls of
                  each hour under a code made from the push token or the IP address. The code changes every hour, and
                  the service deletes it after the hour, when the next call comes. When you turn notifications off, the
                  service keeps a random number, so that nobody can use the old registration. It deletes that number
                  after about 90 days.
                </li>
                <li>You can turn them off at any time in the settings of Portato on your iPhone.</li>
              </ul>
            </section>

            <section className={s.section} aria-labelledby="google">
              <h2 id="google" className={s.heading}>
                Google user data (Gmail)
              </h2>
              <p className={p.prose}>
                Gmail is optional. Portato can access your Gmail only after you connect it in Settings › Integrations.
              </p>

              <h3 className={s.subheading}>What Portato accesses</h3>
              <ul className={p.list}>
                <li>
                  You sign in at Google in your own browser (OAuth with PKCE). Portato never sees your Google password.
                </li>
                <li>
                  Portato asks for two permissions: <code className={s.code}>gmail.readonly</code>, to search your mail
                  and read threads, and <code className={s.code}>gmail.send</code>, to send a draft after you click
                  Send.
                </li>
                <li>
                  You can connect up to 5 Gmail accounts. Portato reads the email address of each connected account, to
                  show which accounts are connected and which account a draft is sent from.
                </li>
              </ul>

              <h3 className={s.subheading}>How Portato uses it</h3>
              <ul className={p.list}>
                <li>
                  The model runs on your computer. When you ask, it searches your mail, reads threads and writes drafts.
                  Each search and read shows in the conversation.
                </li>
                <li>
                  Use in Chat and Use in Work, in Settings › Integrations, control where the model can use each account.
                  Both are on after you connect an account.
                </li>
                <li>
                  The model cannot send mail. Portato sends a draft only when you click Send on it, after 5 seconds in
                  which you can click Undo.
                </li>
                <li>Portato uses Gmail data only to search, read, draft and send mail for you.</li>
              </ul>

              <h3 className={s.subheading}>Where it is stored</h3>
              <p className={p.prose}>Portato stores Gmail data on your computer.</p>
              <ul className={p.list}>
                <li>
                  The sign-in of each account (a refresh token) is stored only in your system's secret store, one item
                  per account: the macOS Keychain, the Windows Credential Manager, or the Secret Service on Linux. No
                  file holds a Google token. The short-lived access tokens stay in memory. On Windows, if your account
                  uses a roaming profile, Windows can copy the stored sign-in with your profile.
                </li>
                <li>
                  The address of each account, the permissions Google granted for it and your Gmail settings are in{' '}
                  <code className={s.code}>~/.mlx-node/chat/gmail.json</code>.
                </li>
                <li>Mail that the model reads becomes part of the conversation, which is stored on your computer.</li>
                <li>
                  What became of each draft is in <code className={s.code}>~/.mlx-node/chat/gmail-drafts/</code>, one
                  file for a conversation and its forks. For a sent draft, this record keeps the account it was sent
                  from, the To and Cc lines, the subject and the text that was sent.
                </li>
              </ul>

              <h3 className={s.subheading}>Who it is shared with</h3>
              <ul className={p.list}>
                <li>
                  Portato gets your mail from Google directly. Portato and its developers never receive it. No Portato
                  server can read it.
                </li>
                <li>
                  Web search and browser tabs after a mail read, in Chat and Work. After a conversation has read mail,
                  each web search, page read, browser page open (<code className={s.code}>browser_open</code>) and
                  browser typing call (<code className={s.code}>browser_type</code>) waits for you — in Chat and in
                  every Work permission mode, including Bypass. A card shows exactly what will be sent and the provider
                  or site it goes to. If you click Allow, it goes to that provider or site. If you click Always allow,
                  these checks stop for every conversation. You can turn them on again with Ask before web search in
                  Settings › Integrations › Gmail. With the checks off, a harmful email could make the model put mail
                  text in a web search, address or page form.
                </li>
                <li>
                  Work. If Use in Work is on, the Work agent can search and read mail. Its commands follow the
                  permission mode that you pick, and a command that you allow can send data, mail text included, to
                  other places.
                </li>
                <li>
                  Apart from what you allow in the two cases above, Portato does not sell, give or transfer Gmail data
                  to anyone.
                </li>
              </ul>

              <h3 className={s.subheading}>What Portato does not do with it</h3>
              <ul className={p.list}>
                <li>It does not use Gmail data to train any model.</li>
                <li>It does not use Gmail data for ads, and it does not sell it.</li>
                <li>No person at Portato reads your mail. We never receive it.</li>
              </ul>

              <h3 className={s.subheading}>How to remove access and delete data</h3>
              <ul className={p.list}>
                <li>
                  Click Disconnect next to an account in Settings › Integrations. Portato turns that account off, asks
                  Google to end its access, and deletes its sign-in from the secret store. If Google cannot be reached,
                  Portato tries again later, and until then the sign-in stays in the secret store, unused.
                </li>
                <li>
                  You can also remove Portato's access at any time on your{' '}
                  <a className={c.link} href={GOOGLE_PERMISSIONS}>
                    Google Account permissions page
                  </a>
                  .
                </li>
                <li>
                  Disconnect does not delete conversations: they keep the mail they show. Deleting a conversation in
                  Portato deletes it and its draft records from your computer. Forks of a conversation share these
                  records, so the records go when you delete the last one.
                </li>
              </ul>

              <h3 className={s.subheading}>Limited Use</h3>
              <p className={p.prose}>
                Portato's use and transfer of information received from Google APIs to any other app will adhere to the{' '}
                <a className={c.link} href={USER_DATA_POLICY}>
                  Google API Services User Data Policy
                </a>
                , including the Limited Use requirements.
              </p>
            </section>

            <section className={s.section} aria-labelledby="website">
              <h2 id="website" className={s.heading}>
                This website
              </h2>
              <ul className={p.list}>
                <li>The site has no analytics, and its own code sets no cookies.</li>
                <li>It keeps your light or dark theme choice in your browser's local storage.</li>
                <li>It loads its fonts, images and scripts from portato.si only.</li>
                <li>
                  The Download button picks the build for your system from what your browser sends (the user agent and
                  platform hints). For each click it records the time, the system (Mac, Windows or Linux), the release
                  and whether it sent you to a file or to the releases page. It does not record your IP address or your
                  user agent. The file then downloads from GitHub.
                </li>
                <li>
                  Like most hosting providers, the provider that runs this site can keep request logs, such as IP
                  addresses, to run and protect the service.
                </li>
              </ul>
            </section>

            <section className={s.section} aria-labelledby="changes">
              <h2 id="changes" className={s.heading}>
                Changes to this policy
              </h2>
              <p className={p.prose}>
                If this policy changes, we post the new text on this page and change the date at the top.
              </p>
            </section>

            <section className={s.section} aria-labelledby="contact">
              <h2 id="contact" className={s.heading}>
                Who makes Portato
              </h2>
              <p className={p.prose}>
                Portato is made by one independent developer, not a company. In this policy, “we” means that developer.
              </p>
              <p className={p.prose}>
                Write to{' '}
                <a className={c.link} href={`mailto:${CONTACT}`}>
                  {CONTACT}
                </a>
                . The{' '}
                <a className={c.link} href="/terms">
                  terms of service
                </a>{' '}
                tell the rules for using Portato.
              </p>
            </section>
          </div>
        </div>
      </main>
      <SiteBottom variant="columns" />
    </>
  );
}
