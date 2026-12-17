import { SectionHeader } from '@/ui/SectionHeader';
import { ChevronRight, Gauge, KeyRound, LaptopMinimal, Server, type LucideIcon } from 'lucide-react';

import l from '../landing.module.css';
import styles from './Privacy.module.css';

const STAYS: { icon: LucideIcon; text: string }[] = [
  {
    icon: Server,
    text: 'The inference server binds 127.0.0.1 only, and every inference route needs a token.',
  },
  { icon: Gauge, text: 'The Control Panel has no HTTP server and opens no port.' },
  {
    icon: KeyRound,
    text: 'On a Mac, search and page reader keys are stored in the Keychain and are not shown again after you enter them.',
  },
  {
    icon: LaptopMinimal,
    text: 'Your phone and your other computers can connect to this one only after you turn on sharing in Settings › Remote and pair them, over TLS 1.3 with a post-quantum key exchange.',
  },
];

interface Leaving {
  to: string;
  when: string;
  /** Behind the disclosure: it needs an action of the reader's own first, or is a detail of one above. */
  more?: boolean;
}

const LEAVES: Leaving[] = [
  { to: 'Hugging Face', when: 'Models download from it.' },
  { to: 'GitHub Releases', when: 'The app checks it for updates on macOS and Linux.' },
  {
    to: 'Agent updates',
    more: true,
    when: 'The app checks for a new version of the agent at launch and every 6 hours.',
  },
  {
    to: 'Web search',
    when: 'It stays off until you pick a provider (DuckDuckGo needs no key; other providers use your own key).',
  },
  {
    to: 'Peek and agent browser tabs',
    more: true,
    when: 'Pages you or the agent open in Peek connect directly to those websites. Agent tabs run in an isolated in-memory session cleared when closed, with no access to your 1Password logins.',
  },
  {
    to: 'GitHub link previews',
    more: true,
    when: 'Only the repository and the issue, pull request, commit or advisory id, never message text.',
  },
  {
    to: 'Gmail',
    when: 'If you connect it, the app gets your mail from Google directly, with no server of ours between, and the model reads it on your machine. After Chat or Work reads mail, each web search, page read, browser open and browser typing shows what it sends and waits for you (even in Bypass), until you pick Always allow.',
  },
  {
    to: '1Password',
    more: true,
    when: 'Optional. Portato talks only to the 1Password app on your computer. Passwords stay in 1Password and fill only your own Peek tabs after you approve.',
  },
  { to: 'Your local network', more: true, when: 'Portato looks for computers that share on it with Bonjour.' },
  {
    to: 'A paired device',
    when: 'Prompts and replies go between your two devices directly, with no server of ours between.',
  },
  {
    to: 'Cloudflare',
    when: 'Optional, only if you set up away-from-home Remote in Settings › Remote. The relay runs in your own Cloudflare account and carries the encrypted TLS 1.3 connection; Cloudflare sees IP addresses, timing and byte counts, never content.',
  },
  {
    to: 'iPhone notifications',
    more: true,
    when: "Off until you turn them on in Portato on your iPhone. Then your computer sends them, encrypted for that phone, through Portato's push service and Apple. Neither can read the words.",
  },
  {
    to: 'An mlx serve server you add',
    more: true,
    when: 'Prompts, replies and the token you enter go to that server when you use its engine.',
  },
  {
    to: 'Work commands',
    more: true,
    when: 'A command that you allow, or that your allow rules let run, can send data to other places.',
  },
];

function LeavingRows({ rows }: { rows: Leaving[] }) {
  return (
    <dl className={styles.rows}>
      {rows.map((row) => (
        <div key={row.to} className={styles.leave}>
          <dt className={styles.to}>{row.to}</dt>
          <dd className={styles.when}>{row.when}</dd>
        </div>
      ))}
    </dl>
  );
}

/**
 * Only what was checked in the code: no "no telemetry" and no "fully offline" line. `local` and `local-title` are the
 * ids of the old /portato page's section of the same content: /portato redirects here with its hash.
 */
export default function Privacy() {
  return (
    <section id="privacy" className={l.section} aria-labelledby="privacy-title">
      <div id="local" className={l.inner}>
        <SectionHeader
          id="privacy-title"
          title="What stays on your device, and what leaves it"
          lead="Inference runs on your machine. These are the main things that reach the network, and when."
        >
          <a className={l.link} href="/privacy#leaves">
            What leaves your computer, in the privacy policy
          </a>
        </SectionHeader>
        <div className={styles.cards}>
          <div className={styles.card}>
            <h3 id="local-title" className={styles.title}>
              Stays on your machine
            </h3>
            <ul className={`${styles.rows} ${styles.stays}`}>
              {STAYS.map(({ icon: Icon, text }) => (
                <li key={text} className={styles.stay}>
                  <Icon className={styles.icon} size={18} strokeWidth={1.75} aria-hidden="true" />
                  <span>{text}</span>
                </li>
              ))}
            </ul>
          </div>
          <div className={styles.card}>
            <h3 className={styles.title}>Leaves it, and when</h3>
            <LeavingRows rows={LEAVES.filter((row) => row.more !== true)} />
            <details className={styles.more}>
              <summary className={styles.summary}>
                <ChevronRight className={styles.chevron} size={16} strokeWidth={1.75} aria-hidden="true" />
                Every other case
              </summary>
              <LeavingRows rows={LEAVES.filter((row) => row.more === true)} />
            </details>
          </div>
        </div>
        <p className={styles.links}>
          <a className={l.link} href="/privacy#google">
            How Portato uses Gmail data
          </a>
          <a className={l.link} href="/privacy">
            Privacy policy
          </a>
        </p>
      </div>
    </section>
  );
}
