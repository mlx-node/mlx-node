import l from '../landing.module.css';
import styles from './portato.module.css';

const STAYS = [
  'The inference server binds 127.0.0.1 only, and every inference route needs a token.',
  'The Control Panel has no HTTP server and opens no port.',
  'On a Mac, search and page reader keys are stored in the Keychain and are not shown again after you enter them.',
];

/** C'6. Only what was checked in the code: no "no telemetry" and no "fully offline" line. */
export default function Local() {
  return (
    <section id="local" className={l.section} aria-labelledby="local-title">
      <div className={l.inner}>
        <header className={l.header}>
          <h2 id="local-title" className={l.heading}>
            What stays on your machine
          </h2>
        </header>
        <div className={styles.stack}>
          <ul className={styles.list}>
            {STAYS.map((line) => (
              <li key={line}>{line}</li>
            ))}
            <li>
              Work starts in Ask mode, where shell commands, file edits and MCP tool calls wait for you. Reading and
              searching files does not ask, and saved grants and allow rules, yours or in the folder's own settings, can
              let a call run without asking.{' '}
              <a className={l.link} href="/docs/portato#what-ask-does-not-cover">
                What Ask does not cover
              </a>
            </li>
          </ul>
          <div className={styles.block}>
            <h3 className={l.subheading}>What leaves it</h3>
            <p className={styles.prose}>
              Inference runs on your machine. Models download from Hugging Face, and the app checks GitHub Releases for
              updates on macOS and Linux. It also checks for a new version of the agent at launch and every 6 hours. Web
              search uses the provider you pick with your own key, or stays off. GitHub link previews send only the
              repository and the issue, pull request, commit or advisory id, never message text. If you connect Gmail,
              the app gets your mail from Google directly, with no server of ours between, and the model reads it on
              your machine. After Chat reads mail, each web search shows what it sends and waits for you, until you pick
              Always allow.{' '}
              <a className={l.link} href="/privacy#google">
                How Portato uses Gmail data
              </a>
            </p>
          </div>
        </div>
      </div>
    </section>
  );
}
