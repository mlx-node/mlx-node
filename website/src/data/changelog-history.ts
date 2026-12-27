import type { ChangelogEntry } from '@dashboard/lib/changelog';

/**
 * The demos the site keeps: each one a past highlight's (src/portato/past-demos.tsx), plus the two Peek demos of the
 * landing page's `#more` section.
 */
export const PAST_DEMO_KEYS = [
  'warm-start',
  'engine-control',
  'recommended-model',
  'web-search-duckduckgo',
  'gmail-route',
  'qwen4-model',
  'peek-dev-server',
  'code-preview',
  'peek-links',
  'remote-pair',
  'remote-switch',
  'remote-cloudflare',
  'qwen4-speed',
  'work-web',
  'agent-browser',
  'onepassword-fill',
  'remote-engine',
  'work-skills',
  'system-one-source',
  'clef-decide',
  'images',
  'pair-phone',
  'cache-page',
  'notify',
  'any-file',
  'picture-model',
  'thread-pictures',
  'start-model',
  'nemochonk',
] as const;

export type PastDemoKey = (typeof PAST_DEMO_KEYS)[number];

/**
 * Every released version before the app's newest one, newest first. The app ships only its newest entry
 * (packages/dashboard/ui/src/lib/changelog.ts); `/changelog` lists both (src/portato/changelog.ts).
 */
export const CHANGELOG_HISTORY: readonly ChangelogEntry<PastDemoKey>[] = [
  {
    version: '0.0.38',
    date: '2026-12-20',
    highlights: [
      {
        title: 'See the pictures the model reads',
        text: 'When the model opens a picture or a PDF page, or takes a screenshot of a web page, you now see it in the conversation, on your computer and on your iPhone. Click or tap it for the full size.',
        demo: 'thread-pictures',
      },
      {
        title: 'One model on all your devices',
        text: 'Your computer, a paired computer and your iPhone now start a new conversation on the same model: the one your computer has in memory, or the one it used last. A model you pick in one conversation changes no other one.',
        demo: 'start-model',
      },
      {
        title: "Run Mistral's NemoChonk Nano",
        text: 'This preview model reads text and pictures, on a Mac with Apple silicon. Run "~/.mlx-node/bin/mlx download model -m mistralai/NemoChonk-Nano-95B-A7B-Preview" in a terminal to download it (63.3 GB), then pick it in the model menu. We tested it on a Mac with 128 GB of memory.',
        demo: 'nemochonk',
      },
    ],
    changes: [
      {
        type: 'new',
        text: 'The Engine page shows how much memory the cache of your conversations uses, as "KV cache pool".',
        pr: 596,
      },
      {
        type: 'improved',
        text: 'On Windows and Linux, Portato uses the words of that system, such as "this PC" and "File Explorer", and Work shows only the name of a Windows folder, not its whole path.',
        pr: 592,
      },
      {
        type: 'improved',
        text: 'In Work, the model waits for the report of a workflow it started and no longer does the same research again.',
        pr: 594,
      },
      {
        type: 'improved',
        text: 'The side menu of the iPhone app opens faster.',
        pr: 598,
      },
      {
        type: 'fixed',
        text: 'On Windows, Portato now brings its own agent, so Work uses the newest one, and the model no longer reads a long conversation from the start again at each message.',
        pr: 599,
      },
      {
        type: 'fixed',
        text: 'In the Microsoft Store version on Windows, the engine no longer stops right after it starts.',
        pr: 593,
      },
      {
        type: 'fixed',
        text: "Two conversations on different models no longer unload each other's model before the answer starts.",
        pr: 597,
      },
      {
        type: 'fixed',
        text: 'The iPhone app no longer shows "Connecting to" your computer each time you return to it.',
        pr: 598,
      },
      {
        type: 'fixed',
        text: 'In the iPhone app, closing a long thought no longer leaves a large empty space.',
        pr: 597,
      },
    ],
  },
  {
    version: '0.0.36',
    date: '2026-12-18',
    highlights: [
      {
        title: 'Know when Portato needs you',
        text: 'Your computer shows a notification when an approval or a question waits for you, and when long work is finished. Turn them on in the iPhone app too, and your phone tells you when you are away.',
        demo: 'notify',
      },
      {
        title: 'Give Work any file',
        text: 'Add a video, an archive or any other file to a message, and the agent in Work opens it from where it is on your disk. From an iPhone, the file goes to your computer first.',
        demo: 'any-file',
      },
      {
        title: 'One model for all your pictures',
        text: 'Images now makes, changes and combines pictures with Qwen-Image-2.1, a 15.3 GB download instead of 45.5 GB, on a Mac with 16 GB of memory or more. The older picture models no longer run, so download it on the Images page. Its license is for non-commercial research and evaluation.',
        demo: 'picture-model',
      },
    ],
    changes: [
      {
        type: 'new',
        text: 'You can install the beta of Portato for iPhone with TestFlight, without Xcode. The link is on portato.si.',
        pr: 573,
      },
      {
        type: 'new',
        text: 'Settings › Notifications has a switch for what needs you, a switch for finished work, and the sound.',
        pr: 586,
      },
      {
        type: 'improved',
        text: 'Large pictures on the Images page now have about 4 megapixels, for example 2048 by 2048 pixels.',
        pr: 585,
      },
      {
        type: 'improved',
        text: 'In the iPhone app, a tap outside the message box puts the keyboard away on every page.',
        pr: 589,
      },
      {
        type: 'fixed',
        text: 'In the iPhone app, the message box is empty after Send with a Pinyin keyboard.',
        pr: 586,
      },
      {
        type: 'fixed',
        text: 'In the iPhone app, Return on a hardware keyboard keeps the Pinyin letters you typed.',
        pr: 590,
      },
      {
        type: 'fixed',
        text: 'On the New screen, the note about a file that Chat refused goes away when you switch to Work.',
        pr: 588,
      },
    ],
  },
  {
    version: '0.0.35',
    date: '2026-12-17',
    highlights: [
      {
        title: 'Make pictures on your Mac',
        text: 'On the new Images page you write what you want to see, watch the picture form step by step, then say what to change. Every version stays, and it all runs on your Mac, which needs Apple silicon and 32 GB of memory or more.',
        demo: 'images',
      },
      {
        title: 'Use Portato from your iPhone',
        text: "Pair an iPhone or iPad to use your computer's Chat, Work, Images and Engine pages, at home or away through Cloudflare. It is a preview for iOS 26 that you build with Xcode.",
        demo: 'pair-phone',
      },
      {
        title: 'Every disk cache on one page',
        text: 'The Cache page now lists the cache of each model beside the shared one. Select a cache to see its size and how often it helps, or delete the ones you no longer need.',
        demo: 'cache-page',
      },
    ],
    changes: [
      {
        type: 'new',
        text: 'From a chat, Make a picture sends your words to the Images page, and Open in Images takes a picture there so you can change it.',
        pr: 579,
      },
      {
        type: 'new',
        text: 'With the mlx command, mlx serve can turn speech into text with Cohere Transcribe 2.0 and give the time of each word.',
        pr: 563,
      },
      {
        type: 'new',
        text: 'With the mlx command, mlx tts and mlx serve can read text aloud with Fish Audio S2-Pro, also in a voice you give them.',
        pr: 571,
      },
      {
        type: 'improved',
        text: "The Models page and the model picker mark the version of a model that fits your computer's memory as Recommended.",
        pr: 569,
      },
      {
        type: 'improved',
        text: 'A new conversation starts on the model that is already in memory. With none in memory, it takes the model you picked last, or Qwen4-35B-A3B the first time.',
        pr: 569,
      },
      {
        type: 'improved',
        text: 'On a Mac, Qwen4-35B-A3B has fewer long pauses when several answers run at the same time.',
        pr: 564,
      },
      {
        type: 'fixed',
        text: 'A device that you pair again no longer shows twice in Settings › Remote, and Forget now ends the pairing on both devices.',
        pr: 581,
      },
      {
        type: 'fixed',
        text: 'An email draft in a conversation you forked can be sent only once.',
        pr: 569,
      },
      {
        type: 'fixed',
        text: 'Open in Gmail and Check in Gmail open the right message again, not a page that is not found.',
        pr: 565,
      },
      {
        type: 'fixed',
        text: 'Messages from QQ Mail no longer show codes such as &nbsp; in their text.',
        pr: 565,
      },
      {
        type: 'fixed',
        text: 'On Windows, an answer no longer stops when the computer is very busy.',
        pr: 567,
      },
    ],
  },
  {
    version: '0.0.34',
    date: '2026-12-14',
    highlights: [
      {
        title: 'Add skills to Work',
        text: 'In Settings › Coding, install skills from a GitHub repository, a folder or a plugin marketplace, for all your projects or just one, and use them as slash commands in Work. Before anything is installed, you see each skill and its files, and whether it comes with scripts.',
        demo: 'work-skills',
      },
      {
        title: 'System One shows what it reads',
        text: 'While a run reads your text, images or PDF pages, System One shows them beside the answers, and in Extract you can select a field to see the words it came from. A run and its answers are still there when you leave the page and come back.',
        demo: 'system-one-source',
      },
      {
        title: 'Clef-2 decides with images',
        text: 'Decide in System One can now use Clef-2, which reads up to four images along with your case. You can download it on the Models page or from Get models in System One.',
        demo: 'clef-decide',
      },
    ],
    changes: [
      {
        type: 'new',
        text: 'Settings › Appearance has a Status icon switch that hides Portato from the menu bar on Mac, or from the system tray on Windows and Linux, where closing the window then quits it.',
        pr: 541,
      },
      {
        type: 'new',
        text: 'Cmd+W (Ctrl+W on Windows and Linux) closes the window, or the Peek tab when Peek has focus.',
        pr: 541,
      },
      {
        type: 'new',
        text: 'In Chat and Work, Tab moves to the message box when no button or field has focus.',
        pr: 541,
      },
      {
        type: 'new',
        text: 'Type /perf-metrics in a Chat or Work conversation to record its speed details, so Export for debug shows where the time went.',
        pr: 558,
      },
      {
        type: 'new',
        text: "The Command Palette can open or close a Peek tab, show the agent's tab, take it over or hand it back, and stop the agent's browsing.",
        pr: 557,
      },
      {
        type: 'new',
        text: 'On RTX Spark and DGX Spark, the Models page offers Clef-2 as an NVFP4-MXFP8 build, which loads in about 5 seconds on RTX Spark.',
        pr: 555,
      },
      {
        type: 'improved',
        text: 'When you switch a Chat or Work conversation to a model of another family, the thread says it is compacted for the new model, and why.',
        pr: 559,
      },
      {
        type: 'improved',
        text: 'In Peek, your matching 1Password logins and one-time codes show right under the field you click into, and picking one opens the approval sheet.',
        pr: 551,
      },
      {
        type: 'improved',
        text: "In Chat and Work, the agent's page screenshots are kept with the conversation, so they still show after you open it again.",
        pr: 557,
      },
      {
        type: 'improved',
        text: 'Chat bubbles no longer show a time tooltip when you hover over them.',
        pr: 541,
      },
      {
        type: 'improved',
        text: 'On RTX Spark and DGX Spark, the recommended Qwen4-35B-A3B download on the Models page is now the NVFP4-MXFP8 build.',
        pr: 544,
      },
      {
        type: 'improved',
        text: 'On a Mac, System One now offers Clairic Flash, Clairic and Clef-2 only as UD-Q6_K builds, and Clef-2 needs 64 GB of memory.',
        pr: 561,
      },
      {
        type: 'improved',
        text: 'On RTX Spark and DGX Spark, System One offers new NVFP4-MXFP8 builds of Clairic, which read long text about twice as fast as 0.0.33 did on RTX Spark.',
        pr: 550,
      },
      {
        type: 'improved',
        text: "In Work, Node.js commands show their own icon, and on Windows a command run through its .exe or .cmd file shows its program's icon too.",
        pr: 544,
      },
      {
        type: 'fixed',
        text: 'On Macs with 96 GB of memory or more, Qwen4-35B-A3B UD-Q6_K loads in 3 to 4 seconds again and takes over 20 GB less memory.',
        pr: 552,
      },
      {
        type: 'fixed',
        text: 'On Macs with 16 GB of memory or less, Qwen3 no longer slows down from swapping right after it loads.',
        pr: 540,
      },
      {
        type: 'fixed',
        text: 'In System One on a Mac, Auto-detect with an image no longer fails with a grammar error.',
        pr: 545,
      },
      {
        type: 'fixed',
        text: "In Work, Qwen4 no longer stops with an error when a file or tool output quotes the model's image markers.",
        pr: 554,
      },
    ],
  },
  {
    version: '0.0.33',
    date: '2026-12-10',
    highlights: [
      {
        title: 'The agent can use a browser',
        text: 'In Chat and Work, the agent opens a page in Peek and clicks, types, presses keys and reads while you watch. It asks before its first click, typing or key press on a site unless Work is set to Bypass, and after reading mail (Ask before web and browser) opening pages and typing still ask even in Bypass. You can take over or stop it at any time.',
        demo: 'agent-browser',
      },
      {
        title: 'Sign in with 1Password',
        text: 'Connect the 1Password app in Settings › Integrations, and Peek fills your logins and one-time codes after you approve. Your passwords stay in 1Password, and the model never sees them.',
        demo: 'onepassword-fill',
      },
      {
        title: "Start a paired device's engine",
        text: 'When the engine of your other device is off, Portato says why and starts it with one click. You can also download models to that device from your Models page.',
        demo: 'remote-engine',
      },
    ],
    changes: [
      {
        type: 'new',
        text: 'In Peek, 1Password can also save a new login, or make a strong password for you when you sign up.',
        pr: 533,
      },
      {
        type: 'new',
        text: '"Agents can ask to sign in" in Settings › Integrations lets the agent ask for a saved login. It is off until you turn it on, and you approve each fill on this device.',
        pr: 533,
      },
      {
        type: 'new',
        text: "A web search API key or a remote server's token can come from 1Password. Portato reads it only when it needs it.",
        pr: 533,
      },
      {
        type: 'new',
        text: 'On Mac and Linux, Portato stops a Work command that uses too much memory, so your conversation can go on.',
        pr: 537,
      },
      {
        type: 'improved',
        text: 'Work now keeps the sign-ins of your MCP servers in an encrypted store locked by your keychain. Sign in to each server again after this update.',
        pr: 535,
      },
      {
        type: 'improved',
        text: 'The engine now starts without a model, and a model you download answers without an engine restart.',
        pr: 536,
      },
      {
        type: 'improved',
        text: 'In Settings › Remote, "Inference only" is now "Engine only". Devices you already paired this way can also download models to this device, and start or stop its engine.',
        pr: 536,
      },
      {
        type: 'improved',
        text: 'On RTX Spark, Qwen4 reads prompts about 48% faster in a long agent session.',
        pr: 538,
      },
      {
        type: 'improved',
        text: 'On RTX Spark, Qwen4 writes 13 to 18% faster when 2 to 4 answers run at once.',
        pr: 532,
      },
      {
        type: 'improved',
        text: 'On RTX Spark, the cache of a long Qwen4 chat takes less than a third of the memory it took before.',
        pr: 534,
      },
      {
        type: 'improved',
        text: "In Work, a subagent's view shows its steps with the same icons and rows as the main thread.",
        pr: 537,
      },
      {
        type: 'fixed',
        text: 'On RTX Spark, unloading Qwen4 gives its memory back.',
        pr: 532,
      },
      {
        type: 'fixed',
        text: 'A new Work chat keeps its folder after you delete the last conversation of that project.',
        pr: 537,
      },
    ],
  },
  {
    version: '0.0.32',
    date: '2026-12-09',
    highlights: [
      {
        title: 'Reach your device from anywhere',
        text: 'Click Set up in Settings › Remote and approve Portato in your free Cloudflare account. Away from home, your paired devices then reach this one through your own relay, encrypted end to end so Cloudflare cannot read it.',
        demo: 'remote-cloudflare',
      },
      {
        title: 'Qwen4 writes twice as fast',
        text: 'On an M5 Max, Qwen4-35B-A3B with its MTP weights now writes about 175 tokens a second, up from 74. Its first answer about 12 images comes almost 3 times sooner.',
        demo: 'qwen4-speed',
      },
      {
        title: 'Web search in Work',
        text: 'Work now searches and reads the web with the provider you set up for Chat. The pages it used show as sources in the thread.',
        demo: 'work-web',
      },
    ],
    changes: [
      {
        type: 'new',
        text: 'Remote names each device by its kind: Mac, RTX Spark or DGX Spark. Nearby devices and saved hosts show the kind beside the address.',
        pr: 529,
      },
      {
        type: 'improved',
        text: 'On your network, a paired device connects directly and skips Cloudflare. It uses the relay only away from home, and the relay passes on only data that Portato encrypts end to end.',
        pr: 529,
      },
      {
        type: 'new',
        text: "Copy address in Settings › Remote gives an address that holds the relay's key, so you can pair a device that is already away from home.",
        pr: 529,
      },
      {
        type: 'new',
        text: 'Turn off in the Cloudflare row deletes the relay from your Cloudflare account. Paired devices still connect on your network.',
        pr: 529,
      },
      {
        type: 'new',
        text: 'If your Cloudflare sign-in reaches more than one account, the Cloudflare row asks which account gets the relay.',
        pr: 529,
      },
      {
        type: 'new',
        text: 'Settings › Remote has a How it works card: pair your devices, pick one in the title bar, use its models, and see how your data stays private away from home.',
        pr: 528,
      },
      {
        type: 'improved',
        text: "With another Mac's engine, the model picker groups each model's quantizations under one row, the same as on that Mac.",
        pr: 528,
      },
      {
        type: 'improved',
        text: 'Qwen4 reads a long chat with images 2.3 to 2.5 times faster past 180K tokens.',
        pr: 524,
      },
      {
        type: 'improved',
        text: 'When one answer is read slowly, the other answers on the same model keep their speed.',
        pr: 522,
      },
      {
        type: 'improved',
        text: 'On RTX Spark and DGX Spark, Hy4-flash runs up to 4 answers at once, keeps its cache between turns, and drafts with the Hy4-flash-DFly2-B6 model.',
        pr: 527,
      },
      {
        type: 'improved',
        text: 'On RTX Spark, Qwen4-35B-A3B NVFP4 reads a long prompt up to 82% faster, writes 4 answers at once about 4 times faster, and keeps its cache when you restart Portato.',
        pr: 530,
      },
      {
        type: 'fixed',
        text: 'The title bar pill no longer cuts the bottom of letters such as the g in Engine.',
        pr: 528,
      },
      {
        type: 'fixed',
        text: 'Send now with files or folders now says that the message runs as its own turn.',
        pr: 528,
      },
    ],
  },
  {
    version: '0.0.31',
    date: '2026-12-07',
    highlights: [
      {
        title: 'Pair your Macs',
        text: 'Turn on sharing on one Mac. Click Pair on another Mac, approve the request on the first, then type the PIN it shows.',
        demo: 'remote-pair',
      },
      {
        title: 'Run on your bigger Mac',
        text: 'Pick a paired Mac in the title bar. Chat and Work on this Mac use its engine, or you control its whole Portato.',
        demo: 'remote-switch',
      },
      {
        title: 'Pages open beside the chat',
        text: 'Links, pull requests and code previews open in Peek, a side pane with tabs. You can keep chatting while the page stays in view.',
        demo: 'peek-links',
      },
    ],
    changes: [
      {
        type: 'new',
        text: 'Settings › Remote shares this Mac in one of two modes. Inference only lets paired Macs use its engine; Full control also lets them use its Chat, Work and Control Panel.',
        pr: 505,
      },
      {
        type: 'new',
        text: 'Click Pair on a Mac found on your network, then approve the request on that Mac. You can also pair by address, for example over Tailscale, or with a pairing code, and use the engine of an mlx serve server.',
        pr: 505,
      },
      {
        type: 'new',
        text: 'Pairing and every connection after it use TLS 1.3 with a post-quantum key exchange (X25519MLKEM768). Pairing sends a proof of the PIN, not the PIN. A PIN works once within 2 minutes, and you can revoke a paired Mac at any time.',
        pr: 505,
      },
      {
        type: 'improved',
        text: "With another Mac's engine, the Engine and Overview pages show its live speed, turns and history, and Work still edits files on this Mac.",
        pr: 505,
      },
      {
        type: 'new',
        text: 'The Name in Settings › Remote is the name other Macs see, and a new Name reaches your paired Macs. A paired Mac on your network shows Nearby, and in Nearby Macs a Mac that uses this one shows Uses this Mac.',
        pr: 515,
      },
      {
        type: 'new',
        text: 'Hover a link to peek at it, open it in your browser or copy it. Settings › Appearance › Links sets what a plain click does; Shift-click always peeks, and Cmd-click (Ctrl-click on Windows and Linux) always opens your browser.',
        pr: 502,
      },
      {
        type: 'new',
        text: 'When the agent starts a dev server in Work, click the localhost chip on its command to open the page in Peek. Ask for a change and watch the page update.',
        pr: 502,
      },
      {
        type: 'new',
        text: 'Finished HTML and SVG code blocks get a Preview button that opens the page in Peek. The page runs in its own sandbox, with no access to the app or your sign-ins.',
        pr: 502,
      },
      {
        type: 'new',
        text: 'Peek keeps up to 6 tabs, and each page stays alive while you read another. Option-Cmd-B (Ctrl+Alt+B on Windows and Linux) shows or hides the pane, and you can drag its edge to resize it.',
        pr: 502,
      },
      {
        type: 'new',
        text: 'Type an address such as localhost:3000 in Peek to open a server on this computer. Server and preview tabs have developer tools.',
        pr: 502,
      },
      {
        type: 'improved',
        text: 'Web pages, local servers and previews each run in their own session, which refuses permissions and downloads. Links that leave a page open in your browser.',
        pr: 502,
      },
      {
        type: 'improved',
        text: 'In Chat, tool calls sit in the thread without boxes, and web rows show the logo of the search provider that answered. A group of calls shows its total time and folds when it ends, unless a call failed or waits for you.',
        pr: 509,
      },
      {
        type: 'improved',
        text: 'An answer in Chat looks the same while it streams as when it is done, and long answers draw faster.',
        pr: 509,
      },
      {
        type: 'improved',
        text: "On the Sessions page, a session's turn timeline colors each step by kind and plays back smoothly.",
        pr: 509,
      },
      {
        type: 'fixed',
        text: 'A tool call no longer fails when the model puts quotes around a one-word value, such as a tool name.',
        pr: 509,
      },
      {
        type: 'improved',
        text: 'On Macs with 36 GB of memory or less, Qwen4-35B-A3B can now use up to 256K tokens of context. The part that does not fit in memory stays on the SSD.',
        pr: 517,
      },
      {
        type: 'improved',
        text: 'On Macs with 36 GB of memory, Qwen4-35B-A3B now keeps the whole model in memory and turns on fast speculative answers. On M3 and M4 Macs, it also reads prompts much faster.',
        pr: 508,
      },
      {
        type: 'improved',
        text: 'In a long agent session on an M5 Max, Qwen4-35B-A3B reads new input 70% faster and answers 48% faster than in 0.0.30.',
        pr: 511,
      },
      {
        type: 'improved',
        text: 'On an M5 Max, Qwen4-35B-A3B answers up to 61% faster in total when 2 to 4 chats run at once.',
        pr: 501,
      },
      {
        type: 'improved',
        text: 'When you add the first picture to a long Qwen4-35B-A3B chat, it no longer reads the whole chat again, and answers after a picture come faster.',
        pr: 511,
      },
      {
        type: 'improved',
        text: 'In Chat and Work, a Qwen4-35B-A3B or Qwen 3.8 Flash Next conversation can now hold up to 64 pictures instead of 4.',
        pr: 504,
      },
      {
        type: 'new',
        text: 'Qwen4-35B-A3B now runs on Windows and Linux with an NVIDIA GPU that has 32 GB of memory or more. On DGX Spark and RTX Spark, it uses the NVFP4 build by default.',
        pr: 500,
      },
      {
        type: 'improved',
        text: 'On DGX Spark and RTX Spark, mlx serve and mlx tts turn speech into text and text into speech faster, and Qwen3-ASR can load Q8_0 GGUF files.',
        pr: 513,
      },
      {
        type: 'fixed',
        text: 'On Windows with an NVIDIA GPU, the first message after you install Portato no longer fails.',
        pr: 503,
      },
      { type: 'improved', text: 'On Windows, Portato now installs about 2,360 files instead of 7,682.', pr: 499 },
    ],
  },
  {
    version: '0.0.30',
    date: '2026-12-06',
    highlights: [
      {
        title: 'Web search with no API key',
        text: 'Choose DuckDuckGo on the Web Search page with Crawler off to search the web and read approved pages directly in Chat and Work. No account or API key needed.',
        demo: 'web-search-duckduckgo',
      },
      {
        title: 'Gmail in Chat and Work',
        text: 'Connect up to 5 Gmail accounts and ask what needs your reply. Gmail connects directly to Google with no Portato server, and only you can send.',
        demo: 'gmail-route',
      },
      {
        title: 'Qwen4-35B-A3B on Apple Silicon',
        text: 'Qwen4-35B-A3B is the new recommended default on Apple Silicon Macs with at least 32 GB of memory. It brings vision, up to 1M context depending on available memory, and fast speculative answers.',
        demo: 'qwen4-model',
      },
    ],
    changes: [
      {
        type: 'new',
        text: 'On Apple Silicon Macs with 64 GB or more of memory, Qwen4-35B-A3B defaults to the higher-precision UD-Q6_K build (51.9 GB), while UD-Q4_K_XL (47.4 GB) remains available for Macs with at least 32 GB; both stream Q8_0 Engram weights from SSD, and Inkling-2-Mini stays the default on Macs under 32 GB, Windows, and Linux.',
        pr: 495,
      },
      {
        type: 'improved',
        text: 'Default sampling settings now match official model-card presets across Qwen4, Qwen3.5/3.6/3.8, Qwen3, and Gemma 4 (including thinking and non-thinking modes where supported), and follow per-model defaults from generation_config.json and GGUF metadata unless overridden.',
        pr: 495,
      },
      {
        type: 'improved',
        text: 'Metal decode and speculative-drafting optimizations keep the draft head active on longer contexts and reduce GPU sync waits for faster Qwen4-35B-A3B replies, especially across concurrent chats.',
        pr: 495,
      },
      {
        type: 'improved',
        text: 'Portato now opens straight into the workspace while scanning your models folder in the background, showing placeholders in Overview Health and a Scanning models status on the Models page.',
        pr: 494,
      },
      {
        type: 'improved',
        text: 'The Sessions page now fills in prefill stats from saved SQLite trace records when a session log does not include prefill counts.',
        pr: 494,
      },
      {
        type: 'new',
        text: 'Connect Gmail from the Tools menu or Settings › Integrations, where GitHub sign-in also moved from Coding.',
        pr: 486,
      },
      {
        type: 'new',
        text: 'Your Gmail sign-in stays in the macOS Keychain, Windows Credential Manager or system keyring, and by default Chat asks before searching the web after reading mail.',
        pr: 486,
      },
      {
        type: 'new',
        text: 'Sending a Gmail draft waits 5 seconds with an Undo button, and each draft shows which account it sends from.',
        pr: 487,
      },
      {
        type: 'new',
        text: 'Gmail settings open with a route view showing the Gmail connection goes straight to Google with no Portato server, alongside the Work access note.',
        pr: 489,
      },
      {
        type: 'improved',
        text: 'Your chosen search provider and separate Firecrawl Crawler toggle on the Web Search page keep working as before; select DuckDuckGo with Crawler off for direct page reads in Chat and Work.',
        pr: 490,
      },
      {
        type: 'new',
        text: 'Set the default permission mode for new Work conversations in Settings › Coding › Work.',
        pr: 484,
      },
      {
        type: 'improved',
        text: 'Portato no longer preloads a model when the window opens, so memory stays free until you send a message.',
        pr: 485,
      },
      {
        type: 'improved',
        text: 'Chat uses a 48% smaller system prompt, and PDF pages are marked as data in Chat and Work.',
        pr: 483,
      },
      {
        type: 'improved',
        text: 'Qwen 3.8 Flash Next and Inkling-2-Mini load and answer faster on NVIDIA GPUs and Windows ARM64, with faster disk cache reuse.',
        pr: 474,
      },
      {
        type: 'fixed',
        text: 'Qwen4 follow-up turns with cached images in memory now run alongside other chats, and the Engine and Overview pages show waiting for active turns instead of no free lane during exclusive turns.',
        pr: 491,
      },
    ],
  },
  {
    version: '0.0.28',
    date: '2026-12-04',
    highlights: [
      {
        title: 'Faster first answer',
        text: 'Portato loads your model as soon as the window opens, so your first message no longer waits for it.',
        demo: 'warm-start',
      },
      {
        title: 'Start and stop the engine on the Engine page',
        text: 'The Engine page has a Start engine and a Stop engine button. The menu bar icon no longer has them.',
        demo: 'engine-control',
      },
      {
        title: 'Inkling-2-Mini is the recommended model',
        text: 'A new setup suggests Inkling-2-Mini first, and the model list shows it at the top.',
        demo: 'recommended-model',
      },
    ],
    changes: [
      {
        type: 'improved',
        text: 'Inkling-2-Mini prepares its GPU kernels while it loads, so its first answer starts sooner.',
        pr: 469,
      },
      {
        type: 'improved',
        text: 'Model caches are kept in ~/.cache/mlx-node. The app leaves the old ~/.mlx-node/cache folder as it is.',
        pr: 469,
      },
      {
        type: 'improved',
        text: 'The Chat item in the sidebar opens the conversation that is answering right now, if there is one.',
        pr: 469,
      },
      { type: 'improved', text: 'The Now strip on the Engine page shows Tokens generated and Disk cache.', pr: 469 },
      {
        type: 'new',
        text: 'This window: after an update, Portato shows what changed. Open it again from the command palette or Settings.',
        pr: 471,
      },
      {
        type: 'new',
        text: 'Portato tells you when an update is ready, in the sidebar and with a notification. Restart from there or from Settings.',
        pr: 475,
      },
      {
        type: 'new',
        text: 'Type /export-for-debug in a conversation, or use Export for debug… on the Sessions page, to save it as a zip for a bug report. Portato takes out keys and private data first, and you review the rest before you share it.',
        pr: 478,
      },
      {
        type: 'new',
        text: 'Ask Portato how to set it up or how to report a problem. Its built-in help answers in Chat and Work.',
        pr: 477,
      },
      {
        type: 'improved',
        text: 'The model knows it runs in Portato, which model it is, and where its weights are on your Mac.',
        pr: 477,
      },
      {
        type: 'improved',
        text: 'After you switch models in a conversation, the new model is told which model it is now.',
        pr: 479,
      },
      { type: 'improved', text: 'Work shows commands and diffs in color.', pr: 477 },
      {
        type: 'new',
        text: 'The Engine and Overview pages warn you when memory is tight or the cache cannot save.',
        pr: 470,
      },
      {
        type: 'fixed',
        text: 'When your Mac is short on memory, Inkling-2 still saves and restores a conversation instead of reading it all again.',
        pr: 470,
      },
      { type: 'fixed', text: 'Chat opens at the latest message when you come back to it from another page.', pr: 476 },
      {
        type: 'fixed',
        text: 'A message no longer fails after you pick a new model for a conversation that was closed.',
        pr: 479,
      },
    ],
  },
  {
    version: '0.0.27',
    date: '2026-12-01',
    highlights: [
      {
        title: 'Inkling-2-Mini is much faster',
        text: 'It writes answers faster and reads long prompts in far less time.',
      },
      {
        title: 'Colored code in Chat and Work',
        text: 'Code blocks in replies are colored for their language, in light and dark.',
      },
      {
        title: 'See what fills the context',
        text: 'The Context panel shows how much of the model’s context window a conversation uses, and what takes the room.',
      },
    ],
    changes: [
      { type: 'new', text: 'Qwen3 MoE models and quantized Qwen3 models run, also from GGUF files.', pr: 454 },
      {
        type: 'new',
        text: 'Pictures you sent show as thumbnails that open in a viewer, and you can copy them.',
        pr: 451,
      },
      { type: 'new', text: 'A Licenses tab in Settings lists the third-party software in the app.', pr: 452 },
      {
        type: 'improved',
        text: 'A new chat in the same folder reuses the saved start of earlier ones, so a long setup is not read again.',
        pr: 459,
      },
      {
        type: 'improved',
        text: 'On DGX Spark, Inkling-2-Mini and Qwen3.5 MoE read prompts much faster.',
        pr: 458,
      },
      {
        type: 'improved',
        text: 'Work runs a newer agent that keeps its token count right after Compact and Stop.',
        pr: 460,
      },
      {
        type: 'fixed',
        text: 'A new conversation stays in the list while its first answer waits for the model.',
        pr: 451,
      },
      {
        type: 'fixed',
        text: 'Opening a newer Portato while an older copy runs no longer quietly brings up the old one.',
        pr: 447,
      },
      { type: 'fixed', text: 'On Windows and Linux the title bar lines up with the sidebar.', pr: 447 },
    ],
  },
  {
    version: '0.0.26',
    date: '2026-11-29',
    highlights: [
      {
        title: 'Token activity on the Overview',
        text: 'See your tokens per day over the last year, with your peak day, longest turn and streaks.',
      },
      {
        title: 'One Settings page',
        text: 'Theme, model colors, fonts, the GitHub sign-in and your data folders are now in one place. Press ⌘, to open it.',
      },
      {
        title: 'Portato on DGX Spark',
        text: 'A Linux build for NVIDIA DGX Spark, installed as a .deb. The app tells you when a new version is out.',
      },
    ],
    changes: [
      {
        type: 'new',
        text: 'Links to GitHub pull requests, issues and commits in a conversation show their title and state.',
        pr: 439,
      },
      { type: 'new', text: 'Commands the agent ran show the logo of the program, such as git, npm or cargo.', pr: 439 },
      { type: 'improved', text: 'Prompts are read faster on Apple Silicon, with a newer MLX.', pr: 442 },
    ],
  },
  {
    version: '0.0.25',
    date: '2026-11-29',
    highlights: [
      {
        title: 'A new model picker',
        text: 'Chat, Work and System One share one model menu: recommended models on top, the rest under More models.',
      },
      {
        title: 'Pictures in Work',
        text: 'Attach pictures to a Work message when the model can see images.',
      },
    ],
    changes: [
      { type: 'new', text: 'Hy4-flash and Qwen 3.8 Flash Next can read pictures.', pr: 435 },
      {
        type: 'new',
        text: 'On Windows with an NVIDIA GPU (preview), several chats run at once and earlier prompts are kept on the SSD.',
        pr: 434,
      },
      { type: 'improved', text: 'The conversation scrolls smoothly while an answer comes in.', pr: 433 },
      { type: 'fixed', text: 'The conversation list no longer jumps when you switch conversations.', pr: 433 },
      {
        type: 'fixed',
        text: 'The server stops a waiting model load when the app that asked for it goes away.',
        pr: 431,
      },
    ],
  },
  {
    version: '0.0.24',
    date: '2026-11-27',
    highlights: [
      {
        title: 'The first Portato release',
        text: 'A menu bar app for local models: Chat, Work in a folder, and the Control Panel to watch the engine.',
      },
    ],
    changes: [{ type: 'new', text: 'Downloads for Macs with Apple Silicon, and a preview for Windows on Arm.' }],
  },
];
