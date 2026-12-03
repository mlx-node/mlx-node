# Updates

Read this for: is there an update, how do I update, what changed.

Never say which version is the newest from memory, and do not look it up to answer. The app knows: the Updates row under the Settings header shows the state. What changed in each version: https://portato.si/changelog. Downloads: https://portato.si/download.

## Where the app shows updates

- Settings, the Updates row under the header, above the tabs. It shows one of: Not checked yet, Up to date, Checking…, Downloading… with a percent, "<version> is ready", "<version> is out", Restarting to update…, Update failed. Next to it is the action that fits: Check for updates, Restart to update or Download.
- A notice once per new version: a toast when a Portato window has focus, else a system notification.
- A card in the sidebar while an update is downloading, ready or out. Hide until restart hides it.
- The menu bar and the app menu have an update item too, such as Check for Updates… or Restart to Update….

Older versions of Portato have only the menu items.

## macOS

1. A signed release build checks at launch and every 6 hours, and downloads a new version by itself.
2. When it is ready, the notice says "Portato <version> is ready". Press Restart, or Restart to update in the Settings row or the sidebar card, or Restart to Update… in the menu bar.
3. If answers are still running, the app asks first. Restart anyway stops them.
4. It also installs when the user quits Portato.

## Linux (.deb)

The app checks on the same schedule but installs nothing. When a version is out, the notice says "Portato <version> is out" and Download opens the release page. Install the new `.deb` over the old one:

```bash
sudo apt install ./Portato-<version>-linux-arm64.deb
```

## Windows

- Installed from the setup program: the Settings row says "Updates come from WinGet". The app does not check or download updates itself. Download the new setup program from https://portato.si/download and run it; it installs over the old one. If the user installed Portato with WinGet, `winget upgrade` shows the update when WinGet has it.
- Installed from the Microsoft Store: the Settings row says "Updates come from the Microsoft Store". The Store updates it.

## The agent

MLX Agent, the agent that runs Chat and Work, has its own update items in the menu bar: Check for MLX Agent Update… and Install MLX Agent… when one is found.

## When it does not work

- "Update failed": press Check for updates again. If it fails again, download the new version from https://portato.si/download.
- On macOS and Linux, a build made from source, a test build or a build with updates turned off shows no Updates row. Download the new version by hand.
