#if DEBUG
  import AppKit
  import LegatoDesk
  import LegatoKit
  import PortatoKit

  /// The app on invented texts and canned answers. Nothing goes to the network, the keychain, a file or another app.
  /// With `-endpointFile` or `-engineURL` the answers come from that engine.
  enum Demo {
    /// Opens the window that the arguments name.
    static func start() -> WaysIn {
      let app = app(updates: .live())
      let ways = WaysIn(app: app)
      NSApp.mainMenu = MainMenu.make(settings: { app.showSettings() }, updates: app.updates)
      switch DebugArguments.demoScreen {
      case "settings": app.showSettings()
      case "setup": app.showSetup()
      default: ways.open(selection())
      }
      return ways
    }

    /// `pace`: the wait before each part of an answer. `change` sets what a picture needs.
    static func app(
      pace: Duration = .milliseconds(350), problem: WritingProblem? = nil, desk: DeskParts? = nil,
      updates: Updates? = nil,
      _ change: (inout WritingSettings) -> Void = { _ in }
    ) -> DeskModel {
      let store = SettingsStore(file: nil)
      store.settings.provider = .portato
      store.settings.hostId = LocalPortato.hostId
      store.settings.consents = [Provider.claude.rawValue: .now]
      store.settings.translateTo = "zh-Hans"
      store.settings.translateBack = "en"
      store.settings.words = WordList(keep: ["Portato", "Legato", "Ines", "Kestrel Lane"])
      store.settings.mac.finishedSetup = true
      change(&store.settings)
      let (keys, vault) = (KeyVault.memory([.claude: "sk-ant-demo-0000000000004f2a"]), vault())
      let engine: any WritingEngine =
        DebugArguments.isReal
        ? LiveWritingEngine(settings: store, keys: keys, vault: vault, localPortato: DebugArguments.localPortato)
        : PreviewWritingEngine(problem: problem, pace: pace)
      return DeskModel(
        store: store, keys: keys, vault: vault, engine: engine, desk: desk ?? parts(), updates: updates)
    }

    static func parts(
      selection: PreviewSelection = PreviewSelection(.success(Demo.selection())),
      access: PreviewAccess = PreviewAccess(), voice: PreviewVoice = PreviewVoice()
    ) -> DeskParts {
      DeskParts(
        selection: selection, access: access, shortcuts: PreviewShortcutKeys(), pictures: PreviewPictureText(),
        voice: voice)
    }

    /// No computer is paired, and nothing can be. It has its own names, so it never sees what the real app stored.
    static func vault() -> HostVault {
      HostVault(
        defaults: UserDefaults(suiteName: "ai.mlxnode.legato.mac.demo") ?? .standard,
        keychainService: "ai.mlxnode.legato.mac.demo", isReadOnly: true)
    }

    /// Apps of every Mac, and an invented one. The pictures never show what the person has.
    static let apps = AppSource {
      [("com.apple.mail", "Mail"), ("com.apple.Notes", "Notes"), ("com.apple.Safari", "Safari")].map(ExcludedApp.init)
    } installed: {
      [
        ("com.apple.iCal", "Calendar"), ("com.example.office", "Kanzleisoftwareverwaltung"),
        ("com.apple.Preview", "Preview"), ("com.apple.TextEdit", "TextEdit"), ("com.apple.TV", "TV"),
        ("com.apple.VoiceMemos", "Voice Memos"),
      ].map(ExcludedApp.init)
    }

    /// The same apps on a Mac that needs a while to read its folders.
    static let slowApps = AppSource {
      apps.running()
    } installed: {
      try? await Task.sleep(for: .milliseconds(1800))
      return await apps.installed()
    }

    /// A selection of an app, as the pill and the panel get it.
    static func selection(_ text: String = PreviewWritingEngine.sampleText, isEditable: Bool = true) -> DeskText {
      var selection = DeskText.preview
      (selection.text, selection.isEditable) = (text, isEditable)
      return selection
    }
  }
#endif
