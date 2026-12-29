#if DEBUG
  import LegatoKit
  import PortatoKit
  import SwiftUI

  /// `-demo` runs the app on invented texts and canned answers. `-demoScreen <name>` opens one screen. Nothing goes to
  /// the network, the Keychain or a file.
  enum Demo {
    static let isOn = ProcessInfo.processInfo.arguments.contains("-demo")
    static let screen: String = {
      let arguments = ProcessInfo.processInfo.arguments
      guard isOn, let index = arguments.firstIndex(of: "-demoScreen"), index + 1 < arguments.count else { return "" }
      return arguments[index + 1]
    }()

    static let isPairing = isOn && screen.hasPrefix("pair")
    static let isSheet = isOn && screen.hasPrefix("sheet")
    static var openAction: String? { isOn && screen == "action-edit" ? "friendly" : nil }
    static var action: WritingAction? { isOn && screen == "action" ? .standard(.formal) : nil }

    static let host = SavedHost(
      id: "9f3c21d07a5e4b8812ac56e0d4f7b901", name: "Studio Mac", addresses: ["192.168.1.42"], port: 8443,
      fingerprint: "", identityPublicKeyPem: "", deviceKind: "mac", hasRelay: true, pairedAt: .now)

    private static let secondHost = SavedHost(
      id: "2b7de4410c9f4f6fa1d35c08e96b7a12", name: "Workshop Spark", addresses: ["192.168.1.43"], port: 8443,
      fingerprint: "", identityPublicKeyPem: "", deviceKind: "dgx-spark", hasRelay: true, pairedAt: .now)

    private static let texts = [
      PreviewWritingEngine.sampleText,
      """
      Notes for the garden party
      Lanterns are in the blue box. Ask Ines about the long table, and bring the speaker back on Monday.
      """,
      "The bakery on Linden Street opens at seven. We take twelve rolls and two loaves.",
      """
      Dear Mr. Hale,
      the heating in our flat does not work since Tuesday. Please send someone this week.
      """,
    ]

    static func app() -> AppModel? {
      guard isOn else { return nil }
      let store = SettingsStore(file: nil)
      let isNew = screen.hasPrefix("first-run")
      if !isNew {
        store.settings.provider = .claude
        store.settings.consents = screen == "consent" ? [:] : [Provider.claude.rawValue: .now]
        store.settings.words = WordList(
          keep: ["Portato", "Legato", "Ines", "Kestrel Lane", "Aurelia", "BLT", "Hale & Sons", "e-bike"],
          replacements: [
            .init(from: "asap", to: "as soon as possible"), .init(from: "e-mail", to: "email"),
            .init(from: "kestrel ln", to: "Kestrel Lane"),
          ])
      }
      let hours = [0.1, 3, 26, 90]
      let drafts = zip(texts, hours).map { text, hours in
        Draft(text: text, changed: .now - hours * 3_600, openCount: text == texts[0] ? 3 : 0)
      }
      let app = AppModel(
        store: store, keys: .memory(isNew ? [:] : [.claude: "sk-ant-demo-0000000000004f2a"]),
        vault: HostVault(defaults: hosts(), isReadOnly: true),
        engine: PreviewWritingEngine(), drafts: DraftStore(folder: nil, drafts: isNew ? [] : drafts),
        setup: SetupState(
          keyboard: isNew ? .missing : .ready, isTranslateSeen: screen == "settings", isFirstRunOver: !isNew),
        hasPortato: screen == "model-connect")
      route(app)
      return app
    }

    private static func hosts() -> UserDefaults {
      let defaults = UserDefaults(suiteName: "legato.demo") ?? .standard
      let all =
        switch screen {
        case "model-portato": [host]
        case "model-two-computers": [host, secondHost]
        default: [SavedHost]()
        }
      defaults.set(try? JSONEncoder().encode(all), forKey: "pairedHosts")
      return defaults
    }

    private static func route(_ app: AppModel) {
      switch screen {
      case "editor", "review", "action", "actions-sheet", "card": app.writePath = [app.drafts.drafts[0].id]
      case "actions", "action-edit", "action-new": app.tab = .actions
      case "words": app.tab = .words
      case "settings": app.tab = .settings
      case "model": (app.tab, app.settingsPath) = (.settings, [.model])
      case "model-key", "consent": (app.tab, app.settingsPath) = (.settings, [.model, .provider(.claude)])
      case "model-new-key": (app.tab, app.settingsPath) = (.settings, [.model, .provider(.gemini)])
      case "model-connect", "model-no-computer", "model-portato":
        (app.tab, app.settingsPath) = (.settings, [.model, .provider(.portato)])
      case "model-two-computers":
        (app.tab, app.settingsPath) = (.settings, [.model, .provider(.portato)])
        app.use(host)
      case "checking": (app.tab, app.settingsPath) = (.settings, [.checking])
      case "rules": (app.tab, app.settingsPath) = (.settings, [.rules])
      case "keyboard": (app.tab, app.settingsPath) = (.settings, [.keyboard])
      case "privacy": (app.tab, app.settingsPath) = (.settings, [.privacy])
      case "licenses": (app.tab, app.settingsPath) = (.settings, [.licenses])
      case "setup-keyboard": app.setupStep = .keyboard
      case "setup-translate": app.setupStep = .translate
      default: break
      }
    }

    /// Opens the sheet or the card of a screen once the first check is there.
    static func prepare(_ model: EditorModel, open: @escaping (EditorSheet) -> Void) {
      guard isOn else { return }
      Task {
        try? await Task.sleep(for: .seconds(1.2))
        switch screen {
        case "review": open(.review)
        case "action", "actions-sheet": open(.actions)
        case "card": model.pick(model.open.all.first?.id)
        default: break
        }
      }
    }
  }

  /// The sheet of the two extensions over an empty page: `sheet-translate`, `sheet-check`, `sheet-note`.
  struct DemoTextSheet: View {
    @State private var isOpen = true
    @State private var store = SettingsStore(file: nil)
    private let isCheck = Demo.screen == "sheet-check"

    var body: some View {
      Theme.muted.ignoresSafeArea().sheet(isPresented: $isOpen) {
        TextSheet(
          text: PreviewWritingEngine.sampleText, start: isCheck ? .check : .translate, engine: PreviewWritingEngine(),
          store: store,
          host: TextSheetHost(
            replace: { _ in },
            replaceNote: isCheck
              ? "Some apps ignore Replace. It also copies the new text, so that you can paste it." : nil,
            close: isCheck ? {} : nil)
        )
        .presentationDetents([.medium, .large])
      }
    }
  }

  /// The pairing pages on fixed stages.
  struct DemoPairView: View {
    @State private var stage: PairingFlow.Stage? = Self.first

    private static var first: PairingFlow.Stage? {
      let name = Demo.host.name
      return switch Demo.screen {
      case "pair-asking": .asking(name: name, until: .now + 112)
      case "pair-codes", "pair-typed": .codes(name: name, until: .now + 112, problem: nil)
      case "pair-wrong": .codes(name: name, until: .now + 18, problem: .wrongPin)
      case "pair-done": .paired(Demo.host)
      case "pair-failed": .failed(.denied)
      default: nil
      }
    }

    var body: some View {
      PairPages(
        hasPortato: Demo.screen.hasPrefix("pair-connect"),
        hosts: [
          NearbyHost(id: "1", name: "Studio Mac", deviceKind: "mac", canPair: true),
          NearbyHost(id: "2", name: "spark-living-room", deviceKind: "dgx-spark", canPair: true),
          NearbyHost(id: "3", name: "Office Mac", deviceKind: "mac", canPair: false),
        ], isDenied: Demo.screen == "pair-denied", stage: stage, asked: Demo.host.name,
        foundCode: Demo.screen == "pair-typed" ? nil : "4F7A-09C2", connect: connect, find: {}, send: { _ in play() },
        submit: { _, pin in check(pin) }, again: play, cancel: { stage = nil }, close: { stage = nil })
    }

    /// `pair-connect` ends with the connected computer, and `pair-connect-failed` does not find Portato.
    private func connect() async -> Bool {
      try? await Task.sleep(for: .seconds(1))
      if Demo.screen == "pair-connect-failed" { return false }
      stage = .paired(Demo.host)
      return true
    }

    private func play() {
      let name = Demo.host.name
      stage = .reaching(name: name)
      Task {
        try? await Task.sleep(for: .seconds(1.2))
        stage = .asking(name: name, until: .now + 120)
        try? await Task.sleep(for: .seconds(2))
        stage = .codes(name: name, until: .now + 120, problem: nil)
      }
    }

    private func check(_ pin: String) {
      let name = Demo.host.name
      stage = .checking(name: name)
      Task {
        try? await Task.sleep(for: .seconds(1))
        stage = pin == "123456" ? .paired(Demo.host) : .codes(name: name, until: .now + 60, problem: .wrongPin)
      }
    }
  }
#endif
