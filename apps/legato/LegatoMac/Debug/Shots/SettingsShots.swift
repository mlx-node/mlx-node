#if DEBUG
  import LegatoDesk
  import LegatoKit
  import PortatoKit
  import SwiftUI

  extension Shot {
    static var settings: [Shot] {
      let changed = WritingAction(
        id: "crew", name: "Für die Besatzung zusammenfassen", symbol: "ferry",
        instruction: "Write it for the crew of the ferry. Say first what they have to do, and by when.")
      return [
        page("model", .model), page("model-key", .model, state: .closed) { $0.provider = .claude },
        page("model-none", .model, state: .missing) { $0.provider = nil },
        page("model-remote", .model, state: .ready(by: "Studio Mac")),
        page("compare", .compare) {
          $0.mac.comparesWith = [
            EnginePick(provider: .claude, model: "claude-sonnet-5-6"),
            EnginePick(provider: .claude, model: "claude-haiku-5-5"),
          ]
        },
        page("pill", .pill, wait: .seconds(1)),
        page("pill-plain", .pill, wait: .seconds(1), access: PreviewAccess(control: .none)) {
          ($0.mac.pillStyle, $0.mac.pillShowsNames) = (.plain, false)
        },
        page("shortcuts", .shortcuts),
        page("shortcuts-problem", .shortcuts, change: { $0.mac.shortcuts.screenText = nil }) {
          $0.shortcutProblems[.open] = .usedBySystem
        },
        page("actions", .actions) { $0.actions.insert(changed, at: 2) },
        page("action", .actions, draft: changed), page("action-builtin", .actions, draft: .standard(.translate)),
        page("languages", .languages) { $0.translateBack = "zh-Hans" },
        page("words", .words) {
          $0.words.replacements = [
            .init(from: "asap", to: "as soon as possible"), .init(from: "KL", to: "Kestrel Lane"),
          ]
          $0.rules = "Write the numbers up to ten as words."
        },
        page("voice", .voice, wait: .seconds(2)), page("voice-natural", .voice) { $0.mac.voice.source = .gemini },
        page("apps", .apps) {
          $0.mac.excludedApps = [
            ExcludedApp(id: "com.example.vault", name: "Key Vault"),
            ExcludedApp(id: "com.example.bank", name: "Hausbank"),
          ]
        },
        page("permissions", .permissions, access: PreviewAccess(control: .someApps, mayReadScreen: false)),
        page("permissions-old", .permissions, access: PreviewAccess(control: .none, hasAppList: false)),
        page("general", .general), page("general-small", .general, size: CGSize(width: 760, height: 480)),
        page("general-updates", .general, updates: Updates()),
        page("general-update-ready", .general, updates: Updates(.ready("0.2.0"))),
        Shot("settings-licenses") { LicensesSheet() },
        Shot("settings-app-picker") {
          AppPicker(known: [], pick: { _ in }) {
            [ExcludedApp(id: "com.example.letters", name: "Letters")]
          } installed: {
            ["Atlas", "Kanzleisoftwareverwaltung", "天气", "Ledger"].map { ExcludedApp(id: $0, name: $0) }
          }
        },
        Shot("settings-consent") { ConsentSheet(provider: .claude) },
        Shot("settings-consent-gemini") { ConsentSheet(provider: .gemini) },
        Shot("settings-key") { KeyForm(provider: .openAI) { _ in }.padding(20).frame(width: 580) },
      ] + pair + mirrored
    }

    /// Names in other scripts, and the page from the right to the left.
    private static var mirrored: [Shot] {
      let arabic = WritingAction(
        id: "ar", name: "اكتبها بلطف لأصدقاء العائلة", symbol: "heart",
        instruction: "اكتب النص بلطف، واترك الأسماء كما هي.")
      let long = "Zusammenfassung für die Eigentümerversammlung"
      let change: (inout WritingSettings) -> Void = {
        $0.actions.insert(arabic, at: 1)
        $0.actions.insert(WritingAction(name: long, symbol: "building", instruction: "x"), at: 2)
        $0.actions.insert(WritingAction(name: "改成给客户的正式邮件", symbol: "envelope", instruction: "x"), at: 3)
        $0.mac.pillActions = ["translate", "ar", "check"]
        $0.words.keep = ["Donaudampfschifffahrtsgesellschaft", "星巴克臻选上海烘焙工坊", "مكتبة الميناء القديم", "Ines"]
        $0.words.replacements = [.init(from: "mfg", to: "Mit freundlichen Grüßen aus der Geschäftsstelle")]
        $0.mac.excludedApps = [
          ExcludedApp(id: "com.example.a", name: "Kanzleisoftwareverwaltung"),
          ExcludedApp(id: "com.example.b", name: "天气"),
        ]
      }
      let pages: [SettingsPage] = [
        .model, .compare, .pill, .shortcuts, .actions, .words, .voice, .apps, .permissions,
      ]
      let shots = pages.map { mirror("\($0)", $0, change) }
      return shots + [mirror("action", .actions, draft: arabic, change)]
    }

    private static func mirror(
      _ name: String, _ page: SettingsPage, draft: WritingAction? = nil,
      _ change: @escaping (inout WritingSettings) -> Void
    ) -> Shot {
      Shot(
        "rtl-\(name)", size: SettingsWindow.size, wait: .seconds(1),
        app: {
          let app = Demo.app(pace: .zero, change)
          app.settingsPage = page
          return app
        }
      ) {
        let open = ActionDraft()
        if let draft { open.open(draft) }
        return SettingsView(portato: PortatoWatch { .closed }, draft: open)
          .safeAreaPadding(.top, 28).environment(\.layoutDirection, .rightToLeft)
      }
    }

    private static func page(
      _ name: String, _ page: SettingsPage, state: PortatoWatch.State = .ready(by: nil), draft: WritingAction? = nil,
      size: CGSize = SettingsWindow.size, wait: Duration = .milliseconds(400), access: PreviewAccess = PreviewAccess(),
      updates: Updates? = nil, change: @escaping (inout WritingSettings) -> Void = { _ in },
      app also: @escaping (DeskModel) -> Void = { _ in }
    ) -> Shot {
      Shot(
        "settings-\(name)", size: size, wait: wait,
        app: {
          let app = Demo.app(pace: .zero, desk: Demo.parts(access: access), updates: updates, change)
          app.settingsPage = page
          also(app)
          return app
        }
      ) {
        let open = ActionDraft()
        if let draft { open.open(draft) }
        return SettingsView(portato: PortatoWatch { state }, draft: open).safeAreaPadding(.top, 28)
      }
    }

    // MARK: Pairing

    private static var pair: [Shot] {
      let hosts = [
        NearbyHost(id: "1", name: "Studio Mac", deviceKind: "mac", canPair: true),
        NearbyHost(id: "2", name: "Rechenzentrum im Dachgeschoss", deviceKind: "dgx-spark", canPair: false),
      ]
      // All pictures together take longer than this.
      let end = { Date.now.addingTimeInterval(95) }
      return [
        pair("find", hosts: hosts), pair("denied", isDenied: true),
        pair("ask", .asking(name: "Studio Mac", until: end())),
        pair("codes", .codes(name: "Studio Mac", until: end(), problem: .wrongPin), found: "7F3A-01BC"),
        pair("codes-typed", .codes(name: "192.168.1.42", until: nil, problem: nil)),
        pair("failed", .failed(.denied)),
      ]
    }

    private static func pair(
      _ name: String, _ stage: @escaping @autoclosure () -> PairingFlow.Stage? = nil, hosts: [NearbyHost] = [],
      isDenied: Bool = false, found: String? = nil
    ) -> Shot {
      Shot("pair-\(name)") {
        PairPages(
          hosts: hosts, isDenied: isDenied, stage: stage(), asked: "Studio Mac", foundCode: found, send: { _ in },
          submit: { _, _ in }, again: {}, cancel: {}, close: {})
      }
    }
  }
#endif
