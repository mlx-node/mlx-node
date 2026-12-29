import LegatoKit
import SwiftUI

struct SettingsPage: View {
  @Environment(AppModel.self) private var app

  var body: some View {
    @Bindable var app = app
    NavigationStack(path: $app.settingsPath) {
      GroupPage(title: "Settings", mode: .large) {
        RowGroup {
          NavigationLink(value: SettingsRoute.model) {
            LinkRow(title: "Model", value: app.modelLine, tone: app.isModelReady ? .neutral : .warning)
          }
          RowLine()
          NavigationLink(value: SettingsRoute.checking) {
            LinkRow(title: "Checking", value: app.settings.level.name)
          }
          RowLine()
          NavigationLink(value: SettingsRoute.rules) {
            LinkRow(title: "Your rules", value: app.settings.rules.allSatisfy(\.isWhitespace) ? "None" : "On")
          }
          RowLine()
          NavigationLink(value: SettingsRoute.keyboard) {
            LinkRow(title: "Keyboard", value: app.settings.keyboard.layout.name)
          }
        }
        RowGroup {
          Button { app.setupStep = .keyboard } label: {
            LinkRow(title: "Set up the keyboard", value: keyboard.value, tone: keyboard.tone)
          }
          RowLine()
          Button { app.setupStep = .translate } label: {
            LinkRow(title: "Use it on selected text", value: translate)
          }
        }
        RowGroup {
          NavigationLink(value: SettingsRoute.privacy) { LinkRow(title: "Privacy") }
          RowLine()
          NavigationLink(value: SettingsRoute.licenses) { LinkRow(title: "Licenses") }
          RowLine()
          HStack {
            Text("Version")
            Spacer(minLength: 0)
            Text(Self.version).foregroundStyle(Theme.secondary)
          }
          .row()
          .accessibilityElement(children: .combine)
        }
      }
      .buttonStyle(.row)
      // The computer can have another model since the last look.
      .onAppear { app.engine.warmUp() }
      .navigationDestination(for: SettingsRoute.self) { route in
        switch route {
        case .model: ModelPage()
        case .provider(.portato): PortatoPage()
        case .provider(let provider): KeyPage(provider: provider)
        case .checking: CheckingPage()
        case .rules: RulesPage()
        case .keyboard: KeyboardPage()
        case .privacy: PrivacyPage()
        case .licenses: LicensePage()
        }
      }
    }
  }

  private var keyboard: (value: String, tone: Tone) {
    switch app.setup.keyboard {
    case .ready: ("Ready", .neutral)
    case .added: ("Needs Full Access", .warning)
    case .old: ("Check that it is on", .neutral)
    case .missing: ("Not added yet", .neutral)
    }
  }

  private var translate: String? {
    if app.setup.isTranslateSeen { return "Ready" }
    return app.setup.isTranslatePicked ? "Not used yet" : nil
  }

  private static let version =
    Bundle.main.object(forInfoDictionaryKey: "CFBundleShortVersionString") as? String ?? "1.0"
}

nonisolated extension KeyboardSettings.Layout {
  var name: String {
    switch self {
    case .qwerty: "QWERTY"
    case .qwertz: "QWERTZ"
    case .azerty: "AZERTY"
    case .spanish: "Spanish"
    }
  }
}
