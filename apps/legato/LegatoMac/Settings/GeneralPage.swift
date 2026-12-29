import LegatoDesk
import SwiftUI

struct GeneralPage: View {
  @Environment(DeskModel.self) private var app
  @State private var areLicensesOpen = false

  var body: some View {
    @Bindable var app = app
    SettingsPageBody {
      RowGroup {
        LoginRow()
        RowLine()
        SwitchRow(
          title: "Copy text from the screen at once",
          detail: "The text goes to the clipboard, and the panel does not open.",
          isOn: $app.settings.mac.copiesScreenText)
      }
      RowGroup {
        SettingRow(title: "First steps", detail: "What Legato does, the model, control of apps, and a text to try.") {
          Button("Open again", action: app.showSetup).buttonStyle(.portato(.secondary, wide: false, scales: true))
        }
      }
      if let updates = app.updates { UpdateRows(updates: updates) }
      RowGroup("About") {
        HStack(spacing: 12) {
          LegatoMark(side: 32)
          VStack(alignment: .leading, spacing: 2) {
            Text("Legato").font(.ui(.callout, .medium))
            Text("Version \(Self.version)").font(.ui(.footnote)).foregroundStyle(Theme.secondary)
          }
          Spacer(minLength: 0)
          Button("Licenses") { areLicensesOpen = true }.buttonStyle(.portato(.secondary, wide: false, scales: true))
        }
        .row()
      } note: {
        Text(
          """
          Legato has no account and no server, and it collects nothing about you. Your keys are in the keychain of \
          this Mac. Texts and answers are stored nowhere.
          """)
      }
    }
    .sheet(isPresented: $areLicensesOpen) { LicensesSheet() }
  }

  private static var version: String {
    let value = { Bundle.main.object(forInfoDictionaryKey: $0) as? String ?? "1" }
    let (version, build) = (value("CFBundleShortVersionString"), value("CFBundleVersion"))
    // A release has the same number twice.
    return version == build ? version : "\(version) (\(build))"
  }
}

/// The system keeps the answer, and the person can change it in System Settings while this page is open.
private struct LoginRow: View {
  @State private var state = LoginItem.state
  @State private var hasFailed = false

  var body: some View {
    VStack(alignment: .leading, spacing: 0) {
      SwitchRow(
        title: "Start at login", detail: "Legato waits in the menu bar.",
        isOn: Binding {
          state == .on
        } set: { isOn in
          hasFailed = (try? LoginItem.set(isOn)) == nil
          state = LoginItem.state
        })
      if state == .needsApproval || hasFailed {
        HStack(spacing: 12) {
          ProblemLine(
            text: hasFailed
              ? "macOS did not change it. Move Legato to the folder Applications, then try again."
              : "It is switched off in System Settings. Switch Legato on there.",
            tone: .warning)
          if state == .needsApproval {
            Button("Open System Settings", action: LoginItem.openSettings)
              .buttonStyle(.portato(.secondary, wide: false, scales: true)).fixedSize()
          }
        }
        .padding([.horizontal, .bottom], 14)
        .transition(.opacity)
      }
    }
    .motion(Motion.smooth, value: state)
    .task {
      while !Task.isCancelled {
        let now = LoginItem.state
        if now != state { (state, hasFailed) = (now, false) }
        try? await Task.sleep(for: .seconds(1))
      }
    }
  }
}

private struct UpdateRows: View {
  @Bindable var updates: Updates

  var body: some View {
    RowGroup("Updates") {
      SwitchRow(
        title: "Update automatically",
        detail: "Once a day, Legato asks GitHub for a new version and downloads it.",
        isOn: $updates.isAutomatic)
      RowLine()
      SettingRow(title: updates.state.title, detail: updates.state.detail) {
        Button(updates.state.button, action: updates.go).buttonStyle(.portato(.secondary, wide: false, scales: true))
      }
    }
    .motion(Motion.smooth, value: updates.state)
  }
}

/// The licenses of what others made.
struct LicensesSheet: View {
  @Environment(\.dismiss) private var dismiss
  @State private var picked = "Inter"

  private static let works = [
    ("Inter", "Inter-OFL"), ("Geist and Geist Mono", "Geist-OFL"), ("Sparkle", "Sparkle-MIT"),
  ]

  var body: some View {
    VStack(alignment: .leading, spacing: 16) {
      Text("Licenses").font(.display(.title3)).accessibilityAddTraits(.isHeader)
      Text("Legato uses these fonts, and Sparkle for its updates.").foregroundStyle(Theme.secondary)
      Segments(title: "License of", choices: Self.works.map { ($0.0, $0.0) }, picked: $picked)
      ScrollView {
        Text(Self.text(Self.works.first { $0.0 == picked }?.1 ?? ""))
          .font(.ui(.footnote)).lineSpacing(3).textSelection(.enabled)
          .frame(maxWidth: .infinity, alignment: .leading)
          .padding(14)
      }
      .frame(height: 300)
      .card()
      .id(picked)
      HStack {
        Spacer(minLength: 0)
        Button("Done") { dismiss() }.buttonStyle(.portato(wide: false, scales: true)).keyboardShortcut(.defaultAction)
      }
    }
    .padding(24)
    .frame(width: 560)
    .font(.ui(.callout))
    .background(Theme.background)
    .onExitCommand { dismiss() }
  }

  private static func text(_ file: String) -> String {
    Bundle.main.url(forResource: file, withExtension: "txt").flatMap { try? String(contentsOf: $0, encoding: .utf8) }
      ?? "This text is missing. You find it with the source of Legato."
  }
}
