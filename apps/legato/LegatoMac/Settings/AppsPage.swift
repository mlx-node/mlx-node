import LegatoKit
import SwiftUI

/// Where the list of the apps comes from.
struct AppSource {
  var running: @MainActor () -> [ExcludedApp] = AppList.running
  var installed: @Sendable () async -> [ExcludedApp] = { await AppList.installed() }
}

extension EnvironmentValues {
  @Entry var apps = AppSource()
}

/// The apps where Legato does nothing.
struct AppsPage: View {
  @Environment(DeskModel.self) private var app
  @Environment(\.apps) private var apps
  /// Nil until all folders are read.
  @State private var installed: [ExcludedApp]?

  var body: some View {
    let excluded = app.settings.mac.excludedApps
    SettingsPageBody(
      intro: "Legato reads nothing in these apps: no pill, no shortcut on a selection, and no copied text."
    ) {
      RowGroup {
        if excluded.isEmpty {
          Text("No app yet").foregroundStyle(Theme.secondary).row()
        }
        ForEach(excluded) { item in
          if item.id != excluded.first?.id { RowLine() }
          HStack(spacing: 12) {
            AppIcon(id: item.id)
            Text(item.name).frame(maxWidth: .infinity, alignment: .leading)
            Button("Remove") { app.settings.mac.excludedApps.removeAll { $0.id == item.id } }
              .buttonStyle(.portato(.plain, wide: false, scales: true))
              .accessibilityLabel("Remove \(item.name)")
          }
          .padding(.trailing, -8)
          .row()
          .transition(.opacity)
        }
        RowLine()
        SettingRow(title: excluded.isEmpty ? "Your first one" : "Another app") {
          SelectField(
            title: "Add an app", value: "Add an app", search: "Find an app",
            looking: installed == nil ? "Looking for more apps" : nil
          ) { groups(without: excluded) }
        }
      } note: {
        Text("A password field is never read, in any app. The text from the screen works everywhere.")
      }
    }
    .motion(Motion.smooth, value: excluded)
    .task { installed = await apps.installed() }
  }

  private func groups(without excluded: [ExcludedApp]) -> [MenuGroup] {
    let (open, others) = AppList.offers(apps.running(), installed ?? [], without: excluded.map(\.id))
    let row = { (new: ExcludedApp) in
      MenuRow(id: new.id, title: new.name, app: new.id) { app.settings.mac.exclude(new) }
    }
    return [MenuGroup("Open now", open.map(row)), MenuGroup("On this Mac", others.map(row))]
  }
}
