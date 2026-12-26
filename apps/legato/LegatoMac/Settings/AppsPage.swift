import AppKit
import LegatoKit
import SwiftUI

/// The apps where Legato does nothing.
struct AppsPage: View {
  @Environment(DeskModel.self) private var app
  @State private var isAdding = false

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
        ButtonRow("Add an app", symbol: "plus") { isAdding = true }
          .popover(isPresented: $isAdding, arrowEdge: .bottom) {
            AppPicker(known: excluded.map(\.id)) { new in
              app.settings.mac.exclude(new)
              isAdding = false
            }
          }
      } note: {
        Text("A password field is never read, in any app. The text from the screen works everywhere.")
      }
    }
    .motion(Motion.smooth, value: excluded)
  }
}

/// The icon of an app, or a plain sign for one that is not on this Mac any more.
private struct AppIcon: View {
  let id: String
  @State private var image: NSImage?

  var body: some View {
    Group {
      if let image {
        Image(nsImage: image).resizable()
      } else {
        Image(systemName: "app.dashed").resizable().foregroundStyle(Theme.tertiary).padding(3)
      }
    }
    .frame(width: 24, height: 24)
    .accessibilityHidden(true)
    .task(id: id) {
      let place = NSWorkspace.shared.urlForApplication(withBundleIdentifier: id)
      image = place.map { NSWorkspace.shared.icon(forFile: $0.path(percentEncoded: false)) }
    }
  }
}

/// The apps that run now, and then the installed ones.
struct AppPicker: View {
  let known: [String]
  let pick: (ExcludedApp) -> Void
  var running: @MainActor () -> [ExcludedApp] = AppList.running
  var installed: @Sendable () async -> [ExcludedApp] = { await AppList.installed() }
  @State private var search = ""
  @State private var open: [ExcludedApp] = []
  @State private var others: [ExcludedApp]?
  @FocusState private var isFocused: Bool

  var body: some View {
    let open = found(open)
    let others = found(others ?? []).filter { app in !self.open.contains { $0.id == app.id } }
    VStack(spacing: 0) {
      TextField("Search", text: $search, prompt: Text("Search apps").foregroundStyle(Theme.tertiary))
        .textFieldStyle(.plain)
        .focused($isFocused)
        .onSubmit { if let first = open.first ?? others.first { pick(first) } }
        .padding(.horizontal, 14)
        .frame(height: 40)
      RowLine()
      ScrollView {
        LazyVStack(alignment: .leading, spacing: 0) {
          part("Open now", open)
          part("On this Mac", others)
          if self.others == nil {
            HStack(spacing: 8) {
              Spinner()
              Text("Looking for apps").foregroundStyle(Theme.secondary)
            }
            .padding(12)
          } else if open.isEmpty, others.isEmpty {
            Text("No app with this name").foregroundStyle(Theme.secondary).padding(12)
          }
        }
        .padding(6)
      }
    }
    .frame(width: 300, height: 360)
    .font(.ui(.callout))
    .onAppear {
      self.open = running()
      isFocused = true
    }
    .task { self.others = await installed() }
  }

  private func found(_ apps: [ExcludedApp]) -> [ExcludedApp] { AppList.found(apps, search, without: known) }

  @ViewBuilder private func part(_ title: String, _ apps: [ExcludedApp]) -> some View {
    if !apps.isEmpty {
      GroupLabel(title: title).padding(.horizontal, 8).padding(.top, 8).padding(.bottom, 4)
      ForEach(apps) { app in
        Button {
          pick(app)
        } label: {
          HStack(spacing: 10) {
            AppIcon(id: app.id)
            Text(app.name).multilineTextAlignment(.leading)
            Spacer(minLength: 0)
          }
          .padding(.horizontal, 8)
          .padding(.vertical, 4)
          .contentShape(.rect)
        }
        .buttonStyle(.row)
      }
    }
  }
}
