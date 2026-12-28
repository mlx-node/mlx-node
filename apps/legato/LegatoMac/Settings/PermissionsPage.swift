import AppKit
import LegatoDesk
import SwiftUI

struct PermissionsPage: View {
  var body: some View {
    SettingsPageBody(
      intro: "Legato works without any permission. With one, it does more in the apps that you choose."
    ) {
      ControlLevels()
      ScreenPermission()
    }
  }
}

/// The permissions as they are now. A page looks once a second while it is open, and keeps no answer.
@MainActor @Observable
final class AccessWatch {
  private(set) var control: ControlAccess
  private(set) var mayReadScreen: Bool
  @ObservationIgnored private let access: any DeskAccess

  init(_ access: any DeskAccess) {
    self.access = access
    (control, mayReadScreen) = (access.control, access.mayReadScreen)
  }

  func follow() async {
    while !Task.isCancelled {
      refresh()
      try? await Task.sleep(for: .seconds(1))
    }
  }

  func refresh() {
    if control != access.control { control = access.control }
    if mayReadScreen != access.mayReadScreen { mayReadScreen = access.mayReadScreen }
  }
}

/// What works with each level of control, and which one is on now. For the settings and for the first run.
struct ControlLevels: View {
  @Environment(DeskModel.self) private var app
  @State private var watch: AccessWatch?

  private struct Level {
    var access: ControlAccess
    var title: String
    var works: String
  }

  private var levels: [Level] {
    let none = Level(
      access: .none, title: "No app",
      works: """
        The Services menu, the window in the menu bar, ⌘C twice, pictures, and the shortcut on a text that you copied \
        with ⌘C.
        """)
    let some = Level(
      access: .someApps, title: "Some apps",
      works: "Also the pill, the shortcut on a selection, and Replace, in the apps that you choose.")
    let all = Level(
      access: .allApps, title: "All apps",
      works: app.desk.access.hasAppList
        ? "The pill, the shortcut and Replace everywhere. macOS warns about this level, and Legato does not need it."
        : "Also the pill, the shortcut on a selection, and Replace, in every app.")
    // Before macOS 27.3 it is all or nothing.
    return app.desk.access.hasAppList ? [none, some, all] : [none, all]
  }

  var body: some View {
    let now = watch?.control ?? app.desk.access.control
    RowGroup("Control of other apps") {
      ForEach(levels, id: \.title) { level in
        if level.access != .none { RowLine() }
        LevelRow(title: level.title, works: level.works, isNow: level.access == now)
      }
      RowLine()
      SettingRow(title: "Change it in System Settings", detail: steps) {
        Button("Open System Settings") { app.desk.access.askForControl() }
          .buttonStyle(.portato(.secondary, wide: false, scales: true))
      }
    } note: {
      Text("Legato reads a selection only when you make one, and it stores no text.")
    }
    .motion(Motion.smooth, value: now)
    .task {
      let watch = watch ?? AccessWatch(app.desk.access)
      self.watch = watch
      await watch.follow()
    }
  }

  private var steps: String {
    app.desk.access.hasAppList
      ? "Find Legato, click the plus button, and choose your apps. This page follows at once."
      : "Switch Legato on in the list. This page follows at once."
  }
}

private struct LevelRow: View {
  let title: String
  let works: String
  let isNow: Bool

  var body: some View {
    HStack(alignment: .firstTextBaseline, spacing: 12) {
      Image(systemName: isNow ? "checkmark.circle.fill" : "circle").iconColumn(18)
        .contentTransition(.symbolEffect(.replace))
        .foregroundStyle(isNow ? Theme.success : Theme.borderStrong)
        .accessibilityHidden(true)
      VStack(alignment: .leading, spacing: 2) {
        Text(title).font(.ui(.callout, .medium))
        Text(works).font(.ui(.footnote)).foregroundStyle(Theme.secondary)
      }
      .fixedSize(horizontal: false, vertical: true)
      .frame(maxWidth: .infinity, alignment: .leading)
      if isNow { StateBadge(text: "Now", tone: .success).transition(.opacity) }
    }
    .row()
    .accessibilityElement(children: .combine)
  }
}

private struct ScreenPermission: View {
  @Environment(DeskModel.self) private var app
  @State private var watch: AccessWatch?
  @State private var hasAsked = false

  var body: some View {
    let isOn = watch?.mayReadScreen ?? app.desk.access.mayReadScreen
    RowGroup("Text from the screen") {
      SettingRow(
        title: "Screen Recording",
        detail: isOn
          ? "Legato takes a picture of the screen when you ask for its text. The picture stays on this Mac."
          : "Legato needs it to read a text in a picture, a video or a menu. The picture stays on this Mac."
      ) {
        HStack(spacing: 8) {
          StateBadge(text: isOn ? "Allowed" : "Not allowed", tone: isOn ? .success : .neutral)
          if !isOn {
            Button("Allow") {
              if !app.desk.access.askForScreen() { app.desk.access.openScreenSettings() }
              hasAsked = true
            }
            .buttonStyle(.portato(.secondary, wide: false, scales: true))
          }
        }
      }
      if hasAsked, !isOn {
        RowLine()
        SettingRow(title: "Allowed it already?", detail: "macOS tells Legato only after a new start.") {
          Button("Restart Legato") { Relaunch.now(app) }.buttonStyle(.portato(.secondary, wide: false, scales: true))
        }
        .transition(.opacity)
      }
    }
    .motion(Motion.smooth, value: isOn)
    .motion(Motion.smooth, value: hasAsked)
    .task {
      let watch = watch ?? AccessWatch(app.desk.access)
      self.watch = watch
      await watch.follow()
    }
  }
}

/// macOS lets an app see the screen only from its next start.
enum Relaunch {
  /// Starts the app a second time, and ends this one when the new one is there. First it asks about an action that is
  /// not saved: this app would stay beside the new one until the answer, and the new one would not know what was saved.
  static func now(_ app: DeskModel) {
    guard app.draft.leave(then: { now(app) }) else { return app.showSettings(.actions) }
    let how = NSWorkspace.OpenConfiguration()
    how.createsNewApplicationInstance = true
    NSWorkspace.shared.openApplication(at: Bundle.main.bundleURL, configuration: how) { app, _ in
      guard app != nil else { return }
      Task { @MainActor in NSApp.terminate(nil) }
    }
  }
}
