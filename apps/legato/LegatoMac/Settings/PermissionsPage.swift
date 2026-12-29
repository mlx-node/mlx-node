import AppKit
import LegatoDesk
import SwiftUI

struct PermissionsPage: View {
  @Environment(DeskModel.self) private var app
  @State private var watch: AccessWatch?

  var body: some View {
    SettingsPageBody(
      intro: "Legato works without any permission. With one, it does more in the apps that you choose."
    ) {
      ControlLevels(watch: watch)
      ScreenPermission(watch: watch)
    }
    .task { await AccessWatch.follow($watch, of: app) }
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

  /// Puts one into `watch`, and looks until the task ends.
  static func follow(_ watch: Binding<AccessWatch?>, of app: DeskModel) async {
    let own = watch.wrappedValue ?? AccessWatch(app.desk.access)
    watch.wrappedValue = own
    while !Task.isCancelled {
      own.refresh()
      try? await Task.sleep(for: .seconds(1))
    }
  }

  private func refresh() {
    if control != access.control { control = access.control }
    if mayReadScreen != access.mayReadScreen { mayReadScreen = access.mayReadScreen }
  }
}

/// What works with each level of control, and which one is on now. For the settings and for the first run.
struct ControlLevels: View {
  /// Nil before the page looks for the first time.
  let watch: AccessWatch?
  /// The button is the main one of the page, as long as nothing is allowed.
  var isMain = false
  @Environment(DeskModel.self) private var app
  @State var hasAsked = false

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
    let state = PermissionState(isAllowed: now != .none, hasAsked: hasAsked)
    RowGroup {
      PermissionHead(icon: "hand.raised", title: "Control of other apps", detail: steps, state: state) {
        Button(state == .allowed ? "Change it" : "Open System Settings") {
          app.desk.access.askForControl()
          hasAsked = true
        }
        .buttonStyle(.portato(isMain && state != .allowed ? .primary : .secondary, wide: false, scales: true))
      }
      RowLine()
      VStack(alignment: .leading, spacing: 12) {
        ForEach(levels, id: \.title) { level in
          LevelRow(title: level.title, works: level.works, isNow: level.access == now)
        }
      }
      .padding(14)
    } note: {
      Text("Legato reads a selection only when you make one, and it stores no text.")
    }
    .motion(Motion.smooth, value: now)
    .motion(Motion.smooth, value: state)
    .endsWait($hasAsked)
  }

  private var steps: String {
    app.desk.access.hasAppList
      ? "In System Settings, find Legato, click the plus button, and choose your apps. This page follows at once."
      : "In System Settings, switch Legato on in the list. This page follows at once."
  }
}

/// What a permission is for, how far it is, and the way to it.
private struct PermissionHead<Action: View>: View {
  let icon: String
  let title: String
  let detail: String
  let state: PermissionState
  @ViewBuilder let action: Action

  var body: some View {
    HStack(alignment: .top, spacing: 12) {
      IconTile(systemImage: icon)
      VStack(alignment: .leading, spacing: 10) {
        VStack(alignment: .leading, spacing: 3) {
          HStack(alignment: .firstTextBaseline, spacing: 12) {
            Text(title).font(.ui(.body, .medium)).frame(maxWidth: .infinity, alignment: .leading)
            StateBadge(text: state.words, tone: state.tone).id(state).transition(.swap)
          }
          Text(detail).font(.ui(.footnote)).foregroundStyle(Theme.secondary)
        }
        .fixedSize(horizontal: false, vertical: true)
        .accessibilityElement(children: .combine)
        action
      }
    }
    .padding(14)
  }
}

extension View {
  /// A person can come back from System Settings and change nothing, so after a while the page waits no more.
  fileprivate func endsWait(_ hasAsked: Binding<Bool>) -> some View {
    task(id: hasAsked.wrappedValue) {
      guard hasAsked.wrappedValue else { return }
      try? await Task.sleep(for: .seconds(120))
      if !Task.isCancelled { hasAsked.wrappedValue = false }
    }
  }
}

private struct LevelRow: View {
  let title: String
  let works: String
  let isNow: Bool

  var body: some View {
    HStack(alignment: .firstTextBaseline, spacing: 12) {
      LegatoIcon(isNow ? "checkmark" : "minus", size: 15)
        .foregroundStyle(isNow ? Theme.success : Theme.borderStrong)
        .frame(width: 36)
      VStack(alignment: .leading, spacing: 2) {
        Text(title).font(.ui(.callout, .medium)).foregroundStyle(isNow ? Theme.foreground : Theme.secondary)
        Text(works).font(.ui(.footnote)).foregroundStyle(Theme.secondary)
      }
      .fixedSize(horizontal: false, vertical: true)
      .frame(maxWidth: .infinity, alignment: .leading)
      if isNow { Badge { Text("Now") }.transition(.opacity) }
    }
    .accessibilityElement(children: .combine)
  }
}

private struct ScreenPermission: View {
  let watch: AccessWatch?
  @Environment(DeskModel.self) private var app
  @State private var hasAsked = false
  /// Also after the wait: macOS can have the answer already, and Legato does not know it.
  @State private var mayNeedRestart = false

  var body: some View {
    let isOn = watch?.mayReadScreen ?? app.desk.access.mayReadScreen
    let state = PermissionState(isAllowed: isOn, hasAsked: hasAsked)
    RowGroup {
      PermissionHead(
        icon: "text.viewfinder", title: "Text from the screen",
        detail: isOn
          ? "Legato takes a picture of the screen when you ask for its text. The picture stays on this Mac."
          : """
          To read a text in a picture, a video or a menu, Legato needs Screen Recording. The picture stays on this Mac.
          """,
        state: state
      ) {
        if !isOn {
          Button("Allow") {
            if !app.desk.access.askForScreen() { app.desk.access.openScreenSettings() }
            (hasAsked, mayNeedRestart) = (true, true)
          }
          .buttonStyle(.portato(.secondary, wide: false, scales: true))
        }
      }
      if mayNeedRestart, !isOn {
        RowLine()
        SettingRow(title: "Allowed it already?", detail: "macOS tells Legato only after a new start.") {
          Button("Restart Legato") { Relaunch.now(app) }.buttonStyle(.portato(.secondary, wide: false, scales: true))
        }
        .transition(.opacity)
      }
    }
    .motion(Motion.smooth, value: state)
    .motion(Motion.smooth, value: mayNeedRestart)
    .endsWait($hasAsked)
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
