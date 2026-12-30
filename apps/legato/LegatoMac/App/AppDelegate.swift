import AppKit
import LegatoDesk

final class AppDelegate: NSObject, NSApplicationDelegate {
  private var ways: WaysIn?

  func applicationDidFinishLaunching(_ notification: Notification) {
    #if DEBUG
      if let folder = DebugArguments.shots { return ShotMaker.run(into: folder) }
      if let folder = DebugArguments.frames { return FilmMaker.run(into: folder) }
      if let text = DebugArguments.selfTest { return SelfTest.run(on: text) }
      if let id = DebugArguments.lookAt {
        NSApp.setActivationPolicy(.prohibited)
        Task {
          await SelectionReport.run(on: id, switches: DebugArguments.isSwitching)
          exit(0)
        }
        return
      }
      if DebugArguments.isDemo { return ways = Demo.start() }
    #endif
    // "Reopen windows" at login would start it a second time, and like a person: with its panel.
    NSApp.disableRelaunchOnLogin()
    let ways = WaysIn(app: .live())
    self.ways = ways
    NSApp.mainMenu = MainMenu.make(settings: { ways.app.showSettings() }, updates: ways.app.updates)
    ways.start()
    if !LoginItem.startedAtLogin { ways.open() }
  }

  /// The person opened the app again, from Finder or Spotlight. The sign in the menu bar can be hidden, so this must
  /// always show something.
  func applicationShouldHandleReopen(_ sender: NSApplication, hasVisibleWindows: Bool) -> Bool {
    ways?.open()
    return false
  }

  /// Asks about an action that is not saved yet.
  func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
    guard let app = ways?.app, !app.draft.leave(then: { sender.terminate(nil) }) else { return .terminateNow }
    app.showSettings(.actions)
    return .terminateCancel
  }

  func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool { false }
}
