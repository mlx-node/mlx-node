import AppKit

/// The windows that a person works in for a while: the settings and the first run. While one is open, Legato is an app
/// with a Dock icon and menus. After the last one it lives in the menu bar only.
@MainActor
final class WindowCenter: NSObject, NSWindowDelegate {
  enum Name: Hashable { case settings, setup }

  private var windows: [Name: NSWindow] = [:]

  func show(_ name: Name, make: () -> NSWindow) {
    let window = windows[name] ?? make()
    if windows[name] == nil {
      windows[name] = window
      window.delegate = self
      window.isReleasedWhenClosed = false
      window.center()
    }
    bringForward(window)
  }

  private func bringForward(_ window: NSWindow) {
    // First, because an app without a Dock icon does not come to the front.
    NSApp.setActivationPolicy(.regular)
    window.deminiaturize(nil)
    NSApp.activate()
    window.makeKeyAndOrderFront(nil)
  }

  func close(_ name: Name) { windows[name]?.close() }

  /// Brings the open window forward. False: there is none.
  func bringForward() -> Bool {
    guard let window = windows[.setup] ?? windows[.settings] else { return false }
    bringForward(window)
    return true
  }

  func windowWillClose(_ notification: Notification) {
    windows = windows.filter { $0.value !== notification.object as? NSWindow }
    guard windows.isEmpty else { return }
    // After the window is gone: a change of the policy in the middle of the closing leaves its menus on the screen.
    Task {
      if windows.isEmpty { NSApp.setActivationPolicy(.accessory) }
    }
  }
}
