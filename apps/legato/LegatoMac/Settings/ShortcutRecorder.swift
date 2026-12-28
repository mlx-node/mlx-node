import AppKit
import Carbon
import LegatoDesk
import LegatoKit

/// Waits for new keys for one shortcut, and tries them before the settings get them.
@MainActor @Observable
final class ShortcutRecorder {
  /// The shortcut that waits for its keys.
  private(set) var name: ShortcutName?
  /// The modifiers that are down now, such as "⌃⌥".
  private(set) var held = ""
  /// Why the last keys do not work, in plain words.
  private(set) var problem: (name: ShortcutName, text: String)?

  @ObservationIgnored private var monitor: Any?
  @ObservationIgnored private var focus: (any NSObjectProtocol)?

  func start(_ name: ShortcutName, _ app: DeskModel) {
    stop(app)
    self.name = name
    problem = nil
    // The keys that Legato has now must come here, and start nothing.
    app.isRecordingShortcut = true
    monitor = NSEvent.addLocalMonitorForEvents(matching: [.keyDown, .flagsChanged, .leftMouseUp]) {
      [weak self] event in
      guard let self, let was = self.name else { return event }
      switch event.type {
      case .flagsChanged: held = Self.signs(event)
      case .keyDown: if !event.isARepeat { take(KeyShortcut(event), app) }
      default:
        // A click ends it, and does what it does. The button of the shortcut acts on this same event and stops by
        // itself: after a stop here, it would start again.
        DispatchQueue.main.async { if self.name == was { self.stop(app) } }
        return event
      }
      return nil
    }
    focus = NotificationCenter.default.addObserver(
      forName: NSWindow.didResignKeyNotification, object: nil, queue: .main
    ) { [weak self] _ in MainActor.assumeIsolated { self?.stop(app) } }
  }

  func stop(_ app: DeskModel) {
    if let monitor { NSEvent.removeMonitor(monitor) }
    if let focus { NotificationCenter.default.removeObserver(focus) }
    (monitor, focus, name, held) = (nil, nil, nil, "")
    if app.isRecordingShortcut { app.isRecordingShortcut = false }
  }

  func clear(_ name: ShortcutName, _ app: DeskModel) {
    problem = nil
    app.settings.mac.shortcuts[name] = nil
  }

  func take(_ keys: KeyShortcut, _ app: DeskModel) {
    guard let name else { return }
    if keys == KeyShortcut(keyCode: UInt32(kVK_Escape), modifiers: 0) { return stop(app) }
    if let words = ShortcutProblemWords.problem(of: keys, for: name, in: app.settings.mac.shortcuts) {
      return problem = (name, words)
    }
    do throws(ShortcutProblem) {
      try app.desk.shortcuts.set(keys, for: name) {}
      try app.desk.shortcuts.set(nil, for: name) {}
    } catch {
      return problem = (name, error.words(keys.words))
    }
    problem = nil
    app.settings.mac.shortcuts[name] = keys
    stop(app)
  }

  private static func signs(_ event: NSEvent) -> String {
    [(NSEvent.ModifierFlags.control, "⌃"), (.option, "⌥"), (.shift, "⇧"), (.command, "⌘")]
      .filter { event.modifierFlags.contains($0.0) }.map(\.1).joined()
  }
}
