import Carbon
import LegatoDesk
import LegatoKit

extension Shortcuts {
  subscript(name: ShortcutName) -> KeyShortcut? {
    get { name == .open ? open : screenText }
    set { if name == .open { open = newValue } else { screenText = newValue } }
  }

  static func standard(_ name: ShortcutName) -> KeyShortcut { name == .open ? openStandard : screenTextStandard }
}

nonisolated extension ShortcutName {
  var title: String {
    switch self {
    case .open: "Open Legato with the selection"
    case .screenText: "Read text from the screen"
    }
  }
}

enum ShortcutProblemWords {
  /// What Legato knows by itself. While it records, the system has none of its shortcuts. Nil: ask the system.
  static func problem(of keys: KeyShortcut, for name: ShortcutName, in shortcuts: Shortcuts) -> String? {
    if let other = ShortcutName.allCases.first(where: { $0 != name && shortcuts[$0] == keys }) {
      return ShortcutProblem.usedByLegato(other).words("")
    }
    // Command and a letter is Copy, Paste or Close somewhere, and a global shortcut takes it away from every app.
    if keys.modifiers == UInt32(cmdKey) {
      return "Every app needs keys with Command alone. Add Control, Option or Shift."
    }
    return nil
  }
}

nonisolated extension ShortcutProblem {
  func words(_ keys: String) -> String {
    switch self {
    case .usedBySystem:
      """
      macOS uses \(keys) itself. Pick other keys, or turn it off in System Settings › Keyboard › Keyboard Shortcuts.
      """
    case .usedByLegato(let other): "“\(other.title)” has these keys already."
    case .needsModifier: "Add Command, Control or Option. Without one, typing would start it."
    case .failed: "macOS did not take \(keys). Pick other keys."
    }
  }
}

extension KeyShortcut {
  /// Each key alone, for its drawing: "⌃", "⌥", "L".
  var caps: [String] {
    let words = words
    let signs = words.prefix { "⌃⌥⇧⌘".contains($0) }
    return signs.map(String.init) + [String(words.dropFirst(signs.count))]
  }

  /// VoiceOver says the signs in its own way, and not always.
  var spoken: String {
    let names = ["⌃": "Control", "⌥": "Option", "⇧": "Shift", "⌘": "Command"]
    return caps.map { names[$0] ?? $0 }.joined(separator: " ")
  }
}
