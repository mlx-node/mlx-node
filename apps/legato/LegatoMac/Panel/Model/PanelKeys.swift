import AppKit
import Carbon

/// What the keys of the panel do.
enum PanelCommand: Equatable {
  case close, copy, paste, replace, again, stop, larger, smaller, normalSize
  /// The place in the list of the actions, from 0.
  case pick(Int)

  init?(_ event: NSEvent) {
    // A layout without Latin letters has them only while Command is down, and Dvorak has other ones then.
    self.init(
      letters: [event.characters, event.charactersIgnoringModifiers].compactMap { $0?.lowercased() },
      key: Int(event.keyCode), held: event.modifierFlags)
  }

  /// `letters`: what the key gives with Command, and then without it.
  init?(letters: [String], key: Int, held: NSEvent.ModifierFlags) {
    let held = held.intersection([.command, .option, .control, .shift])
    if key == kVK_Escape, held.isEmpty {
      self = .close
      return
    }
    guard held == .command || held == [.command, .shift] else { return nil }
    // Only the first one: on "Dvorak – QWERTY ⌘" the key of ⌘X alone is a Q.
    if held == .command, let command = letters.first.flatMap({ Self.letters[$0] }) {
      self = command
      return
    }
    for letter in letters {
      if let sign = Self.signs[letter] {
        self = sign
        return
      }
      guard held == .command else { continue }
      if let number = Int(letter), (1...9).contains(number) {
        self = .pick(number - 1)
        return
      }
    }
    // A French keyboard has the digits behind Shift.
    guard held == .command, let place = Self.digits.firstIndex(of: key) else { return nil }
    self = .pick(place)
  }

  /// Some keyboards have these behind Shift.
  private static let signs: [String: PanelCommand] = [
    "+": .larger, "=": .larger, "-": .smaller, "0": .normalSize, ".": .stop,
  ]
  private static let letters: [String: PanelCommand] = [
    "c": .copy, "v": .paste, "r": .replace, "t": .again,
    // The menu bar shows the app under the panel, so these must not end or hide the whole of Legato.
    "q": .close, "h": .close, "w": .close,
  ]
  private static let digits = [
    kVK_ANSI_1, kVK_ANSI_2, kVK_ANSI_3, kVK_ANSI_4, kVK_ANSI_5, kVK_ANSI_6, kVK_ANSI_7, kVK_ANSI_8, kVK_ANSI_9,
  ]
}
