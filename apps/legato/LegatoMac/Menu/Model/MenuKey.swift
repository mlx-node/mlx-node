import AppKit
import Carbon

/// What the keys do while a menu is open.
enum MenuKey: Equatable {
  case up, down, top, bottom, pick, close, tab
  case letters(String)

  init?(_ event: NSEvent) {
    self.init(key: Int(event.keyCode), letters: event.characters ?? "", held: event.modifierFlags)
  }

  init?(key: Int, letters: String, held: NSEvent.ModifierFlags) {
    let held = held.intersection([.command, .option, .control])
    guard held.isEmpty else { return nil }
    switch key {
    case kVK_UpArrow: self = .up
    case kVK_DownArrow: self = .down
    case kVK_Home, kVK_PageUp: self = .top
    case kVK_End, kVK_PageDown: self = .bottom
    case kVK_Return, kVK_ANSI_KeypadEnter, kVK_Space: self = .pick
    case kVK_Escape: self = .close
    case kVK_Tab: self = .tab
    default:
      guard let first = letters.first, first.isLetter || first.isNumber else { return nil }
      self = .letters(letters)
    }
  }
}
