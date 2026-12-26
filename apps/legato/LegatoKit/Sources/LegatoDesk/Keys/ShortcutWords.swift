#if os(macOS)
  import AppKit
  import Carbon
  import LegatoKit

  extension KeyShortcut {
    static let modifierBits = UInt32(cmdKey | optionKey | controlKey | shiftKey)

    /// The shortcut as the keyboard of the person has it now, such as ⌃⌥L.
    @MainActor public var words: String { words { KeyboardLayout.character(of: $0) } }

    func words(_ character: (UInt32) -> String?) -> String {
      let signs = [(controlKey, "⌃"), (optionKey, "⌥"), (shiftKey, "⇧"), (cmdKey, "⌘")]
        .filter { modifiers & UInt32($0.0) != 0 }.map(\.1).joined()
      return signs + keyName(character)
    }

    /// The key that was pressed, for a field that records a shortcut.
    public init(_ event: NSEvent) {
      let all: [(NSEvent.ModifierFlags, Int)] = [
        (.command, cmdKey), (.option, optionKey), (.control, controlKey), (.shift, shiftKey),
      ]
      let modifiers = all.filter { event.modifierFlags.contains($0.0) }.reduce(0) { $0 | $1.1 }
      self.init(keyCode: UInt32(event.keyCode), modifiers: UInt32(modifiers))
    }

    private func keyName(_ character: (UInt32) -> String?) -> String {
      if let name = Self.names[Int(keyCode)] { return name }
      guard let text = character(keyCode), text.contains(where: { !$0.isWhitespace }) else { return "Key \(keyCode)" }
      let big = text.uppercased()
      // "ß" would become "SS".
      return big.count == text.count ? big : text
    }

    var isFunctionKey: Bool { Self.functionKeys.contains(Int(keyCode)) }

    private static let functionKeys = [
      kVK_F1, kVK_F2, kVK_F3, kVK_F4, kVK_F5, kVK_F6, kVK_F7, kVK_F8, kVK_F9, kVK_F10, kVK_F11, kVK_F12, kVK_F13,
      kVK_F14, kVK_F15, kVK_F16, kVK_F17, kVK_F18, kVK_F19, kVK_F20,
    ]

    private static let names: [Int: String] = {
      var names = [
        kVK_Space: "Space", kVK_Return: "↩", kVK_ANSI_KeypadEnter: "⌤", kVK_Tab: "⇥", kVK_Delete: "⌫",
        kVK_ForwardDelete: "⌦", kVK_Escape: "⎋", kVK_LeftArrow: "←", kVK_RightArrow: "→", kVK_UpArrow: "↑",
        kVK_DownArrow: "↓", kVK_Home: "↖", kVK_End: "↘", kVK_PageUp: "⇞", kVK_PageDown: "⇟", kVK_Help: "Help",
      ]
      for (place, key) in functionKeys.enumerated() { names[key] = "F\(place + 1)" }
      return names
    }()
  }
#endif
