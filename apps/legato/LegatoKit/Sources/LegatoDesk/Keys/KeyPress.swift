#if os(macOS)
  import Carbon

  /// A key with Command that Legato presses in another app.
  @MainActor
  enum KeyPress {
    enum Way: Sendable, Equatable {
      /// As if the person pressed it: the app in front gets it.
      case everywhere
      /// To one app only. With a list of single apps (macOS 27.3), the system can drop the other way.
      case toApp
    }

    /// Our events have it, so that Legato does not take them for the person.
    static let mark: Int64 = 0x6C65_6761_746F

    static func command(_ letter: Character, to pid: pid_t, way: Way) {
      let places = ["c": kVK_ANSI_C, "v": kVK_ANSI_V]
      guard let key = KeyboardLayout.key(for: letter) ?? places[String(letter)].map(UInt32.init) else { return }
      // A private source: the person still holds the modifiers of the shortcut, and they must not get into this key.
      let source = CGEventSource(stateID: .privateState)
      for isDown in [true, false] {
        guard let event = CGEvent(keyboardEventSource: source, virtualKey: CGKeyCode(key), keyDown: isDown) else {
          return
        }
        event.flags = .maskCommand
        event.setIntegerValueField(.eventSourceUserData, value: mark)
        switch way {
        case .everywhere: event.post(tap: .cghidEventTap)
        case .toApp: event.postToPid(pid)
        }
      }
    }
  }
#endif
