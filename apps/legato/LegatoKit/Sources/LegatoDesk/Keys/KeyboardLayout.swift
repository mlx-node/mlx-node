#if os(macOS)
  import Carbon

  /// What the keys give on the keyboard of the person.
  @MainActor
  enum KeyboardLayout {
    /// The text of a key without modifiers. A layout without Latin letters, such as a Russian one, or an input method
    /// such as Pinyin, gives the letters of the Latin layout that the person used last: a shortcut is written with
    /// these.
    static func character(of key: UInt32) -> String? {
      guard let source = TISCopyCurrentASCIICapableKeyboardLayoutInputSource()?.takeRetainedValue() else { return nil }
      return text(of: key, command: false, in: source)
    }

    /// The key that gives `letter` with Command. `kVK_ANSI_C` is a place on the keyboard, and on Dvorak it is a J. Some
    /// layouts are different again while Command is down.
    static func key(for letter: Character) -> UInt32? {
      let sources = [
        TISCopyCurrentKeyboardLayoutInputSource()?.takeRetainedValue(),
        TISCopyCurrentASCIICapableKeyboardLayoutInputSource()?.takeRetainedValue(),
      ]
      for case let source? in sources {
        for key in UInt32(0)..<128 where text(of: key, command: true, in: source) == String(letter) { return key }
      }
      return nil
    }

    private static func text(of key: UInt32, command: Bool, in source: TISInputSource) -> String? {
      guard let property = TISGetInputSourceProperty(source, kTISPropertyUnicodeKeyLayoutData) else { return nil }
      let data = Unmanaged<CFData>.fromOpaque(property).takeUnretainedValue()
      guard let bytes = CFDataGetBytePtr(data) else { return nil }
      return bytes.withMemoryRebound(to: UCKeyboardLayout.self, capacity: 1) { layout in
        var dead: UInt32 = 0
        var length = 0
        var units = [UniChar](repeating: 0, count: 4)
        let status = UCKeyTranslate(
          layout, UInt16(key), UInt16(kUCKeyActionDown), command ? UInt32(cmdKey >> 8) : 0, UInt32(LMGetKbdType()),
          OptionBits(1 << kUCKeyTranslateNoDeadKeysBit), &dead, units.count, &length, &units)
        guard status == noErr, length > 0 else { return nil }
        return String(utf16CodeUnits: units, count: length)
      }
    }
  }
#endif
