#if os(macOS)
  import Carbon
  import LegatoKit

  /// Global shortcuts through the system. They need no permission. Another app can have the same one, and the system
  /// then tells both and says nothing, so a shortcut that was taken here is not surely free.
  @MainActor
  public final class Hotkeys: ShortcutKeys {
    /// The calls of the system. A test has its own.
    struct System {
      /// The shortcuts of System Settings that are switched on.
      var taken: @MainActor () -> [KeyShortcut]
      /// Nil when the system does not take it. The answer removes it again.
      var register: @MainActor (KeyShortcut, UInt32, @escaping () -> Void) -> (@MainActor () -> Void)?
    }

    private struct Kept {
      var keys: KeyShortcut
      var action: () -> Void
      var remove: @MainActor () -> Void
    }

    private let system: System
    private var kept: [ShortcutName: Kept] = [:]

    public convenience init() { self.init(system: .carbon) }
    init(system: System) { self.system = system }

    public func set(
      _ keys: KeyShortcut?, for name: ShortcutName, action: @escaping () -> Void
    ) throws(ShortcutProblem) {
      guard let keys else {
        kept.removeValue(forKey: name)?.remove()
        return
      }
      if let problem = Self.problem(of: keys, for: name, kept: kept.mapValues(\.keys), system: system.taken) {
        throw problem
      }
      // The system does not take the same keys twice from one app.
      let old = kept.removeValue(forKey: name)
      old?.remove()
      if keep(keys, name, action) { return }
      if let old { _ = keep(old.keys, name, old.action) }
      throw .failed
    }

    private func keep(_ keys: KeyShortcut, _ name: ShortcutName, _ action: @escaping () -> Void) -> Bool {
      let id = UInt32(ShortcutName.allCases.firstIndex(of: name)! + 1)
      guard let remove = system.register(keys, id, action) else { return false }
      kept[name] = Kept(keys: keys, action: action, remove: remove)
      return true
    }

    static func problem(
      of keys: KeyShortcut, for name: ShortcutName, kept: [ShortcutName: KeyShortcut], system: () -> [KeyShortcut]
    ) -> ShortcutProblem? {
      guard keys.modifiers & UInt32(cmdKey | optionKey | controlKey) != 0 || keys.isFunctionKey else {
        return .needsModifier
      }
      if let other = kept.first(where: { $0.key != name && $0.value == keys }) { return .usedByLegato(other.key) }
      return system().contains(keys) ? .usedBySystem : nil
    }
  }

  extension Hotkeys.System {
    @MainActor static var carbon: Self {
      Self(taken: { takenBySystem() }, register: { CarbonKeys.shared.register($0, $1, $2) })
    }

    private static func takenBySystem() -> [KeyShortcut] {
      var list: Unmanaged<CFArray>?
      guard CopySymbolicHotKeys(&list) == noErr, let all = list?.takeRetainedValue() as? [[String: Any]] else {
        return []
      }
      return all.compactMap { Self.shortcut(of: $0) }
    }

    /// Nil for one that is off, and for one with the Globe key: that one is another shortcut than the same keys without
    /// it.
    static func shortcut(of entry: [String: Any]) -> KeyShortcut? {
      guard entry[kHISymbolicHotKeyEnabled] as? Bool == true, let code = entry[kHISymbolicHotKeyCode] as? Int,
        let modifiers = entry[kHISymbolicHotKeyModifiers] as? Int, (0..<128).contains(code), modifiers >= 0,
        modifiers & ~Int(KeyShortcut.modifierBits) == 0
      else { return nil }
      return KeyShortcut(keyCode: UInt32(code), modifiers: UInt32(modifiers))
    }
  }

  /// The one handler of the process for its shortcuts.
  @MainActor
  private final class CarbonKeys {
    static let shared = CarbonKeys()
    private static let signature: OSType = 0x4C47_5430  // "LGT0"
    private var actions: [UInt32: () -> Void] = [:]
    private var handler: EventHandlerRef?

    func register(_ keys: KeyShortcut, _ id: UInt32, _ action: @escaping () -> Void) -> (@MainActor () -> Void)? {
      guard listen() else { return nil }
      var key: EventHotKeyRef?
      let name = EventHotKeyID(signature: Self.signature, id: id)
      let status = RegisterEventHotKey(keys.keyCode, keys.modifiers, name, GetEventDispatcherTarget(), 0, &key)
      guard status == noErr, let key else { return nil }
      actions[id] = action
      return { [self] in
        UnregisterEventHotKey(key)
        actions[id] = nil
      }
    }

    private func listen() -> Bool {
      guard handler == nil else { return true }
      var kind = EventTypeSpec(eventClass: OSType(kEventClassKeyboard), eventKind: UInt32(kEventHotKeyPressed))
      let status = InstallEventHandler(
        GetEventDispatcherTarget(),
        { _, event, _ in
          var id = EventHotKeyID()
          let status = GetEventParameter(
            event, EventParamName(kEventParamDirectObject), EventParamType(typeEventHotKeyID), nil,
            MemoryLayout<EventHotKeyID>.size, nil, &id)
          guard status == noErr else { return OSStatus(eventNotHandledErr) }
          // The system calls it on the main thread.
          return MainActor.assumeIsolated { CarbonKeys.shared.pressed(id) }
        }, 1, &kind, nil, &handler)
      return status == noErr
    }

    private func pressed(_ id: EventHotKeyID) -> OSStatus {
      guard id.signature == Self.signature, let action = actions[id.id] else { return OSStatus(eventNotHandledErr) }
      action()
      return noErr
    }
  }
#endif
