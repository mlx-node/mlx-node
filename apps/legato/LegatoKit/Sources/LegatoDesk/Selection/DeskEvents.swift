#if os(macOS)
  import AppKit
  import ApplicationServices
  import Carbon

  /// The events of other apps, for a ``SelectionWatcher``. The windows of Legato send none of these.
  @MainActor
  final class DeskEvents {
    private let watcher: SelectionWatcher
    private var monitors: [Any] = []
    private var keys: Any?
    private var notes: [any NSObjectProtocol] = []

    init(_ watcher: SelectionWatcher) {
      self.watcher = watcher
      // Mouse events need no permission. An event without a window has its place in the coordinates of the screen.
      monitor([.leftMouseDown]) { $0.pointerDown(at: $1.locationInWindow, isShift: $1.modifierFlags.contains(.shift)) }
      monitor([.leftMouseUp]) { $0.pointerUp(at: $1.locationInWindow, clicks: $1.clickCount) }
      monitor([.rightMouseDown, .otherMouseDown]) { watcher, _ in watcher.otherButton() }
      monitor([.scrollWheel]) { $0.scrolled(by: abs($1.scrollingDeltaX) + abs($1.scrollingDeltaY)) }
      let center = NSWorkspace.shared.notificationCenter
      for name in [NSWorkspace.didActivateApplicationNotification, NSWorkspace.activeSpaceDidChangeNotification] {
        notes.append(
          center.addObserver(forName: name, object: nil, queue: .main) { [weak watcher] _ in
            MainActor.assumeIsolated { watcher?.appChanged() }
          })
      }
    }

    @discardableResult
    private func monitor(
      _ events: NSEvent.EventTypeMask, _ use: @escaping (SelectionWatcher, NSEvent) -> Void
    ) -> Any? {
      let monitor = NSEvent.addGlobalMonitorForEvents(matching: events) { [weak watcher] event in
        if let watcher { use(watcher, event) }
      }
      if let monitor { monitors.append(monitor) }
      return monitor
    }

    /// Keys come only with the control of apps. A monitor from before the person allowed it stays deaf.
    func hearKeys(_ isAllowed: Bool) {
      guard isAllowed, keys == nil else { return }
      keys = monitor([.keyDown]) { watcher, event in
        guard event.cgEvent?.getIntegerValueField(.eventSourceUserData) != KeyPress.mark else { return }
        let letter = event.charactersIgnoringModifiers?.lowercased()
        watcher.key(KeyMeaning(key: Int(event.keyCode), letter: letter, modifiers: event.modifierFlags))
      }
    }

    func stop() {
      monitors.forEach(NSEvent.removeMonitor)
      monitors = []
      keys = nil
      notes.forEach(NSWorkspace.shared.notificationCenter.removeObserver)
      notes = []
    }
  }

  /// Hears from one app that its selection changed. Only for an app that Legato may control.
  @MainActor
  final class SelectionObserver {
    private var observer: AXObserver?
    private var pid: pid_t = 0
    private let onChange: (Bool) -> Void

    /// `true`: the keys that select a text are down.
    init(onChange: @escaping (Bool) -> Void) { self.onChange = onChange }

    func observe(_ pid: pid_t) async {
      guard pid != self.pid else { return }
      stop()
      self.pid = pid
      let owner = Owner(pointer: Unmanaged.passUnretained(self).toOpaque())
      // The other app has to answer, so it is not asked from here.
      let made = await Elsewhere.run(within: .seconds(2), late: Made?.none) { Self.make(pid, owner) }
      guard let made, self.pid == pid, observer == nil else { return }
      observer = made.observer
      CFRunLoopAddSource(CFRunLoopGetMain(), AXObserverGetRunLoopSource(made.observer), .commonModes)
    }

    func stop() {
      if let observer { CFRunLoopRemoveSource(CFRunLoopGetMain(), AXObserverGetRunLoopSource(observer), .commonModes) }
      observer = nil
      pid = 0
    }

    // Safe: the pointer is only used on the main thread, while the observer is in the run loop, and `stop` ends that.
    private struct Owner: @unchecked Sendable { let pointer: UnsafeMutableRawPointer }
    private struct Made: @unchecked Sendable { let observer: AXObserver }

    private nonisolated static func make(_ pid: pid_t, _ owner: Owner) -> Made? {
      var made: AXObserver?
      let callback: AXObserverCallback = { _, _, _, owner in
        guard let owner else { return }
        let address = UInt(bitPattern: owner)
        MainActor.assumeIsolated {
          guard let owner = UnsafeRawPointer(bitPattern: address) else { return }
          Unmanaged<SelectionObserver>.fromOpaque(owner).takeUnretainedValue().changed()
        }
      }
      guard AXObserverCreate(pid, callback, &made) == .success, let made else { return nil }
      let app = AXUIElementCreateApplication(pid)
      AXUIElementSetMessagingTimeout(app, 0.5)
      let name = kAXSelectedTextChangedNotification as CFString
      guard AXObserverAddNotification(made, app, name, owner.pointer) == .success else { return nil }
      return Made(observer: made)
    }

    private func changed() {
      let flags = CGEventSource.flagsState(.combinedSessionState)
      let isSelectingAll =
        flags.contains(.maskCommand)
        && CGEventSource.keyState(.combinedSessionState, key: CGKeyCode(KeyboardLayout.key(for: "a") ?? 0))
      onChange(flags.contains(.maskShift) || isSelectingAll)
    }
  }
#endif
