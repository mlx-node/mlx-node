#if os(macOS)
  import AppKit

  /// Finds `⌘C` twice in what anybody can see without a permission: how often the clipboard changed, and how many keys
  /// were pressed. Not which keys.
  struct DoubleCopyRule {
    /// Between the two copies.
    static let window = 0.5
    /// One copy can count twice, because an app clears the clipboard and then writes. This is too short for a finger.
    static let gap = 0.06
    /// Between a key and its copy.
    static let delay = 0.35

    private var count: Int
    private var presses: UInt32
    private var keys: [TimeInterval] = []
    private var first: TimeInterval?

    init(count: Int, presses: UInt32) {
      self.count = count
      self.presses = presses
    }

    enum Copy: Equatable { case single, double }

    /// What happened since the last look. Nil: nobody copied.
    mutating func look(at time: TimeInterval, count: Int, presses: UInt32) -> Copy? {
      for _ in 0..<min(presses &- self.presses, 4) { keys.append(time) }
      self.presses = presses
      keys.removeAll { time - $0 > Self.window + Self.delay }
      guard count != self.count else { return nil }
      self.count = count
      guard let first, time - first <= Self.window else {
        self.first = time
        return .single
      }
      if time - first < Self.gap { return .single }
      // A clipboard tool that writes each copy again also changes it twice, but nobody pressed a second key.
      guard keys.count(where: { $0 >= first - Self.delay }) >= 2 else { return .single }
      self.first = nil
      return .double
    }
  }

  /// Watches the clipboard while Command is down, and only then.
  @MainActor
  final class CopyWatch {
    /// A copy of the person.
    struct Copy: Sendable, Equatable {
      var app: SourceApp
      var count: Int
      var at: Date
    }

    /// What the person did, without which keys. A test has its own.
    struct System {
      var now: @MainActor () -> TimeInterval = { ProcessInfo.processInfo.systemUptime }
      var presses: @MainActor () -> UInt32 = {
        CGEventSource.counterForEventType(.combinedSessionState, eventType: .keyDown)
      }
      var isCommandDown: @MainActor () -> Bool = {
        CGEventSource.flagsState(.hidSystemState).contains(.maskCommand)
      }
    }

    var last: Copy?
    private let clipboard: Clipboard
    private let system: System
    /// Nil: the copy does not count, because the app is excluded or it is Legato.
    private let source: () -> SourceApp?
    private let onDouble: (SourceApp) -> Void
    private var monitor: Any?
    private(set) var looking: Task<Void, Never>?

    init(
      _ clipboard: Clipboard, system: System, source: @escaping () -> SourceApp?,
      onDouble: @escaping (SourceApp) -> Void
    ) {
      self.clipboard = clipboard
      self.system = system
      self.source = source
      self.onDouble = onDouble
    }

    func start() {
      guard monitor == nil else { return }
      // Events of Legato itself never come to a global monitor, so ``look()`` asks the system when Command is up again:
      // the panel can have the keys by then.
      monitor = NSEvent.addGlobalMonitorForEvents(matching: .flagsChanged) { [weak self] event in
        let isDown = event.modifierFlags.contains(.command)
        MainActor.assumeIsolated { if isDown { self?.commandDown() } }
      }
    }

    func stop() {
      if let monitor { NSEvent.removeMonitor(monitor) }
      monitor = nil
      looking?.cancel()
      looking = nil
    }

    func commandDown() {
      guard looking == nil else { return }
      looking = Task { [weak self] in
        await self?.look()
        self?.looking = nil
      }
    }

    private func look() async {
      var rule = DoubleCopyRule(count: clipboard.count, presses: system.presses())
      var uses = clipboard.uses
      var lastUp = system.now()
      while !Task.isCancelled {
        try? await Task.sleep(for: .milliseconds(30))
        let now = system.now()
        if system.isCommandDown() { lastUp = now }
        // Some let Command go between the two, and the copy comes after the key.
        guard now - lastUp <= DoubleCopyRule.window + DoubleCopyRule.delay else { return }
        if clipboard.isTaken || clipboard.uses != uses {
          uses = clipboard.uses
          rule = DoubleCopyRule(count: clipboard.count, presses: system.presses())
          continue
        }
        let count = clipboard.count
        guard let copy = rule.look(at: now, count: count, presses: system.presses()), let app = source() else {
          continue
        }
        last = Copy(app: app, count: count, at: .now)
        if copy == .double { onDouble(app) }
      }
    }
  }
#endif
