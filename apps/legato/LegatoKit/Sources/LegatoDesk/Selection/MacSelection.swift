#if os(macOS)
  import AppKit
  import Carbon

  /// The selection of the app in front, through Accessibility, and with a Copy of the app where that says nothing.
  @MainActor
  public final class MacSelection: SelectionSource {
    /// What it asks the system. A test has its own.
    struct System {
      var front: @MainActor () -> SourceApp?
      /// Brings an app to the front.
      var activate: @MainActor (SourceApp) -> Void
      /// A password field has the keys, in any app.
      var isSecure: @MainActor () -> Bool
      /// A window of Legato has the keys. That can be while another app is in front.
      var hasKeys: @MainActor () -> Bool
      var root: @Sendable (SourceApp) -> any ForeignElement
      var press: @MainActor (_ letter: Character, _ app: SourceApp, _ way: KeyPress.Way) -> Void
      /// The height of the first screen, and the frames of all.
      var screens: @MainActor () -> (height: CGFloat, frames: [CGRect])
      var copies = CopyWatch.System()
      /// Nil for an app without Electron.
      var electron: @MainActor (SourceApp) -> ElectronSwitches.App? = { _ in nil }
    }

    struct Pace: Sendable {
      /// The app answers in this time, or Legato gives up.
      var answer = Duration.milliseconds(1500)
      /// Until an app has the keys back after a panel of Legato had them.
      var focus = Duration.milliseconds(500)
      var tick = Duration.milliseconds(25)
      /// A shortcut takes a copy of the person that is not older than this, when the app itself says nothing.
      var copyAge = 120.0
      /// An app that only starts answers after a few seconds. So long it is asked again, with this pause.
      var start = Duration.seconds(20)
      var again = Duration.milliseconds(300)
    }

    public var excluded: Set<String> = []

    private let access: any DeskAccess
    private let system: System
    private let clipboard: Clipboard
    private let pace: Pace

    /// Where a text was selected, for the way back. `isWhole`: it is the real text, and not what a web page says of it.
    private var origins: [(id: DeskText.ID, selection: FieldSelection, isWhole: Bool)] = []

    private var doubleCopy: ((DeskText) -> Void)?
    private(set) var copies: CopyWatch?
    private var watcher: SelectionWatcher?
    private var events: DeskEvents?
    private var observer: SelectionObserver?
    private var activation: (any NSObjectProtocol)?
    private var switches: ElectronSwitches
    private var opening: Task<Void, Never>?

    /// Make one, and keep it as long as the app runs.
    public convenience init(access: any DeskAccess) {
      self.init(access: access, system: .real, clipboard: Clipboard(), switches: ElectronSwitches(in: .standard))
      copies?.start()
      activation = NSWorkspace.shared.notificationCenter.addObserver(
        forName: NSWorkspace.didActivateApplicationNotification, object: nil, queue: .main
      ) { [weak self] _ in MainActor.assumeIsolated { self?.cameToFront() } }
      // Not the app that is in front now: ``excluded`` is still empty.
    }

    init(
      access: any DeskAccess, system: System, clipboard: Clipboard, pace: Pace = Pace(),
      switches: ElectronSwitches = ElectronSwitches()
    ) {
      self.access = access
      self.system = system
      self.clipboard = clipboard
      self.pace = pace
      self.switches = switches
      copies = CopyWatch(
        clipboard, system: system.copies, source: { [weak self] in self?.copier() },
        onDouble: { [weak self] in self?.copiedTwice(in: $0) })
    }

    // MARK: Read

    public func read(isAsked: Bool) async throws(SelectionProblem) -> DeskText {
      guard let app = system.front() else { throw .noAnswer(nil) }
      if app.pid == getpid() { throw .nothingSelected }
      if excluded.contains(app.bundleId) { throw .excluded(app) }
      if system.isSecure() { throw .secure }
      if !access.mayControl(app.bundleId) {
        if isAsked, let text = await lastCopy(in: app) { return text }
        // From macOS 27.3 an app can be on "Ask First", and a question to it brings the alert of the system. So only a
        // person who asked for it gets there.
        guard isAsked, access.hasAppList, access.control != .none else { throw .noAccess(app) }
      }
      switch await ask(app) {
      case .selection(let selection):
        let text = keep(selection, in: app)
        return isAsked && selection.isWeb ? try await whole(text, selection, in: app) : text
      case .secure: throw .secure
      case .tooLong: throw .tooLong
      case .refused: throw .noAccess(app)
      case .nothing(let isSure):
        guard isAsked, !isSure else { throw .nothingSelected }
        // After the Copy, because the app is busy with it for a moment.
        defer { openPagesForNext(of: app) }
        // Nobody knows where it is selected, so it cannot be replaced.
        if let text = try await copy(from: app) { return DeskText(text: text, way: .selection, app: app) }
        throw .nothingSelected
      case .silent:
        if isAsked {
          if let text = try await copy(from: app) { return DeskText(text: text, way: .selection, app: app) }
          if let text = await lastCopy(in: app) { return text }
        }
        throw .noAnswer(app)
      }
    }

    public func complete(_ text: DeskText) async throws(SelectionProblem) -> DeskText {
      guard let app = text.app, let origin = origins.last(where: { $0.id == text.id }), !origin.isWhole,
        !excluded.contains(app.bundleId), !system.isSecure(), access.mayControl(app.bundleId),
        // A Copy takes what is selected now, and that can be another text.
        case .selection(let now) = await ask(app), now.isStill(origin.selection)
      else { return text }
      return try await whole(text, now, in: app)
    }

    /// `text` as a Copy has it. When the app copies nothing, the text of the page is still good to read.
    private func whole(
      _ text: DeskText, _ selection: FieldSelection, in app: SourceApp
    ) async throws(SelectionProblem) -> DeskText {
      var whole = text
      let copied: String?
      do throws(SelectionProblem) { copied = try await copy(selection, from: app) } catch {
        guard error == .clipboardNotSaved else { throw error }
        whole.lacksClipboard = selection.isEditable
        return whole
      }
      guard let copied else { return text }
      whole.text = copied
      whole.isEditable = selection.isEditable
      remember(whole, selection, isWhole: true)
      return whole
    }

    private func ask(_ app: SourceApp) async -> FieldAnswer {
      // A question to the own process runs AppKit on the thread of the question.
      if app.pid == getpid() { return .refused }
      let root = system.root
      return await Elsewhere.run(within: pace.answer, late: .silent) { FieldReader.read(in: root(app)) }
    }

    /// Nil: the app copied no text. `selection` is what the app says of it.
    private func copy(
      _ selection: FieldSelection? = nil, from app: SourceApp
    ) async throws(SelectionProblem) -> String? {
      let copied = await clipboard.copy(of: selection?.text) {
        // The person can have selected another text while the clipboard was saved, and Replace would go to this one.
        if let selection {
          guard case .selection(let now) = await self.ask(app), now.isStill(selection) else { return false }
        }
        return self.isReady(app)
      } _: {
        self.system.press("c", app, self.way)
      }
      if copied == .notSaved { throw .clipboardNotSaved }
      guard case .text(let text) = copied, text.contains(where: { !$0.isWhitespace }) else { return nil }
      guard text.count <= DeskLimits.characters else { throw .tooLong }
      return text
    }

    /// A key gets to this app now, and not to the panel of Legato.
    private func isReady(_ app: SourceApp) -> Bool { system.front()?.pid == app.pid && !system.hasKeys() }

    private var way: KeyPress.Way { access.hasAppList && access.control != .allApps ? .toApp : .everywhere }

    private func keep(_ selection: FieldSelection, in app: SourceApp) -> DeskText {
      let text = DeskText(
        text: selection.text, way: .selection, app: app, frame: selection.frame.flatMap(onScreen),
        // An answer to a shortened text must not get in the place of the whole one.
        isEditable: selection.isEditable && !selection.isWeb)
      remember(text, selection, isWhole: !selection.isWeb)
      return text
    }

    private func remember(_ text: DeskText, _ selection: FieldSelection, isWhole: Bool) {
      // The whole text comes in the place of what the page said.
      origins.removeAll { $0.id == text.id }
      origins.append((text.id, selection, isWhole))
      // More than the panel keeps in Recent.
      if origins.count > 32 { origins.removeFirst() }
    }

    /// Accessibility counts from the top of the first screen, and AppKit from its bottom. Nil for a frame that says
    /// nothing: some apps answer with an empty one, or with one that is on no screen.
    private func onScreen(_ frame: CGRect) -> CGRect? {
      guard frame.width > 0, frame.height > 0, frame.width.isFinite, frame.height.isFinite else { return nil }
      let screens = system.screens()
      let turned = CGRect(
        x: frame.minX, y: screens.height - frame.maxY, width: frame.width, height: frame.height)
      return screens.frames.contains { $0.intersects(turned) } ? turned : nil
    }

    // MARK: Replace

    public func replace(_ old: DeskText, with text: String) async -> ReplaceOutcome {
      guard let app = old.app, old.isEditable, !excluded.contains(app.bundleId), !system.isSecure() else {
        return .refused
      }
      let new = FieldWriter.keepingEdges(of: old.text, in: text)
      if new == old.text { return .replaced }

      guard let origin = origins.last(where: { $0.id == old.id })?.selection else { return .changed }
      var onlyPaste = false
      switch await write(new, over: origin) {
      case .replaced: return .replaced
      case .unsure: return .pasted
      case .needsPaste: onlyPaste = true
      // Some apps say nothing of a selection while a panel of Legato has the keys.
      case .changed, .refused: break
      }

      guard await bringToFront(app) else { return .changed }
      // The panel gave up the keys a moment ago, and the app needs a moment to have them again. Until then a page can
      // say that the whole page has them, and not the field.
      let end = ContinuousClock.now + pace.focus
      while true {
        switch await ask(app) {
        case .selection(let now) where now.isStill(origin):
          guard now.isEditable else { return .refused }
          return await put(new, over: now, in: app, onlyPaste: onlyPaste)
        case .secure, .refused: return .refused
        case .tooLong: return .changed
        case .selection, .nothing, .silent:
          guard ContinuousClock.now < end else { return .changed }
          await Elsewhere.pause(pace.tick)
        }
      }
    }

    private func write(_ new: String, over old: FieldSelection) async -> FieldWriter.Result {
      await Elsewhere.run(within: pace.answer * 2, late: .unsure) { FieldWriter.write(new, over: old) }
    }

    /// The field that has the keys has the old text.
    private func put(
      _ new: String, over now: FieldSelection, in app: SourceApp, onlyPaste: Bool
    ) async -> ReplaceOutcome {
      switch onlyPaste ? .needsPaste : await write(new, over: now) {
      case .replaced: return .replaced
      case .unsure: return .pasted
      case .changed: return .changed
      case .refused: return .refused
      case .needsPaste: break
      }
      let pasted = await clipboard.paste(new) {
        // The person can have gone to another field while the clipboard was saved.
        guard case .selection(let last) = await self.ask(app), last.isStill(now) else { return false }
        return self.isReady(app)
      } look: {
        await Elsewhere.run(within: self.pace.answer, late: .silent) { FieldWriter.look(for: new, over: now) }
      } _: {
        self.system.press("v", app, self.way)
      }
      return switch pasted {
      case .arrived: .replaced
      case .sent: .pasted
      case .notReady: .changed
      case .notSaved: .clipboardNotSaved
      }
    }

    private func bringToFront(_ app: SourceApp) async -> Bool {
      if system.front()?.pid != app.pid { system.activate(app) }
      let end = ContinuousClock.now + pace.focus
      while !isReady(app) {
        guard ContinuousClock.now < end else { return false }
        await Elsewhere.pause(pace.tick)
      }
      return true
    }

    // MARK: Copies of the person

    public func onDoubleCopy(_ action: ((DeskText) -> Void)?) { doubleCopy = action }

    /// The app of a copy that counts.
    private func copier() -> SourceApp? {
      guard let app = system.front(), app.pid != getpid(), !excluded.contains(app.bundleId) else { return nil }
      return system.hasKeys() || system.isSecure() ? nil : app
    }

    private func copiedTwice(in app: SourceApp) {
      guard doubleCopy != nil else { return }
      Task {
        var copied = await clipboard.text()
        // The clipboard changes when an app clears it, a moment before the text is in it.
        for _ in 0..<10 where copied == nil {
          await Elsewhere.pause(pace.tick)
          copied = await clipboard.text()
        }
        guard let text = copied, text.contains(where: { !$0.isWhitespace }) else { return }
        doubleCopy?(DeskText(text: text, way: .copied, app: app))
      }
    }

    /// What the person copied in `app` a moment ago, with `⌘C`.
    private func lastCopy(in app: SourceApp) async -> DeskText? {
      guard let last = copies?.last, last.app.pid == app.pid, last.count == clipboard.count,
        Date.now.timeIntervalSince(last.at) <= pace.copyAge, let text = await clipboard.text(),
        text.contains(where: { !$0.isWhitespace }), text.count <= DeskLimits.characters
      else { return nil }
      return DeskText(text: text, way: .copied, app: app)
    }

    public func place(_ text: DeskText) async -> DeskText {
      guard let app = text.app, !excluded.contains(app.bundleId), !system.isSecure(), access.mayControl(app.bundleId)
      else { return text }
      let answer = await ask(app)
      if case .nothing(isSure: false) = answer { openPagesForNext(of: app) }
      guard case .selection(let selection) = answer, selection.text.hasSameSigns(as: text.text) else { return text }
      var placed = text
      // A native field also has the spaces at the ends, which Replace keeps. A page does not say its line breaks.
      if !selection.isWeb { placed.text = selection.text }
      placed.frame = selection.frame.flatMap(onScreen)
      placed.isEditable = selection.isEditable
      remember(placed, selection, isWhole: true)
      return placed
    }

    // MARK: Watch

    public func watch(onSelect: @escaping (DeskText) -> Void, onEnd: @escaping () -> Void) {
      stopWatching()
      let watcher = SelectionWatcher(read: { [weak self] in await self?.look() }, onSelect: onSelect, onEnd: onEnd)
      self.watcher = watcher
      events = DeskEvents(watcher)
      observer = SelectionObserver { [weak watcher] in watcher?.selectionChanged(isSelecting: $0) }
      cameToFront()
    }

    public func stopWatching() {
      events?.stop()
      observer?.stop()
      (events, observer, watcher) = (nil, nil, nil)
    }

    /// A selection of the person, without any question to them. Nil for every problem.
    func look() async -> (text: DeskText, key: SelectionWatcher.Key)? {
      guard let app = system.front(), app.pid != getpid(), !excluded.contains(app.bundleId), !system.isSecure(),
        access.mayControl(app.bundleId), case .selection(let selection) = await ask(app)
      else { return nil }
      let key = SelectionWatcher.Key(pid: app.pid, text: selection.text, place: selection.place)
      return (keep(selection, in: app), key)
    }

    private func cameToFront() {
      events?.hearKeys(access.control != .none)
      opening?.cancel()
      guard let app = system.front(), app.pid != getpid(), !excluded.contains(app.bundleId),
        access.mayControl(app.bundleId)
      else {
        observer?.stop()
        return
      }
      let isWatching = watcher != nil
      opening = Task {
        if await openPages(of: app, switches: isWatching, waits: true) { await observer?.observe(app.pid) }
      }
    }

    /// Without the pill nobody did it yet. The next text that the person takes from `app` can be replaced then.
    private func openPagesForNext(of app: SourceApp) {
      if watcher == nil { Task { await openPages(of: app, switches: true) } }
    }

    /// Chrome makes its pages readable when somebody asks for the role of the app, and Electron with a switch of its
    /// own. Both need up to two seconds. `AXEnhancedUserInterface` would do it too, and breaks window managers.
    ///
    /// An app comes to the front before it answers, and nothing says when it does. With `waits` Legato asks again while
    /// the app stays in front. False: it did not answer, or it is not in front any more.
    @discardableResult
    func openPages(of app: SourceApp, switches isWanted: Bool, waits: Bool = false) async -> Bool {
      let root = system.root
      let end = ContinuousClock.now + pace.start
      // After each question, because the person goes on while the app takes its time.
      let hasLeft = { [system] in waits && (Task.isCancelled || system.front()?.pid != app.pid) }
      while true {
        let isAwake = await Elsewhere.run(within: .seconds(1), late: false) {
          do throws(ElementProblem) { _ = try root(app).value("AXRole") } catch { return error != .silent }
          return true
        }
        if hasLeft() { return false }
        if isAwake { break }
        guard waits, ContinuousClock.now < end else { return false }
        await Elsewhere.pause(pace.again)
      }
      // Only to an app that answers: a busy one would take the switch late, and a second one after it.
      guard isWanted, let electron = system.electron(app), switches.begin(electron) else { return true }
      let isOn = await Elsewhere.run(within: .seconds(1), late: false) { root(app).switchOn("AXManualAccessibility") }
      if !isOn { switches.failed(electron) }
      return !hasLeft()
    }
  }

  /// Which Electron apps got `AXManualAccessibility`. The first one makes the pages readable, and each further one
  /// tells the editor in VS Code and Cursor that a screen reader is there: it then shows a message and changes its
  /// lines.
  struct ElectronSwitches {
    /// One run of an app: the system uses the number of a process again.
    struct App: Hashable, Codable {
      var pid: pid_t
      var start: Date?
    }
    private static let key = "legato.electron"
    private let store: UserDefaults?
    private var done: [App]

    /// `store` keeps them, because the other app goes on when Legato starts again.
    init(in store: UserDefaults? = nil) {
      self.store = store
      done = store?.data(forKey: Self.key).flatMap { try? JSONDecoder().decode([App].self, from: $0) } ?? []
    }

    /// False: this one has it already.
    mutating func begin(_ app: App) -> Bool {
      if done.contains(app) { return false }
      done = done.suffix(31) + [app]
      keep()
      return true
    }

    /// The app did not take it, so the next time tries again.
    mutating func failed(_ app: App) {
      done.removeAll { $0 == app }
      keep()
    }

    private func keep() {
      // Without its start nobody knows the run again.
      store?.set(try? JSONEncoder().encode(done.filter { $0.start != nil }), forKey: Self.key)
    }
  }

  extension ElectronSwitches.App {
    /// Nil for an app without Electron.
    init?(_ pid: pid_t) {
      guard let app = NSRunningApplication(processIdentifier: pid), let bundle = app.bundleURL else { return nil }
      let framework = bundle.appending(path: "Contents/Frameworks/Electron Framework.framework")
      guard FileManager.default.fileExists(atPath: framework.path) else { return nil }
      self.init(pid: pid, start: app.launchDate)
    }
  }

  extension MacSelection.System {
    @MainActor static var real: Self {
      Self(
        front: { SourceApp.inFront },
        activate: { _ = NSRunningApplication(processIdentifier: $0.pid)?.activate() },
        isSecure: { IsSecureEventInputEnabled() }, hasKeys: { NSApp?.keyWindow != nil },
        root: { AccessibleElement(app: $0.pid, patience: 0.5) },
        press: { KeyPress.command($0, to: $1.pid, way: $2) },
        screens: { (NSScreen.screens.first?.frame.height ?? 0, NSScreen.screens.map(\.frame)) },
        electron: { ElectronSwitches.App($0.pid) })
    }
  }
#endif
