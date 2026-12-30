#if os(macOS)
  import AppKit
  import Synchronization
  import Testing

  @testable import LegatoDesk

  /// What the system would say, and the keys that Legato presses.
  @MainActor
  private final class Mac {
    let fake = FakeBoard("mine")
    var front: SourceApp? = notes
    var isSecure = false
    /// So often Legato still has the keys when it looks.
    var looksWithKeys = 0
    var pressed: [Character] = []
    var ways: [KeyPress.Way] = []
    /// What the app does with a key.
    var onPress: (Character, FakeBoard) -> Void = { _, _ in }
    var time = 100.0
    var presses: UInt32 = 0
    var isCommandDown = false
    /// Its run, for an app with Electron.
    var electron: ElectronSwitches.App?
  }

  /// One app in front, with a field that can be anything.
  @MainActor
  private struct Desk {
    let mac = Mac()
    let access: PreviewAccess
    let root: FakeField
    let selection: MacSelection
    let focus: Focus

    /// What has the keys at each question. The last one keeps them.
    final class Focus: Sendable {
      private let apps: Mutex<[FakeField]>
      init(_ app: FakeField) { apps = Mutex([app]) }
      func next() -> FakeField { apps.withLock { $0.count > 1 ? $0.removeFirst() : $0[0] } }
      func go(to fields: FakeField...) { apps.withLock { $0 = fields.map(FakeField.app) } }
    }

    init(_ field: FakeField? = nil, access: PreviewAccess = PreviewAccess(), focus time: Duration = .milliseconds(60)) {
      let root = field.map(FakeField.app) ?? FakeField()
      let focus = Focus(root)
      self.root = root
      self.focus = focus
      self.access = access
      selection = MacSelection(
        access: access,
        system: .init(
          front: { [mac] in mac.front }, activate: { [mac] in mac.front = $0 }, isSecure: { [mac] in mac.isSecure },
          hasKeys: { [mac] in
            mac.looksWithKeys -= 1
            return mac.looksWithKeys >= 0
          }, root: { _ in focus.next() },
          press: { [mac] letter, _, way in
            mac.pressed.append(letter)
            mac.ways.append(way)
            mac.onPress(letter, mac.fake)
          }, screens: { (900, [CGRect(x: 0, y: 0, width: 1440, height: 900)]) },
          copies: .init(
            now: { [mac] in mac.time }, presses: { [mac] in mac.presses },
            isCommandDown: { [mac] in mac.isCommandDown }), electron: { [mac] _ in mac.electron }),
        clipboard: mac.fake.clipboard,
        pace: .init(answer: .seconds(5), focus: time, tick: .milliseconds(5), again: .milliseconds(5)))
    }

    func problem(isAsked: Bool) async -> SelectionProblem? {
      do {
        _ = try await selection.read(isAsked: isAsked)
        return nil
      } catch { return error }
    }
  }

  @MainActor
  struct ReadTests {
    @Test func aSelectionHasItsFrameInTheCoordinatesOfAppKit() async throws {
      let text = try await Desk(.native("Bring a warm coat.", selected: "warm coat")).selection.read(isAsked: false)
      #expect(text.text == "warm coat")
      #expect(text.app == notes && text.isEditable && text.way == .selection)
      // 900 high, and the app counted 20 from the top.
      #expect(text.frame == CGRect(x: 10, y: 866, width: 50, height: 14))
    }

    @Test func aFrameThatSaysNothingIsLeftOut() async throws {
      for frame in [CGRect(x: 0, y: 900, width: 0, height: 0), CGRect(x: 9000, y: 10, width: 40, height: 10)] {
        let field = FakeField.native("Bring a warm coat.", selected: "warm coat")
        field.state.withLock { $0.values["AXBoundsForRange"] = .frame(frame) }
        #expect(try await Desk(field).selection.read(isAsked: true).frame == nil)
      }
    }

    @Test func theOrderIsExcludedThenSecureThenAllowed() async {
      let desk = Desk(.native("a b", selected: "a"), access: PreviewAccess(control: .none))
      desk.selection.excluded = [notes.bundleId]
      desk.mac.isSecure = true
      #expect(await desk.problem(isAsked: true) == .excluded(notes))
      desk.selection.excluded = []
      #expect(await desk.problem(isAsked: true) == .secure)
      desk.mac.isSecure = false
      #expect(await desk.problem(isAsked: true) == .noAccess(notes))
      // Nobody asked the app itself for anything.
      #expect(desk.root.asked.isEmpty && desk.mac.pressed.isEmpty)
    }

    @Test func onlyAShortcutMaySpeakToAnAppThatIsNotAllowedYet() async throws {
      let access = PreviewAccess(control: .someApps, allowed: [mail.bundleId])
      let desk = Desk(.native("Bring a warm coat.", selected: "warm coat"), access: access)
      #expect(await desk.problem(isAsked: false) == .noAccess(notes))
      #expect(await desk.selection.look() == nil)
      #expect(desk.root.asked.isEmpty)
      // The system asked the person, and they said yes.
      #expect(try await desk.selection.read(isAsked: true).text == "warm coat")
      desk.root.state.withLock { $0.problem = .refused }
      #expect(await desk.problem(isAsked: true) == .noAccess(notes))
    }

    @Test func theWindowsOfLegatoNeverCount() async {
      let desk = Desk(.native("a b", selected: "a"))
      desk.mac.front = SourceApp(bundleId: "ai.mlxnode.legato.mac", name: "Legato", pid: getpid())
      #expect(await desk.problem(isAsked: true) == .nothingSelected)
      #expect(await desk.selection.look() == nil)
      #expect(await desk.selection.place(DeskText(text: "a", way: .service, app: desk.mac.front)).frame == nil)
      #expect(desk.root.asked.isEmpty)
    }

    @Test func aShortcutTakesTheCopyOfAnAppThatDoesNotSayItsSelection() async throws {
      let desk = Desk(FakeField { $0.values = ["AXRole": .text("AXGroup")] })
      desk.mac.onPress = { $1.copy("warm coat") }
      #expect(await desk.problem(isAsked: false) == .nothingSelected)
      #expect(desk.mac.pressed.isEmpty)
      let text = try await desk.selection.read(isAsked: true)
      #expect(text.text == "warm coat" && text.way == .selection && text.frame == nil && !text.isEditable)
      #expect(desk.mac.pressed == ["c"])
      #expect(desk.mac.fake.text == "mine")
    }

    /// A page with two paragraphs, and what its app does with the keys.
    private func page() -> (desk: Desk, field: FakeField) {
      let field = FakeField.web("Hello.\nBring a coat.\nThe wind is strong.\n", selected: "coat.\nThe wind")
      let desk = Desk(field)
      desk.mac.onPress = { letter, board in
        if letter == "c" { board.copy(field.selected) } else { field.type(board.text ?? "") }
      }
      return (desk, field)
    }

    @Test func aShortcutTakesTheRealTextOfAPage() async throws {
      let (desk, field) = page()
      let text = try await desk.selection.read(isAsked: true)
      #expect(text.text == "coat.\nThe wind" && text.frame != nil && text.isEditable)
      #expect(desk.mac.fake.text == "mine")
      #expect(await desk.selection.replace(text, with: "jacket.\nThe storm") != .changed)
      #expect(field.text == "Hello.\nBring a jacket.\nThe storm is strong.\n")
      #expect(desk.mac.pressed == ["c", "v"] && desk.mac.fake.text == "mine")
    }

    @Test func thePillGetsTheRealTextWithTheTap() async throws {
      let (desk, field) = page()
      let shown = try #require(await desk.selection.look()).text
      #expect(shown.text == "coat.The wind" && !shown.isEditable && desk.mac.pressed.isEmpty)
      let whole = try await desk.selection.complete(shown)
      #expect(whole.id == shown.id && whole.text == "coat.\nThe wind" && whole.isEditable)
      // Nothing is missing any more.
      #expect(try await desk.selection.complete(whole).text == whole.text && desk.mac.pressed == ["c"])
      // Another text was selected before the tap.
      let old = try #require(await desk.selection.look()).text
      field.state.withLock { $0.selection = NSRange(location: 0, length: 5) }
      #expect(try await desk.selection.complete(old).text == "coat.The wind" && desk.mac.pressed == ["c"])
    }

    @Test func anotherTextThatWasSelectedMeanwhileIsNotTaken() async throws {
      let (desk, field) = page()
      let other = FakeField.web("Another page.", selected: "Another")
      // It gets the keys while the clipboard is saved.
      desk.focus.go(to: field, other)
      let text = try await desk.selection.read(isAsked: true)
      #expect(text.text == "coat.The wind" && !text.isEditable && desk.mac.pressed.isEmpty)
      #expect(desk.mac.fake.text == "mine")
    }

    @Test func aNativeTextIsWholeAtOnce() async throws {
      let desk = Desk(.native("Bring a warm coat.", selected: "warm coat"))
      let shown = try #require(await desk.selection.look()).text
      #expect(shown.isEditable)
      #expect(try await desk.selection.complete(shown).text == "warm coat" && desk.mac.pressed.isEmpty)
    }

    @Test func withoutACopyAPageCanOnlyBeRead() async throws {
      let (desk, _) = page()
      desk.mac.onPress = { _, _ in }
      let text = try await desk.selection.read(isAsked: true)
      #expect(text.text == "coat.The wind" && !text.isEditable && desk.mac.pressed == ["c"])
      #expect(await desk.selection.replace(text, with: "jacket") == .refused)
      #expect(!text.lacksClipboard)
      desk.mac.fake.copySecret()
      let read = try await desk.selection.read(isAsked: true)
      #expect(!read.isEditable && read.lacksClipboard && desk.mac.pressed == ["c"])
    }

    @Test func anOldTextKeepsItsPlaceForAWhile() async throws {
      let (desk, field) = page()
      let text = try await desk.selection.read(isAsked: true)
      let old = field.state.withLock(\.selection)
      field.state.withLock { $0.selection = NSRange(location: 0, length: 5) }
      // As many as the panel has in its last texts.
      for _ in 0..<20 { _ = try await desk.selection.read(isAsked: true) }
      field.state.withLock { $0.selection = old }
      #expect(await desk.selection.replace(text, with: "jacket") != .changed)
    }

    @Test(arguments: [true, false]) func aTextMakesThePagesOfAnElectronAppReadable(isShortcut: Bool) async throws {
      let desk = Desk(FakeField())
      desk.mac.electron = .init(pid: notes.pid, start: .now)
      desk.mac.onPress = { $1.copy("warm coat") }
      for _ in 0..<2 {
        if isShortcut {
          #expect(try await desk.selection.read(isAsked: true).text == "warm coat")
        } else {
          _ = await desk.selection.place(DeskText(text: "warm coat", way: .copied, app: notes))
        }
      }
      for _ in 0..<200 where desk.root.state.withLock(\.switched).isEmpty {
        try? await Task.sleep(for: .milliseconds(5))
      }
      // A second time would tell VS Code that a screen reader is there.
      #expect(desk.root.state.withLock(\.switched) == ["AXManualAccessibility"])
    }

    /// It comes to the front some time before it answers, and a person can stay in it from then on.
    @Test func anAppThatOnlyStartsIsAskedUntilItAnswers() async {
      let desk = Desk(FakeField())
      desk.mac.electron = .init(pid: notes.pid, start: .now)
      desk.root.state.withLock { $0.problem = .silent }
      async let isOpen = desk.selection.openPages(of: notes, switches: true, waits: true)
      for _ in 0..<1000 where desk.root.asked.count < 3 { try? await Task.sleep(for: .milliseconds(5)) }
      // A switch that comes late would be a second one.
      #expect(desk.root.state.withLock(\.switched).isEmpty)
      desk.root.state.withLock { $0.problem = nil }
      #expect(await isOpen)
      #expect(desk.root.state.withLock(\.switched) == ["AXManualAccessibility"])
    }

    @Test func anAppThatIsNotInFrontAnyMoreIsLeftAlone() async {
      let desk = Desk(FakeField())
      desk.root.state.withLock { $0.problem = .silent }
      async let isOpen = desk.selection.openPages(of: notes, switches: true, waits: true)
      for _ in 0..<1000 where desk.root.asked.isEmpty { try? await Task.sleep(for: .milliseconds(5)) }
      desk.mac.front = mail
      #expect(await !isOpen)
    }

    /// An app can need a second to take the switch, and the person goes on meanwhile.
    @Test func anAppThatLeavesDuringTheSwitchIsLeftAlone() async {
      let desk = Desk(FakeField())
      let mac = desk.mac
      mac.electron = .init(pid: notes.pid, start: .now)
      desk.root.state.withLock { state in
        state.onSwitch = { DispatchQueue.main.sync { MainActor.assumeIsolated { mac.front = mail } } }
      }
      #expect(await !desk.selection.openPages(of: notes, switches: true, waits: true))
      #expect(desk.root.state.withLock(\.switched) == ["AXManualAccessibility"])
    }

    @Test func aSecretOnTheClipboardIsTheReason() async {
      let desk = Desk()
      desk.mac.fake.copySecret()
      #expect(await desk.problem(isAsked: true) == .clipboardNotSaved)
      #expect(desk.mac.pressed.isEmpty)
    }

    @Test func aFieldThatIsSureNeedsNoCopy() async {
      let field = FakeField.native("Bring a coat.", selected: "")
      field.state.withLock { $0.selection = NSRange(location: 3, length: 0) }
      let desk = Desk(field)
      #expect(await desk.problem(isAsked: true) == .nothingSelected)
      #expect(desk.mac.pressed.isEmpty)
    }

    /// VS Code copies the line of the caret when nothing is selected. It can have a key or a password in it.
    @Test(arguments: [true, false]) func theLineOfTheCaretIsNoSelection(isOnlyLine: Bool) async throws {
      let desk = Desk(FakeField { $0.values = ["AXRole": .text("AXGroup")] })
      desk.mac.onPress = { _, board in
        // As Chromium packs it: the length of each word, and then the word.
        let said = ["vscode-editor-data", #"{"version":1,"isFromEmptySelection":\#(isOnlyLine),"mode":"swift"}"#]
        let packed = said.reduce(into: Data()) { data, word in
          withUnsafeBytes(of: UInt32(word.utf16.count).littleEndian) { data.append(contentsOf: $0) }
          for unit in word.utf16 { withUnsafeBytes(of: unit.littleEndian) { data.append(contentsOf: $0) } }
        }
        board.copy("let code = 0000\n")
        board.board.setData(packed, forType: .init("org.chromium.web-custom-data"))
      }
      if isOnlyLine {
        #expect(await desk.problem(isAsked: true) == .nothingSelected)
      } else {
        #expect(try await desk.selection.read(isAsked: true).text == "let code = 0000\n")
      }
      #expect(desk.mac.pressed == ["c"] && desk.mac.fake.text == "mine")
    }

    @Test func anAppThatHangsAndCopiesNothingGivesNoAnswer() async throws {
      let desk = Desk()
      desk.root.state.withLock { $0.problem = .silent }
      #expect(await desk.problem(isAsked: false) == .noAnswer(notes))
      #expect(await desk.problem(isAsked: true) == .noAnswer(notes))
      #expect(desk.mac.pressed == ["c"])
      // The panel says that a copy helps.
      desk.selection.copies?.last = .init(app: notes, count: desk.mac.fake.board.changeCount, at: .now)
      #expect(try await desk.selection.read(isAsked: true).way == .copied)
    }

    @Test func theCopyKeyNeverGetsToAPanelOfLegato() async {
      let desk = Desk()
      desk.mac.looksWithKeys = .max
      #expect(await desk.problem(isAsked: true) == .nothingSelected)
      #expect(desk.mac.pressed.isEmpty)
    }

    @Test func aCopyThatIsTooLongIsNotTaken() async {
      let desk = Desk()
      desk.mac.onPress = { $1.copy(String(repeating: "a", count: DeskLimits.characters + 1)) }
      #expect(await desk.problem(isAsked: true) == .tooLong)
      #expect(desk.mac.fake.text == "mine")
    }

    @Test func withAListOfAppsTheKeyGoesToTheAppOnly() async {
      for (control, way) in [(ControlAccess.someApps, KeyPress.Way.toApp), (.allApps, .everywhere)] {
        let desk = Desk(access: PreviewAccess(control: control, allowed: [notes.bundleId]))
        _ = await desk.problem(isAsked: true)
        #expect(desk.mac.ways == [way])
      }
    }

    @Test func withoutAPermissionTheLastCopyOfThatAppCounts() async throws {
      let desk = Desk(access: PreviewAccess(control: .none))
      func copied(in app: SourceApp, ago seconds: Double) {
        desk.selection.copies?.last = .init(
          app: app, count: desk.mac.fake.board.changeCount, at: .now.addingTimeInterval(-seconds))
      }
      copied(in: notes, ago: 5)
      let text = try await desk.selection.read(isAsked: true)
      #expect(text.text == "mine" && text.way == .copied && !text.isEditable)
      #expect(await desk.problem(isAsked: false) == .noAccess(notes))
      copied(in: mail, ago: 5)
      #expect(await desk.problem(isAsked: true) == .noAccess(notes))
      copied(in: notes, ago: 500)
      #expect(await desk.problem(isAsked: true) == .noAccess(notes))
      copied(in: notes, ago: 5)
      desk.mac.fake.copy("from somewhere else")
      #expect(await desk.problem(isAsked: true) == .noAccess(notes))
    }

    @Test func aCopiedTextFindsItsPlace() async {
      let desk = Desk(.native("Bring a warm coat.\n", selected: "warm coat.\n"))
      let placed = await desk.selection.place(DeskText(text: "warm coat.", way: .copied, app: notes))
      #expect(placed.frame != nil && placed.isEditable && placed.way == .copied)
      let other = DeskText(text: "another text", way: .service, app: notes)
      #expect(await desk.selection.place(other).frame == nil)
      desk.access.control = .none
      #expect(await desk.selection.place(DeskText(text: "warm coat.", way: .copied, app: notes)).frame == nil)
    }

    @Test func aCopiedTextOfAPageKeepsItsLines() async {
      let (desk, _) = page()
      let placed = await desk.selection.place(DeskText(text: "coat.\nThe wind", way: .copied, app: notes))
      #expect(placed.text == "coat.\nThe wind" && placed.frame != nil && placed.isEditable)
      #expect(await desk.selection.replace(placed, with: "jacket") != .changed)
      #expect(desk.mac.pressed == ["v"])
    }

    @Test func aCopiedListOfAPageFindsItsPlace() async {
      let list = "• one ticket\n• two gloves"
      let desk = Desk(.web(list, selected: list))
      let placed = await desk.selection.place(DeskText(text: "one ticket\ntwo gloves", way: .copied, app: notes))
      #expect(placed.text == "one ticket\ntwo gloves" && placed.isEditable)
    }
  }

  @MainActor
  struct CopyTwiceTests {
    private let desk = Desk(access: PreviewAccess(control: .none))

    /// The person presses `⌘C`, and Legato saw it.
    private func copy(_ text: String, after seconds: Double) async {
      desk.mac.time += seconds
      desk.mac.presses += 1
      desk.mac.fake.copy(text)
      for _ in 0..<100 where desk.selection.copies?.last?.count != desk.mac.fake.board.changeCount {
        try? await Task.sleep(for: .milliseconds(20))
      }
    }

    private func texts(expected: Int, _ work: () async -> Void) async -> [DeskText] {
      var texts: [DeskText] = []
      desk.selection.onDoubleCopy { texts.append($0) }
      desk.mac.isCommandDown = true
      desk.selection.copies?.commandDown()
      try? await Task.sleep(for: .milliseconds(40))
      await work()
      for _ in 0..<(expected > 0 ? 200 : 5) where texts.isEmpty { try? await Task.sleep(for: .milliseconds(20)) }
      desk.selection.copies?.stop()
      return texts
    }

    @Test func theCopiedTextComes() async {
      let texts = await texts(expected: 1) {
        await copy("warm coat", after: 1)
        await copy("warm coat", after: 0.2)
      }
      #expect(texts.map(\.text) == ["warm coat"])
      #expect(texts.first?.way == .copied && texts.first?.app == notes)
    }

    @Test func theWatchEndsWithoutTheEventOfTheKey() async {
      desk.mac.isCommandDown = true
      desk.selection.copies?.commandDown()
      desk.mac.time += 5
      try? await Task.sleep(for: .milliseconds(80))
      #expect(desk.selection.copies?.looking != nil)
      // The panel has the keys, so nobody hears that Command is up.
      desk.mac.isCommandDown = false
      desk.mac.time += 5
      for _ in 0..<100 where desk.selection.copies?.looking != nil { try? await Task.sleep(for: .milliseconds(20)) }
      #expect(desk.selection.copies?.looking == nil)
      desk.selection.copies?.stop()
    }

    enum Reason { case excluded, keysOfLegato, secure }

    @Test(arguments: [Reason.excluded, .keysOfLegato, .secure]) func someCopiesDoNotCount(reason: Reason) async {
      switch reason {
      case .excluded: desk.selection.excluded = [notes.bundleId]
      case .keysOfLegato: desk.mac.looksWithKeys = .max
      case .secure: desk.mac.isSecure = true
      }
      let texts = await texts(expected: 0) {
        for seconds in [1, 0.2] {
          desk.mac.time += seconds
          desk.mac.presses += 1
          desk.mac.fake.copy("warm coat")
          try? await Task.sleep(for: .milliseconds(80))
        }
      }
      #expect(texts.isEmpty && desk.selection.copies?.last == nil)
    }

    @Test func theCopyThatLegatoMakesDoesNotCount() async {
      desk.access.control = .allApps
      desk.mac.onPress = { $1.copy("warm coat") }
      let texts = await texts(expected: 0) {
        for _ in 0..<2 {
          desk.mac.time += 0.2
          desk.mac.presses += 1
          _ = await desk.problem(isAsked: true)
          // Takes longer than one look.
          _ = await desk.mac.fake.clipboard.paste("jacket", look: { .unknown }) {}
        }
      }
      #expect(texts.isEmpty && desk.selection.copies?.last == nil)
    }
  }

  struct ElectronTests {
    @Test func eachRunOfAnAppIsSwitchedOnce() {
      var switches = ElectronSwitches()
      let app = ElectronSwitches.App(pid: 71_003, start: Date(timeIntervalSince1970: 1))
      func begin(_ app: ElectronSwitches.App) -> Bool { switches.begin(app) }
      #expect(begin(app))
      #expect(!begin(app))
      // The number of the process is used again.
      #expect(begin(.init(pid: 71_003, start: Date(timeIntervalSince1970: 2))))
      switches.failed(app)
      #expect(begin(app))
    }

    /// A real one with a name of its own leaves a file in the folder of the person.
    private final class Store: UserDefaults {
      private var kept: [String: Any] = [:]
      override func data(forKey key: String) -> Data? { kept[key] as? Data }
      override func set(_ value: Any?, forKey key: String) { kept[key] = value }
    }

    @Test func theNextStartOfLegatoKnowsThem() {
      let store = Store()
      let app = ElectronSwitches.App(pid: 71_003, start: Date(timeIntervalSince1970: 1.23))
      let isFirst = { (app: ElectronSwitches.App) in
        var switches = ElectronSwitches(in: store)
        return switches.begin(app)
      }
      #expect(isFirst(app))
      #expect(!isFirst(app))
      // It cannot be told from another one with the same number.
      let unknown = ElectronSwitches.App(pid: 71_003)
      #expect(isFirst(unknown) && isFirst(unknown))
    }
  }

  @MainActor
  struct ReplaceTests {
    @Test func aFieldThatCanBeSetNeedsNoClipboard() async throws {
      let field = FakeField.native("Bring a warm coat.", selected: "warm coat")
      let desk = Desk(field)
      let old = try await desk.selection.read(isAsked: false)
      // The person is in another app, and the field still has its selection.
      desk.mac.front = mail
      #expect(await desk.selection.replace(old, with: "jacket") == .replaced)
      #expect(field.text == "Bring a jacket.")
      #expect(desk.mac.pressed.isEmpty && desk.mac.front == mail)
    }

    /// An editor that says its selection and lets nobody set it, as a web page does.
    private func editor() -> FakeField {
      let field = FakeField.native("Bring a warm coat.", selected: "warm coat")
      field.state.withLock { $0.settable = ["AXValue"] }
      return field
    }

    @Test func elseItIsPastedAndLookedAt() async throws {
      let field = editor()
      let desk = Desk(field)
      desk.mac.onPress = { field.type($1.text ?? "") }
      let old = try await desk.selection.read(isAsked: false)
      #expect(await desk.selection.replace(old, with: "jacket") == .replaced)
      #expect(field.text == "Bring a jacket.")
      #expect(desk.mac.pressed == ["v"])
      #expect(desk.mac.fake.text == "mine")
    }

    @Test func aFieldThatTakesNoWriteIsWrittenToOnce() async throws {
      let field = FakeField.native("Bring a warm coat.", selected: "warm coat")
      field.state.withLock { $0.setting = .ignored }
      let desk = Desk(field)
      desk.mac.onPress = { field.type($1.text ?? "") }
      let old = try await desk.selection.read(isAsked: false)
      #expect(await desk.selection.replace(old, with: "jacket") == .replaced)
      #expect(field.text == "Bring a jacket.")
      #expect(field.state.withLock(\.writes) == 1 && desk.mac.pressed == ["v"])
    }

    @Test func aPasteThatCannotBeSeenIsNotRepeated() async throws {
      let desk = Desk(editor())
      let old = try await desk.selection.read(isAsked: false)
      #expect(await desk.selection.replace(old, with: "jacket") == .pasted)
      #expect(desk.mac.pressed == ["v"])
      #expect(desk.mac.fake.text == "mine")
    }

    @Test func anotherSelectionIsLeftAlone() async throws {
      let field = editor()
      let desk = Desk(field)
      let old = try await desk.selection.read(isAsked: false)
      field.state.withLock { $0.selection = NSRange(location: 0, length: 5) }
      #expect(await desk.selection.replace(old, with: "jacket") == .changed)
      #expect(desk.mac.pressed.isEmpty)
      #expect(field.text == "Bring a warm coat.")
    }

    @Test func whatCannotBeChangedIsRefused() async {
      let desk = Desk(editor())
      let picture = DeskText(text: "warm coat", way: .picture)
      #expect(await desk.selection.replace(picture, with: "jacket") == .refused)
      let old = DeskText(text: "warm coat", way: .selection, app: notes, isEditable: true)
      desk.mac.isSecure = true
      #expect(await desk.selection.replace(old, with: "jacket") == .refused)
      desk.mac.isSecure = false
      desk.selection.excluded = [notes.bundleId]
      #expect(await desk.selection.replace(old, with: "jacket") == .refused)
      #expect(desk.mac.pressed.isEmpty)
    }

    @Test func aPasteWaitsUntilThePanelGaveUpTheKeys() async throws {
      let desk = Desk(editor())
      let old = try await desk.selection.read(isAsked: false)
      desk.mac.looksWithKeys = .max
      #expect(await desk.selection.replace(old, with: "jacket") == .changed)
      #expect(desk.mac.pressed.isEmpty)
      desk.mac.looksWithKeys = 1
      #expect(await desk.selection.replace(old, with: "jacket") == .pasted)
    }

    @Test func aBigClipboardIsNotLostForAPaste() async throws {
      let desk = Desk(editor())
      let old = try await desk.selection.read(isAsked: false)
      desk.mac.fake.board.declareTypes([.init("com.example.promise")], owner: nil)
      #expect(await desk.selection.replace(old, with: "jacket") == .clipboardNotSaved)
      #expect(desk.mac.pressed.isEmpty)
    }

    @Test func theSameWordsInAnotherPlaceAreLeftAlone() async throws {
      let field = FakeField.native("A coat for you, a coat for me.", selected: "coat")
      let desk = Desk(field)
      let old = try await desk.selection.read(isAsked: false)
      field.state.withLock { $0.selection = NSRange(location: 18, length: 4) }
      #expect(field.selected == "coat")
      #expect(await desk.selection.replace(old, with: "jacket") == .changed)
      #expect(field.text == "A coat for you, a coat for me.")
      // The first place again.
      field.state.withLock { $0.selection = NSRange(location: 2, length: 4) }
      #expect(await desk.selection.replace(old, with: "jacket") == .replaced)
      #expect(field.text == "A jacket for you, a coat for me.")
    }

    @Test func aFieldThatGotTheKeysDuringTheWaitIsLeftAlone() async throws {
      let field = editor()
      let desk = Desk(field)
      let old = try await desk.selection.read(isAsked: false)
      // The same words in the same place, in another field. It gets the keys while the clipboard is saved.
      desk.focus.go(to: field, editor())
      #expect(await desk.selection.replace(old, with: "jacket") == .changed)
      #expect(desk.mac.pressed.isEmpty && desk.mac.fake.text == "mine")
    }

    @Test func aFieldCanNeedAMomentToHaveTheKeysAgain() async throws {
      let field = editor()
      let desk = Desk(field, focus: .seconds(5))
      let old = try await desk.selection.read(isAsked: false)
      // The page around it has the keys for a moment, with the same words.
      desk.focus.go(to: editor(), editor(), field)
      #expect(await desk.selection.replace(old, with: "jacket") == .pasted)
      #expect(desk.mac.pressed == ["v"])
    }
  }
#endif
