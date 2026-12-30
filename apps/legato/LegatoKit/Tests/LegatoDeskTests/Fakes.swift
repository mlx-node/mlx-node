#if os(macOS)
  import AppKit
  import Synchronization

  @testable import LegatoDesk

  /// A field of an app, with a text that changes.
  final class FakeField: ForeignElement {
    enum Setting { case works, ignored, silent }
    struct State {
      var values: [String: ElementValue] = [:]
      var settable: Set<String> = []
      var problem: ElementProblem?
      var setting = Setting.works
      var text = ""
      var selection: NSRange?
      /// It says its text without the line breaks, as Chromium does.
      var isStuck = false
      var asked: [String] = []
      var writes = 0
      var switched: [String] = []
      /// While the app takes a switch.
      var onSwitch: (@Sendable () -> Void)?
    }
    let state: Mutex<State>

    init(_ make: (inout State) -> Void = { _ in }) {
      var state = State()
      make(&state)
      self.state = Mutex(state)
    }

    /// A native field with `selected` as its selection.
    static func native(_ text: String, selected: String, editable: Bool = true) -> FakeField {
      FakeField {
        $0.text = text
        $0.selection = (text as NSString).range(of: selected)
        $0.values = [
          "AXRole": .text("AXTextArea"), "AXBoundsForRange": .frame(CGRect(x: 10, y: 20, width: 50, height: 14)),
        ]
        // As a text view of AppKit that cannot be changed: its range can still be set.
        $0.settable = editable ? ["AXSelectedText", "AXSelectedTextRange", "AXValue"] : ["AXSelectedTextRange"]
      }
    }

    /// A field in a page of Chromium. It says yes to a write and does nothing.
    static func web(_ text: String, selected: String) -> FakeField {
      let field = native(text, selected: selected)
      field.state.withLock {
        $0.values["AXSelectedTextMarkerRange"] = .marker(Marker(ref: "selection" as CFString))
        $0.setting = .ignored
        $0.isStuck = true
      }
      return field
    }

    /// An app with `field` as the one that has the keys.
    static func app(_ field: FakeField) -> FakeField {
      FakeField { $0.values = ["AXFocusedUIElement": .element(field)] }
    }

    var text: String { state.withLock(\.text) }
    /// What a Copy gives.
    var selected: String {
      state.withLock { state in state.selection.map { (state.text as NSString).substring(with: $0) } ?? "" }
    }
    var asked: [String] { state.withLock(\.asked) }

    func value(_ name: String) throws(ElementProblem) -> ElementValue { try answer(name, nil) }
    func value(_ name: String, for parameter: ElementValue) throws(ElementProblem) -> ElementValue {
      try answer(name, parameter)
    }

    private func answer(_ name: String, _ parameter: ElementValue?) throws(ElementProblem) -> ElementValue {
      let result: Result<ElementValue, ElementProblem> = state.withLock { state in
        state.asked.append(name)
        if let problem = state.problem { return .failure(problem) }
        if let value = state.values[name] { return .success(value) }
        guard let selection = state.selection else { return .failure(.nothing) }
        let text = state.text as NSString
        func said(_ range: NSRange) -> Result<ElementValue, ElementProblem> {
          let part = text.substring(with: range)
          return .success(.text(state.isStuck ? part.filter { !$0.isNewline } : part))
        }
        switch (name, parameter) {
        case ("AXSelectedTextRange", _): return .success(.range(selection))
        case ("AXSelectedText", _): return said(selection)
        case ("AXStringForRange", .range(let range)?) where NSMaxRange(range) <= text.length: return said(range)
        default: return .failure(.nothing)
        }
      }
      return try result.get()
    }

    func canSet(_ name: String) throws(ElementProblem) -> Bool { state.withLock { $0.settable.contains(name) } }

    func set(_ name: String, to text: String) throws(ElementProblem) {
      let setting = state.withLock { state in
        state.writes += 1
        return state.setting
      }
      if setting == .silent { throw .silent }
      if setting == .works { type(text) }
    }

    func switchOn(_ name: String) -> Bool {
      let onSwitch = state.withLock { state in
        state.switched.append(name)
        return state.onSwitch
      }
      onSwitch?()
      return true
    }

    func isSame(as other: any ForeignElement) -> Bool { other as? FakeField === self }

    /// As the person or a paste would do it.
    func type(_ new: String) {
      state.withLock { state in
        guard let selection = state.selection else { return }
        state.text = (state.text as NSString).replacingCharacters(in: selection, with: new)
        state.selection = NSRange(location: selection.location + new.utf16.count, length: 0)
      }
    }
  }

  /// A clipboard of its own, never the one of the person.
  @MainActor
  final class FakeBoard {
    let board = NSPasteboard(name: .init("ai.mlxnode.legato.test.\(UUID().uuidString)"))
    var isCommandHeld = false
    /// Set it before ``clipboard``.
    var latePaste = Duration.milliseconds(300)
    private(set) lazy var clipboard = Clipboard(
      board,
      // The long ones are only waited for when something is wrong.
      pace: .init(
        tick: .milliseconds(5), copy: .milliseconds(120), settle: .seconds(5), lateCopy: .seconds(5),
        paste: .milliseconds(120), latePaste: latePaste, save: .seconds(5)),
      isCommandHeld: { [weak self] in self?.isCommandHeld ?? false })

    init(_ text: String? = nil) { if let text { copy(text) } }
    isolated deinit { board.releaseGlobally() }

    func copy(_ text: String) {
      board.clearContents()
      board.setString(text, forType: .string)
    }
    /// As a password manager does it.
    func copySecret() {
      board.clearContents()
      let item = NSPasteboardItem()
      item.setString("invented-secret", forType: .string)
      item.setData(Data(), forType: .concealed)
      board.writeObjects([item])
    }
    var text: String? { board.string(forType: .string) }

    /// Waits for `text`, so that no test needs a fixed time.
    func waits(for text: String) async -> Bool {
      for _ in 0..<1000 {
        if self.text == text { return true }
        try? await Task.sleep(for: .milliseconds(5))
      }
      return false
    }
  }

  let notes = SourceApp(bundleId: "com.example.notes", name: "Notes", pid: 71_001)
  let mail = SourceApp(bundleId: "com.example.mail", name: "Mail", pid: 71_002)
#endif
