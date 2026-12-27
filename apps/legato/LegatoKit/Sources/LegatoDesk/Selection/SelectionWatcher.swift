#if os(macOS)
  import AppKit
  import Carbon

  /// Whether a press of the mouse can have selected a text.
  struct PointerGesture {
    /// Less is a hand that shakes.
    static let distance = 4.0
    private var start: (point: CGPoint, isShift: Bool)?

    mutating func down(at point: CGPoint, isShift: Bool) { start = (point, isShift) }

    mutating func up(at point: CGPoint, clicks: Int) -> Bool {
      guard let start else { return false }
      self.start = nil
      return clicks >= 2 || start.isShift || hypot(point.x - start.point.x, point.y - start.point.y) >= Self.distance
    }

    var isDown: Bool { start != nil }
  }

  /// What a key does with the selection.
  enum KeyMeaning: Equatable {
    case selects, copies, types

    init(_ event: NSEvent) {
      // What the key gives while Command is down: a Russian or Greek layout has its Latin letters only then.
      self.init(key: Int(event.keyCode), letter: event.characters?.lowercased(), modifiers: event.modifierFlags)
    }

    init(key: Int, letter: String?, modifiers: NSEvent.ModifierFlags) {
      let arrows = [
        kVK_LeftArrow, kVK_RightArrow, kVK_UpArrow, kVK_DownArrow, kVK_Home, kVK_End, kVK_PageUp, kVK_PageDown,
      ]
      let held = modifiers.intersection([.command, .option, .control, .shift])
      if held.contains(.shift), arrows.contains(key) {
        self = .selects
      } else if held == .command, letter == "a" {
        self = .selects
      } else if held == .command, letter == "c" {
        self = .copies
      } else {
        self = .types
      }
    }
  }

  /// Decides when a new selection is there and when the pill has no reason to stay.
  @MainActor
  final class SelectionWatcher {
    /// The same selection has the same key, also after a scroll.
    struct Key: Hashable, Sendable {
      var pid: pid_t
      var text: String
      var place: FieldSelection.Place
    }

    struct Pace {
      /// An app needs a moment after the mouse to know its selection.
      var pointer = Duration.milliseconds(80)
      /// With the keyboard a selection grows step by step.
      var keyboard = Duration.milliseconds(350)
    }

    private let pace: Pace
    private let read: () async -> (text: DeskText, key: Key)?
    private let onSelect: (DeskText) -> Void
    private let onEnd: () -> Void
    private var gesture = PointerGesture()
    private var known: Key?
    private var isShown = false
    /// Counts what the person does. An answer to an older question is thrown away.
    private var turn = 0
    private(set) var looking: Task<Void, Never>?

    init(
      pace: Pace = Pace(), read: @escaping () async -> (text: DeskText, key: Key)?,
      onSelect: @escaping (DeskText) -> Void, onEnd: @escaping () -> Void
    ) {
      self.pace = pace
      self.read = read
      self.onSelect = onSelect
      self.onEnd = onEnd
    }

    func pointerDown(at point: CGPoint, isShift: Bool) {
      gesture.down(at: point, isShift: isShift)
      end()
    }

    func pointerUp(at point: CGPoint, clicks: Int) {
      if gesture.up(at: point, clicks: clicks) {
        // Two clicks always select anew. The look after the first one can come too late to say so.
        if clicks >= 2 { known = nil }
        look(after: pace.pointer) { $0.found($1) }
      } else if known != nil {
        // A click mostly takes the selection away. The same words can then be selected again, and that is a new one.
        look(after: pace.pointer) { if $1?.key != $0.known { $0.known = nil } }
      }
    }

    func key(_ meaning: KeyMeaning) {
      switch meaning {
      case .copies: return
      case .types: end()
      case .selects:
        end()
        look(after: pace.keyboard) { $0.found($1) }
      }
    }

    func scrolled(by distance: Double) {
      // Fingers that only rest on the trackpad also send events.
      if distance >= 1 { hide() }
    }

    func otherButton() { end() }
    func appChanged() { end() }

    /// The app says that its selection is another one. `isSelecting`: the keys that select are down.
    func selectionChanged(isSelecting: Bool) {
      if isSelecting, !gesture.isDown {
        key(.selects)
      } else if isShown {
        look(after: pace.pointer) { if $1?.key != $0.known { $0.hide() } }
      } else {
        // The same words can then be selected again, and that is a new one.
        known = nil
      }
    }

    private func found(_ selection: (text: DeskText, key: Key)?) {
      guard let selection else {
        known = nil
        return
      }
      guard selection.key != known else { return }
      known = selection.key
      isShown = true
      onSelect(selection.text)
    }

    private func look(
      after wait: Duration, _ use: @escaping (SelectionWatcher, (text: DeskText, key: Key)?) -> Void
    ) {
      turn += 1
      let mine = turn
      looking = Task { [weak self] in
        try? await Task.sleep(for: wait)
        guard let self, turn == mine else { return }
        let selection = await read()
        if turn == mine { use(self, selection) }
      }
    }

    private func end() {
      turn += 1
      hide()
    }

    private func hide() {
      guard isShown else { return }
      isShown = false
      onEnd()
    }
  }
#endif
