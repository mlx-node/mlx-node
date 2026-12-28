#if os(macOS)
  import AppKit
  import Carbon
  import Testing

  @testable import LegatoDesk

  struct DoubleCopyTests {
    /// Each step: the time, how often the clipboard changed until then, and how many keys were pressed.
    private func copies(_ steps: [(Double, Int, UInt32)]) -> Int {
      var rule = DoubleCopyRule(count: 10, presses: 100)
      return steps.count { rule.look(at: $0.0, count: 10 + $0.1, presses: 100 + $0.2) == .double }
    }

    @Test func twoCopiesAreADouble() { #expect(copies([(0, 0, 1), (0.03, 1, 1), (0.2, 1, 2), (0.24, 2, 2)]) == 1) }

    @Test func oneCopyThatCountsTwiceIsNot() { #expect(copies([(0.03, 1, 1), (0.06, 2, 1), (0.3, 2, 1)]) == 0) }

    @Test func aToolThatWritesTheCopyAgainIsNot() { #expect(copies([(0.03, 1, 1), (0.25, 2, 1)]) == 0) }

    @Test func aSlowSecondCopyIsNot() { #expect(copies([(0.03, 1, 1), (0.7, 2, 2)]) == 0) }

    @Test func aSlowAppCopiesAfterBothKeys() {
      #expect(copies([(0, 0, 1), (0.18, 0, 2), (0.21, 1, 2), (0.39, 2, 2)]) == 1)
    }

    @Test func theThirdOneDoesNotStartItAgain() {
      #expect(copies([(0.03, 1, 1), (0.2, 2, 2), (0.4, 3, 3)]) == 1)
    }
  }

  struct GestureTests {
    @Test func aDragAWordAndAShiftClickCanSelect() {
      var gesture = PointerGesture()
      func press(from: Double, to: Double, clicks: Int = 1, isShift: Bool = false) -> Bool {
        gesture.down(at: CGPoint(x: from, y: 0), isShift: isShift)
        return gesture.up(at: CGPoint(x: to, y: 0), clicks: clicks)
      }
      #expect(press(from: 0, to: 40))
      #expect(press(from: 0, to: 1, clicks: 2))
      #expect(press(from: 0, to: 0, isShift: true))
      #expect(!press(from: 0, to: 2))
      // It began in a window of Legato.
      let isFromElsewhere = gesture.up(at: CGPoint(x: 90, y: 0), clicks: 2)
      #expect(!isFromElsewhere)
    }

    @Test func whatAKeyMeans() {
      #expect(KeyMeaning(key: kVK_RightArrow, letter: nil, modifiers: [.shift, .option]) == .selects)
      #expect(KeyMeaning(key: 0, letter: "a", modifiers: .command) == .selects)
      #expect(KeyMeaning(key: 0, letter: "c", modifiers: .command) == .copies)
      #expect(KeyMeaning(key: 0, letter: "a", modifiers: .shift) == .types)
      #expect(KeyMeaning(key: kVK_RightArrow, letter: nil, modifiers: []) == .types)
      #expect(KeyMeaning(key: 0, letter: "v", modifiers: .command) == .types)
    }

    @Test func aRussianKeyboardHasTheLettersWithCommand() throws {
      for (letter, own, key, meaning) in [
        ("a", "ф", kVK_ANSI_A, KeyMeaning.selects), ("c", "с", kVK_ANSI_C, .copies), ("v", "м", kVK_ANSI_V, .types),
      ] {
        let event = try #require(
          NSEvent.keyEvent(
            with: .keyDown, location: .zero, modifierFlags: .command, timestamp: 0, windowNumber: 0, context: nil,
            characters: letter, charactersIgnoringModifiers: own, isARepeat: false, keyCode: UInt16(key)))
        #expect(KeyMeaning(event) == meaning)
      }
    }
  }

  @MainActor
  struct SelectionWatcherTests {
    @MainActor
    private final class Desk {
      var selected: String?
      var reads = 0
      var log: [String] = []
      private(set) lazy var watcher = SelectionWatcher(
        pace: .init(pointer: .milliseconds(2), keyboard: .milliseconds(5)),
        read: { [weak self] in self?.read() }, onSelect: { [weak self] in self?.log.append($0.text) },
        onEnd: { [weak self] in self?.log.append("end") })

      private func read() -> (text: DeskText, key: SelectionWatcher.Key)? {
        reads += 1
        guard let selected else { return nil }
        let place = FieldSelection.Place.range(NSRange(location: 0, length: selected.count))
        return (DeskText(text: selected, way: .selection), .init(pid: 1, text: selected, place: place))
      }

      func click(_ clicks: Int = 1, to: Double = 0) async {
        watcher.pointerDown(at: .zero, isShift: false)
        watcher.pointerUp(at: CGPoint(x: to, y: 0), clicks: clicks)
        await rest()
      }
      func rest() async { await watcher.looking?.value }
    }
    private let desk = Desk()

    @Test func aDragShowsItAndTheNextPressEndsIt() async {
      desk.selected = "warm coat"
      await desk.click(to: 50)
      #expect(desk.log == ["warm coat"])
      desk.watcher.pointerDown(at: .zero, isShift: false)
      #expect(desk.log == ["warm coat", "end"])
    }

    @Test func theSameSelectionComesOnce() async {
      desk.selected = "warm coat"
      await desk.click(to: 50)
      // A window that is moved, for example.
      await desk.click(to: 90)
      #expect(desk.log == ["warm coat", "end"])
    }

    @Test func theSameWordsSelectedAgainAreNew() async {
      desk.selected = "coat"
      await desk.click(2)
      desk.selected = nil
      await desk.click()
      desk.selected = "coat"
      await desk.click(2)
      #expect(desk.log == ["coat", "end", "coat"])
    }

    @Test func aFastDoubleClickOnTheSameWordsIsNew() async {
      desk.selected = "coat"
      await desk.click(2)
      desk.watcher.scrolled(by: 12)
      // The second click comes before the look after the first one.
      for clicks in 1...2 {
        desk.watcher.pointerDown(at: .zero, isShift: false)
        desk.watcher.pointerUp(at: .zero, clicks: clicks)
      }
      await desk.rest()
      #expect(desk.log == ["coat", "end", "coat"])
    }

    /// The app says in between that its selection changed.
    @Test func aDragOverTheSameWordsIsNew() async {
      desk.selected = "warm coat"
      await desk.click(to: 50)
      desk.watcher.key(.types)
      desk.watcher.pointerDown(at: .zero, isShift: false)
      desk.watcher.selectionChanged(isSelecting: false)
      desk.watcher.pointerUp(at: CGPoint(x: 50, y: 0), clicks: 1)
      await desk.rest()
      #expect(desk.log == ["warm coat", "end", "warm coat"])
    }

    @Test func theSameWordsSelectedAgainWithTheKeysAreNew() async {
      desk.selected = "warm coat"
      desk.watcher.key(.selects)
      await desk.rest()
      // An arrow takes the selection away.
      desk.watcher.key(.types)
      desk.watcher.selectionChanged(isSelecting: false)
      desk.watcher.selectionChanged(isSelecting: true)
      await desk.rest()
      #expect(desk.log == ["warm coat", "end", "warm coat"])
    }

    @Test func aPlainClickAsksNobody() async {
      await desk.click()
      #expect(desk.reads == 0)
    }

    @Test func keysSelectOnceWhenTheyRest() async {
      desk.selected = "warm coat"
      for _ in 0..<4 { desk.watcher.key(.selects) }
      await desk.rest()
      #expect(desk.log == ["warm coat"])
      #expect(desk.reads == 1)
      desk.watcher.key(.copies)
      #expect(desk.log.count == 1)
      desk.watcher.key(.types)
      #expect(desk.log == ["warm coat", "end"])
    }

    @Test func aSelectionThatIsGoneBeforeTheAnswerDoesNotShow() async {
      desk.selected = "warm coat"
      desk.watcher.pointerDown(at: .zero, isShift: false)
      desk.watcher.pointerUp(at: CGPoint(x: 50, y: 0), clicks: 1)
      desk.watcher.appChanged()
      await desk.rest()
      #expect(desk.log.isEmpty)
    }

    @Test func aScrollEndsItAndRestingFingersDoNot() async {
      desk.selected = "warm coat"
      await desk.click(to: 50)
      desk.watcher.scrolled(by: 0)
      #expect(desk.log.count == 1)
      desk.watcher.scrolled(by: 12)
      desk.watcher.scrolled(by: 12)
      #expect(desk.log == ["warm coat", "end"])
    }

    @Test func aWordOfTheAppEndsItOnlyWhenTheSelectionIsAnotherOne() async {
      desk.selected = "warm coat"
      await desk.click(to: 50)
      desk.watcher.selectionChanged(isSelecting: false)
      await desk.rest()
      #expect(desk.log == ["warm coat"])
      desk.selected = nil
      desk.watcher.selectionChanged(isSelecting: false)
      await desk.rest()
      #expect(desk.log == ["warm coat", "end"])
    }
  }
#endif
