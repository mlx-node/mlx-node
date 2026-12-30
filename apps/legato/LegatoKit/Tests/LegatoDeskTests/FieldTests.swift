#if os(macOS)
  import CoreGraphics
  import Foundation
  import Testing

  @testable import LegatoDesk

  struct FieldTests {
    private func selection(_ answer: FieldAnswer) -> FieldSelection? {
      if case .selection(let selection) = answer { selection } else { nil }
    }

    private func isNothing(_ answer: FieldAnswer, sure: Bool) -> Bool {
      if case .nothing(sure) = answer { true } else { false }
    }

    // MARK: Read

    @Test func aNativeFieldGivesTheTextWithItsPlace() throws {
      let field = FakeField.native("Bring a warm coat.", selected: "warm coat")
      let found = try #require(selection(FieldReader.read(in: FakeField.app(field))))
      #expect(found.text == "warm coat")
      #expect(found.place == .range(NSRange(location: 8, length: 9)))
      #expect(found.frame == CGRect(x: 10, y: 20, width: 50, height: 14))
      #expect(found.isEditable && !found.isWeb)
    }

    @Test func aFieldWithoutAPlaceCannotBeReplaced() throws {
      let field = FakeField.native("Bring a warm coat.", selected: "warm coat")
      field.state.withLock { $0.values["AXSelectedTextRange"] = .text("") }
      let found = try #require(selection(FieldReader.read(in: FakeField.app(field))))
      #expect(found.text == "warm coat" && !found.isEditable)
    }

    @Test(arguments: ["AXSelectedTextMarkerRange", "ChromeAXNodeId"]) func aFieldInAPageIsKnown(sign: String) {
      let field = FakeField.native("Bring a warm coat.", selected: "warm coat")
      field.state.withLock { $0.values[sign] = .marker(Marker(ref: "place" as CFString)) }
      #expect(selection(FieldReader.read(in: FakeField.app(field)))?.isWeb == true)
    }

    /// The focus in Claude is on the part around the text.
    @Test func aPartOfAPageWithAnEmptyFrameGivesTheOneOfItsMarkers() {
      let field = FakeField.web("Bring a warm coat.", selected: "warm coat")
      let real = CGRect(x: 40, y: 60, width: 120, height: 18)
      field.state.withLock {
        $0.values["AXBoundsForRange"] = .frame(CGRect(x: 0, y: 967, width: 0, height: 0))
        $0.values["AXBoundsForTextMarkerRange"] = .frame(real)
      }
      #expect(selection(FieldReader.read(in: FakeField.app(field)))?.frame == real)
    }

    @Test func aFieldThatKnowsOnlyItsRangeGivesTheTextToo() {
      let field = FakeField.native("Bring a warm coat.", selected: "warm coat")
      field.state.withLock { $0.values["AXSelectedText"] = .text("") }
      #expect(selection(FieldReader.read(in: FakeField.app(field)))?.text == "warm coat")
    }

    @Test func aTextToReadCannotBeReplaced() throws {
      // Its range can be set, as in a text view of AppKit.
      let field = FakeField.native("Terms of the ferry", selected: "ferry", editable: false)
      #expect(try #require(selection(FieldReader.read(in: FakeField.app(field)))).isEditable == false)
    }

    @Test func aPasswordFieldIsNotAskedForItsText() {
      let field = FakeField.native("invented", selected: "invented")
      field.state.withLock { $0.values["AXSubrole"] = .text("AXSecureTextField") }
      guard case .secure = FieldReader.read(in: FakeField.app(field)) else { return #expect(Bool(false)) }
      #expect(field.asked == ["AXSubrole"])
    }

    private func page(editable: Bool) -> FakeField {
      FakeField {
        $0.values = [
          "AXRole": .text("AXWebArea"), "AXSelectedTextMarkerRange": .marker(Marker(ref: "place" as CFString)),
          "AXStringForTextMarkerRange": .text("the upper deck"),
          "AXBoundsForTextMarkerRange": .frame(CGRect(x: 1, y: 2, width: 3, height: 4)),
        ]
        if editable { $0.settable = ["AXSelectedTextRange"] }
      }
    }

    @Test func aPageGivesItsTextThroughMarkers() throws {
      let link = FakeField { [page = page(editable: false)] in
        $0.values = ["AXRole": .text("AXLink"), "AXParent": .element(page)]
      }
      let found = try #require(selection(FieldReader.read(in: FakeField.app(link))))
      #expect(found.text == "the upper deck")
      #expect(found.place == .marker(Marker(ref: "place" as CFString)))
      #expect(found.frame?.width == 3)
      #expect(!found.isEditable)
    }

    @Test func aPageWhereAPersonTypesCanBeReplaced() {
      #expect(selection(FieldReader.read(in: FakeField.app(page(editable: true))))?.isEditable == true)
    }

    @Test func aVeryLongTextIsNotMoved() {
      let long = FakeField.native("a", selected: "a")
      long.state.withLock { $0.values["AXSelectedTextRange"] = .range(NSRange(location: 0, length: 900_000)) }
      guard case .tooLong = FieldReader.read(in: FakeField.app(long)) else { return #expect(Bool(false)) }
      #expect(!long.asked.contains("AXSelectedText"))
      let text = String(repeating: "é", count: DeskLimits.characters + 1)
      guard case .tooLong = FieldReader.read(in: FakeField.app(.native(text, selected: text))) else {
        return #expect(Bool(false))
      }
    }

    @Test func onlyAFieldThatTakesPartIsSureThatNothingIsSelected() {
      let empty = FakeField.native("Bring a coat.", selected: "")
      empty.state.withLock { $0.selection = NSRange(location: 3, length: 0) }
      #expect(isNothing(FieldReader.read(in: FakeField.app(empty)), sure: true))
      // An editor in a page that draws its own text. The keys go to an empty field.
      let hidden = FakeField.web("", selected: "")
      hidden.state.withLock { $0.selection = NSRange(location: 0, length: 0) }
      #expect(isNothing(FieldReader.read(in: FakeField.app(hidden)), sure: false))
      #expect(isNothing(FieldReader.read(in: FakeField()), sure: false))
    }

    @Test func spacesAloneAreNoSelection() {
      let field = FakeField.native("a   b", selected: "   ")
      #expect(isNothing(FieldReader.read(in: FakeField.app(field)), sure: true))
    }

    @Test func anAppThatHangsIsAskedOnce() {
      let app = FakeField { $0.problem = .silent }
      guard case .silent = FieldReader.read(in: app) else { return #expect(Bool(false)) }
      #expect(app.asked.count == 1)
      guard case .refused = FieldReader.read(in: FakeField { $0.problem = .refused }) else {
        return #expect(Bool(false))
      }
    }

    // MARK: Write

    private func write(_ new: String, over old: String, in field: FakeField) -> FieldWriter.Result {
      let whole = field.text as NSString
      return FieldWriter.write(
        new,
        over: FieldSelection(text: old, place: .range(whole.range(of: old)), isEditable: true, field: field),
        tries: 2, wait: .milliseconds(1))
    }

    @Test func aFieldGetsTheNewText() {
      let field = FakeField.native("Bring a warm coat.", selected: "warm coat")
      #expect(write("thick jacket", over: "warm coat", in: field) == .replaced)
      #expect(field.text == "Bring a thick jacket.")
    }

    @Test func aShorterStartOfTheOldTextIsNotTakenForTheNewOne() {
      let field = FakeField.native("Bring a warm coat.", selected: "warm coat")
      field.state.withLock { $0.setting = .ignored }
      #expect(write("warm", over: "warm coat", in: field) == .needsPaste)
    }

    @Test func anotherSelectionIsNeverReplaced() {
      let field = FakeField.native("Bring a warm coat.", selected: "coat")
      #expect(write("jacket", over: "warm coat", in: field) == .changed)
      #expect(field.text == "Bring a warm coat.")
    }

    @Test func theSameWordsInAnotherPlaceAreNeverReplaced() {
      let field = FakeField.native("A coat for you, a coat for me.", selected: "coat")
      let old = selection(FieldReader.read(field: field))
      field.state.withLock { $0.selection = NSRange(location: 18, length: 4) }
      #expect(field.selected == "coat")
      #expect(old.map { FieldWriter.write("jacket", over: $0) } == .changed)
      #expect(field.text == "A coat for you, a coat for me.")
    }

    @Test func aPageOnlyTakesAPaste() {
      let field = FakeField.web("Bring a warm coat.", selected: "warm coat")
      #expect(write("jacket", over: "warm coat", in: field) == .needsPaste)
      #expect(field.state.withLock(\.writes) == 0)
    }

    @Test func aPlaceIsLookedAt() throws {
      let field = FakeField.native("Bring a warm coat.", selected: "warm coat")
      let old = try #require(selection(FieldReader.read(field: field)))
      #expect(FieldWriter.look(for: "jacket", over: old) == .old)
      field.state.withLock { $0.problem = .silent }
      #expect(FieldWriter.look(for: "jacket", over: old) == .silent)
      field.state.withLock { $0.problem = nil }
      field.type("jacket")
      #expect(FieldWriter.look(for: "jacket", over: old) == .new)
    }

    @Test func aFieldThatDoesNotAnswerAfterTheWriteIsNotAskedAgain() {
      let field = FakeField.native("Bring a warm coat.", selected: "warm coat")
      field.state.withLock { $0.setting = .silent }
      #expect(write("jacket", over: "warm coat", in: field) == .unsure)
    }

    @Test func aTextToReadRefuses() {
      #expect(write("a", over: "ferry", in: .native("The ferry", selected: "ferry", editable: false)) == .refused)
    }

    @Test(arguments: [
      ("Bring a coat.\n", "Bring a jacket.", "Bring a jacket.\n"), ("  coat", "\njacket \n", "  jacket"),
      ("coat", "jacket", "jacket"), ("coat ", "", ""),
    ])
    func theSpacesAroundTheOldTextStay(old: String, answer: String, new: String) {
      #expect(FieldWriter.keepingEdges(of: old, in: answer) == new)
    }
  }
#endif
