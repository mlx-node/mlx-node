import FakeUIKit
import LegatoKeys
import Testing

@testable import LegatoKeyboardParts

/// A tap on a word of the bar.
struct PickTests {
  /// `isProven`: the app told its text once more before the person left the field.
  @Test(arguments: [false, true], [false, true])
  func aPickInAnotherFieldChangesNothing(_ isProven: Bool, _ hasVoice: Bool) async throws {
    try await withVoiceOver(hasVoice) {
      let desk = Desk("", "Bern", app: .web)
      desk.type("see it and yuo")
      let word = try await desk.word("you")
      if isProven { #expect(await desk.model.prove(isAsked: true)) }
      desk.pause()
      desk.page.tap(1)
      desk.model.pick(word)
      await desk.rest()
      #expect(desk.page.texts == ["See it and yuo|", "Bern|"])
      #expect(desk.model.words.candidates.isEmpty)
    }
  }

  /// The other field ends with the same word.
  @Test func aPickInAFieldWithTheSameLastWordChangesNothing() async throws {
    let desk = Desk("", "The label says yuo", app: .web)
    desk.type("see it and yuo")
    let word = try await desk.word("you")
    desk.pause()
    desk.page.tap(1)
    desk.model.pick(word)
    await desk.rest()
    #expect(desk.page.texts == ["See it and yuo|", "The label says yuo|"])
  }

  /// An empty field tells nothing, so the letters that both words have must come, too.
  @Test func aPickInAnEmptyFieldWritesTheWholeWord() async throws {
    let desk = Desk("", "", app: .web)
    desk.type("yuo")
    let word = try await desk.word("You")
    desk.pause()
    desk.page.tap(1)
    desk.model.pick(word)
    await desk.rest()
    #expect(desk.page.texts == ["Yuo|", "You |"])
  }

  @Test(arguments: [(false, "See it and you |"), (true, "S|ee it and yuo")])
  func aPickAfterSelectAllKeepsTheText(_ leavesAtTheStart: Bool, _ result: String) async throws {
    let desk = Desk("", app: .web)
    desk.page.leavesAtTheStart = leavesAtTheStart
    desk.type("see it and yuo")
    let word = try await desk.word("you")
    await desk.rest()
    desk.pause()
    desk.page.selectAll()
    desk.model.pick(word)
    await desk.rest()
    #expect(desk.page.text == result)
  }

  /// The period asks the app first. When it is typed, the word has ended.
  @Test func aPickBehindAWaitingKeyIsLate() async throws {
    let desk = Desk("", app: .web)
    desk.type("yuo")
    let word = try await desk.word("You")
    desk.pause()
    desk.type(".")
    desk.model.pick(word)
    await desk.rest()
    #expect(desk.page.text == "You.|")
  }

  @Test func twoTapsOnAWordWriteItOnce() async throws {
    let desk = Desk("", app: .web)
    desk.type("yuo")
    let word = try await desk.word("You")
    desk.pause()
    for _ in 0..<2 { desk.model.pick(word) }
    await desk.rest()
    #expect(desk.page.text == "You |")
  }

  @Test func theFieldAfterAPickStartsWithACapital() async throws {
    let desk = Desk("", "All good. ", app: .web)
    desk.type("see yuo")
    let word = try await desk.word("you")
    desk.pause()
    desk.page.tap(1)
    desk.model.pick(word)
    await desk.rest()
    desk.type("it")
    await desk.rest()
    #expect(desk.page.text == "All good. It|")
  }

  // MARK: The space behind the word

  enum Case: CaseIterable {
    case quick, afterAPause, withVoiceOver, inASilentApp
    var app: Page.Habit { self == .inASilentApp ? .silent : .web }
  }

  @Test(arguments: Case.allCases, [" and", ".", ",", "?"])
  func theKeyBehindAPickedWordFindsItsSpace(_ how: Case, _ keys: String) async throws {
    try await withVoiceOver(how == .withVoiceOver) {
      let desk = Desk("", app: how.app)
      desk.type("see you tom")
      let word = try await desk.word("tomorrow")
      if how != .quick { desk.pause() }
      desk.model.pick(word)
      await desk.rest()
      #expect(desk.page.text == "See you tomorrow |")
      if how != .quick { desk.pause() }
      desk.type(keys)
      await desk.rest()
      #expect(desk.page.text == "See you tomorrow\(keys)|")
    }
  }

  /// The space behind the picked word is not in the field where the person types now.
  @Test(
    arguments: [("Hello", " and you", "Hello and you|"), ("Hello", ".", "Hello.|"), ("Hello ", ".", "Hello .|")],
    [false, true])
  func theFirstKeyInAnotherFieldIsTyped(
    _ keys: (field: String, typed: String, result: String), _ hasVoice: Bool
  ) async throws {
    try await withVoiceOver(hasVoice) {
      let desk = Desk("", keys.field, app: .web)
      desk.type("tom")
      desk.model.pick(try await desk.word("Tomorrow"))
      await desk.rest()
      desk.pause()
      desk.page.tap(1)
      desk.type(keys.typed)
      await desk.rest()
      #expect(desk.page.texts == ["Tomorrow |", keys.result])
    }
  }
}
