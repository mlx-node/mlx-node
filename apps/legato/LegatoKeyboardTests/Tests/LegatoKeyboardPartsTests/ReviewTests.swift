import FakeUIKit
import LegatoKeys
import LegatoKit
import Testing

@testable import LegatoKeyboardParts

struct ReviewTests {
  /// What keeps the keyboard from a check that nobody asked for.
  enum Case: CaseIterable {
    case settingIsOff, voiceOverRuns, fieldRefuses

    func desk(_ text: String) -> Desk {
      Desk(
        text, app: .native, field: Field(refusesSpelling: self == .fieldRefuses),
        checksWhileTyping: self != .settingIsOff)
    }
  }

  private let right = "You can have it all."
  private let wrong = "I think they was late."

  @Test(arguments: Case.allCases) func anOpenReviewChecksTheNextSentence(_ how: Case) async {
    await withVoiceOver(how == .voiceOverRuns) {
      let desk = how.desk(right)
      desk.model.tapMark()
      await wait { desk.model.review?.isByModel == true }
      #expect(desk.model.review?.text == right)
      #expect(desk.model.corrections.isEmpty)
      desk.page.show(wrong)
      await wait { desk.model.review?.isByModel == true && desk.model.review?.text == wrong }
      #expect(desk.model.corrections.map(\.corrected) == ["I think they were late."])
    }
  }

  /// Nobody checks two words, so the good news of the last sentence must go.
  @Test func anOpenReviewSaysNothingOfAShortSentence() async {
    let desk = Desk(right, app: .native)
    desk.model.tapMark()
    await wait { desk.model.review?.isByModel == true }
    desk.page.show("Hi Ana.")
    #expect(desk.model.review == nil)
  }

  @Test(arguments: Case.allCases) func undoBringsTheCardBack(_ how: Case) async throws {
    try await withVoiceOver(how == .voiceOverRuns) {
      let desk = how.desk(wrong)
      desk.model.tapMark()
      await wait { !desk.model.corrections.isEmpty && desk.model.phase == .found(1) }
      desk.model.fix(try #require(desk.model.corrections.first))
      await wait { desk.model.canUndo && desk.model.corrections.isEmpty }
      #expect(desk.page.text == "I think they were late.|")
      desk.model.undo()
      await wait { !desk.model.corrections.isEmpty }
      #expect(desk.page.text == wrong + "|")
    }
  }

  @Test(arguments: Case.allCases) func withoutReviewNobodyAsks(_ how: Case) async {
    await withVoiceOver(how == .voiceOverRuns) {
      let desk = how.desk("")
      desk.type("I think they was late")
      await desk.rest()
      await desk.model.checkWait?.value
      #expect(desk.model.review == nil)
      #expect(desk.page.steps == 0)
    }
  }

  /// The device finds the spelling by itself. Without the model that is only a part, and the mark must say so.
  @Test func aSilentModelStaysVisible() async throws {
    let desk = Desk("They come tomorow. We leave tomorow.", app: .native, problem: .timeout)
    desk.model.tapMark()
    await wait { desk.model.phase == .found(2, isPart: true) }
    desk.model.skip(try #require(desk.model.corrections.first))
    #expect(desk.model.phase == .found(1, isPart: true))
    desk.page.show("We leave today.")
    desk.model.dropLostCorrections()
    #expect(desk.model.phase == .trouble)
  }

  // MARK: Fix

  /// The person changed the text between the check and the tap.
  @Test func fixFindsASentenceThatStandsThereOnce() async throws {
    let desk = Desk("They saw it and they was late. All good.", app: .native)
    desk.model.tapMark()
    await wait { desk.model.phase == .found(1) }
    desk.page.show("They saw it and they was late. All fine.")
    desk.model.fix(try #require(desk.model.corrections.first))
    await wait { desk.model.canUndo }
    #expect(desk.page.text == "They saw it and they were late. All fine.|")
  }

  @Test func fixLeavesTheOtherOneOfTwoEqualSentencesAlone() async throws {
    let desk = Desk("Then they was late. Good. Then they was late.", app: .native)
    desk.model.tapMark()
    await wait { desk.model.phase == .found(2) }
    desk.page.show("Then they was late. Fine. Then they was late.")
    desk.model.fix(try #require(desk.model.corrections.last))
    await wait { desk.model.notice != nil }
    #expect(desk.model.notice == "The text has changed")
    #expect(desk.page.text == "Then they was late. Fine. Then they was late.|")
  }

  /// The person went to the first one, and iOS shows only the sentence at the cursor.
  @Test func fixChangesNoneOfTwoEqualSentencesWhenOneIsVisible() async throws {
    let desk = Desk("Then they was late. Good. Then they was late.", app: .native)
    desk.model.tapMark()
    await wait { desk.model.phase == .found(2) }
    desk.page.show("Then they was late.")
    desk.model.fix(try #require(desk.model.corrections.last))
    await wait { desk.model.notice != nil }
    #expect(desk.model.notice == "The text has changed")
    #expect(desk.page.text == "Then they was late.|")
  }

  // MARK: Replace

  private func answered(_ text: String) async -> Desk {
    let desk = Desk(text, app: .native)
    desk.model.openActions()
    await desk.rest()
    desk.model.start(.standard(.improve))
    await wait { desk.model.run.phase == .done }
    return desk
  }

  @Test func aSecondTapOnReplaceDoesNothing() async {
    let desk = await answered(wrong)
    desk.model.replace()
    await Task.yield()
    desk.model.replace()
    await wait { desk.model.panel == .keys }
    await desk.rest()
    #expect(desk.page.text == "I think they were late.|")
    #expect(desk.model.notice == nil)
    #expect(desk.model.canUndo)
  }

  @Test func aReplaceThatFailedCanBeTappedAgain() async {
    let desk = await answered(wrong)
    desk.page.show("It is another text.")
    desk.model.replace()
    await wait { desk.model.notice != nil }
    #expect(desk.model.notice == "The text has changed. You can copy the answer.")
    desk.page.show(wrong)
    desk.model.replace()
    await wait { desk.model.panel == .keys }
    #expect(desk.page.text == "I think they were late.|")
  }
}
