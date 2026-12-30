import LegatoKeys
import Testing

@testable import LegatoKeyboardParts

struct TypingTests {
  @Test(arguments: Page.Habit.allCases) func theSpaceBarCorrectsAWord(_ app: Page.Habit) async {
    let desk = Desk("", app: app)
    desk.type("i saw teh cat")
    await desk.rest()
    #expect(desk.page.text == "I saw the cat|")
  }

  @Test(arguments: Page.Habit.allCases) func aDeleteTakesTheCorrectionBack(_ app: Page.Habit) async {
    let desk = Desk("", app: app)
    desk.type("I saw teh ")
    desk.model.delete()
    await desk.rest()
    #expect(desk.page.text == "I saw teh|")
    // The person wants it so.
    desk.type(" cat")
    await desk.rest()
    #expect(desk.page.text == "I saw teh cat|")
  }

  @Test(arguments: Page.Habit.allCases) func twoSpacesAreAPeriod(_ app: Page.Habit) async {
    let desk = Desk("", app: app)
    desk.type("I saw it  and")
    await desk.rest()
    #expect(desk.page.text == "I saw it. And|")
  }

  @Test func theRowOfWordsStaysBetweenTwoWords() {
    let desk = Desk("", app: .native)
    #expect(!desk.model.keepsWords)
    desk.type("I saw ")
    #expect(desk.model.keepsWords && desk.model.words.candidates.isEmpty)
    desk.model.disappear()
    #expect(!desk.model.keepsWords)
  }

  /// The first space asks the app for its text, and the other keys wait behind it.
  @Test(arguments: [Page.Habit.native, .web]) func theKeysStayInTheirOrder(_ app: Page.Habit) async {
    let desk = Desk("", app: app)
    desk.type("I saw teh")
    desk.pause()
    desk.type(" cat and")
    desk.model.delete()
    desk.type("d teh dog.")
    #expect(desk.model.document.snapshot.before == "I saw teh")
    await desk.rest()
    #expect(desk.page.text == "I saw the cat and the dog.|")
  }

  @Test func aKeyInAnotherFieldChangesNothingOld() async {
    let desk = Desk("", "Bern", "Bern", app: .web)
    desk.type("I saw teh")
    await desk.rest()
    desk.pause()
    desk.page.tap(1)
    desk.type(" ")
    await desk.rest()
    #expect(desk.page.texts == ["I saw teh|", "Bern |", "Bern|"])
    desk.page.tap(0)
    desk.type("teh ")
    await desk.rest()
    desk.pause()
    desk.page.tap(2)
    desk.model.delete()
    await desk.rest()
    #expect(desk.page.texts[2] == "Ber|")
  }

  // MARK: VoiceOver

  @Test func withVoiceOverOnlyTheSecondSpaceAsksTheApp() async {
    await withVoiceOver(true) {
      let desk = Desk("", app: .web)
      desk.type("I saw teh")
      desk.pause()
      desk.type(" ")
      await desk.rest()
      #expect(desk.page.text == "I saw teh |")
      #expect(desk.page.steps == 0)
      desk.pause()
      desk.type(" ")
      await desk.rest()
      #expect(desk.page.text == "I saw teh. |")
    }
  }

  // MARK: Capitals

  /// The app tells its text after Return when the first letter of the line is on its way.
  @Test(arguments: [Page.Habit.native, .web]) func aSlowAppPutsNoCapitalIntoAWord(_ app: Page.Habit) async {
    let desk = Desk("I saw it.", app: app)
    desk.page.isHeld = true
    desk.type("\n")
    await wait { desk.page.isMomentOver }
    desk.type("t")
    await wait { desk.page.isMomentOver }
    desk.page.answer()
    #expect(desk.model.document.snapshot.before == "I saw it.\n")
    desk.type("he")
    await wait { desk.page.isMomentOver }
    while !desk.page.isResting { desk.page.answer() }
    #expect(desk.page.text == "I saw it.\nThe|")
  }

  @Test func aFieldThatWantsCapitalsGetsThem() async {
    let desk = Desk("", app: .native, capitals: .all)
    desk.type("it")
    await desk.rest()
    desk.type("s")
    await desk.rest()
    #expect(desk.page.text == "ITS|")
  }

  // MARK: Tell it what to do

  /// The last word of the app's text is no part of the first one here.
  @Test(arguments: ["I saw it", "I saw it "]) func theFirstWordOfThePromptIsCorrected(_ text: String) {
    let desk = Desk("", app: .native)
    desk.type(text)
    desk.model.openPrompt()
    desk.type("mkae it shoretr ")
    #expect(desk.model.prompt?.text == "Make it shorter ")
  }

  @Test func aCorrectionInThePromptIsNotTheOneOfTheApp() async {
    let desk = Desk("The ", app: .native)
    desk.model.openPrompt()
    desk.type("teh ")
    #expect(desk.model.prompt?.text == "The ")
    desk.model.cancelPrompt()
    desk.model.delete()
    await desk.rest()
    #expect(desk.page.text == "The|")
  }
}
