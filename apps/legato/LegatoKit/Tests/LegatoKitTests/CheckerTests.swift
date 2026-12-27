import Foundation
import Testing

@testable import LegatoKit

@MainActor
struct CheckerTests {
  private let checker = Checker(spelling: FakeSpelling(["recieved": "received"]))
  private var rules = CheckRules()
  private var words = WordList()

  private func check(_ text: String, _ model: FakeModel?, _ problem: WritingProblem? = nil) async -> (
    values: [CheckResult], problem: WritingProblem?
  ) {
    var rules = rules
    rules.keep = words.keep
    return await checker.check(text, rules: rules, words: words, model: model, problem: problem).all()
  }

  @Test func theModelTakesThePlaceOfTheDevice() async throws {
    let model = FakeModel { _ in ["1 | I received ", "it and she likes it. | agreement"] }
    let (results, problem) = await check("I recieved it and she like it.", model)
    #expect(problem == nil)
    #expect(results.first?.corrections.map(\.kind) == [.spelling])
    #expect(results.first?.isComplete == false)
    let last = try #require(results.last)
    #expect(last.isComplete)
    #expect(last.corrections.map(\.kind) == [.mistake])
    #expect(last.corrections.first?.corrected == "I received it and she likes it.")
    #expect(last.corrections.first?.reason == "agreement")
  }

  @Test(arguments: [
    ("I like the new office alot.", "en", "I like the new office a lot."),
    ("Alot of people came, and noone left.", "en", "A lot of people came, and no one left."),
    ("Infact, we met everytime aswell as atleast twice.", "en", "In fact, we met every time as well as at least twice."),
    ("Thankyou, bring abit more incase they help eachother alittle.", "en",
      "Thank you, bring a bit more in case they help each other a little."),
    ("The allotment and the abitur are fine.", "en", "The allotment and the abitur are fine."),
    ("Das Wort alot ist hier kein englisches Wort.", "de", "Das Wort alto ist hier kein englisches Wort."),
  ])
  func twoWordsWrittenAsOneComeApart(_ text: String, _ language: String, _ wanted: String) {
    let list = FakeSpelling(["alot": "alto"])
    let fixes = Spelling.fixes(text, language: language, english: .any, list: list)
    #expect(Spelling.applied(fixes, to: text) == wanted)
  }

  @Test func aSentenceThatTheModelFindsRightLosesTheFixOfTheDevice() async {
    let (results, _) = await check("She recieved it well.", FakeModel { _ in ["OK"] })
    #expect(results.first?.corrections.count == 1)
    #expect(results.last?.corrections.isEmpty == true)
  }

  /// "Fix" would write the reason into the text.
  @Test func aReasonNeverBecomesAPartOfTheSentence() async {
    let model = FakeModel { _ in ["1 | Please bring apples, pears, and oranges. | Replaced separators with commas."] }
    let (results, problem) = await check("Please bring apples | pears | oranges.", model)
    #expect(problem == nil && results.last?.isComplete == true && results.last?.corrections.isEmpty == true)
  }

  /// The list of the system is slow for a text with many typos, and the person goes on meanwhile.
  @Test func theDeviceStopsBetweenTwoSentences() async {
    let list = FakeSpelling([:])
    let checker = Checker(spelling: list)
    let text = (0..<40).map { "Sentence number \($0) stands here." }.joined(separator: " ")
    let model = FakeModel { _ in ["OK"] }
    let work = checker.check(text, rules: rules, words: words, model: model, problem: nil)
    let task = Task { await work.all() }
    while list.asked == 0 { await Task.yield() }
    task.cancel()
    _ = await task.value
    #expect(list.asked < 40 && model.prompts.isEmpty)
  }

  @Test func onlyNewSentencesGoToTheModel() async throws {
    let model = FakeModel { _ in ["OK"] }
    _ = await check("The first one is here. The second one is here.", model)
    _ = await check("The first one is here. The second one is here.", model)
    #expect(model.prompts.count == 1)
    _ = await check("The first one is here. The second one is here. The third one is new.", model)
    #expect(model.prompts.count == 2)
    let user = try #require(model.prompts.last?.user)
    #expect(user.contains("[3] The third one is new."))
    #expect(user.contains("Check only sentence 3. The others are context."))
  }

  @Test func anotherModelAndOtherRulesAskAgain() async {
    let one = FakeModel("one") { _ in ["OK"] }
    let two = FakeModel("two") { _ in ["OK"] }
    _ = await check("The first one is here.", one)
    _ = await check("The first one is here.", two)
    #expect(two.prompts.count == 1)
    var other = CheckRules()
    other.rules = "No dashes."
    _ = await checker.check("The first one is here.", rules: other, words: words, model: one, problem: nil).all()
    #expect(one.prompts.count == 2)
  }

  @Test func anAnswerForContextDoesNotCount() async {
    let model = FakeModel { prompt in
      prompt.user.contains("Check only") ? ["1 | The first one was here. | x"] : ["OK"]
    }
    _ = await check("The first one is here.", model)
    let (results, _) = await check("The first one is here. The second one is here.", model)
    #expect(results.last?.corrections.isEmpty == true)
  }

  @Test func withoutAModelTheDeviceStillHelps() async {
    let (results, problem) = await check("I recieved it.", nil, .needsConsent(.claude))
    #expect(results.map(\.isComplete) == [false])
    #expect(results.first?.corrections.first?.corrected == "I received it.")
    #expect(problem == .needsConsent(.claude))
  }

  @Test func whatCameBeforeAnErrorStaysAndIsNotAskedAgain() async {
    let text = (0..<45).map { "Sentence number \($0) stand here." }.joined(separator: " ")
    let model = FakeModel { prompt in
      if prompt.user.contains("number 44 ") { throw WritingProblem.offline }
      return ["1 | Sentence number 0 stands here. | agreement\n"]
    }
    let (results, problem) = await check(text, model)
    #expect(problem == .offline)
    #expect(results.last?.corrections.map(\.corrected) == ["Sentence number 0 stands here."])
    #expect(results.last?.isComplete == false)
    #expect(model.prompts.count == 2)
    _ = await check(text, model)
    #expect(model.prompts.count == 3)
  }

  /// The corrections can come in any order, so one for the second sentence says nothing about the first one.
  @Test func anAnswerThatBreaksOffSaysNothingAboutTheOtherSentences() async throws {
    let text = "I recieved it today. She like it."
    let cut = FakeModel(end: { _ in throw WritingProblem.offline }) { _ in ["2 | She likes it. | agreement\n"] }
    let (results, problem) = await check(text, cut)
    #expect(problem == .offline)
    #expect(results.last?.corrections.map(\.kind) == [.spelling, .mistake] && results.last?.isComplete == false)
    let again = FakeModel { _ in ["OK"] }
    #expect(await check(text, again).values.last?.corrections.map(\.corrected) == ["She likes it."])
    #expect(try #require(again.prompts.first?.user).contains("Check only sentence 1."))
  }

  @Test func anEmptyAnswerIsAskedOnceMoreAndIsNoOK() async {
    let empty = FakeModel { _ in ["\n"] }
    let (results, problem) = await check("I recieved it.", empty)
    #expect(problem == .badAnswer && empty.prompts.count == 2)
    #expect(results.map(\.isComplete) == [false] && results.last?.corrections.map(\.kind) == [.spelling])
    // At 0 the second answer would be the first one again.
    let second = FakeModel { $0.temperature == 0 ? [] : ["OK"] }
    #expect(await check("I recieved it.", second).values.last?.isComplete == true)
  }

  @Test func aDismissedFixStaysAwayUntilTheSentenceChanges() async throws {
    let model = FakeModel { prompt in
      prompt.user.contains("today") ? ["1 | He goes home today. | x"] : ["1 | He goes home. | x"]
    }
    let correction = try #require(await check("He go home.", model).values.last?.corrections.first)
    checker.dismiss(correction)
    #expect(await check("He go home.", model).values.last?.corrections.isEmpty == true)
    #expect(await check("Well then. He go home.", model).values.last?.corrections.isEmpty == true)
    #expect(await check("He go home today.", model).values.last?.corrections.count == 1)
  }

  @Test func theSameSentenceTwiceIsOneQuestionAndTwoCards() async throws {
    let model = FakeModel { _ in ["1 | He goes home. | x"] }
    let result = try #require(await check("He go home. He go home.", model).values.last)
    #expect(result.corrections.count == 2)
    #expect(Set(result.corrections.map(\.id)).count == 2)
    checker.dismiss(result.corrections[1])
    #expect(await check("He go home. He go home.", model).values.last?.corrections.isEmpty == true)
  }

  @Test func theOwnWordsNeedNoModel() async throws {
    var test = self
    test.words = WordList(replacements: [WordList.Replacement(from: "omw", to: "on my way")])
    let model = FakeModel { _ in ["OK"] }
    let result = try #require(await test.check("I am omw to you.", model).values.last)
    #expect(result.corrections.map(\.kind) == [.ownWord])
    #expect(result.corrections.first?.corrected == "I am on my way to you.")
    #expect(model.prompts.first?.user.contains("on my way") == true)
  }

  @Test func aTextWithoutWordsAsksNobody() async {
    let model = FakeModel { _ in ["OK"] }
    #expect(await check("12:30 👍\nhttps://example.com/a", model).values.map(\.isComplete) == [true])
    #expect(await check("", model).values.map(\.isComplete) == [true])
    #expect(model.prompts.isEmpty)
  }

  @Test func eachLongTextIsAskedInWindows() {
    let windows = CheckWindow.windows(for: Array(0..<90), lengths: Array(repeating: 20, count: 90))
    #expect(windows.map(\.asked.count) == [40, 40, 10])
    #expect(windows[1].places.first == 38 && windows[1].places.last == 80)
    #expect(windows[1].asked.first == 3)
    let long = CheckWindow.windows(for: [0, 1, 2], lengths: [3000, 3000, 9000])
    #expect(long.map(\.asked.count) == [1, 1, 1])
  }

  @Test func whoStopsTheCheckStopsTheRequest() async {
    let (stopped, tellStopped) = AsyncStream.makeStream(of: Void.self)
    let (started, tellStarted) = AsyncStream.makeStream(of: Void.self)
    let model = FakeModel { _ in
      let (never, keep) = AsyncStream.makeStream(of: Void.self)
      tellStarted.finish()
      for await _ in never {}
      _ = keep
      tellStopped.finish()
      throw CancellationError()
    }
    let task = Task { await check("The first one is here.", model) }
    for await _ in started {}
    task.cancel()
    for await _ in stopped {}
    #expect(await task.value.values.last?.isComplete != true)
  }

  @Test func aCompanyAnswersTwoWindowsAtOnce() async {
    // Each answer waits for the other one: with one request at a time this test would never end.
    let gate = Gate(2)
    let model = FakeModel(width: 2) { _ in
      await gate.arrive()
      return ["OK"]
    }
    let text = (0..<80).map { "Sentence number \($0) stands here." }.joined(separator: " ")
    let (results, problem) = await check(text, model)
    #expect(problem == nil && results.last?.isComplete == true)
    #expect(model.prompts.count == 2)
  }
}

/// Opens when `count` tasks are there.
private actor Gate {
  private let count: Int
  private var waiting: [CheckedContinuation<Void, Never>] = []
  init(_ count: Int) { self.count = count }
  func arrive() async {
    await withCheckedContinuation { waiting.append($0); if waiting.count == count { open() } }
  }
  private func open() {
    for one in waiting { one.resume() }
    waiting = []
  }
}
