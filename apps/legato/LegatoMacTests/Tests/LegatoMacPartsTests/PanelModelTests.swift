import AppKit
import LegatoDesk
import LegatoKit
import Testing

@testable import LegatoMacParts

struct PanelModelTests {
  private let store = SettingsStore(file: nil)
  private let engine = PreviewWritingEngine(pace: .zero)
  private let pictures = PreviewPictureText()

  init() {
    store.settings.provider = .portato
    store.settings.translateTo = "de"
    store.settings.translateBack = "en"
  }

  private func model() -> PanelModel {
    let model = PanelModel(store: store, engine: engine, pictures: pictures, voice: PreviewVoice())
    model.copies = { _ in }
    model.retryPause = .milliseconds(20)
    return model
  }

  private func text(_ text: String, isEditable: Bool = true) -> PanelStart {
    .text(DeskText(text: text, way: .selection, app: .preview, isEditable: isEditable), nil)
  }

  private func wait(_ condition: () -> Bool, at place: SourceLocation = #_sourceLocation) async {
    for _ in 0..<400 where !condition() { try? await Task.sleep(for: .milliseconds(5)) }
    #expect(condition(), sourceLocation: place)
  }

  @Test func selectionGetsTheFirstActionAndCanBeReplaced() async {
    let model = model()
    model.open(text("Bring a warm coat for the upper deck."))
    #expect(model.choice?.id == "translate")
    #expect(model.replacement == nil)
    await wait { model.replacement != nil }
    var sent: (DeskText, String)?
    model.onReplace = { sent = ($0, $1) }
    model.replace()
    #expect(sent?.0.text == "Bring a warm coat for the upper deck.")
    #expect(sent?.1 == model.copyable)
  }

  @Test func noteAndFixedTextHaveNoReplace() async {
    let model = model()
    model.open(text("The wind is brisk today."))
    model.pick(.action(.standard(.explain)))
    await wait { model.copyable != nil }
    #expect(!model.hasPlace)
    model.open(text("The wind is brisk today.", isEditable: false))
    await wait { model.copyable != nil }
    #expect(!model.hasPlace)
  }

  @Test func onlyAnAnswerThatCouldReplaceTheTextSaysWhyItCannot() {
    let model = model()
    var read = DeskText(text: "The wind is brisk today.", way: .selection, app: .preview)
    model.open(.text(read, nil))
    #expect(!model.lacksClipboard)
    read.lacksClipboard = true
    model.open(.text(read, nil))
    #expect(model.lacksClipboard && !model.hasPlace)
    model.pick(.action(.standard(.explain)))
    #expect(!model.lacksClipboard)
  }

  @Test func answerOfAnOlderTextIsNotReplaced() async {
    let model = model()
    model.open(text("They was here."))
    await wait { model.replacement != nil }
    model.text = "They was there."
    #expect(model.replacement == nil)
    #expect(model.copyable == nil)
  }

  @Test func anotherActionComesBackWithItsAnswer() async throws {
    let model = model()
    model.open(text("I have went home."))
    await wait { model.copyable != nil }
    let first = try #require(model.work?.answers)
    model.pick(.check)
    await wait { model.work?.answers?.check?.isComplete == true }
    #expect(model.replacement == "I went home.")
    model.pick(model.choices[0])
    #expect(model.work?.answers === first)
    model.again()
    await wait { model.copyable != nil }
    #expect(model.work?.answers === first)
  }

  // MARK: Languages

  @Test func languagesOfOneText() async {
    let model = model()
    model.open(text("Der Wind auf dem oberen Deck ist heute sehr stark."))
    #expect(model.detected == "de")
    #expect(model.target == "en")
    model.pickTo("ja")
    #expect(model.work?.question.to == "ja")
    #expect(store.settings.mac.recentLanguages == ["ja"])
    model.pickFrom("ja")
    #expect(model.from == "ja")
    #expect(model.target == "de")
    model.open(text("Bring a warm coat for the upper deck."))
    #expect(model.from == nil)
    #expect(model.target == "de")
  }

  @Test func pinnedPanelKeepsTheLanguageUnlessTheTextIsInIt() {
    let model = model()
    model.open(text("Bring a warm coat for the upper deck."))
    model.pickTo("fr")
    model.open(text("The wind is strong, so close the door."), keeps: true)
    #expect(model.target == "fr")
    model.open(text("Le vent est très fort sur le pont supérieur."), keeps: true)
    #expect(model.target == "de")
  }

  /// The person did not pick English, so another text goes its own way.
  @Test func theAutomaticLanguageOfALastTextIsNoPick() async throws {
    let model = model()
    model.open(text("Der Wind auf dem oberen Deck ist heute sehr stark."))
    await wait { model.copyable != nil }
    let work = try #require(model.work)
    model.show(work)
    #expect(model.target == "en" && model.copyable != nil)
    model.text = "Bring a warm coat for the upper deck."
    #expect(model.target == "de")
    model.show(work)
    model.pickTo("ja")
    model.show(work)
    model.text = "Bring a warm coat for the upper deck."
    #expect(model.target == "ja")
  }

  @Test func swapPutsTheAnswerIntoThePlaceOfTheText() async {
    let model = model()
    model.open(text("Bring a warm coat for the upper deck."))
    model.pickTo("zh-Hans")
    await wait { model.copyable != nil }
    let answer = model.copyable
    model.swap()
    #expect(model.text == answer)
    #expect(model.from == "zh-Hans")
    #expect(model.target == "en")
    // Replace still means the selection in the app.
    #expect(model.work?.origin.text == "Bring a warm coat for the upper deck.")
  }

  // MARK: Compare

  @Test func comparedModelsAnswerBesideTheFirst() async {
    let claude = EnginePick(provider: .claude, model: "claude-sonnet-5-6")
    store.settings.mac.comparesWith = [EnginePick(provider: .portato, model: "other"), claude]
    let model = model()
    #expect(model.compared == [claude])
    model.open(text("Bring a warm coat for the upper deck."))
    #expect(model.work?.answers?.others.isEmpty == true)
    model.toggleCompare()
    #expect(model.work?.answers?.others.map(\.pick) == [claude])
    await wait { model.work?.answers?.others.first?.run.phase == .done }
  }

  /// The button is for the text that is there. A later one, perhaps a private one, must not go to more models.
  @Test func compareIsForOneText() {
    store.settings.mac.comparesWith = [EnginePick(provider: .claude)]
    let model = model()
    model.open(text("Bring a warm coat for the upper deck."))
    model.toggleCompare()
    #expect(model.compares)
    #expect(!store.settings.mac.compares)
    model.open(text("The wind is strong, so close the door."), keeps: true)
    #expect(!model.compares)
    #expect(model.work?.answers?.others.isEmpty == true)
    model.toggleCompare()
    model.text = "The wind is strong, so close the blue door."
    model.start()
    #expect(!model.compares)

    store.settings.mac.compares = true
    model.open(text("The boat is late."), keeps: true)
    #expect(model.work?.answers?.others.count == 1)
    model.toggleCompare()
    #expect(!model.compares)
    #expect(store.settings.mac.compares)
  }

  /// It cost the person money, and only the first model failed.
  @Test func aGoodComparedAnswerIsNotAskedForAgain() async {
    store.settings.mac.comparesWith = [EnginePick(provider: .claude)]
    store.settings.mac.compares = true
    let engine = FakeEngine()
    engine.answer = { $0 == nil ? .breaks("", .hostAway(name: "Studio Mac")) : .text("Good") }
    let model = PanelModel(store: store, engine: engine, pictures: pictures, voice: PreviewVoice())
    model.open(text("Bring a coat."))
    await wait { model.recent.count == 1 && model.work?.problem != nil }
    engine.asked = []
    engine.answer = { _ in .text("Fine") }
    model.show(model.recent[0])
    await wait { model.copyable == "Fine" }
    #expect(engine.asked == ["main: Bring a coat."])
    #expect(model.work?.answers?.others.map(\.run.answer) == ["Good"])
    // The start button asks all of them.
    model.start(isNew: true)
    await wait { model.work?.answers?.others.map(\.run.answer) == ["Fine"] }
  }

  @Test func oneComputerGivesOneComparedAnswer() {
    store.settings.provider = .claude
    let computer = EnginePick(provider: .portato)
    store.settings.mac.comparesWith = [computer, EnginePick(provider: .portato, model: "other")]
    let engine = LiveWritingEngine(settings: store, keys: .memory([.claude: "sk-ant-test"]), vault: .init(
      defaults: UserDefaults(suiteName: "legato.panel.test") ?? .standard, keychainService: "legato.panel.test",
      isReadOnly: true))
    let model = PanelModel(store: store, engine: engine, pictures: pictures, voice: PreviewVoice())
    #expect(model.compared == [computer])
  }

  // MARK: Problems

  @Test func engineThatStartsIsAskedAgain() async throws {
    engine.problem = .engineStarting(name: "this Mac")
    let model = model()
    model.open(text("The wind is brisk today."))
    await wait { model.work?.answers?.main.isStarting == true }
    engine.problem = nil
    await wait { model.copyable != nil && model.work?.answers?.main.isStarting == false }
  }

  @Test func aCheckAlsoComesByItselfWhenTheEngineIsReady() async {
    engine.problem = .engineStarting(name: "this Mac")
    let model = model()
    model.open(.text(DeskText(text: "I have went home.", way: .copied), ActionChoice.checkId))
    await wait { model.work?.answers?.main.isStarting == true }
    engine.problem = nil
    await wait { model.copyable == "I went home." && model.recent.count == 1 }
    #expect(model.work?.answers?.main.isStarting == false)
  }

  enum End: CaseIterable { case text, model, stop, close }

  /// The same rules as for an answer.
  @Test(arguments: End.allCases) func aCheckThatWaitsForTheEngineIsNotAskedAfter(_ end: End) async throws {
    let engine = FakeEngine()
    engine.answer = { _ in .breaks("", .engineStarting(name: "this Mac")) }
    let model = PanelModel(store: store, engine: engine, pictures: pictures, voice: PreviewVoice())
    model.retryPause = .milliseconds(20)
    model.open(.text(DeskText(text: "Bring a coat.", way: .copied), ActionChoice.checkId))
    let (answer, check) = (try #require(model.work?.answers?.main), try #require(model.work?.answers?.check))
    await wait { answer.isStarting && engine.asked.count > 1 }
    // Right after the end of a try, before the panel saw it.
    for _ in 0..<1000 where check.isWorking { await Task.yield() }
    switch end {
    case .text: model.text = "Bring a hat."
    case .model: engine.provider = .claude
    case .stop: model.stop()
    case .close: model.close()
    }
    // One can be on its way.
    try await Task.sleep(for: .milliseconds(60))
    engine.asked = []
    try await Task.sleep(for: .milliseconds(80))
    #expect(engine.asked.isEmpty)
    #expect(answer.isStarting == (end == .text) && answer.isStopped == (end == .stop))
  }

  /// Its engine says only after the answer which model it loaded. A later model did not give this answer.
  @Test func answerGetsTheNameOfItsModelAndKeepsIt() async {
    let engine = FakeEngine()
    let model = PanelModel(store: store, engine: engine, pictures: pictures, voice: PreviewVoice())
    model.open(text("Bring a warm coat."))
    await wait { model.copyable != nil }
    #expect(model.work?.answers?.main.source?.model == nil)
    engine.name = "Qwen4-35B-A3B"
    await wait { model.work?.answers?.main.source?.model == "Qwen4-35B-A3B" }
    engine.name = "Muse-Glimmer-1.5-30B"
    try? await Task.sleep(for: .milliseconds(20))
    #expect(model.work?.answers?.main.source?.model == "Qwen4-35B-A3B")
  }

  /// A company checks with another model than the one that answers.
  @Test func theCheckNamesItsOwnModel() {
    let engine = FakeEngine()
    engine.provider = .claude
    engine.name = "Large"
    let model = PanelModel(store: store, engine: engine, pictures: pictures, voice: PreviewVoice())
    model.open(.text(DeskText(text: "They was here.", way: .copied), ActionChoice.checkId))
    #expect(model.work?.answers?.main.source?.words == "Small, Anthropic")
  }

  /// The first model has its answer, so nothing else would ask the other one again.
  @Test func engineThatStartedMeanwhileAnswersFromTheLastTexts() async {
    store.settings.provider = .claude
    store.settings.mac.comparesWith = [EnginePick(provider: .portato)]
    store.settings.mac.compares = true
    let engine = FakeEngine()
    engine.provider = .claude
    engine.answer = { $0 == nil ? .text("Fine") : .breaks("", .engineStarting(name: "Studio Mac")) }
    let model = PanelModel(store: store, engine: engine, pictures: pictures, voice: PreviewVoice())
    model.retryPause = .milliseconds(20)
    model.open(text("Bring a coat."))
    await wait { model.recent.count == 1 && model.work?.answers?.others.first?.isStarting == true }
    model.close()
    try? await Task.sleep(for: .milliseconds(60))
    engine.asked = []
    engine.answer = { _ in .text("Fine") }
    model.show(model.recent[0])
    await wait { model.work?.answers?.others.first?.run.phase == .done }
    #expect(engine.asked == ["portato/: Bring a coat."])
  }

  /// The computer starts. Meanwhile the person takes a line out of the text, or picks a company.
  @Test func anEngineThatStartsGetsNoOldTextAndNoOtherModelGetsIt() async throws {
    let engine = FakeEngine()
    engine.answer = { _ in .breaks("", .engineStarting(name: "this Mac")) }
    let model = PanelModel(store: store, engine: engine, pictures: pictures, voice: PreviewVoice())
    model.retryPause = .milliseconds(20)
    model.open(text("Bring a coat. The code is 0000."))
    await wait { model.work?.answers?.main.isStarting == true }
    model.text = "Bring a coat."
    engine.asked = []
    engine.answer = { _ in .text("Fine") }
    try await Task.sleep(for: .milliseconds(120))
    #expect(engine.asked.isEmpty)
    model.text = "Bring a coat. The code is 0000."
    engine.provider = .claude
    await wait { model.work?.answers?.main.isStarting == false }
    #expect(engine.asked.isEmpty && model.work?.problem == .engineStarting(name: "this Mac"))
  }

  @Test func stopAlsoEndsTheWaitForAnEngine() async throws {
    let engine = FakeEngine()
    engine.answer = { _ in .breaks("", .engineStarting(name: "this Mac")) }
    let model = PanelModel(store: store, engine: engine, pictures: pictures, voice: PreviewVoice())
    model.retryPause = .milliseconds(20)
    model.open(text("Bring a coat."))
    await wait { model.work?.answers?.main.isStarting == true }
    model.stop()
    engine.asked = []
    try await Task.sleep(for: .milliseconds(80))
    #expect(engine.asked.isEmpty && model.work?.answers?.main.isStarting == false)
    let answer = try #require(model.work?.answers?.main)
    #expect(model.change(since: answer) == .stopped)
    model.again()
    await wait { model.change(since: answer) == nil }
  }

  /// The icon under one answer. Between two tries there is no run to stop.
  @Test func stopOfOneAnswerEndsItsWaitAndNoOtherAnswer() async throws {
    store.settings.mac.comparesWith = [EnginePick(provider: .claude)]
    store.settings.mac.compares = true
    let engine = FakeEngine()
    engine.answer = { $0 == nil ? .breaks("", .engineStarting(name: "this Mac")) : .waits }
    let model = PanelModel(store: store, engine: engine, pictures: pictures, voice: PreviewVoice())
    model.retryPause = .milliseconds(20)
    model.open(text("Bring a coat."))
    let answer = try #require(model.work?.answers?.main)
    await wait { answer.isStarting && !answer.run.isWorking }
    answer.stop()
    engine.asked = []
    try await Task.sleep(for: .milliseconds(80))
    #expect(engine.asked.isEmpty && model.change(since: answer) == .stopped)
    #expect(model.work?.answers?.others.first?.run.isWorking == true)
  }

  /// "Open Portato" takes a while, and then the answer comes by itself.
  @Test func onlyTheSameTextForTheSameModelComesByItself() async throws {
    let engine = FakeEngine()
    engine.answer = { _ in .breaks("", .hostAway(name: "Portato")) }
    let model = PanelModel(store: store, engine: engine, pictures: pictures, voice: PreviewVoice())
    model.open(text("Bring a coat."))
    await wait { model.work?.problem != nil }
    let answer = try #require(model.work?.answers?.main)
    #expect(model.change(since: answer) == nil)
    model.text = "Bring a warm coat."
    #expect(model.change(since: answer) == .text)
    model.text = "Bring a coat."
    engine.provider = .claude
    #expect(model.change(since: answer) == .model)
  }

  @Test func aModelThatLeftTheComparisonIsNotAskedAgain() async throws {
    store.settings.provider = .claude
    store.settings.mac.comparesWith = [EnginePick(provider: .portato)]
    store.settings.mac.compares = true
    let engine = FakeEngine()
    engine.provider = .claude
    engine.answer = { $0 == nil ? .text("Fine") : .breaks("", .engineStarting(name: "Studio Mac")) }
    let model = PanelModel(store: store, engine: engine, pictures: pictures, voice: PreviewVoice())
    model.retryPause = .milliseconds(60)
    model.open(text("Bring a coat."))
    await wait { model.work?.answers?.others.first?.isStarting == true }
    store.settings.mac.comparesWith = []
    engine.asked = []
    await wait { model.work?.answers?.others.first?.isStarting == false }
    #expect(engine.asked.isEmpty)
  }

  @Test func anUnsentTextWaitsForTheStart() async throws {
    let engine = FakeEngine()
    let model = PanelModel(store: store, engine: engine, pictures: pictures, voice: PreviewVoice())
    model.open(.empty())
    model.text = "A half"
    model.open(.unsent(DeskText(text: "Gate 7", way: .picture)))
    try await Task.sleep(for: .milliseconds(30))
    #expect(model.text == "Gate 7" && model.isTextOpen && engine.asked.isEmpty)
    // A click outside loses neither this text nor the one that the person typed before.
    model.text = "Gate 17"
    model.close()
    model.close()
    model.open(.empty())
    #expect(model.text == "A half" && model.recent.map(\.text) == ["Gate 17"] && engine.asked.isEmpty)
    // A look at it sends nothing, and it is in the list again when the panel closes without a start.
    for _ in 0..<2 {
      #expect(model.recent.map(\.isUnsent) == [true])
      model.show(model.recent[0])
      #expect(model.text == "Gate 17" && model.isTextOpen)
      try await Task.sleep(for: .milliseconds(30))
      model.close()
    }
    #expect(engine.asked.isEmpty)
    model.show(model.recent[0])
    model.start()
    // The answer can be copied a moment before its text is in the list.
    await wait { engine.asked == ["main: Gate 17"] && model.recent.map(\.isUnsent) == [false] }
  }

  /// The person changed the text of another app, and then selected something else.
  @Test func aChangedTextThatWasNotStartedIsInTheLastTexts() async throws {
    let engine = FakeEngine()
    let model = PanelModel(store: store, engine: engine, pictures: pictures, voice: PreviewVoice())
    model.open(.text(DeskText(text: "Bring a coat.", way: .selection, app: .preview, isEditable: true), "explain"))
    await wait { model.recent.count == 1 }
    model.text = "Bring a warm coat."
    model.open(text("Close the door."))
    await wait { model.recent.map(\.text) == ["Close the door.", "Bring a warm coat.", "Bring a coat."] }
    engine.asked = []
    model.show(model.recent[1])
    try await Task.sleep(for: .milliseconds(30))
    #expect(model.text == "Bring a warm coat." && model.choice?.id == "explain" && engine.asked.isEmpty)
    model.start()
    await wait { model.copyable != nil }
    // Its place in the app is still known.
    #expect(engine.asked == ["main: Bring a warm coat."] && model.work?.origin.text == "Bring a coat.")
  }

  /// The person took something out of the text, and goes to the settings for a model.
  @Test func aChangedTextComesBeforeTheOlderOneWithoutAnAnswer() async {
    engine.problem = .notSetUp
    let model = model()
    model.open(text("Bring a coat. The code is 0000."))
    await wait { model.work?.problem == .notSetUp }
    model.text = "Bring a coat."
    model.close()
    model.open(.empty())
    #expect(model.recent.map(\.text) == ["Bring a coat.", "Bring a coat. The code is 0000."])
  }

  @Test func closedPanelAsksNoMore() async throws {
    engine.problem = .engineStarting(name: "this Mac")
    let model = model()
    model.open(text("The wind is brisk today."))
    await wait { model.work?.answers?.main.isStarting == true }
    model.close()
    engine.problem = nil
    try await Task.sleep(for: .milliseconds(120))
    #expect(model.copyable == nil)
  }

  @Test func textWithoutAModelIsThereAfterTheSettings() async {
    engine.problem = .notSetUp
    let model = model()
    model.open(text("The wind is brisk today."))
    await wait { model.work?.problem == .notSetUp }
    model.close()
    engine.problem = nil
    #expect(model.recent.map(\.text) == ["The wind is brisk today."])
    model.show(model.recent[0])
    await wait { model.replacement != nil }
    #expect(model.recent.count == 1)
  }

  /// The person takes something out of the text while the panel asks for the permission.
  @Test func allowSendsTheTextThatIsThereNow() async {
    let engine = FakeEngine()
    engine.answer = { _ in .breaks("", .needsConsent(.claude)) }
    store.settings.mac.comparesWith = [EnginePick(provider: .gemini)]
    let model = PanelModel(store: store, engine: engine, pictures: pictures, voice: PreviewVoice())
    model.open(.empty())
    model.text = "The code of the door is 0000. Bring a coat."
    model.start()
    await wait { model.work?.problem == .needsConsent(.claude) }
    engine.asked = []
    engine.answer = { _ in .text("Fine") }
    model.text = "Bring a coat."
    model.toggleCompare()
    #expect(engine.asked.isEmpty)
    if let answer = model.work?.answers?.main { model.again(answer) }
    await wait { model.copyable != nil }
    #expect(engine.asked == ["main: Bring a coat."])
  }

  /// The same, while the natural voice waits for the permission. An answer is read as it stands there.
  @Test func allowReadsTheTextThatIsThereNow() async {
    let voice = FakeVoice()
    let model = PanelModel(store: store, engine: engine, pictures: pictures, voice: voice)
    model.open(.empty())
    model.text = "The code of the door is 0000. Bring a coat."
    model.speakText()
    model.text = "Bring a coat."
    model.speakAgain()
    model.speakWithMac()
    #expect(voice.spoken.suffix(2) == ["Bring a coat.", "Bring a coat."])
    model.start()
    await wait { model.copyable != nil }
    if let answer = model.work?.answers?.main { model.speak(answer) }
    let answer = voice.spoken.last
    model.text = "Bring a hat."
    model.speakAgain()
    #expect(voice.spoken.last == answer)
  }

  @Test func onePermissionIsForAllModelsOfTheCompany() async {
    let engine = FakeEngine()
    let (large, other) = (EnginePick(provider: .claude, model: "Large"), EnginePick(provider: .gemini))
    engine.answer = { .breaks("", .needsConsent($0 == other ? .gemini : .claude)) }
    store.settings.mac.comparesWith = [large, other]
    store.settings.mac.compares = true
    let model = PanelModel(store: store, engine: engine, pictures: pictures, voice: PreviewVoice())
    model.open(text("Bring a coat."))
    await wait { model.work?.answers?.others.last?.run.problem != nil && model.work?.problem != nil }
    engine.asked = []
    engine.answer = { _ in .text("Fine") }
    if let answer = model.work?.answers?.main { model.again(answer) }
    await wait { model.work?.answers?.others.first?.run.phase == .done && model.copyable != nil }
    #expect(engine.asked.sorted() == ["claude/Large: Bring a coat.", "main: Bring a coat."])
    #expect(model.work?.answers?.others.last?.run.problem == .needsConsent(.gemini))
  }

  /// Nobody sees the half of it.
  @Test func answerThatBrokeOffIsNotCopied() async {
    let engine = FakeEngine()
    engine.answer = { _ in .breaks("Half of a", .offline) }
    let model = PanelModel(store: store, engine: engine, pictures: pictures, voice: PreviewVoice())
    model.open(text("Bring a coat."))
    await wait { model.work?.problem == .offline }
    #expect(model.copyable == nil)
    #expect(model.work?.shownAnswer.isEmpty == true)
  }

  @Test func tooLongTextIsNotSent() {
    let model = model()
    model.open(.empty())
    model.text = String(repeating: "a", count: DeskLimits.characters + 1)
    #expect(model.isTooLong)
    model.start()
    #expect(model.work == nil)
    // A dropped one says so, because the line with the count is only in the open field.
    model.take(.text(model.text))
    #expect(model.notice == .selection(.tooLong))
  }

  /// A pinned panel took another text while the app was busy with the paste.
  @Test func outcomeOfReplaceStaysWithItsText() async throws {
    let model = model()
    var sent: DeskText?
    model.onReplace = { text, _ in sent = text }
    model.open(text("Bring a coat."))
    await wait { model.replacement != nil }
    model.replace()
    let old = try #require(sent)
    model.replaced(old, .pasted)
    #expect(model.outcome == .pasted)
    model.open(text("Close the door."), keeps: true)
    model.replaced(old, .changed)
    #expect(model.outcome == nil)
  }

  // MARK: Memory

  @Test func recentHasTheLastTwentyTextsOnce() async {
    let model = model()
    for number in 0..<22 {
      model.open(text("The boat number \(number) is late."))
      await wait { model.copyable != nil }
      model.again()
      await wait { model.copyable != nil && model.recent.first?.text == model.text }
    }
    #expect(model.recent.count == 20)
    #expect(model.recent.first?.text == "The boat number 21 is late.")
    model.show(model.recent[3])
    #expect(model.text == "The boat number 18 is late.")
    #expect(model.copyable != nil)
  }

  @Test func typedTextComesBackUntilItWasStarted() async {
    let model = model()
    model.open(.empty())
    model.text = "Half a thought"
    model.close()
    model.open(text("The wind is brisk today."))
    model.open(.empty())
    #expect(model.text == "Half a thought")
    model.start()
    model.open(.empty())
    #expect(model.text.isEmpty)
  }

  @Test func typedTextWithoutAnAnswerIsInTheLastTexts() async {
    let engine = FakeEngine()
    let model = PanelModel(store: store, engine: engine, pictures: pictures, voice: PreviewVoice())
    engine.answer = { _ in .waits }
    model.open(.empty())
    model.text = "Bring a coat."
    model.start()
    model.close()
    engine.answer = { _ in .breaks("", .offline) }
    model.open(.empty())
    model.text = "Close the door."
    model.start()
    await wait { model.work?.problem == .offline }
    model.close()
    // The app still has this one.
    model.open(text("The wind is strong."))
    model.close()
    #expect(model.recent.map(\.text) == ["Close the door.", "Bring a coat."])
  }

  /// The translation is there, and Explain was stopped by the close of the panel.
  @Test func lastTextAsksAgainForAnAnswerThatNeverCame() async {
    let engine = FakeEngine()
    let model = PanelModel(store: store, engine: engine, pictures: pictures, voice: PreviewVoice())
    model.open(text("Bring a coat."))
    await wait { model.recent.count == 1 }
    engine.answer = { _ in .waits }
    model.pick(.action(.standard(.explain)))
    model.close()
    engine.answer = { _ in .text("Fine") }
    model.show(model.recent[0])
    await wait { model.copyable == "Fine" }
    #expect(model.choice?.id == "explain")
  }

  /// The text without corrections would look like a text without mistakes.
  @Test func aStoppedCheckIsNoAnswer() async {
    let model = PanelModel(
      store: store, engine: PreviewWritingEngine(pace: .seconds(60)), pictures: pictures, voice: PreviewVoice())
    model.open(.empty())
    model.text = "They was here."
    model.pick(.check)
    model.close()
    #expect(model.recent.map(\.text) == ["They was here."])
    #expect(model.recent.first?.shownAnswer.isEmpty == true)
  }

  @Test func noticeKeepsTheTypedText() {
    let model = model()
    model.open(.empty())
    model.text = "Half a thought"
    model.close()
    model.open(.notice(.selection(.secure)))
    model.close()
    model.open(.empty())
    #expect(model.text == "Half a thought")
    // The panel closes while it reads a picture.
    model.take(.file(URL(filePath: "/nowhere/sign.png")))
    model.close()
    model.open(.empty())
    #expect(model.text == "Half a thought")
  }

  // MARK: Pictures and files

  private func board(_ name: String) -> NSPasteboard {
    let board = NSPasteboard(name: NSPasteboard.Name("legato.panel.\(name)"))
    board.clearContents()
    return board
  }

  @Test func pictureIsReadOnThisMacAndItsLineBreaksAreNotTrusted() async {
    let model = model()
    let board = board("picture")
    defer { board.releaseGlobally() }
    let picture = NSImage(size: CGSize(width: 4, height: 4), flipped: false) { NSColor.red.setFill(); $0.fill(); return true }
    board.setData(picture.tiffRepresentation, forType: .tiff)
    board.setString("https://example.com/sign.png", forType: .string)
    #expect(model.take(board))
    #expect(model.isReading)
    await wait { model.copyable != nil }
    #expect(model.work?.origin.way == .picture)

    pictures.answer = .failure(.noText)
    model.take(board)
    await wait { model.notice == .picture(.noText) }
  }

  @Test func droppedFiles() async throws {
    let folder = URL.temporaryDirectory.appending(path: UUID().uuidString)
    try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
    defer { try? FileManager.default.removeItem(at: folder) }
    let (note, sheet) = (folder.appending(path: "note.txt"), folder.appending(path: "sheet.zip"))
    try "Der Wind ist stark.".write(to: note, atomically: true, encoding: .isoLatin1)
    try Data([1, 2, 3]).write(to: sheet)
    let model = model()
    let board = board("file")
    defer { board.releaseGlobally() }
    board.writeObjects([note as NSURL])
    #expect(model.take(board))
    await wait { model.text == "Der Wind ist stark." }
    model.take(.file(sheet))
    await wait { model.notice == .file }
    try String(repeating: "x", count: DeskLimits.characters + 1).write(to: note, atomically: true, encoding: .utf8)
    model.take(.file(note))
    await wait { model.notice == .selection(.tooLong) }
  }

  @Test func emptyClipboardHasNothing() {
    let board = board("empty")
    defer { board.releaseGlobally() }
    board.setString("  ", forType: .string)
    #expect(!model().take(board))
  }

  @Test func textSizeHasEnds() {
    let model = model()
    for _ in 0..<12 { model.resize(by: 1) }
    #expect(store.settings.mac.textSize == 6)
    for _ in 0..<12 { model.resize(by: -1) }
    #expect(PanelModel.points(of: store.settings.mac.textSize) == 12)
    model.resize(by: nil)
    #expect(model.textSize == 15)
  }

  // MARK: The answer that stays

  @Test func theLastAnswerStaysUntilTheFirstWord() async throws {
    let model = model()
    model.open(text("Bring a warm coat for the upper deck."))
    await wait { model.copyable != nil }
    let first = try #require(model.work?.answers?.main)
    let seen = try #require(first.seen)
    #expect(first.old == nil && seen.text == model.copyable)
    engine.pace = .seconds(60)
    model.again()
    #expect(first.run.answer.isEmpty && first.old == seen)
    // Another action on the same text also has it under its waiting time, and a new text does not.
    model.pick(.action(.standard(.shorten)))
    let second = try #require(model.work?.answers?.main)
    #expect(second !== first && second.old == seen)
    #expect(model.copyable == nil && model.replacement == nil)
    model.open(text("The wind is brisk today."))
    #expect(model.work?.answers?.main.old == nil)
    model.close()
  }

  @Test func aProblemAndACheckLeaveNoOldAnswer() async throws {
    let model = model()
    model.open(text("Bring a warm coat for the upper deck."))
    await wait { model.copyable != nil }
    engine.problem = .offline
    model.again()
    await wait { model.work?.problem == .offline }
    #expect(model.work?.answers?.main.seen == nil)
    (engine.problem, engine.pace) = (nil, .seconds(60))
    model.again()
    #expect(model.work?.answers?.main.old == nil)
    model.close()
  }
}

/// Says nothing, and keeps what it got.
@Observable
private final class FakeVoice: Voice {
  @ObservationIgnored var spoken: [String] = []
  var speaking: String? { nil }
  var isWaiting: Bool { false }
  var word: NSRange? { nil }
  var problem: VoiceProblem? { .model(.needsConsent(.gemini)) }
  func speak(_ text: String, language: String?, id: String) { spoken.append(text) }
  func stop() {}
}

/// Gives the answers and the name of its model that the test wants, and keeps who got which text.
@Observable
private final class FakeEngine: WritingEngine {
  enum Answer {
    case text(String), breaks(String, WritingProblem), waits
  }

  var provider = Provider.portato
  var name: String?
  @ObservationIgnored var answer: (EnginePick?) -> Answer = { _ in .text("Done") }
  @ObservationIgnored var asked: [String] = []

  var problem: WritingProblem? { nil }
  func problem(of pick: EnginePick?) -> WritingProblem? { nil }
  func source(of pick: EnginePick?, isCheck: Bool) -> AnswerSource? {
    AnswerSource(provider: pick?.provider ?? provider, model: pick?.model ?? (isCheck ? "Small" : name))
  }
  func models(of provider: Provider) async throws -> [ModelInfo] { [] }
  func test(key: String, for provider: Provider) async throws {}
  func warmUp() {}
  func dismiss(_ correction: Correction) {}
  func check(_ text: String) -> AsyncThrowingStream<CheckResult, any Error> {
    asked.append("check: \(text)")
    let answer = answer(nil)
    return AsyncThrowingStream { sink in
      switch answer {
      case .text:
        sink.yield(CheckResult(text: text, corrections: [], isComplete: true))
        sink.finish()
      case .breaks(_, let problem): sink.finish(throwing: problem)
      case .waits: break
      }
    }
  }
  func run(_ action: WritingAction, on text: String, not earlier: [String], with options: RunOptions)
    -> AsyncThrowingStream<String, any Error>
  {
    asked.append("\(options.by?.id ?? "main"): \(text)")
    let answer = answer(options.by)
    return AsyncThrowingStream { sink in
      switch answer {
      case .text(let text):
        sink.yield(text)
        sink.finish()
      case .breaks(let half, let problem):
        if !half.isEmpty { sink.yield(half) }
        sink.finish(throwing: problem)
      case .waits: break
      }
    }
  }
}
