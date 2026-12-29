import AppKit
import LegatoDesk
import LegatoKit
import Observation

/// The text of the panel, what is done with it, and the answers. There is one, and it stays when the panel closes: the
/// last texts are in it.
@Observable
final class PanelModel {
  enum Page { case work, recent }

  /// What the voice reads, or read last.
  struct Speech: Equatable {
    var id: String
    var text: String
    var language: String?
  }

  static let sourceId = "source"
  static let mostRecent = 20
  static let sizes = -3...6

  @ObservationIgnored let store: SettingsStore
  @ObservationIgnored let engine: any WritingEngine
  @ObservationIgnored private let pictures: any PictureText
  let voice: any Voice
  /// Puts an answer in the place of a text in another app. The owner of the window knows how.
  @ObservationIgnored var onReplace: (DeskText, String) -> Void = { _, _ in }
  /// Lets the person drag a frame on the screen.
  @ObservationIgnored var onReadScreen: () -> Void = {}
  /// Reads the selection of the app in front once more.
  @ObservationIgnored var onReadAgain: () -> Void = {}
  @ObservationIgnored var copies: (String) -> Void = { Pasteboard.copy($0) }
  /// Until an engine that starts is asked again.
  @ObservationIgnored var retryPause = Duration.seconds(3)

  /// The text in the field. The answers are for the one of ``work``.
  var text = "" { didSet { if text != oldValue { textChanged() } } }
  /// The language of ``text``, as far as this Mac can tell.
  private(set) var detected: String?
  /// The languages that the person picked for this text.
  private(set) var from: String?
  private(set) var to: String?
  /// The text can be changed. False: one line of it stands there.
  var isTextOpen = true
  var page = Page.work
  var isPinned = false

  private(set) var work: PanelWork?
  private(set) var recent: [PanelWork] = []
  private(set) var notice: PanelNotice?
  /// A picture or a file is being read.
  private(set) var isReading = false
  /// What came of the last Replace.
  private(set) var outcome: ReplaceOutcome?
  /// The id of what was copied a moment ago.
  private(set) var copied: String?
  private(set) var speech: Speech?

  private var pickedId: String?
  /// Where ``text`` is from.
  private var origin: DeskText?
  /// A text that the person typed and did not start.
  @ObservationIgnored private var draft = ""
  @ObservationIgnored private var isOpen = false
  @ObservationIgnored private var reading: Task<Void, Never>?
  @ObservationIgnored private var copyMark: Task<Void, Never>?

  init(store: SettingsStore, engine: any WritingEngine, pictures: any PictureText, voice: any Voice) {
    self.store = store
    self.engine = engine
    self.pictures = pictures
    self.voice = voice
  }

  // MARK: Open

  /// `keeps`: the panel is open already, so the picked action and the languages stay.
  func open(_ start: PanelStart, keeps: Bool = false) {
    close()
    isOpen = true
    from = nil
    if !keeps { (pickedId, to) = (nil, nil) }
    switch start {
    case .empty(let hint):
      (origin, work) = (nil, nil)
      text = draft
      isTextOpen = true
      notice = hint.map(PanelNotice.selection)
    case .text(let given, let id):
      if let id { pickedId = id }
      take(given)
    case .notice(let notice):
      (origin, work) = (nil, nil)
      text = ""
      self.notice = notice
    case .picture(let image): read { [pictures] in await Self.text(in: image, pictures) }
    case .unsent(let given):
      (origin, work) = (given, nil)
      text = given.text
      isTextOpen = true
    }
  }

  private func take(_ given: DeskText) {
    origin = given
    work = nil
    text = given.text
    // Into its own language: that pick was for another text.
    if let to, let detected, LanguageChoices.known(to) == LanguageChoices.known(detected) { self.to = nil }
    isTextOpen = false
    start()
  }

  /// The panel goes away, or another text comes.
  func close() {
    keepDraft()
    if isOpen {
      if let work, isLost(work) { remember(work) }
      // Read from the screen or changed here, and not started. It comes before the older text, because the person can
      // have taken something out of that one.
      if isChanged, !isBlank, let origin, let choice {
        remember(
          PanelWork(origin: origin, text: text, compares: store.settings.mac.compares, question: question(choice)))
      }
    }
    isOpen = false
    reading?.cancel()
    (reading, isReading) = (nil, false)
    work?.answers?.stop()
    silence()
    (notice, outcome, copied) = (nil, nil, nil)
    page = .work
  }

  /// Not a second time for a closed panel, and not while the field is empty for a notice or a picture.
  private func keepDraft() {
    if isOpen, !isReading, origin == nil, notice == nil || notice == .selection(.nothingSelected) {
      draft = work?.text == text ? "" : text
    }
  }

  /// It has no answer, and the person looks for it here: no other app has it, or they go to the settings now.
  private func isLost(_ work: PanelWork) -> Bool {
    guard let answers = work.answers, !answers.isAnswered else { return false }
    return work.isOnlyHere || work.problem.map { $0.isFixedInApp || $0.isOnThisMac } == true
  }

  // MARK: The text

  var isBlank: Bool { text.allSatisfy(\.isWhitespace) }
  var isTooLong: Bool { text.count > DeskLimits.characters }
  /// The answers belong to an older text.
  var isChanged: Bool { work?.text != text }
  var canStart: Bool { !isBlank && !isTooLong && !isReading }

  private func textChanged() {
    outcome = nil
    if !isBlank, notice == .selection(.nothingSelected) { notice = nil }
    // The start says enough, and this runs with each key.
    detected = Languages.detect(String(text.prefix(2000)))
  }

  func forgetText() {
    work?.answers?.stop()
    silence()
    (origin, work, text, notice) = (nil, nil, "", nil)
    (from, to) = (nil, nil)
    isTextOpen = true
  }

  /// A paste outside of the field, or a drop. False: there is nothing in it that Legato can read.
  @discardableResult
  func take(_ board: NSPasteboard) -> Bool {
    guard let given = GivenText(board) else { return false }
    take(given)
    return true
  }

  func take(_ given: GivenText) {
    switch given {
    case .text(let text) where text.count > DeskLimits.characters:
      open(.notice(.selection(.tooLong)), keeps: true)
    case .text(let text): open(.text(DeskText(text: text, way: .typed), nil), keeps: true)
    case .picture(let image): open(.picture(image), keeps: true)
    case .file(let url):
      close()
      isOpen = true
      read { [pictures] in
        switch GivenFile(url) {
        case .picture: await Self.text(inFile: url, pictures)
        case let file: await file.read(url).map { DeskText(text: $0, way: .typed) }
        }
      }
    }
  }

  private func read(_ work: @escaping () async -> Result<DeskText, PanelNotice>) {
    (origin, self.work, text) = (nil, nil, "")
    isReading = true
    reading = Task { [weak self] in
      let result = await work()
      guard !Task.isCancelled, let self else { return }
      isReading = false
      switch result {
      case .success(let given) where given.text.count > DeskLimits.characters: notice = .selection(.tooLong)
      case .success(let given): take(given)
      case .failure(let problem): notice = problem
      }
    }
  }

  private static func text(in image: CGImage, _ pictures: any PictureText) async -> Result<DeskText, PanelNotice> {
    do throws(PictureProblem) {
      return .success(DeskText(text: try await pictures.text(in: image), way: .picture))
    } catch { return .failure(.picture(error)) }
  }

  private static func text(inFile url: URL, _ pictures: any PictureText) async -> Result<DeskText, PanelNotice> {
    do throws(PictureProblem) {
      return .success(DeskText(text: try await pictures.text(inFile: url), way: .picture))
    } catch { return .failure(.picture(error)) }
  }

  // MARK: The action

  var choices: [ActionChoice] { ActionChoice.all(store.settings) }
  var choice: ActionChoice? { choices.first { $0.id == pickedId } ?? choices.first }

  func pick(_ choice: ActionChoice) {
    pickedId = choice.id
    page = .work
    if canStart { start() }
  }

  /// Asks about the text, or shows the answer that it has already.
  func start(isNew: Bool = false) {
    guard canStart, let choice else { return }
    let question = question(choice)
    page = .work
    if !isNew, !isChanged, isWorking, work?.question == question { return }
    silence()
    work?.answers?.stop()
    (notice, outcome) = (nil, nil)
    if let work, work.text == text {
      work.show(question)
    } else {
      work = PanelWork(
        origin: origin ?? DeskText(text: text, way: .typed), text: text, compares: store.settings.mac.compares,
        question: question)
    }
    guard let work, isNew || work.answers?.isAnswered != true else { return compare() }
    ask(work, isNew: isNew)
  }

  private func question(_ choice: ActionChoice) -> PanelWork.Question {
    .init(choice: choice, from: choice.takesLanguage ? from : nil, to: choice.takesLanguage ? target : nil)
  }

  private func ask(_ work: PanelWork, isNew: Bool) {
    let answers = work.begin(engine, keeps: !isNew)
    switch work.question.choice {
    case .check:
      let check = CheckRun(engine: engine)
      answers.check = check
      answers.main.see(engine, isCheck: true)
      check.start(on: work.text)
      follow(check, answers.main, of: work)
    case .action(let action):
      begin(answers.main, action, of: work)
      compare()
    }
  }

  private func begin(_ answer: PanelAnswer, _ action: WritingAction, of work: PanelWork) {
    answer.stand(for: answer.seen ?? work.before(answer), language: answerLanguage)
    let options = RunOptions(
      from: work.question.from, to: work.question.to, by: answer.pick, isFromPicture: work.origin.way == .picture)
    answer.run.start(action, on: work.text, with: options)
    follow(answer, of: work)
  }

  private func follow(_ answer: PanelAnswer, of work: PanelWork) {
    Task { [weak self, engine, retryPause] in
      switch await answer.end(engine) {
      case .done: self?.remember(work)
      case .failed(.engineStarting):
        // The engine of the person's own computer takes a minute, and then the answer comes by itself. A text that the
        // person changes now waits for Return.
        repeat {
          try? await Task.sleep(for: retryPause)
        } while self?.isStarting(answer) == true && self?.isChanged == true
        self?.retryStart(answer)
      default: break
      }
    }
  }

  /// The same for a check, which has a run of its own.
  private func follow(_ check: CheckRun, _ answer: PanelAnswer, of work: PanelWork) {
    Task { [weak self, retryPause] in
      while true {
        for await isWorking in Observations({ check.isWorking }) where !isWorking { break }
        guard case .engineStarting? = check.problem, !answer.isStopped else { break }
        answer.waitForStart()
        repeat {
          try? await Task.sleep(for: retryPause)
        } while answer.isStarting && self?.isShown(answer) == true && self?.isChanged == true
        guard let self, answer.isStarting, isShown(answer), change(since: answer) == nil else { break }
        check.start(on: work.text)
      }
      if answer.isStarting { answer.giveUpStart() }
      answer.keepSource()
      if check.isComplete { self?.remember(work) }
    }
  }

  private func isStarting(_ answer: PanelAnswer) -> Bool {
    if answer.isStarting, case .failed(.engineStarting) = answer.run.phase { isShown(answer) } else { false }
  }

  private func retryStart(_ answer: PanelAnswer) {
    guard isStarting(answer) else { return }
    if change(since: answer) == nil { retry(answer) } else { answer.giveUpStart() }
  }

  enum Change { case text, model, stopped }

  /// Why `answer` does not come by itself any more: only the one that has the text already gets it again without a
  /// question. The person can have picked another model since then, or taken this one out of the comparison.
  func change(since answer: PanelAnswer) -> Change? {
    if isChanged { return .text }
    if answer.isStopped { return .stopped }
    let now = engine.source(of: answer.pick)
    let isSame = now?.provider == answer.source?.provider && now?.computer == answer.source?.computer
    return isSame && answer.pick.map(compared.contains) ?? true ? nil : .model
  }

  private var shownAnswers: [PanelAnswer] {
    guard isOpen, let answers = work?.answers else { return [] }
    return [answers.main] + (compares ? answers.others : [])
  }

  private func isShown(_ answer: PanelAnswer) -> Bool { shownAnswers.contains { $0 === answer } }

  /// Another answer. Each run keeps the text that it got, so a text that changed gets a new start: the person can have
  /// taken something out of it.
  func again(_ answer: PanelAnswer) {
    if isChanged { return start() }
    if case .needsConsent? = answer.run.problem {
      // One permission is for all models of the company.
      for other in shownAnswers where other !== answer && other.run.problem == answer.run.problem { retry(other) }
    }
    retry(answer)
  }

  private func retry(_ answer: PanelAnswer) {
    guard let work, isShown(answer) else { return }
    if speech?.id == answer.id { silence() }
    outcome = nil
    answer.stand(for: answer.seen, language: answerLanguage)
    answer.run.again()
    follow(answer, of: work)
  }

  /// Another answer of the main model, or an answer to a text that changed.
  func again() {
    guard let answers = work?.answers, !isChanged else { return start() }
    if answers.check != nil { start(isNew: true) } else { again(answers.main) }
  }

  func stop() {
    work?.answers?.stop()
    for answer in shownAnswers { answer.giveUpStart(isStopped: true) }
  }
  var isWorking: Bool { work?.answers?.isWorking == true }

  // MARK: Compare

  /// Only for this text. A new one begins with the setting, and the button never changes that.
  var compares: Bool { work?.compares == true }

  /// What the person picked, without the model that gives the first answer. One computer has one model in it.
  var compared: [EnginePick] {
    guard let main = engine.source(of: nil) else { return [] }
    var hasComputer = main.provider == .portato
    return store.settings.mac.comparesWith.prefix(3).filter { pick in
      if pick.provider != .portato { return engine.source(of: pick) != main }
      defer { hasComputer = true }
      return !hasComputer
    }
  }

  /// Not for a text that changed: its next answer begins anew.
  func toggleCompare() {
    guard let work, !isChanged else { return }
    work.compares.toggle()
    if work.compares { compare() } else { work.answers?.others.forEach { $0.run.stop() } }
  }

  /// Asks the picked models that did not get the question yet.
  private func compare() {
    guard compares, let work, let answers = work.answers, case .action(let action) = work.question.choice else {
      return
    }
    let picks = compared
    answers.others = picks.map { pick in
      answers.others.first { $0.pick == pick } ?? PanelAnswer(pick: pick, engine: engine)
    }
    // A computer that starts is not asked again while Compare is off.
    for answer in answers.others where [.idle, .stopped].contains(answer.run.phase) || answer.isStarting {
      begin(answer, action, of: work)
    }
  }

  // MARK: Languages

  /// Where Translate goes with this text.
  var target: String {
    to ?? Languages.target(for: "", from: from ?? detected, settings: store.settings)
  }

  func pickFrom(_ tag: String?) {
    // From a language into itself: the two change places.
    if let tag, tag == target { to = from ?? detected }
    from = tag
    use(tag)
  }

  func pickTo(_ tag: String) {
    if tag == from { from = target }
    to = tag
    use(tag)
  }

  private func use(_ tag: String?) {
    if let tag {
      let others = store.settings.mac.recentLanguages.filter { $0 != tag }
      store.settings.mac.recentLanguages = Array(([tag] + others).prefix(6))
    }
    if work != nil, canStart { start() }
  }

  var canSwap: Bool { !isWorking && (from ?? detected) != nil }

  /// The answer becomes the text, and goes the way back.
  func swap() {
    guard canSwap, let source = from ?? detected else { return }
    let old = target
    let answer = isChanged ? nil : work?.answers?.main
    if let answer, answer.run.phase == .done { text = answer.run.answer }
    (from, to) = (old, source)
    if canStart, work != nil { start() }
  }

  // MARK: The answer

  /// What ⌘C and the button copy.
  var copyable: String? {
    guard let answers = work?.answers, !isChanged else { return nil }
    if let check = answers.check { return check.isComplete || !check.corrections.isEmpty ? check.corrected : nil }
    return answers.main.canCopy ? answers.main.run.answer : nil
  }

  func copy() { if let copyable { copy(copyable, id: PanelAnswer.mainId) } }

  func copy(_ text: String, id: String) {
    copies(text)
    copied = id
    copyMark?.cancel()
    copyMark = Task { [weak self] in
      try? await Task.sleep(for: .seconds(1.6))
      if !Task.isCancelled { self?.copied = nil }
    }
  }

  /// There is a place that Replace can write to.
  var hasPlace: Bool { work?.origin.isEditable == true && work?.question.choice.isReplacement == true }
  /// There would be one with another clipboard.
  var lacksClipboard: Bool { work?.origin.lacksClipboard == true && work?.question.choice.isReplacement == true }

  var replacement: String? {
    guard hasPlace, !isChanged, let answers = work?.answers else { return nil }
    if let check = answers.check { return check.isComplete && !check.corrections.isEmpty ? check.corrected : nil }
    return answers.main.canReplace ? answers.main.run.answer : nil
  }

  func replace() { if let replacement { replace(with: replacement) } }

  func replace(with answer: String) {
    guard let work, hasPlace else { return }
    silence()
    outcome = nil
    onReplace(work.origin, answer)
  }

  /// A paste can take seconds, and a pinned panel can have another text by then.
  func replaced(_ text: DeskText, _ outcome: ReplaceOutcome) {
    if work?.origin.id == text.id { self.outcome = outcome }
  }

  // MARK: The last texts

  private func remember(_ work: PanelWork) {
    recent.removeAll { $0 === work }
    recent.insert(work, at: 0)
    if recent.count > Self.mostRecent { recent.removeLast(recent.count - Self.mostRecent) }
  }

  func show(_ old: PanelWork) {
    close()
    isOpen = true
    origin = old.origin
    text = old.text
    pickedId = old.question.choice.id
    (from, to) = (old.question.from, nil)
    // The automatic language is no pick of the person: another text can come in the place of this one.
    if old.question.to != target { to = old.question.to }
    isTextOpen = old.isUnsent
    if old.isUnsent {
      // Only the person sends it. Until then the field has it, and the list again when the panel closes.
      recent.removeAll { $0 === old }
      work = nil
      return
    }
    work = old
    if old.answers?.isAnswered != true { return start() }
    // Nobody asked it again while the panel was closed, and it still says that its answer comes by itself.
    for answer in shownAnswers where answer.isStarting { retryStart(answer) }
  }

  func forgetRecent() {
    recent = []
    page = .work
  }

  // MARK: Voice

  /// The same `id` again stops it.
  func speak(_ text: String, language: String?, id: String) {
    speech = Speech(id: id, text: text, language: language)
    voice.speak(text, language: language, id: id)
  }

  func speakText() { speak(text, language: from ?? detected, id: Self.sourceId) }

  func speak(_ answer: PanelAnswer) { speak(answer.run.answer, language: answerLanguage, id: answer.id) }

  /// The voice of the Mac, after a problem of the natural one.
  func speakWithMac() {
    guard let speech = speechNow() else { return }
    voice.speak(speech.text, language: speech.language, id: speech.id, by: .system)
  }

  func speakAgain() {
    guard let speech = speechNow() else { return }
    voice.speak(speech.text, language: speech.language, id: speech.id)
  }

  /// The person can have taken something out of the text while the panel asked if a company may get it.
  private func speechNow() -> Speech? {
    if speech?.id == Self.sourceId { speech = Speech(id: Self.sourceId, text: text, language: from ?? detected) }
    return speech
  }

  func silence() {
    if speech != nil { voice.stop() }
    speech = nil
  }

  func problem(ofVoice id: String) -> VoiceProblem? { speech?.id == id ? voice.problem : nil }

  /// Nil: the voice finds it.
  var answerLanguage: String? {
    guard let question = work?.question else { return nil }
    if question.choice.isTranslation { return question.to }
    return question.choice.isReplacement ? detected : nil
  }

  // MARK: Text size

  var textSize: CGFloat { Self.points(of: store.settings.mac.textSize) }

  static func points(of step: Int) -> CGFloat {
    [12, 13, 14, 15, 16, 18, 20, 22, 24, 27][min(max(step, sizes.lowerBound), sizes.upperBound) - sizes.lowerBound]
  }

  /// Nil: the normal size.
  func resize(by step: Int?) {
    let size = step.map { store.settings.mac.textSize + $0 } ?? 0
    store.settings.mac.textSize = min(max(size, Self.sizes.lowerBound), Self.sizes.upperBound)
  }
}

/// What the panel opens with.
enum PanelStart {
  /// With the reason why there is no text, after a shortcut.
  case empty(SelectionProblem? = nil)
  /// Nil: the first action.
  case text(DeskText, String?)
  case picture(CGImage)
  /// The text stands in the field, and no model gets it before the person starts.
  case unsent(DeskText)
  case notice(PanelNotice)
}
