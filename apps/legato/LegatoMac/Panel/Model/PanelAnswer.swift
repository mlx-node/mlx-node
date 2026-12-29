import LegatoDesk
import LegatoKit
import Observation

/// Something that the person must know in the place of an answer.
enum PanelNotice: Error, Equatable {
  case selection(SelectionProblem)
  case picture(PictureProblem)
  /// A dropped file that has no text for Legato.
  case file
}

/// The answer of one model.
@Observable
final class PanelAnswer: Identifiable {
  /// A text as it was on the screen.
  struct Seen: Equatable {
    var text: String
    var language: String?
  }

  static let mainId = "main"

  /// Nil: the model of the settings.
  let pick: EnginePick?
  let run: ActionRun
  /// Who got the text. It stays when the person picks another model for the next one.
  private(set) var source: AnswerSource?
  /// The engine of a computer starts, and is asked again and again until it can answer.
  private(set) var isStarting = false
  /// The old and the new words, in the place of the new text.
  var showsChanges = false
  /// What stands here until the first word comes: the last answer to the same text.
  private(set) var old: Seen?
  @ObservationIgnored private var language: String?
  @ObservationIgnored private var naming: Task<Void, Never>?

  init(pick: EnginePick?, engine: any WritingEngine) {
    self.pick = pick
    run = ActionRun(engine: engine)
  }

  deinit { naming?.cancel() }

  var id: String { pick?.id ?? Self.mainId }
  /// Half of an answer can be copied when the person stopped it. After a problem nobody sees that half.
  var canCopy: Bool { !run.isWorking && run.problem == nil && !run.answer.isEmpty }
  var canReplace: Bool { run.phase == .done && run.action?.result == .replace }

  /// Nil: a problem stood there, or nothing.
  var seen: Seen? {
    if run.problem != nil { return nil }
    return run.answer.isEmpty ? old : Seen(text: run.answer, language: language)
  }

  func stand(for old: Seen?, language: String?) { (self.old, self.language) = (old, language) }

  /// Keeps who gets the text now. A computer can load a model for this text, and only says a moment after the answer
  /// which one.
  func see(_ engine: any WritingEngine, isCheck: Bool = false) {
    naming?.cancel()
    source = engine.source(of: pick, isCheck: isCheck)
    guard let source, source.provider == .portato else { return }
    naming = Task { [weak self, pick] in
      for await next in Observations({ engine.source(of: pick, isCheck: isCheck) }) {
        guard !Task.isCancelled, let self, let next, next.provider == .portato, next.computer == source.computer else {
          return
        }
        let isNew = next != self.source
        self.source = next
        if isNew, next.model != nil, run.phase == .done { return }
      }
    }
  }

  /// A model that the computer loads later did not give this answer.
  func keepSource() {
    let naming = naming
    Task {
      try? await Task.sleep(for: .seconds(5))
      naming?.cancel()
    }
  }

  /// The person stopped it, so it does not come by itself any more.
  private(set) var isStopped = false

  /// The engine starts, and the check of this answer is asked again until it can answer.
  func waitForStart() { isStarting = true }

  /// Nobody asks it again by itself now.
  func giveUpStart(isStopped: Bool = false) { (isStarting, self.isStopped) = (false, isStopped) }

  /// Also between two tries, while no run is there to stop.
  func stop() {
    run.stop()
    giveUpStart(isStopped: true)
  }

  /// Waits for the end of the run.
  func end(_ engine: any WritingEngine) async -> ActionRun.Phase {
    isStopped = false
    see(engine)
    for await phase in Observations({ [run] in run.phase }) where phase != .working {
      if case .failed(.engineStarting) = phase { isStarting = true } else { isStarting = false }
      keepSource()
      return phase
    }
    return .idle
  }
}

/// One text, and all answers that it got.
@Observable
final class PanelWork: Identifiable {
  /// What was asked about the text.
  struct Question: Hashable {
    var choice: ActionChoice
    var from: String?
    var to: String?
  }

  /// The model of the settings, or the check, and the compared models.
  @Observable
  final class Answers {
    let main: PanelAnswer
    var check: CheckRun?
    var others: [PanelAnswer] = []

    init(main: PanelAnswer) { self.main = main }

    var isWorking: Bool { main.run.isWorking || check?.isWorking == true || others.contains { $0.run.isWorking } }
    var isAnswered: Bool { check.map(\.isComplete) ?? (main.run.phase == .done) }

    func stop() {
      for answer in [main] + others { answer.run.stop() }
      check?.stop()
    }
  }

  /// Where the text is from, and where Replace goes.
  let origin: DeskText
  let text: String
  /// The other models get this text too.
  var compares: Bool
  private(set) var question: Question
  private var known: [Question: Answers] = [:]
  /// The ones that were on the screen before those for ``question``.
  @ObservationIgnored private var before: Answers?

  init(origin: DeskText, text: String, compares: Bool, question: Question) {
    self.origin = origin
    self.text = text
    self.compares = compares
    self.question = question
  }

  /// Nil: ``question`` was not asked yet.
  var answers: Answers? { known[question] }

  /// No model was asked about it yet.
  var isUnsent: Bool { known.isEmpty }

  /// Why the last question has no answer.
  var problem: WritingProblem? { answers.flatMap { $0.check?.problem ?? $0.main.run.problem } }

  func show(_ question: Question) {
    before = answers ?? before
    self.question = question
  }

  /// What the same model answered last. Not in the place of a check, or after one: those show other things.
  func before(_ answer: PanelAnswer) -> PanelAnswer.Seen? {
    guard let before, before.check == nil else { return nil }
    return ([before.main] + before.others).first { $0.id == answer.id }?.seen
  }

  /// Forgets what was known for ``question``. `keeps`: but not the good answers of the compared models.
  func begin(_ engine: any WritingEngine, keeps: Bool) -> Answers {
    let new = Answers(main: PanelAnswer(pick: nil, engine: engine))
    before = answers ?? before
    if keeps { new.others = answers?.others.filter { $0.run.phase == .done } ?? [] }
    known[question] = new
    return new
  }

  /// What the last answer is, for the list of the last texts. The half of one that broke off is none, and so is a check
  /// that found nothing yet: its text would look like one without mistakes.
  var shownAnswer: String {
    guard let answers else { return "" }
    if let check = answers.check { return check.isComplete || !check.corrections.isEmpty ? check.corrected : "" }
    return answers.main.run.problem == nil ? answers.main.run.answer : ""
  }

  /// It was written, read from a picture or changed here, so no other app has it.
  var isOnlyHere: Bool { [.typed, .picture].contains(origin.way) || text != origin.text }
}
