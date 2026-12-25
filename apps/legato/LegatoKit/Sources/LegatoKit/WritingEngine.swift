import Foundation

/// A model that a person can pick.
public struct ModelInfo: Sendable, Hashable, Identifiable {
  public var id: String
  public var name: String
  /// One short line, such as "Fast". Empty when nothing is known.
  public var detail: String
  /// The one that ``WritingEngine`` takes when the person picks none.
  public var isDefaultForChecks: Bool
  public var isDefaultForRewrites: Bool

  public init(
    id: String, name: String, detail: String = "", isDefaultForChecks: Bool = false, isDefaultForRewrites: Bool = false
  ) {
    self.id = id
    self.name = name
    self.detail = detail
    self.isDefaultForChecks = isDefaultForChecks
    self.isDefaultForRewrites = isDefaultForRewrites
  }
}

/// Checks and rewrites texts with the model that the person picked. The app and each extension have one.
@MainActor
public protocol WritingEngine: AnyObject {
  /// What keeps the engine from its work now, without asking the network. Nil: ready.
  var problem: WritingProblem? { get }

  /// The corrections of `text`. Each value is the whole list so far, first what the device finds by itself. A sentence
  /// that was checked before costs nothing, so call it again after each pause of the typing. The stream ends after the
  /// value with `isComplete`, or throws a ``WritingProblem``. End the task to stop.
  func check(_ text: String) -> AsyncThrowingStream<CheckResult, any Error>

  /// Never offers this correction again, until the sentence changes.
  func dismiss(_ correction: Correction)

  /// The answer of `action` for `text`. Each value is the whole answer so far, clean. `not` has the earlier answers
  /// that the person did not take.
  func run(_ action: WritingAction, on text: String, not earlier: [String], with options: RunOptions)
    -> AsyncThrowingStream<String, any Error>

  /// ``problem`` for one model. Nil is the model that the person picked in the settings.
  func problem(of pick: EnginePick?) -> WritingProblem?

  /// Where the text of a run goes, for the line under its answer. Nil: nothing is set up.
  /// `isCheck`: a company can have another model for ``check(_:)``.
  func source(of pick: EnginePick?, isCheck: Bool) -> AnswerSource?

  /// Opens the connection before the first request, for example when the keyboard comes up.
  func warmUp()

  /// The models that `provider` offers to this person, the best ones for writing first.
  func models(of provider: Provider) async throws -> [ModelInfo]

  /// Asks the provider about a key before ``KeyVault`` keeps it. Returns when the key works.
  func test(key: String, for provider: Provider) async throws
}

extension WritingEngine {
  public func run(_ action: WritingAction, on text: String, not earlier: [String]) -> AsyncThrowingStream<
    String, any Error
  > {
    run(action, on: text, not: earlier, with: RunOptions())
  }

  public func source(of pick: EnginePick?) -> AnswerSource? { source(of: pick, isCheck: false) }

  /// Free words of the person, such as "make it rhyme".
  public func run(instruction: String, on text: String, not earlier: [String] = []) -> AsyncThrowingStream<
    String, any Error
  > {
    run(WritingAction(name: instruction, instruction: instruction), on: text, not: earlier)
  }
}
