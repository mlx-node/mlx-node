import LegatoKit
import Observation

/// One action on one text: the answer while it streams, and the ones that the person did not take.
@MainActor @Observable
final class ActionRun {
  enum Phase: Equatable {
    case idle, working, done
    /// The person stopped it in the middle of an answer.
    case stopped
    case failed(WritingProblem)
  }

  private(set) var action: WritingAction?
  private(set) var source = ""
  private(set) var answer = ""
  /// What changed, once the answer is complete. Empty when the answer reads better alone.
  private(set) var changes: [Correction.Piece] = []
  private(set) var phase = Phase.idle

  @ObservationIgnored private let engine: any WritingEngine
  @ObservationIgnored private var earlier: [String] = []
  @ObservationIgnored private var options = RunOptions()
  @ObservationIgnored private var work: Task<Void, Never>?

  init(engine: any WritingEngine) { self.engine = engine }

  var isWorking: Bool { phase == .working }
  var problem: WritingProblem? { if case .failed(let problem) = phase { problem } else { nil } }

  func start(_ action: WritingAction, on text: String, with options: RunOptions = RunOptions()) {
    self.action = action
    self.options = options
    source = text
    earlier = []
    begin()
  }

  /// Another answer for the same text.
  func again() {
    if phase == .done { earlier.append(answer) }
    begin()
  }

  func stop() {
    work?.cancel()
    work = nil
    if phase == .working { phase = answer.isEmpty ? .idle : .stopped }
  }

  func clear() {
    stop()
    (action, source, answer, changes, phase) = (nil, "", "", [], .idle)
  }

  private func begin() {
    guard let action else { return }
    work?.cancel()
    (answer, changes, phase) = ("", [], .working)
    let (engine, source, earlier, options) = (engine, source, earlier, options)
    work = Task { [weak self] in
      do {
        for try await text in engine.run(action, on: source, not: earlier, with: options) {
          guard !Task.isCancelled else { return }
          self?.answer = text
        }
        guard !Task.isCancelled else { return }
        self?.finish()
      } catch {
        guard !Task.isCancelled else { return }
        self?.phase = .failed(WritingProblem(error))
      }
    }
  }

  private func finish() {
    guard !answer.isEmpty else { return phase = .failed(.badAnswer) }
    if action?.result == .replace, action?.builtin != .translate {
      changes = Correction.Piece.changes(from: source, to: answer)
    }
    phase = .done
  }
}

nonisolated extension WritingProblem {
  init(_ error: any Error) {
    self = error as? WritingProblem ?? .other("The model gave no answer. Try again.")
  }
}
