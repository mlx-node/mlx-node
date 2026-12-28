import Foundation
import LegatoKit
import Observation

/// The corrections of one text that does not change, as in the sheets on selected text.
@MainActor @Observable
final class CheckRun {
  private(set) var source = ""
  private(set) var corrections: [Correction] = []
  private(set) var isWorking = false
  private(set) var isComplete = false
  private(set) var problem: WritingProblem?

  @ObservationIgnored private let engine: any WritingEngine
  @ObservationIgnored private var work: Task<Void, Never>?

  init(engine: any WritingEngine) { self.engine = engine }

  /// The text with all corrections that are left.
  var corrected: String { TextFixes.apply(corrections.flatMap(\.edits), to: source) ?? source }

  var changes: [Correction.Piece] {
    TextFixes.pieces(
      of: source, in: NSRange(location: 0, length: source.utf16.count), edits: corrections.flatMap(\.edits))
  }

  func start(on text: String) {
    work?.cancel()
    (source, corrections, isWorking, isComplete, problem) = (text, [], true, false, nil)
    let engine = engine
    work = Task { [weak self] in
      do {
        for try await result in engine.check(text) {
          guard !Task.isCancelled else { return }
          self?.corrections = result.corrections
          self?.isComplete = result.isComplete
        }
      } catch {
        guard !Task.isCancelled else { return }
        self?.problem = WritingProblem(error)
      }
      guard !Task.isCancelled else { return }
      self?.isWorking = false
    }
  }

  func skip(_ correction: Correction) {
    engine.dismiss(correction)
    corrections.removeAll { $0.id == correction.id && $0.range == correction.range }
  }

  func stop() {
    work?.cancel()
    isWorking = false
  }
}
