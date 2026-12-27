import Foundation
import PortatoKit
import Synchronization

@testable import LegatoKit

/// A model with answers of its own. It keeps each question.
final class FakeModel: TextModel {
  let provider = Provider.portato
  let format: AnswerFormat
  let width: Int
  let model: String
  private let answers: @Sendable (Prompt) async throws -> [String]
  private let end: @Sendable (Prompt) throws -> Void
  private let asked = Mutex<[Prompt]>([])
  var prompts: [Prompt] { asked.withLock { $0 } }

  /// `end` can throw after the pieces, when the answer breaks off.
  init(
    _ model: String = "one", format: AnswerFormat = .lines, width: Int = 1,
    end: @escaping @Sendable (Prompt) throws -> Void = { _ in },
    answers: @escaping @Sendable (Prompt) async throws -> [String]
  ) {
    self.model = model
    self.format = format
    self.width = width
    self.answers = answers
    self.end = end
  }

  func name(for task: Prompt.Task) -> String { model }
  func models() async throws -> [ModelInfo] { [] }

  func answer(_ prompt: Prompt) -> AsyncThrowingStream<String, any Error> {
    asked.withLock { $0.append(prompt) }
    let (answers, end) = (answers, end)
    return AsyncThrowingStream { sink in
      let task = Task {
        do {
          for piece in try await answers(prompt) { sink.yield(piece) }
          try end(prompt)
          sink.finish()
        } catch {
          sink.finish(throwing: error)
        }
      }
      sink.onTermination = { _ in task.cancel() }
    }
  }
}

struct Recorded: Sendable {
  var status = 200
  var headers: [String: String] = [:]
  var body = ""

  /// Events with their data only, and the last one with its blank line.
  static func events(_ data: [String]) -> Recorded { Recorded(body: data.map { "data: \($0)\n\n" }.joined()) }
}

/// Answers each request from a list of what a server said.
final class FakeTransport: ModelTransport {
  private let answers: Mutex<[Recorded]>
  private let byPath: [String: Recorded]
  private let inTurn: Mutex<[String: [Recorded]]>
  private let sent = Mutex<[ModelRequest]>([])
  var requests: [ModelRequest] { sent.withLock { $0 } }

  init(_ answers: [Recorded] = [], byPath: [String: Recorded] = [:], inTurn: [String: [Recorded]] = [:]) {
    self.answers = Mutex(answers)
    self.byPath = byPath
    self.inTurn = Mutex(inTurn)
  }

  func send(_ request: ModelRequest) async throws -> ModelReply {
    sent.withLock { $0.append(request) }
    let path = request.path.split(separator: "?").first.map(String.init) ?? request.path
    let next = inTurn.withLock { $0[path]?.isEmpty == false ? $0[path]?.removeFirst() : nil }
    guard let answer = next ?? byPath[path] ?? answers.withLock({ $0.isEmpty ? nil : $0.removeFirst() }) else {
      throw WritingProblem.offline
    }
    let body = Data(answer.body.utf8)
    return ModelReply(
      status: answer.status, headers: answer.headers,
      body: AsyncThrowingStream { sink in
        // In pieces that end inside a line and inside a character.
        for start in stride(from: 0, to: body.count, by: 7) { sink.yield(body[start..<min(start + 7, body.count)]) }
        sink.finish()
      })
  }
}

@MainActor
final class FakeSpelling: SpellChecking {
  var words: [String: String]
  private(set) var asked = 0
  init(_ words: [String: String]) { self.words = words }
  func fixes(_ text: String, language: String, english: EnglishVariant) -> [WordFix] {
    asked += 1
    return words.compactMap { from, to in
      text.range(of: from).map { WordFix(range: NSRange($0, in: text), replacement: to) }
    }
  }
}

extension AsyncThrowingStream where Failure == any Error {
  /// All values, and the error at the end.
  func all() async -> (values: [Element], problem: WritingProblem?) where Element: Sendable {
    var values: [Element] = []
    do { for try await value in self { values.append(value) } } catch { return (values, error as? WritingProblem) }
    return (values, nil)
  }
}
