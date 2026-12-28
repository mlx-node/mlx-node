import Foundation
import PortatoKit
import Synchronization

/// One question to a model.
struct Prompt: Sendable {
  enum Task: Sendable { case check, rewrite }
  var task: Task
  var system: String
  var user: String
  /// Only for a model that holds its answer to a schema.
  var schema: JSON?
  /// Enough for the longest useful answer, without thinking.
  var outputTokens: Int
  /// Only for a computer: a company takes none. Nil is the one of the model.
  var temperature: Double?

  /// Time to the first byte. Over the web it is also the longest silence inside the answer.
  var limit: Duration { task == .check ? .seconds(20) : .seconds(60) }
  /// ``limit`` for a company, whose model can be silent for 30 seconds while it thinks.
  func limit(thinks: Bool) -> Duration { thinks ? max(limit, .seconds(60)) : limit }
}

/// A way to one provider with its models.
protocol TextModel: Sendable {
  var provider: Provider { get }
  var format: AnswerFormat { get }
  /// How many checks can run at once.
  var width: Int { get }
  /// The model for `task`, for the cache of checked sentences.
  func name(for task: Prompt.Task) -> String
  /// The answer in the pieces that come. Throws a ``WritingProblem``, or a `CancellationError`.
  func answer(_ prompt: Prompt) -> AsyncThrowingStream<String, any Error>
  func models() async throws -> [ModelInfo]
}

// MARK: Requests

struct ModelRequest: Sendable {
  var method = "POST"
  var path: String
  var headers: [String: String] = [:]
  var body: JSON?
  /// See ``Prompt/limit``.
  var limit: Duration
}

struct ModelReply: Sendable {
  var status: Int
  /// Lowercase names.
  var headers: [String: String]
  var body: AsyncThrowingStream<Data, any Error>

  /// The whole body, up to 8 MB.
  func json() async throws -> JSON {
    var data = Data()
    for try await piece in body where data.count < 8 * 1024 * 1024 { data.append(piece) }
    try Task.checkCancellation()
    return (try? JSON(data: data)) ?? .null
  }
}

/// Sends a request. Throws a ``WritingProblem`` when no answer comes, or a `CancellationError`.
protocol ModelTransport: Sendable {
  func send(_ request: ModelRequest) async throws -> ModelReply
  /// An error of the body in the words of ``WritingProblem``.
  func told(_ error: any Error) -> any Error
}

extension ModelTransport {
  func told(_ error: any Error) -> any Error { error }
}

// MARK: Answers

/// Reads the text out of the events of one provider.
protocol AnswerEvents: Sendable {
  /// The text that the event adds. Throws a ``WritingProblem`` for an answer that is no use.
  mutating func read(_ event: ServerEvent) throws(WritingProblem) -> String?
  /// The provider said that the answer is whole.
  var isWhole: Bool { get }
}

/// How a request asks for as little thinking as the model allows.
enum Thinking: Sendable, Equatable {
  /// No field at all. Also what is left when the model refused the field.
  case unsaid
  case off
  case level(String)
}

/// The models that refused the field for their thinking. It lives as long as the process.
final class ThinkingMemory: Sendable {
  private let refused = Mutex<Set<String>>([])
  func hasRefused(_ model: String) -> Bool { refused.withLock { $0.contains(model) } }
  func refuse(_ model: String) { refused.withLock { _ = $0.insert(model) } }
}

enum Asking {
  /// Runs one question: the request, a second one without the thinking field when the model does not take it, and the
  /// events of the answer.
  static func stream<Events: AnswerEvents>(
    model: String, thinking: Thinking, memory: ThinkingMemory, transport: any ModelTransport, events: Events,
    request: @escaping @Sendable (Thinking) -> ModelRequest,
    problem: @escaping @Sendable (_ status: Int, _ headers: [String: String], _ body: JSON) -> WritingProblem
  ) -> AsyncThrowingStream<String, any Error> {
    AsyncThrowingStream { sink in
      let task = Task {
        do {
          let field = memory.hasRefused(model) ? .unsaid : thinking
          var reply = try await transport.send(request(field))
          if reply.status != 200 {
            var body = try await reply.json()
            if reply.status == 400, field != .unsaid, namesThinking(body) {
              reply = try await transport.send(request(.unsaid))
              // Only a second try that works proves that the field was the reason.
              if reply.status == 200 { memory.refuse(model) } else { body = try await reply.json() }
            }
            if reply.status != 200 { throw problem(reply.status, reply.headers, body) }
          }
          var parser = ServerEventParser()
          var events = events
          for try await piece in reply.body {
            for event in parser.feed(piece) {
              if let text = try events.read(event), !text.isEmpty { sink.yield(text) }
            }
          }
          try Task.checkCancellation()
          guard events.isWhole else { throw WritingProblem.badAnswer }
          sink.finish()
        } catch {
          sink.finish(throwing: Task.isCancelled ? CancellationError() : transport.told(error))
        }
      }
      sink.onTermination = { _ in task.cancel() }
    }
  }

  private static func namesThinking(_ body: JSON) -> Bool {
    let words = [body.error.message.string, body.error.param.string].compactMap { $0?.lowercased() }
      .joined(separator: " ")
    return ["thinking", "effort", "reasoning"].contains(where: words.contains)
  }
}
