import Foundation
import PortatoKit

/// The engine of the person's own computer.
///
/// A request without a picked model names ``ownModel``. No computer has a model of that name, and its engine then
/// answers with the model that is loaded, or loads the one it had last (`resolveModel` in
/// `packages/server/src/host/swap.ts`). The name of the loaded model would not do: when the person changes the model on
/// the computer a moment later, a request with the old name brings the old model back.
struct PortatoModel: TextModel {
  static let ownModel = "legato"
  let provider = Provider.portato
  let format = AnswerFormat.lines
  let width = 1

  /// Names the computer in the cache of checked sentences.
  var hostId: String
  var hostName: String
  /// The name in "The engine on … is starting", when it is another one than ``hostName``.
  var placeName: String?
  var choice: ModelChoice
  var transport: any ModelTransport
  var engine: PortatoEngine
  var memory = ThinkingMemory()

  func name(for task: Prompt.Task) -> String { "\(hostId)/\(picked(task) ?? Self.ownModel)" }

  private func picked(_ task: Prompt.Task) -> String? { task == .check ? choice.check : choice.rewrite }

  func answer(_ prompt: Prompt) -> AsyncThrowingStream<String, any Error> {
    let picked = picked(prompt.task)
    return AsyncThrowingStream { sink in
      let task = Task {
        do {
          let facts = try await engine.facts(transport, with: picked)
          let model = picked ?? facts.start ?? Self.ownModel
          let thinking = facts.thinking(picked ?? facts.answering, for: prompt.task)
          for try await piece in ask(prompt, model: model, thinking: thinking) { sink.yield(piece) }
          try Task.checkCancellation()
          // The line under an answer names its model, and only a loaded one has a name that is sure. Not in this task,
          // because the end of the stream ends it.
          if prompt.task == .rewrite, picked == nil { Task { await engine.look(transport) } }
          sink.finish()
        } catch {
          sink.finish(throwing: await told(error, picked: picked))
        }
      }
      sink.onTermination = { _ in task.cancel() }
    }
  }

  private func ask(_ prompt: Prompt, model: String, thinking: Thinking) -> AsyncThrowingStream<String, any Error> {
    Asking.stream(
      model: model, thinking: thinking, memory: memory, transport: transport,
      events: MessageEvents(provider: provider, model: model),
      request: { thinking in
        let room = thinking == .off ? 0 : 4000
        var body: [String: JSON] = [
          "model": .string(model), "max_tokens": .number(Double(prompt.outputTokens + room)),
          "system": .string(prompt.system), "stream": true,
          "messages": [["role": "user", "content": .string(prompt.user)]],
        ]
        if let temperature = prompt.temperature { body["temperature"] = .number(temperature) }
        switch thinking {
        case .unsaid: break
        case .off:
          body["thinking"] = ["type": "disabled"]
          body["extra_body"] = ["reasoning_effort": "none"]
        case .level(let level):
          var extra: [String: JSON] = ["reasoning_effort": .string(level)]
          // The engine knows the limit of a level only for a model of its list, and ``ownModel`` is none. Without a
          // limit, the thinking can take all the tokens. A check keeps the shorter limit of the engine.
          if prompt.task == .rewrite { extra["thinking_budget"] = 1024 }
          body["extra_body"] = .object(extra)
        }
        return ModelRequest(path: "/v1/messages", body: .object(body), limit: prompt.limit)
      },
      problem: { status, headers, body in
        MessageEvents.problem(provider, model, status: status, headers: headers, body.error)
      })
  }

  /// The error in the words of a computer.
  private func told(_ error: any Error, picked: String?) async -> any Error {
    if Task.isCancelled { return CancellationError() }
    switch error as? WritingProblem {
    case .offline: return WritingProblem.hostAway(name: hostName)
    case .modelNotFound: return picked == nil ? WritingProblem.noModel(name: hostName) : error
    case .timeout:
      // A large model can load for longer than a check waits. The computer goes on with the load.
      let isLoading = await engine.isLoading(transport)
      return isLoading ? WritingProblem.engineStarting(name: placeName ?? hostName) : error
    default: return error
    }
  }

  func models() async throws -> [ModelInfo] {
    do {
      let facts = try await engine.facts(transport, isFresh: true)
      if facts.rows.isEmpty { throw WritingProblem.noModel(name: hostName) }
      let answering = facts.answering
      let models = facts.rows.map { row in
        let name = facts.name(row.id)
        let isOwn = row.id == answering
        return ModelInfo(
          id: row.id, name: name, detail: row.id == facts.loaded ? "Loaded now" : name == row.id ? "" : row.variant,
          isDefaultForChecks: isOwn, isDefaultForRewrites: isOwn)
      }
      return models.filter(\.isDefaultForChecks) + models.filter { !$0.isDefaultForChecks }
    } catch {
      throw await told(error, picked: nil)
    }
  }
}

/// What the engine of a computer said about its models, for a minute.
actor PortatoEngine {
  struct Row: Sendable, Equatable {
    var id: String
    var base: String
    var variant: String
    /// The least thinking first. Empty when the model has no levels.
    var efforts: [String]
  }

  struct Facts: Sendable, Equatable {
    var rows: [Row] = []
    var loaded: String?
    /// The model to name when the engine never loaded one: by itself it takes the first of the alphabet then.
    var start: String?
    /// The model that will answer, when that is known.
    var answering: String?

    /// The name of a model for a person: without its build when there is only one build of it.
    func name(_ id: String) -> String {
      guard let row = rows.first(where: { $0.id == id }) else { return id }
      return rows.count { $0.base == row.base } == 1 ? row.base : id
    }

    /// A check runs at each pause and must be quick. A rewrite thinks a little: without that, a small model adds
    /// sentences, or writes about the task in place of the text.
    func thinking(_ model: String?, for task: Prompt.Task) -> Thinking {
      guard let row = rows.first(where: { $0.id == model }) else { return .off }
      let little = task == .rewrite ? row.efforts.first { $0 == "minimal" || $0 == "low" } : nil
      let level = little ?? row.efforts.first
      return level.map { $0 == "none" ? .off : .level($0) } ?? .off
    }
  }

  private static let life = Duration.seconds(60)
  private static let limit = Duration.seconds(8)

  private let now: @Sendable () -> ContinuousClock.Instant
  /// The start model of Portato on this Mac. Nil for a paired computer, which has a history of its loads.
  private let start: (@Sendable () -> String?)?
  private let learned: @Sendable (Facts) -> Void
  private var known: (facts: Facts, at: ContinuousClock.Instant)?

  /// `learned` gets all facts that come.
  init(
    now: @escaping @Sendable () -> ContinuousClock.Instant = { .now }, start: (@Sendable () -> String?)? = nil,
    learned: @escaping @Sendable (Facts) -> Void = { _ in }
  ) {
    self.now = now
    self.start = start
    self.learned = learned
  }

  /// After an answer: the model that gave it can be loaded only since then, or the person took another one meanwhile.
  func look(_ transport: any ModelTransport) async {
    if let known, let health = try? await get("/v1/health", transport),
      let loaded = Self.loaded(health, of: known.facts), loaded == known.facts.loaded
    {
      return
    }
    _ = try? await facts(transport, isFresh: true)
  }

  /// The loaded model has its own name here, and those that requests used for it.
  private static func loaded(_ health: JSON, of facts: Facts) -> String? {
    health.models.resident.array.compactMap(\.string).first { id in facts.rows.contains { $0.id == id } }
  }

  /// The facts for a request to `picked`. The engine takes a name that it does not know for its own model, and then
  /// another model would answer under the name of the picked one. So a list without it is read once more, and a model
  /// that is still not in it is a problem.
  func facts(_ transport: any ModelTransport, with picked: String?) async throws -> Facts {
    let wasKnown = known != nil
    var facts = try await facts(transport)
    guard let picked else { return facts }
    let isThere = { (facts: Facts) in facts.rows.contains { $0.id == picked } }
    if !isThere(facts), wasKnown { facts = try await self.facts(transport, isFresh: true) }
    guard isThere(facts) else { throw WritingProblem.modelNotFound(.portato, model: picked) }
    return facts
  }

  func facts(_ transport: any ModelTransport, isFresh: Bool = false) async throws -> Facts {
    if !isFresh, let known, now() - known.at < Self.life { return known.facts }
    let list = try await get("/v1/models", transport)
    let health = try await get("/v1/health", transport)
    var facts = Facts(rows: list.data.array.compactMap(Self.row))
    let ids = Set(facts.rows.map(\.id))
    facts.loaded = Self.loaded(health, of: facts)
    facts.answering = facts.loaded ?? health.lastLoad.label.string.flatMap { ids.contains($0) ? $0 : nil }
    if facts.loaded == nil, health.lastLoad.isNull {
      facts.start = try await lastLoaded(transport, of: ids)
      facts.answering = facts.start
    } else if facts.answering == nil {
      // An idle computer dropped its model, and a load for a request has no label. Good to know, and no reason to fail.
      facts.answering = try? await lastLoaded(transport, of: ids)
    }
    // The next request must not name `start` again: the person can have picked another model on the computer by then.
    known = facts.start == nil ? (facts, now()) : nil
    learned(facts)
    return facts
  }

  func isLoading(_ transport: any ModelTransport) async -> Bool {
    known = nil
    guard let health = try? await get("/v1/health", transport) else { return false }
    return health.status.string == "loading" || health.work.writerActive.bool == true
  }

  /// The chat model that the computer loaded last in the past two weeks. Its history lives longer than its engine.
  private func lastLoaded(_ transport: any ModelTransport, of ids: Set<String>) async throws -> String? {
    // The engine of this Mac has no history for others, and an older Portato does not name its start model.
    if let start { return start().flatMap { ids.contains($0) ? $0 : nil } }
    let hour = 3_600_000
    let to = Int(Date.now.timeIntervalSince1970 * 1000)
    let path = "/remote/engine/series?from=\(to - 14 * 24 * hour)&to=\(to)&bucketMs=\(hour)"
    let series: JSON
    // The history comes from the app around the engine, and that can be away while the engine answers. Without it, the
    // engine picks the model.
    do { series = try await get(path, transport) } catch let problem as WritingProblem
    where problem == .badAnswer || problem == .overloaded(.portato) { return nil }
    let loads = series.loads.array.filter { load in
      load.ok.bool == true && (load.capability.string ?? "chat") == "chat"
        && load.model.string.map(ids.contains) == true
    }
    return loads.max { ($0.ts.double ?? 0) < ($1.ts.double ?? 0) }?.model.string
  }

  private func get(_ path: String, _ transport: any ModelTransport) async throws -> JSON {
    let reply = try await transport.send(ModelRequest(method: "GET", path: path, limit: Self.limit))
    let body = try await reply.json()
    guard reply.status == 200 else {
      if reply.status == 429 || reply.status >= 500 { throw WritingProblem.overloaded(.portato) }
      throw WritingProblem.badAnswer
    }
    return body
  }

  private static func row(_ json: JSON) -> Row? {
    // The two families of models that only decide look like chat models here.
    guard let id = json.id.string, json.task.isNull, json.modality.string ?? "text" == "text",
      !["clairic", "clef"].contains(json.model_family.string)
    else { return nil }
    return Row(
      id: id, base: json.base.string ?? id, variant: json.variant.string ?? "",
      efforts: json.reasoningEfforts.array.compactMap(\.value.string))
  }
}

/// The paired computer, over its pinned connection.
struct HostTransport: ModelTransport {
  var engine: HostEngine
  var name: String

  func send(_ request: ModelRequest) async throws -> ModelReply {
    do {
      let stream = try await engine.stream(request.method, request.path, request.body, limit: request.limit)
      return ModelReply(status: stream.status, headers: stream.headers, body: stream.body)
    } catch {
      throw told(error)
    }
  }

  func told(_ error: any Error) -> any Error {
    guard let problem = error as? HostEngineProblem else { return error }
    return switch problem {
    case .timeout: WritingProblem.timeout
    case .cut, .link(.unreachable), .link(.hostOffline): WritingProblem.hostAway(name: name)
    // To pair again is what helps a computer with a new identity too.
    case .link(.notPaired), .link(.identityChanged): WritingProblem.notPaired(name: name)
    case .link(.sharingOff), .link(.controlOff): WritingProblem.sharingOff(name: name)
    case .engine(.starting): WritingProblem.engineStarting(name: name)
    case .engine: WritingProblem.engineOff(name: name)
    }
  }
}
