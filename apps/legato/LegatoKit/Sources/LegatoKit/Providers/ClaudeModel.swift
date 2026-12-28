import Foundation
import PortatoKit
import Synchronization

/// The Messages API of Anthropic. There is no SDK for Swift.
struct ClaudeModel: TextModel {
  static let address = "https://api.anthropic.com"
  let provider = Provider.claude
  let format = AnswerFormat.schema
  let width = 2

  /// How each model turns its thinking down, as the list of the models said.
  final class Traits: Sendable {
    private let known = Mutex<[String: Thinking]>([:])
    func learn(_ id: String, _ thinking: Thinking) { known.withLock { $0[id] = thinking } }
    /// Haiku can turn it off. The newer Sonnet and Opus refuse that, and take the lowest effort.
    func thinking(_ id: String) -> Thinking {
      known.withLock { $0[id] } ?? (id.hasPrefix("claude-haiku-5-5") ? .off : .level("low"))
    }
  }

  var key: String
  var choice: ModelChoice
  var transport: any ModelTransport
  var memory = ThinkingMemory()
  var traits = Traits()

  func name(for task: Prompt.Task) -> String { provider.model(for: task, choice) }

  private var headers: [String: String] {
    ["Authorization": "Bearer \(key)", "anthropic-version": "2026-10-21"]
  }

  func answer(_ prompt: Prompt) -> AsyncThrowingStream<String, any Error> {
    let model = name(for: prompt.task)
    let headers = headers
    return Asking.stream(
      model: model, thinking: traits.thinking(model), memory: memory, transport: transport,
      events: MessageEvents(provider: provider, model: model),
      request: { thinking in
        // The tokens of the thinking count too.
        let room = thinking == .off ? 0 : 8000
        var body: [String: JSON] = [
          "model": .string(model), "max_tokens": .number(Double(prompt.outputTokens + room)),
          "system": .string(prompt.system), "stream": true,
          "messages": [["role": "user", "content": .string(prompt.user)]],
        ]
        var output: [String: JSON] = [:]
        switch thinking {
        case .unsaid: break
        case .off: body["thinking"] = ["type": "disabled"]
        case .level(let level): output["effort"] = .string(level)
        }
        if let schema = prompt.schema { output["format"] = ["type": "json_schema", "schema": schema] }
        if !output.isEmpty { body["output_config"] = .object(output) }
        return ModelRequest(
          path: "/v1/messages", headers: headers, body: .object(body), limit: prompt.limit(thinks: thinking != .off))
      },
      problem: { status, headers, body in
        MessageEvents.problem(provider, model, status: status, headers: headers, body.error)
      })
  }

  func models() async throws -> [ModelInfo] {
    let reply = try await transport.send(
      ModelRequest(method: "GET", path: "/v1/models?limit=1000", headers: headers, limit: .seconds(15)))
    let body = try await reply.json()
    guard reply.status == 200 else {
      throw MessageEvents.problem(provider, "", status: reply.status, headers: reply.headers, body.error)
    }
    let models = body.data.array.compactMap { row -> ModelInfo? in
      guard let id = row.id.string, id.hasPrefix("claude-") else { return nil }
      if !row.capabilities.isNull {
        let canTurnOff = Self.supports(row.capabilities.thinking.types.disabled)
        let hasEffort = Self.supports(row.capabilities.effort.low)
        traits.learn(id, canTurnOff ? .off : hasEffort ? .level("low") : .unsaid)
      }
      return ModelInfo(id: id, name: row.display_name.string ?? id, detail: Self.detail(id))
    }
    return ModelList.sorted(models, for: provider)
  }

  private static func supports(_ field: JSON) -> Bool { field.bool ?? field.supported.bool ?? false }

  private static func detail(_ id: String) -> String {
    if id.contains("haiku") { return "Fast" }
    if id.contains("sonnet") { return "Balanced" }
    return id.contains("opus") || id.contains("fable") ? "Best, slower" : ""
  }
}

/// The events of a Messages answer, from Anthropic or from the engine of a computer.
struct MessageEvents: AnswerEvents {
  var provider: Provider
  var model: String
  private(set) var isWhole = false

  init(provider: Provider, model: String) {
    self.provider = provider
    self.model = model
  }

  mutating func read(_ event: ServerEvent) throws(WritingProblem) -> String? {
    guard let json = try? JSON(text: event.data) else { return nil }
    switch json.type.string {
    // Thinking comes as a delta of another type.
    case "content_block_delta": return json.delta.type.string == "text_delta" ? json.delta.text.string : nil
    case "message_delta":
      switch json.delta.stop_reason.string {
      case "refusal": throw .declined
      case "max_tokens", "model_context_window_exceeded": throw .textTooLong
      case "schema_enforcement_failed": throw .badAnswer
      default: return nil
      }
    case "message_stop":
      isWhole = true
      return nil
    case "error": throw Self.problem(provider, model, status: 200, headers: [:], json.error)
    default: return nil
    }
  }

  static func problem(
    _ provider: Provider, _ model: String, status: Int, headers: [String: String], _ error: JSON
  ) -> WritingProblem {
    let words = error.message.string?.lowercased() ?? ""
    // A limit on the money comes with the status of a wrong request, or of too many requests.
    if words.contains("credit balance") || words.contains("api usage limits")
      || error.details.error_code.string == "enforced_spend_limit_reached"
    {
      return .noCredit(provider)
    }
    if words.contains("prompt is too long") || words.contains("context window") || words.contains("context length") {
      return .textTooLong
    }
    if words.contains("not scoped to a workspace") {
      return .other("This key is for a whole organization. Make one for a single workspace.")
    }
    return switch (status, error.type.string) {
    case (401, _), (_, "authentication_error"): .wrongKey(provider)
    case (402, _), (_, "billing_error"): .noCredit(provider)
    case (403, _), (_, "permission_error"):
      words.contains("region") || words.contains("country")
        ? .regionNotSupported(provider) : .other("The key has no access to this model.")
    case (404, _), (_, "not_found_error"): .modelNotFound(provider, model: model)
    case (413, _), (_, "request_too_large"): .textTooLong
    case (429, _), (_, "rate_limit_error"): .rateLimited(provider, retryAfter: WebProblem.retryAfter(headers))
    case (504, _), (_, "timeout_error"): .timeout
    case (500..., _), (_, "overloaded_error"), (_, "api_error"): .overloaded(provider)
    default: .other("The model did not take the request (\(status)).")
    }
  }
}

enum ModelList {
  /// The two that Legato takes by itself first, then the order of the provider.
  static func sorted(_ models: [ModelInfo], for provider: Provider) -> [ModelInfo] {
    var seen: Set<String> = []
    let marked = models.filter { seen.insert($0.id).inserted }.map { model in
      var model = model
      model.isDefaultForChecks = model.id == provider.defaultModel(for: .check)
      model.isDefaultForRewrites = model.id == provider.defaultModel(for: .rewrite)
      return model
    }
    return marked.filter { $0.isDefaultForChecks } + marked.filter { $0.isDefaultForRewrites && !$0.isDefaultForChecks }
      + marked.filter { !$0.isDefaultForChecks && !$0.isDefaultForRewrites }
  }
}

extension Provider {
  /// The picked model, or the one that Legato takes by itself.
  func model(for task: Prompt.Task, _ choice: ModelChoice) -> String {
    (task == .check ? choice.check : choice.rewrite) ?? defaultModel(for: task) ?? ""
  }

  /// Nil for a computer: it has a model of its own.
  func defaultModel(for task: Prompt.Task) -> String? {
    switch (self, task) {
    case (.portato, _): nil
    case (.claude, .check): "claude-haiku-5-5"
    case (.claude, .rewrite): "claude-sonnet-5-6"
    case (.openAI, .check): "gpt-6-luna"
    case (.openAI, .rewrite): "gpt-6.1-terra"
    case (.gemini, .check): "gemini-3.5-flash-lite"
    case (.gemini, .rewrite): "gemini-helium"
    }
  }
}
