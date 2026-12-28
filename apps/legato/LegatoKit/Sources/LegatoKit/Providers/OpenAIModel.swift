import Foundation
import PortatoKit

/// The Responses API of OpenAI.
struct OpenAIModel: TextModel {
  static let address = "https://api.openai.com"
  let provider = Provider.openAI
  let format = AnswerFormat.schema
  let width = 2

  var key: String
  var choice: ModelChoice
  var transport: any ModelTransport
  var memory = ThinkingMemory()

  func name(for task: Prompt.Task) -> String { provider.model(for: task, choice) }

  private var headers: [String: String] { ["Authorization": "Bearer \(key)"] }

  /// Only these two take `none`. Another model answers it with an error.
  static func thinking(_ model: String) -> Thinking {
    let takesNone = ["gpt-6-luna", "gpt-6.1-terra"].contains { model == $0 || model.hasPrefix($0 + "-") }
    return .level(takesNone ? "none" : "low")
  }

  func answer(_ prompt: Prompt) -> AsyncThrowingStream<String, any Error> {
    let model = name(for: prompt.task)
    let headers = headers
    return Asking.stream(
      model: model, thinking: Self.thinking(model), memory: memory, transport: transport,
      events: ResponseEvents(model: model),
      request: { thinking in
        var body: [String: JSON] = [
          "model": .string(model), "instructions": .string(prompt.system), "input": .string(prompt.user),
          "store": false, "stream": true,
        ]
        if case .level(let level) = thinking { body["reasoning"] = ["effort": .string(level)] }
        if let schema = prompt.schema {
          body["text"] = ["format": ["type": "json_schema", "name": "check", "strict": true, "schema": schema]]
        }
        return ModelRequest(
          path: "/v1/responses", headers: headers, body: .object(body),
          limit: prompt.limit(thinks: thinking != .level("none")))
      },
      problem: { status, headers, body in
        ResponseEvents.problem(model, status: status, headers: headers, body.error)
      })
  }

  func models() async throws -> [ModelInfo] {
    // Without a limit in the request, this is the whole list.
    let reply = try await transport.send(
      ModelRequest(method: "GET", path: "/v1/models", headers: headers, limit: .seconds(15)))
    let body = try await reply.json()
    guard reply.status == 200 else {
      // A good key, with no permission to read this list.
      if body.error.message.string?.contains("api.model.read") == true {
        let own = [Prompt.Task.check, .rewrite].compactMap { provider.defaultModel(for: $0) }
        return ModelList.sorted(own.compactMap(Self.info), for: provider)
      }
      throw ResponseEvents.problem("", status: reply.status, headers: reply.headers, body.error)
    }
    // The newest version first. The list goes by the day of the release, and a small model can come after a larger one.
    let models = body.data.array.compactMap(\.id.string).compactMap(Self.info)
      .sorted { $0.id.compare($1.id, options: .numeric) == .orderedDescending }
    return ModelList.sorted(models, for: provider)
  }

  /// The list has only ids, also of models for pictures and speech. So only the known families of text models show.
  static func info(_ id: String) -> ModelInfo? {
    let words = id.split(separator: "-").map(String.init)
    let families = [
      "luna": "Fast", "mini": "Fast", "nano": "Fast", "terra": "Balanced", "sol": "Best, slower",
      "astra": "Best, slower",
    ]
    guard words.count >= 2, words[0] == "gpt", let major = Int(words[1].prefix { $0.isWholeNumber }), major >= 5,
      words[1].allSatisfy({ $0.isWholeNumber || $0 == "." }), words[2...].allSatisfy({ families[$0] != nil })
    else { return nil }
    let name = (["GPT-\(words[1])"] + words[2...].map(\.capitalized)).joined(separator: " ")
    return ModelInfo(id: id, name: name, detail: words.dropFirst(2).first.flatMap { families[$0] } ?? "")
  }
}

struct ResponseEvents: AnswerEvents {
  var model: String
  private(set) var isWhole = false

  init(model: String) { self.model = model }

  mutating func read(_ event: ServerEvent) throws(WritingProblem) -> String? {
    guard let json = try? JSON(text: event.data) else { return nil }
    switch json.type.string {
    case "response.output_text.delta": return json.delta.string
    case "response.refusal.delta": throw .declined
    case "response.completed": isWhole = true
    case "response.incomplete":
      throw json.response.incomplete_details.reason.string == "content_filter" ? .declined : .textTooLong
    case "response.failed": throw Self.problem(model, status: 200, headers: [:], json.response.error)
    case "error": throw Self.problem(model, status: 200, headers: [:], json.error.isNull ? json : json.error)
    default: break
    }
    return nil
  }

  static func problem(_ model: String, status: Int, headers: [String: String], _ error: JSON) -> WritingProblem {
    let provider = Provider.openAI
    let code = error.code.string ?? error.type.string ?? ""
    if code == "credit_balance_exhausted" || code == "insufficient_quota" { return .noCredit(provider) }
    // `rate_limit_exceeded` is a pause. The other limits are those of the money of a project or an organization.
    if code.hasSuffix("_limit_exceeded"), code != "rate_limit_exceeded" { return .noCredit(provider) }
    // An input that a safety check stopped. `invalid_prompt` is also the code of an input with a mistake.
    let isBlocked = code == "invalid_prompt" && error.message.string?.lowercased().contains("policy") == true
    if isBlocked || code.hasSuffix("_policy") || code.hasSuffix("_policy_violation") { return .declined }
    return switch (status, code) {
    case (_, "context_length_exceeded"), (413, _): .textTooLong
    case (_, "model_not_found"), (404, _): .modelNotFound(provider, model: model)
    case (_, "missing_scope"): .other("The key has no access to this model.")
    case (401, _), (_, "invalid_api_key"): .wrongKey(provider)
    case (403, _):
      code.contains("region") ? .regionNotSupported(provider) : .other("The key has no access to this model.")
    case (429, _), (_, "rate_limit_exceeded"): .rateLimited(provider, retryAfter: WebProblem.retryAfter(headers))
    case (500..., _), (_, "server_error"), (_, "server_is_overloaded"): .overloaded(provider)
    default: .other("The model did not take the request (\(status)).")
    }
  }
}
