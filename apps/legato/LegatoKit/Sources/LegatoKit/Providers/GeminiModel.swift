import Foundation
import PortatoKit

/// The Interactions API of Google.
struct GeminiModel: TextModel {
  static let address = "https://generativelanguage.googleapis.com"
  let provider = Provider.gemini
  let format = AnswerFormat.schema
  let width = 2

  var key: String
  var choice: ModelChoice
  var transport: any ModelTransport
  var memory = ThinkingMemory()

  func name(for task: Prompt.Task) -> String { provider.model(for: task, choice) }

  private var headers: [String: String] { ["x-goog-api-key": key] }

  static func thinking(_ model: String) -> Thinking {
    let takesMinimal = ["gemini-3.5-flash-lite", "gemini-helium"].contains { model == $0 || model.hasPrefix($0 + "-") }
    return .level(takesMinimal ? "minimal" : "low")
  }

  func answer(_ prompt: Prompt) -> AsyncThrowingStream<String, any Error> {
    let model = name(for: prompt.task)
    let headers = headers
    return Asking.stream(
      model: model, thinking: Self.thinking(model), memory: memory, transport: transport,
      events: InteractionEvents(model: model),
      request: { thinking in
        var body: [String: JSON] = [
          "model": .string(model), "system_instruction": .string(prompt.system), "input": .string(prompt.user),
          "store": false, "stream": true,
        ]
        if case .level(let level) = thinking { body["generation_config"] = ["thinking_level": .string(level)] }
        if let schema = prompt.schema {
          body["response_format"] = ["type": "text", "mime_type": "application/json", "schema": schema]
        }
        return ModelRequest(
          path: "/v1beta/interactions", headers: headers, body: .object(body),
          limit: prompt.limit(thinks: thinking != .level("minimal")))
      },
      problem: { status, headers, body in
        // Google puts the error of a streamed request in a list.
        InteractionEvents.problem(model, status: status, headers: headers, (body.array.first ?? body).error)
      })
  }

  func models() async throws -> [ModelInfo] {
    let reply = try await transport.send(
      ModelRequest(method: "GET", path: "/v1beta/models?pageSize=1000", headers: headers, limit: .seconds(15)))
    let body = try await reply.json()
    guard reply.status == 200 else {
      throw InteractionEvents.problem("", status: reply.status, headers: reply.headers, body.error)
    }
    return ModelList.sorted(body.models.array.compactMap(Self.info), for: provider)
  }

  static func info(_ row: JSON) -> ModelInfo? {
    guard let name = row.name.string, name.hasPrefix("models/gemini-"),
      row.supportedGenerationMethods.array.contains(where: {
        $0.string == "generateContent" || $0.string?.lowercased().contains("interaction") == true
      })
    else { return nil }
    let id = String(name.dropFirst("models/".count))
    let others = [
      "image", "banana", "omni", "tts", "audio", "transcribe", "live", "embedding", "robotics", "computer", "vision",
      "decision",
    ]
    guard !id.split(separator: "-").contains(where: { others.contains(String($0)) }) else { return nil }
    let detail = id.contains("flash") ? "Fast" : id.contains("pro") ? "Best, slower" : ""
    return ModelInfo(id: id, name: row.displayName.string ?? id, detail: detail)
  }
}

struct InteractionEvents: AnswerEvents {
  var model: String
  private(set) var isWhole = false
  /// A step can also be a thought.
  private var isAnswerStep = false

  init(model: String) { self.model = model }

  mutating func read(_ event: ServerEvent) throws(WritingProblem) -> String? {
    // The last event is `[DONE]`.
    guard let json = try? JSON(text: event.data) else { return nil }
    switch json.event_type.string {
    case "step.start":
      isAnswerStep = json.step.type.string == "model_output"
      guard isAnswerStep else { return nil }
      return json.step.content.array.filter { $0.type.string == "text" }.compactMap(\.text.string).joined()
    case "step.delta":
      return isAnswerStep && json.delta.type.string == "text" ? json.delta.text.string : nil
    case "interaction.completed":
      switch json.interaction.status.string {
      case "completed", nil: isWhole = true
      case "incomplete": throw .textTooLong
      default: throw .badAnswer
      }
    case "error": throw Self.problem(model, status: 200, headers: [:], json.error)
    default: break
    }
    return nil
  }

  static func problem(_ model: String, status: Int, headers: [String: String], _ error: JSON) -> WritingProblem {
    let provider = Provider.gemini
    let words = error.message.string?.lowercased() ?? ""
    if words.contains("api key not valid") || words.contains("api key expired") { return .wrongKey(provider) }
    if words.contains("location is not supported") { return .regionNotSupported(provider) }
    if words.contains("token count") || words.contains("maximum number of tokens") { return .textTooLong }
    return switch (error.code.string, status) {
    case ("safety", _), ("recitation", _), ("language", _), ("prohibited_content", _), ("spii", _), ("blocklist", _),
      ("content_blocked", _):
      .declined
    case ("gateway_timeout", _), ("deadline_exceeded", _): .timeout
    case ("authentication", _), ("permission_denied", _), (_, 401), (_, 403): .wrongKey(provider)
    case ("payment_required", _), ("quota_exceeded", _), (_, 402): .noCredit(provider)
    case ("rate_limit_exceeded", _), ("too_many_requests", _), (_, 429):
      .rateLimited(provider, retryAfter: WebProblem.retryAfter(headers))
    case ("model_not_found", _), (_, 404): .modelNotFound(provider, model: model)
    case ("service_unavailable", _), ("api_error", _), (_, 500...): .overloaded(provider)
    default: .other("The model did not take the request (\(status)).")
    }
  }
}
