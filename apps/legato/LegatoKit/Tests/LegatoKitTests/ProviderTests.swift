import Foundation
import Testing

@testable import LegatoKit
@testable import PortatoKit

private let check = Prompt(
  task: .check, system: "SYSTEM", user: "USER", schema: CheckPrompt.answerSchema(.standard), outputTokens: 600,
  temperature: 0)
private let rewrite = Prompt(task: .rewrite, system: "SYSTEM", user: "USER", outputTokens: 900, temperature: 0.3)

private func error(_ status: Int, _ body: String, _ headers: [String: String] = [:]) -> Recorded {
  Recorded(status: status, headers: headers, body: body)
}

private func isWithoutSampling(_ body: JSON) -> Bool {
  body.temperature.isNull && body.top_p.isNull && body.top_k.isNull
}

struct ClaudeTests {
  private let good = Recorded.events([
    #"{"type":"message_start","message":{"id":"a"}}"#,
    #"{"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}"#,
    #"{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"secret"}}"#,
    #"{"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"Hé"}}"#, #"{"type":"ping"}"#,
    #"{"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"llo 你"}}"#,
    #"{"type":"message_delta","delta":{"stop_reason":"end_turn"}}"#, #"{"type":"message_stop"}"#,
  ])

  private func model(_ transport: FakeTransport, _ choice: ModelChoice = ModelChoice()) -> ClaudeModel {
    ClaudeModel(key: "KEY", choice: choice, transport: transport)
  }

  @Test func aCheckGoesToHaikuWithoutThinking() async throws {
    let transport = FakeTransport([good])
    let (pieces, problem) = await model(transport).answer(check).all()
    #expect(pieces.joined() == "Héllo 你" && problem == nil)
    let request = try #require(transport.requests.first)
    #expect(request.path == "/v1/messages" && request.limit == .seconds(20))
    #expect(request.headers == ["Authorization": "Bearer KEY", "anthropic-version": "2026-10-21"])
    let body = try #require(request.body)
    #expect(body.model.string == "claude-haiku-5-5")
    #expect(body.thinking.type.string == "disabled" && body.output_config.effort.isNull)
    #expect(body.output_config.format.type.string == "json_schema" && !body.output_config.format.schema.isNull)
    #expect(body.system.string == "SYSTEM" && body.stream.bool == true && isWithoutSampling(body))
  }

  @Test func aRewriteGoesToSonnetWithTheLowestEffort() async throws {
    let transport = FakeTransport([good])
    _ = await model(transport).answer(rewrite).all()
    let body = try #require(transport.requests.first?.body)
    #expect(body.model.string == "claude-sonnet-5-6")
    #expect(body.thinking.isNull && body.output_config.effort.string == "low" && body.output_config.format.isNull)
  }

  /// The stream of a model that thinks can be silent for 30 seconds.
  @Test(arguments: [("claude-haiku-5-5", 20), ("claude-sonnet-5-6", 60), ("claude-opus-5-6", 60)])
  func aCheckWaitsLongerForAModelThatThinks(_ id: String, _ seconds: Int) async {
    let transport = FakeTransport([good])
    _ = await model(transport, ModelChoice(check: id)).answer(check).all()
    #expect(transport.requests.map(\.limit) == [.seconds(seconds)])
  }

  @Test func aModelThatRefusesTheFieldIsAskedOnceMoreWithoutIt() async {
    let refused = error(400, #"{"error":{"type":"invalid_request_error","message":"thinking.type: not supported"}}"#)
    let transport = FakeTransport([refused, good, good])
    let model = model(transport)
    #expect(await model.answer(check).all().values.joined() == "Héllo 你")
    #expect(transport.requests.map { $0.body?.thinking.isNull } == [false, true])
    _ = await model.answer(check).all()
    #expect(transport.requests.count == 3 && transport.requests[2].body?.thinking.isNull == true)
  }

  @Test func theListOfTheModelsSaysHowToTurnThinkingOff() async throws {
    let list = Recorded(
      body: """
        {"data":[
          {"id":"claude-opus-5-6","display_name":"Claude Opus 5.6","capabilities":{"effort":{"low":{"supported":true}},
           "thinking":{"types":{"disabled":{"supported":false}}}}},
          {"id":"claude-haiku-4-5","display_name":"Claude Haiku 4.5","capabilities":{"effort":{"low":false},
           "thinking":{"types":{"disabled":true}}}},
          {"id":"claude-sonnet-5-6","display_name":"Claude Sonnet 5.6"},
          {"id":"claude-haiku-5-5","display_name":"Claude Haiku 5.5"}]}
        """)
    let transport = FakeTransport([list, good])
    let model = model(transport, ModelChoice(check: "claude-haiku-4-5"))
    let models = try await model.models()
    #expect(models.map(\.id) == ["claude-haiku-5-5", "claude-sonnet-5-6", "claude-opus-5-6", "claude-haiku-4-5"])
    #expect(models[0].isDefaultForChecks && models[1].isDefaultForRewrites && models[2].name == "Claude Opus 5.6")
    _ = await model.answer(check).all()
    #expect(transport.requests[1].body?.thinking.type.string == "disabled")
  }

  @Test(arguments: [
    (401, #"{"error":{"type":"authentication_error","message":"invalid"}}"#, WritingProblem.wrongKey(.claude)),
    (402, #"{"error":{"type":"billing_error","message":"pay"}}"#, .noCredit(.claude)),
    (400, #"{"error":{"type":"invalid_request_error","message":"Your credit balance is too low"}}"#, .noCredit(.claude)),
    (400, #"{"error":{"type":"invalid_request_error","message":"You have reached your specified API usage limits."}}"#,
      .noCredit(.claude)),
    (429, #"{"error":{"type":"rate_limit_error","details":{"error_code":"enforced_spend_limit_reached"}}}"#,
      .noCredit(.claude)),
    (400, #"{"error":{"type":"invalid_request_error","message":"prompt is too long: 9 tokens"}}"#, .textTooLong),
    (400,
      #"{"error":{"type":"invalid_request_error","message":"This API key is not scoped to a workspace, so this …"}}"#,
      .other("This key is for a whole organization. Make one for a single workspace.")),
    (404, #"{"error":{"type":"not_found_error","message":"model"}}"#,
      .modelNotFound(.claude, model: "claude-haiku-5-5")),
    (429, #"{"error":{"type":"rate_limit_error","message":"slow"}}"#,
      .rateLimited(.claude, retryAfter: .seconds(12))),
    (529, #"{"error":{"type":"overloaded_error","message":"busy"}}"#, .overloaded(.claude)),
    (500, "<html>", .overloaded(.claude)),
  ])
  func errorsHaveAName(_ status: Int, _ body: String, _ wanted: WritingProblem) async {
    let transport = FakeTransport([error(status, body, ["retry-after": "12"])])
    #expect(await model(transport).answer(check).all().problem == wanted)
    #expect(transport.requests.count == 1)
  }

  @Test(arguments: [
    (#"{"type":"message_delta","delta":{"stop_reason":"refusal"}}"#, WritingProblem.declined),
    (#"{"type":"message_delta","delta":{"stop_reason":"max_tokens"}}"#, .textTooLong),
    (#"{"type":"message_delta","delta":{"stop_reason":"schema_enforcement_failed"}}"#, .badAnswer),
    (#"{"type":"error","error":{"type":"overloaded_error","message":"busy"}}"#, .overloaded(.claude)),
    // The connection ended before the answer did.
    (#"{"type":"ping"}"#, .badAnswer),
  ])
  func anAnswerCanEndBadly(_ event: String, _ wanted: WritingProblem) async {
    #expect(await model(FakeTransport([.events([event])])).answer(check).all().problem == wanted)
  }
}

struct OpenAITests {
  private let good = Recorded.events([
    #"{"type":"response.created","response":{}}"#, #"{"type":"response.output_text.delta","delta":"Hel"}"#,
    #"{"type":"response.output_text.delta","delta":"lo"}"#, #"{"type":"response.completed","response":{}}"#,
  ])
  private func model(_ transport: FakeTransport, _ choice: ModelChoice = ModelChoice()) -> OpenAIModel {
    OpenAIModel(key: "KEY", choice: choice, transport: transport)
  }

  @Test func theBodyOfACheck() async throws {
    let transport = FakeTransport([good])
    #expect(await model(transport).answer(check).all().values.joined() == "Hello")
    let request = try #require(transport.requests.first)
    #expect(request.path == "/v1/responses" && request.headers["Authorization"] == "Bearer KEY")
    let body = try #require(request.body)
    #expect(body.model.string == "gpt-6-luna" && body.instructions.string == "SYSTEM" && body.input.string == "USER")
    #expect(body.reasoning.effort.string == "none" && body.store.bool == false && isWithoutSampling(body))
    #expect(body.text.format.type.string == "json_schema" && body.text.format.name.string == "check")
    #expect(body.text.format.strict.bool == true)
  }

  @Test(arguments: [("gpt-6-luna", "none"), ("gpt-6.1-terra", "none"), ("gpt-6.2-sol", "low"), ("gpt-6-lunar", "low")])
  func theEffortFitsTheModel(_ id: String, _ effort: String) async {
    #expect(OpenAIModel.thinking(id) == .level(effort))
    let transport = FakeTransport([good])
    _ = await model(transport, ModelChoice(check: id)).answer(check).all()
    #expect(transport.requests.map(\.limit) == [.seconds(effort == "none" ? 20 : 60)])
  }

  @Test(arguments: [
    (401, #"{"error":{"code":"invalid_api_key","type":"invalid_request_error","message":""}}"#,
      WritingProblem.wrongKey(.openAI)),
    (429, #"{"error":{"code":"credit_balance_exhausted","message":""}}"#, .noCredit(.openAI)),
    (429, #"{"error":{"code":"project_spend_limit_exceeded","message":""}}"#, .noCredit(.openAI)),
    (429, #"{"error":{"code":"rate_limit_exceeded","message":""}}"#, .rateLimited(.openAI, retryAfter: .seconds(12))),
    (503, #"{"error":{"message":"busy"}}"#, .overloaded(.openAI)),
    (404, #"{"error":{"code":"model_not_found","message":""}}"#, .modelNotFound(.openAI, model: "gpt-6-luna")),
    (400, #"{"error":{"code":"context_length_exceeded","message":""}}"#, .textTooLong),
    (403, #"{"error":{"code":"unsupported_country_region_territory","message":""}}"#, .regionNotSupported(.openAI)),
    (403, #"{"error":{"code":null,"message":""}}"#, .other("The key has no access to this model.")),
    (401, #"{"error":{"code":"missing_scope","message":""}}"#, .other("The key has no access to this model.")),
    (400, #"{"error":{"code":"invalid_prompt","message":"Your prompt was flagged by our usage policy."}}"#, .declined),
    (400, #"{"error":{"code":"invalid_prompt","message":"The input is empty."}}"#,
      .other("The model did not take the request (400).")),
    (403, #"{"error":{"code":"misalignment_policy_violation","message":""}}"#, .declined),
  ])
  func errorsHaveAName(_ status: Int, _ body: String, _ wanted: WritingProblem) async {
    let transport = FakeTransport([error(status, body, ["retry-after": "12"])])
    #expect(await model(transport).answer(check).all().problem == wanted)
  }

  @Test(arguments: [
    (#"{"type":"response.refusal.delta","delta":"I"}"#, WritingProblem.declined),
    (#"{"type":"response.incomplete","response":{"incomplete_details":{"reason":"max_output_tokens"}}}"#, .textTooLong),
    (#"{"type":"response.failed","response":{"error":{"code":"server_error","message":""}}}"#, .overloaded(.openAI)),
    (#"{"type":"response.failed","response":{"error":{"code":"bio_policy","message":""}}}"#, .declined),
    (#"{"type":"error","code":"rate_limit_exceeded","message":""}"#, .rateLimited(.openAI, retryAfter: nil)),
  ])
  func anAnswerCanEndBadly(_ event: String, _ wanted: WritingProblem) async {
    #expect(await model(FakeTransport([.events([event])])).answer(check).all().problem == wanted)
  }

  @Test(arguments: [401, 403])
  func aKeyThatMayOnlyWriteIsAGoodKey(_ status: Int) async throws {
    let body = #"{"error":{"code":"missing_scope","message":"Missing scopes: api.model.read."}}"#
    let models = try await model(FakeTransport([error(status, body)])).models()
    #expect(models.map(\.id) == ["gpt-6-luna", "gpt-6.1-terra"])
    #expect(models[0].isDefaultForChecks && models[1].isDefaultForRewrites)
  }

  @Test(arguments: [("gpt-6.3-astra", "GPT-6.3 Astra"), ("gpt-6.2-sol", "GPT-6.2 Sol"), ("gpt-6-astra-image", nil)])
  func eachFamilyThatWritesIsInTheList(_ id: String, _ name: String?) { #expect(OpenAIModel.info(id)?.name == name) }

  @Test func theListHasOnlyTextModels() async throws {
    let ids = ["gpt-6-luna", "gpt-image-3", "whisper-1", "gpt-6.2-sol", "gpt-6.1-terra", "gpt-6-luna-tts"]
    let rows = ids.map { #"{"id":"\#($0)"}"# }.joined(separator: ",")
    let transport = FakeTransport([Recorded(body: #"{"data":[\#(rows)],"has_more":false}"#)])
    let models = try await model(transport).models()
    #expect(models.map(\.id) == ["gpt-6-luna", "gpt-6.1-terra", "gpt-6.2-sol"])
    #expect(models[0].name == "GPT-6 Luna")
    #expect(transport.requests.map(\.path) == ["/v1/models"])
  }
}

struct GeminiTests {
  private let good = Recorded.events([
    #"{"event_type":"interaction.start"}"#, #"{"event_type":"step.start","step":{"type":"thought"}}"#,
    #"{"event_type":"step.delta","delta":{"type":"text","text":"secret"}}"#,
    #"{"event_type":"step.start","step":{"type":"model_output","content":[{"type":"text","text":"He"}]}}"#,
    #"{"event_type":"step.delta","delta":{"type":"text","text":"llo"}}"#,
    #"{"event_type":"interaction.completed","interaction":{"status":"completed"}}"#, "[DONE]",
  ])
  private func model(_ transport: FakeTransport) -> GeminiModel {
    GeminiModel(key: "KEY", choice: ModelChoice(), transport: transport)
  }

  @Test func theBodyOfACheck() async throws {
    let transport = FakeTransport([good])
    let (pieces, problem) = await model(transport).answer(check).all()
    #expect(pieces.joined() == "Hello" && problem == nil)
    let request = try #require(transport.requests.first)
    #expect(request.path == "/v1beta/interactions" && request.headers == ["x-goog-api-key": "KEY"])
    let body = try #require(request.body)
    #expect(body.model.string == "gemini-3.5-flash-lite" && body.system_instruction.string == "SYSTEM")
    #expect(body.generation_config.thinking_level.string == "minimal" && body.store.bool == false)
    #expect(body.response_format.mime_type.string == "application/json" && isWithoutSampling(body))
    #expect(isWithoutSampling(body.generation_config))
  }

  /// The real answer to a wrong key, without its details.
  @Test func aWrongKeyComesInAList() async {
    let body =
      #"[{"error":{"code":400,"message":"API key not valid. Please pass a valid API key.","status":"INVALID_ARGUMENT"}}]"#
    #expect(await model(FakeTransport([error(400, body)])).answer(check).all().problem == .wrongKey(.gemini))
  }

  @Test(arguments: [("gemini-helium", "minimal"), ("gemini-3.5-pro", "low")])
  func theLevelFitsTheModel(_ id: String, _ level: String) async {
    #expect(GeminiModel.thinking(id) == .level(level))
    let transport = FakeTransport([good])
    let model = GeminiModel(key: "KEY", choice: ModelChoice(check: id), transport: transport)
    _ = await model.answer(check).all()
    #expect(transport.requests.map(\.limit) == [.seconds(level == "minimal" ? 20 : 60)])
  }

  @Test(arguments: [
    (401, "authentication", WritingProblem.wrongKey(.gemini)), (402, "payment_required", .noCredit(.gemini)),
    (403, "permission_denied", .wrongKey(.gemini)), (429, "quota_exceeded", .noCredit(.gemini)),
    (429, "rate_limit_exceeded", .rateLimited(.gemini, retryAfter: .seconds(12))),
    (503, "service_unavailable", .overloaded(.gemini)),
    (404, "model_not_found", .modelNotFound(.gemini, model: "gemini-3.5-flash-lite")),
  ])
  func errorsHaveAName(_ status: Int, _ code: String, _ wanted: WritingProblem) async {
    let body = #"{"error":{"code":"\#(code)","message":""}}"#
    let transport = FakeTransport([error(status, body, ["retry-after": "12"])])
    #expect(await model(transport).answer(check).all().problem == wanted)
    let event = Recorded.events([#"{"event_type":"error","error":{"code":"\#(code)","message":""}}"#])
    let late = await model(FakeTransport([event])).answer(check).all().problem
    #expect(late == (code == "rate_limit_exceeded" ? .rateLimited(.gemini, retryAfter: nil) : wanted))
  }

  /// With `stream`, these come as an event of an answer with status 200.
  @Test(arguments: [
    ("safety", WritingProblem.declined), ("recitation", .declined), ("language", .declined), ("spii", .declined),
    ("prohibited_content", .declined), ("blocklist", .declined), ("content_blocked", .declined),
    ("gateway_timeout", .timeout), ("deadline_exceeded", .timeout), ("api_error", .overloaded(.gemini)),
    ("too_many_requests", .rateLimited(.gemini, retryAfter: nil)),
  ])
  func anAnswerCanEndBadly(_ code: String, _ wanted: WritingProblem) async {
    let event = Recorded.events([#"{"event_type":"error","error":{"code":"\#(code)","message":""}}"#])
    #expect(await model(FakeTransport([event])).answer(check).all().problem == wanted)
  }

  @Test func theListHasOnlyTextModels() async throws {
    let rows = [
      "gemini-3.5-pro", "gemini-3.5-flash-image", "gemini-helium", "gemini-3.5-flash-lite", "embedding-2",
      "gemini-nano-banana-3", "gemini-omni-1.2-flash", "gemini-3.5-transcribe", "gemini-decision-2",
    ].map {
      #"{"name":"models/\#($0)","displayName":"\#($0) name","supportedGenerationMethods":["generateContent"]}"#
    }
    let transport = FakeTransport([Recorded(body: #"{"models":[\#(rows.joined(separator: ","))]}"#)])
    let models = try await model(transport).models()
    #expect(models.map(\.id) == ["gemini-3.5-flash-lite", "gemini-helium", "gemini-3.5-pro"])
    #expect(models[1].name == "gemini-helium name")
  }
}

struct PortatoTests {
  private let good = Recorded.events([
    #"{"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"secret"}}"#,
    #"{"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":"OK"}}"#, #"{"type":"message_stop"}"#,
  ])
  private let list = Recorded(
    body: """
      {"data":[
        {"id":"alpha-8b","base":"Alpha 8B","reasoningEfforts":[{"value":"low"},{"value":"high"}]},
        {"id":"beta-35b-Q4","base":"Beta 35B","variant":"Q4","reasoningEfforts":[{"value":"none"},{"value":"max"}]},
        {"id":"speech","modality":"audio","task":"asr"},{"id":"gamma","base":"Gamma"},
        {"id":"judge","model_family":"clairic"},{"id":"judge-2","model_family":"clef"}]}
      """)
  private func health(_ resident: String, last: String = "null", status: String = "ok") -> Recorded {
    Recorded(
      body: #"{"status":"\#(status)","models":{"resident":[\#(resident)]},"lastLoad":\#(last),"work":{"writerActive":false}}"#)
  }
  private func model(_ transport: FakeTransport, _ choice: ModelChoice = ModelChoice()) -> PortatoModel {
    PortatoModel(
      hostId: "h", hostName: "Studio", choice: choice, transport: transport, engine: PortatoEngine())
  }
  private func question(_ transport: FakeTransport) throws -> JSON {
    try #require(transport.requests.last { $0.path == "/v1/messages" }?.body)
  }

  @Test func withoutAPickedModelTheLoadedOneAnswers() async throws {
    let transport = FakeTransport(byPath: [
      "/v1/models": list, "/v1/health": health(#""beta-35b-Q4","legato""#, last: "{}"), "/v1/messages": good,
    ])
    #expect(await model(transport).answer(check).all().values == ["OK"])
    let body = try question(transport)
    // Never the name of the loaded model: that could bring it back after the person changed it.
    #expect(body.model.string == "legato")
    #expect(body.thinking.type.string == "disabled" && body.extra_body.reasoning_effort.string == "none")
    #expect(body.output_config.isNull && body.temperature.double == 0)
  }

  @Test func aModelThatAlwaysThinksGetsItsLowestLevel() async throws {
    let transport = FakeTransport(byPath: [
      "/v1/models": list, "/v1/health": health(#""alpha-8b""#, last: "{}"), "/v1/messages": good,
    ])
    _ = await model(transport).answer(check).all()
    let body = try question(transport)
    #expect(body.thinking.isNull && body.extra_body.reasoning_effort.string == "low")
  }

  /// The levels of a model, and what a rewrite asks for. Nil: thinking is off.
  @Test(arguments: [
    (["none", "low", "high"], "low" as String?), (["none", "max"], nil), (["low", "high"], "low"), (["high"], "high"),
    ([], nil),
  ])
  func aRewriteThinksALittle(_ levels: [String], _ wanted: String?) async throws {
    let efforts = levels.map { #"{"value":"\#($0)"}"# }.joined(separator: ",")
    let transport = FakeTransport(byPath: [
      "/v1/models": Recorded(body: #"{"data":[{"id":"delta-9b","reasoningEfforts":[\#(efforts)]}]}"#),
      "/v1/health": health(#""delta-9b""#, last: "{}"), "/v1/messages": good,
    ])
    _ = await model(transport).answer(rewrite).all()
    let body = try question(transport)
    #expect(body.extra_body.reasoning_effort.string == wanted ?? "none")
    #expect((body.thinking.type.string == "disabled") == (wanted == nil) && body.temperature.double == 0.3)
  }

  @Test func aPickedModelIsNamed() async throws {
    let transport = FakeTransport(byPath: [
      "/v1/models": list, "/v1/health": health(#""alpha-8b""#, last: "{}"), "/v1/messages": good,
    ])
    _ = await model(transport, ModelChoice(check: "beta-35b-Q4")).answer(check).all()
    let body = try question(transport)
    #expect(body.model.string == "beta-35b-Q4" && body.thinking.type.string == "disabled")
  }

  /// The engine would answer a name that it does not know with another model.
  @Test func aPickedModelThatIsGoneGetsNoText() async throws {
    let healthy = health(#""alpha-8b""#, last: "{}")
    let transport = FakeTransport(byPath: ["/v1/models": list, "/v1/health": healthy, "/v1/messages": good])
    let gone = model(transport, ModelChoice(rewrite: "delta-9b"))
    let problem = WritingProblem.modelNotFound(.portato, model: "delta-9b")
    #expect(await gone.answer(rewrite).all().problem == problem)
    #expect(!transport.requests.contains { $0.path == "/v1/messages" })
    // A model that came to the computer since the last look.
    let more = Recorded(body: list.body.replacing("gamma", with: "delta-9b"))
    let later = FakeTransport(
      byPath: ["/v1/models": more, "/v1/health": healthy, "/v1/messages": good], inTurn: ["/v1/models": [list]])
    let new = model(later, ModelChoice(check: "alpha-8b", rewrite: "delta-9b"))
    #expect(await new.answer(check).all().problem == nil)
    #expect(await new.answer(rewrite).all().problem == nil)
    #expect(try question(later).model.string == "delta-9b")
  }

  @Test func afterARestartTheModelOfLastTimeStarts() async throws {
    let series = Recorded(
      body: """
        {"loads":[{"ts":5,"model":"beta-35b-Q4","capability":"chat","ok":true},
          {"ts":9,"model":"gone","capability":"chat","ok":true},{"ts":8,"model":"gamma","capability":"chat","ok":false},
          {"ts":7,"model":"speech","capability":"asr","ok":true},{"ts":2,"model":"alpha-8b","capability":"chat","ok":true}]}
        """)
    let transport = FakeTransport(byPath: [
      "/v1/models": list, "/v1/health": health(""), "/remote/engine/series": series, "/v1/messages": good,
    ])
    _ = await model(transport).answer(check).all()
    #expect(try question(transport).model.string == "beta-35b-Q4")
  }

  /// The app around the engine keeps the history, and it can be away.
  @Test(arguments: [404, 503]) func withoutAHistoryTheEnginePicks(_ status: Int) async throws {
    let transport = FakeTransport(byPath: [
      "/v1/models": list, "/v1/health": health(""), "/v1/messages": good,
      "/remote/engine/series": Recorded(status: status, body: #"{"error":"not ready"}"#),
    ])
    #expect(await model(transport).answer(check).all().values == ["OK"])
    #expect(try question(transport).model.string == "legato")
  }

  private let lastBeta = Recorded(body: #"{"loads":[{"ts":5,"model":"beta-35b-Q4","capability":"chat","ok":true}]}"#)

  /// The name of the last model is for the first request only. Then the person can have changed the model.
  @Test func onlyTheFirstRequestNamesTheModelOfLastTime() async {
    let loaded = health(#""alpha-8b""#, last: "{}")
    // After the first answer it looks for the model that gave it.
    let healths = [health(""), loaded, loaded]
    let transport = FakeTransport(
      byPath: ["/v1/models": list, "/remote/engine/series": lastBeta, "/v1/messages": good],
      inTurn: ["/v1/health": healths])
    let model = model(transport)
    _ = await model.answer(rewrite).all()
    _ = await model.answer(rewrite).all()
    let asked = transport.requests.filter { $0.path == "/v1/messages" }
    #expect(asked.map { $0.body?.model.string } == ["beta-35b-Q4", "legato"])
  }

  /// The line under an answer names the model, and a load that the request started has a name only afterward.
  @Test func afterAnAnswerTheModelIsKnown() async throws {
    let transport = FakeTransport(
      byPath: [
        "/v1/models": list, "/remote/engine/series": Recorded(status: 404, body: "{}"), "/v1/messages": good,
        "/v1/health": health(#""beta-35b-Q4""#, last: "{}"),
      ], inTurn: ["/v1/health": [health("")]])
    let (names, sink) = AsyncStream.makeStream(of: String?.self)
    let model = PortatoModel(
      hostId: "h", hostName: "Studio", choice: ModelChoice(), transport: transport,
      engine: PortatoEngine(learned: { facts in sink.yield(facts.rows.first { $0.id == facts.answering }?.name) }))
    #expect(await model.answer(rewrite).all().values == ["OK"])
    var iterator = names.makeAsyncIterator()
    #expect(await iterator.next() == String?.none)
    #expect(await iterator.next() == "Beta 35B")
  }

  /// An idle computer drops its model, and the load that a request started has no label.
  @Test func anIdleComputerStillThinksForARewrite() async throws {
    var paths = [
      "/v1/models": list, "/v1/health": health("", last: #"{"label":null,"ok":true}"#), "/v1/messages": good,
      "/remote/engine/series": lastBeta,
    ]
    paths["/v1/models"]?.body = list.body.replacing(#"{"value":"none"},"#, with: #"{"value":"none"},{"value":"low"},"#)
    let transport = FakeTransport(byPath: paths)
    _ = await model(transport).answer(rewrite).all()
    let body = try question(transport)
    #expect(body.model.string == "legato" && body.extra_body.reasoning_effort.string == "low")
  }

  /// The engine has the limit of a level only for a model of its list, and `legato` is none.
  @Test func onlyARewriteSaysHowLongToThink() async throws {
    for (prompt, budget) in [(check, nil), (rewrite, 1024.0)] {
      let transport = FakeTransport(byPath: [
        "/v1/models": list, "/v1/health": health(#""alpha-8b""#, last: "{}"), "/v1/messages": good,
      ])
      _ = await model(transport).answer(prompt).all()
      let extra = try question(transport).extra_body
      #expect(extra.reasoning_effort.string == "low" && extra.thinking_budget.double == budget)
    }
  }

  @Test func anOldComputerWithoutAHistoryStillAnswers() async throws {
    let transport = FakeTransport(byPath: [
      "/v1/models": list, "/v1/health": health(""), "/remote/engine/series": Recorded(status: 404, body: "{}"),
      "/v1/messages": good,
    ])
    #expect(await model(transport).answer(check).all().values == ["OK"])
    #expect(try question(transport).model.string == "legato")
  }

  @Test func theFactsAreReadOnce() async {
    let transport = FakeTransport(byPath: [
      "/v1/models": list, "/v1/health": health(#""alpha-8b""#, last: "{}"), "/v1/messages": good,
    ])
    let model = model(transport)
    _ = await model.answer(check).all()
    _ = await model.answer(check).all()
    #expect(transport.requests.map(\.path).filter { $0 == "/v1/models" }.count == 1)
  }

  @Test func theListSaysWhichModelIsLoaded() async throws {
    let transport = FakeTransport(byPath: ["/v1/models": list, "/v1/health": health(#""beta-35b-Q4""#, last: "{}")])
    let models = try await model(transport).models()
    #expect(models.map(\.id) == ["beta-35b-Q4", "alpha-8b", "gamma"])
    #expect(models[0].name == "Beta 35B" && models[0].detail == "Loaded now" && models[0].isDefaultForChecks)
    #expect(models.map(\.build) == ["Q4", nil, nil])
  }

  @Test func twoBuildsOfAModelHaveOneName() async throws {
    let list = Recorded(
      body: """
        {"data":[{"id":"Qwen4-35B-A3B-UD-Q4_K_XL","base":"Qwen4-35B-A3B","variant":"UD-Q4_K_XL"},
        {"id":"Qwen4-35B-A3B-UD-Q6_K","base":"Qwen4-35B-A3B","variant":"UD-Q6_K"}]}
        """)
    let transport = FakeTransport(byPath: [
      "/v1/models": list, "/v1/health": health(#""Qwen4-35B-A3B-UD-Q6_K""#, last: "{}"),
    ])
    let models = try await model(transport).models()
    #expect(models.map(\.name) == ["Qwen 4 35B-A3B", "Qwen 4 35B-A3B"])
    #expect(models.map(\.build) == ["UD-Q6_K", "UD-Q4_K_XL"] && models.map(\.detail) == ["Loaded now", ""])
  }

  @Test(arguments: [
    ("Qwen4-35B-A3B", "Qwen 4 35B-A3B"), ("qwen4-35b-a3b", "Qwen 4 35B-A3B"), ("Qwen3.8-27B", "Qwen 3.8 27B"),
    ("Qwen3.8-Flash-Next", "Qwen 3.8 Flash Next"), ("Muse-Glimmer-1.5-30B", "Muse Glimmer 1.5 30B"),
    ("Hy4-flash", "Hy 4 Flash"), ("Gemma-4-12B", "Gemma 4 12B"), ("gemma-4-26b-a4b-it", "Gemma 4 26B-A4B it"),
    ("Nemotron-3.5-Lightning-30B-A3B", "Nemotron 3.5 Lightning 30B-A3B"), ("LFM2.5-1.2B", "LFM 2.5 1.2B"),
    ("Agents-A1-35B", "Agents A1 35B"), ("mlx-community/Qwen3-8B", "Qwen 3 8B"), ("Beta 35B", "Beta 35B"), ("", ""),
    ("-", "-"),
  ])
  func aModelHasANameToRead(_ base: String, _ name: String) { #expect(ModelTitle.words(base) == name) }

  @Test func errorsAreThoseOfAComputer() async {
    let missing = error(404, #"{"error":{"type":"not_found_error","message":"no model"}}"#)
    let transport = FakeTransport(byPath: [
      "/v1/models": list, "/v1/health": health("", last: "{}"), "/v1/messages": missing,
    ])
    #expect(await model(transport).answer(check).all().problem == .noModel(name: "Studio"))
    #expect(
      await model(transport, ModelChoice(check: "gone")).answer(check).all().problem
        == .modelNotFound(.portato, model: "gone"))
    #expect(await model(FakeTransport()).answer(check).all().problem == .hostAway(name: "Studio"))
  }

  @Test(arguments: [("loading", WritingProblem.engineStarting(name: "Studio")), ("ok", .timeout)])
  func aLoadThatTakesLongIsNoTimeout(_ status: String, _ wanted: WritingProblem) async {
    let transport = LateTransport(
      facts: FakeTransport(byPath: ["/v1/models": list, "/v1/health": health("", last: "{}", status: status)]))
    let model = PortatoModel(
      hostId: "h", hostName: "Studio", choice: ModelChoice(), transport: transport, engine: PortatoEngine())
    #expect(await model.answer(check).all().problem == wanted)
  }

  @Test func theLinkHasItsOwnProblems() {
    let engine = HostEngine(source: HostEngine.Source(open: { () async throws(LinkFailure) in
      throw LinkFailure(problem: .unreachable)
    }, headers: { nil }))
    let transport = HostTransport(engine: engine, name: "Studio")
    let told: [(HostEngineProblem, WritingProblem)] = [
      (.link(.unreachable), .hostAway(name: "Studio")), (.link(.notPaired), .notPaired(name: "Studio")),
      (.link(.identityChanged), .notPaired(name: "Studio")), (.link(.sharingOff), .sharingOff(name: "Studio")),
      (.engine(.stopped), .engineOff(name: "Studio")), (.engine(.starting), .engineStarting(name: "Studio")),
      (.engine(.failed), .engineOff(name: "Studio")), (.timeout, .timeout), (.cut, .hostAway(name: "Studio")),
    ]
    for (problem, wanted) in told { #expect(transport.told(problem) as? WritingProblem == wanted) }
    #expect(transport.told(CancellationError()) is CancellationError)
  }
}

/// Answers all but the question itself.
private struct LateTransport: ModelTransport {
  var facts: FakeTransport
  func send(_ request: ModelRequest) async throws -> ModelReply {
    if request.path == "/v1/messages" { throw WritingProblem.timeout }
    return try await facts.send(request)
  }
}
