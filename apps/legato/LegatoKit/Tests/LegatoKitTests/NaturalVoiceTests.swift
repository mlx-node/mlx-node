import Foundation
import PortatoKit
import Testing

@testable import LegatoKit

/// The events have the shape of Google's guide. No test asks Google.
@MainActor
struct NaturalVoiceTests {
  private let settings = SettingsStore(file: nil)

  private func sound(_ bytes: [UInt8]) -> String {
    #"{"event_type":"step.delta","delta":{"type":"audio","data":"\#(Data(bytes).base64EncodedString())"}}"#
  }
  private let done = #"{"event_type":"interaction.completed","interaction":{"status":"completed"}}"#

  private func voice(_ transport: FakeTransport, keys: [Provider: String] = [.gemini: "KEY"]) -> NaturalVoice {
    settings.settings.consents["gemini"] = .now
    return NaturalVoice(keys: .memory(keys), settings: settings, transport: transport)
  }

  @Test func givesWholeSamples() async throws {
    let transport = FakeTransport([
      .events([
        #"{"event_type":"step.start","step":{"type":"model_output"}}"#, sound([1, 0, 2]), sound([0]), sound([3, 0]),
        done, "[DONE]",
      ])
    ])
    let (pieces, problem) = await voice(transport).speech("Good morning.", voice: "Puck").all()
    #expect(problem == nil && pieces == [Data([1, 0]), Data([2, 0]), Data([3, 0])])
    let request = try #require(transport.requests.first)
    #expect(request.path == "/v1beta/interactions" && request.headers == ["x-goog-api-key": "KEY"])
    let body = try #require(request.body)
    #expect(body.model.string == "gemini-3.8-flash-lite-tts" && body.stream.bool == true && body.store.bool == false)
    #expect(body.input[0].type.string == "user_input" && body.input[0].content[0].text.string == "Good morning.")
    #expect(body.response_format.mime_type.string == "audio/l16" && body.response_format.sample_rate.int == 24_000)
    #expect(body.generation_config.speech_config[0].voice.string == "Puck")
  }

  @Test func aLongTextIsManyRequestsInOrder() async {
    let sentence = "The harbor lies north of the old town, and the boats come back at nine. "
    let transport = FakeTransport([.events([sound([1, 0]), done]), .events([sound([2, 0]), done])])
    let (pieces, problem) = await voice(transport).speech(String(repeating: sentence, count: 80), voice: "Kore").all()
    #expect(problem == nil && pieces == [Data([1, 0]), Data([2, 0])])
    let texts = transport.requests.compactMap { $0.body?.input[0].content[0].text.string }
    #expect(texts.count == 2 && texts.allSatisfy { $0.count <= 4000 && $0.hasSuffix("at nine.") })
  }

  @Test func aPermissionThatIsTakenBackStopsTheRest() async {
    let sentence = "The harbor lies north of the old town, and the boats come back at nine. "
    let transport = FakeTransport([.events([sound([1, 0]), done]), .events([sound([2, 0]), done])])
    let speech = voice(transport).speech(String(repeating: sentence, count: 80), voice: "Kore")
    settings.settings.consents = [:]
    #expect(await speech.all().problem == .needsConsent(.gemini) && transport.requests.isEmpty)
  }

  @Test func aPartEndsWithASentence() {
    #expect(NaturalVoice.parts(of: "One two. Three four. Five.", largest: 22) == ["One two. Three four.", "Five."])
    #expect(NaturalVoice.parts(of: "One two three four", largest: 9) == ["One two", "three", "four"])
    #expect(NaturalVoice.parts(of: "今天天气很好。我们去海边。", largest: 24) == ["今天天气很好。", "我们去海边。"])
    #expect(NaturalVoice.parts(of: "风很大风很大", largest: 9) == ["风很大", "风很大"])
    #expect(NaturalVoice.parts(of: "One.\nTwo.", largest: 20) == ["One.\nTwo."])
    #expect(NaturalVoice.parts(of: " \n--- 🎉").isEmpty)
  }

  /// `<laugh>` would laugh, and `|yes|` would be another voice.
  @Test func noMarkOfGoogleIsInTheText() {
    let parts = NaturalVoice.parts(of: "Use <b>bold</b> or |pipes| here.")
    #expect(parts.count == 1 && !parts[0].contains { "<>|".contains($0) } && parts[0].contains("pipes"))
  }

  @Test func needsAKeyAndTheConsent() async {
    let transport = FakeTransport()
    #expect(voice(transport, keys: [:]).problem == .notSetUp)
    let voice = voice(transport)
    #expect(voice.problem == nil)
    settings.settings.consents = [:]
    #expect(voice.problem == .needsConsent(.gemini))
    #expect(await voice.speech("Hello", voice: "Kore").all().problem == .needsConsent(.gemini))
    #expect(transport.requests.isEmpty)
  }

  @Test(arguments: [
    ("quota_exceeded", WritingProblem.noCredit(.gemini)), ("language", .declined),
    ("service_unavailable", .overloaded(.gemini)),
  ])
  func anErrorCanComeInTheMiddle(_ code: String, _ wanted: WritingProblem) async {
    let error = #"{"event_type":"error","error":{"code":"\#(code)","message":""}}"#
    let transport = FakeTransport([.events([sound([1, 0]), error])])
    let (pieces, problem) = await voice(transport).speech("Hi", voice: "Kore").all()
    #expect(pieces == [Data([1, 0])] && problem == wanted)
  }

  @Test func withoutSoundItIsAProblem() async {
    #expect(await voice(FakeTransport([.events([done])])).speech("Hi", voice: "Kore").all().problem == .badAnswer)
    // The connection ended before the answer did.
    let cut = voice(FakeTransport([.events([sound([1, 0])])]))
    #expect(await cut.speech("Hi", voice: "Kore").all().problem == .badAnswer)
    let refused = Recorded(status: 429, headers: ["retry-after": "7"], body: #"{"error":{"code":"rate_limit_exceeded"}}"#)
    #expect(
      await voice(FakeTransport([refused])).speech("Hi", voice: "Kore").all().problem
        == .rateLimited(.gemini, retryAfter: .seconds(7)))
  }

  @Test func theStandardVoiceIsInTheList() {
    #expect(NaturalVoice.speakers.count == 30 && Set(NaturalVoice.speakers.map(\.id)).count == 30)
    #expect(NaturalVoice.speakers.contains { $0.id == VoiceSettings().geminiVoice })
  }
}
