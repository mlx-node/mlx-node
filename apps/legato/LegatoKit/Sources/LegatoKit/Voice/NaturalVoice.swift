import Foundation
import PortatoKit

/// Reads a text aloud with Gemini and the person's own key. It gives the sound and plays nothing.
///
/// The text goes to Google, so it needs the same key and the same consent as a text for a Gemini model.
@MainActor
public final class NaturalVoice {
  /// One of the voices that Google ships.
  public struct Speaker: Sendable, Hashable, Identifiable {
    /// The name, also for ``VoiceSettings/geminiVoice``.
    public var id: String
    /// How it sounds, in one word of Google.
    public var detail: String
  }

  /// The sound is PCM with 16 bits, little-endian, one channel, with so many samples in a second.
  public nonisolated static let sampleRate = 24_000
  nonisolated static let model = "gemini-3.8-flash-lite-tts"

  private let keys: KeyVault
  private let settings: SettingsStore
  private let transport: any ModelTransport

  public convenience init(keys: KeyVault, settings: SettingsStore) {
    self.init(keys: keys, settings: settings, transport: WebTransport(base: GeminiModel.address))
  }

  init(keys: KeyVault, settings: SettingsStore, transport: any ModelTransport) {
    self.keys = keys
    self.settings = settings
    self.transport = ConsentTransport(web: transport, company: .gemini, settings: settings)
  }

  /// What keeps it from its work now, without asking the network. Nil: ready.
  public var problem: WritingProblem? {
    guard keys.has(.gemini) else { return .notSetUp }
    return settings.settings.consents[Provider.gemini.rawValue] == nil ? .needsConsent(.gemini) : nil
  }

  /// The sound of `text`. Each piece has whole samples, and it comes faster than it plays. The stream throws a
  /// ``WritingProblem``, also in the middle of a long text. End the task to stop.
  public func speech(_ text: String, voice: String) -> AsyncThrowingStream<Data, any Error> {
    let key = keys.read(.gemini)
    let problem = problem ?? (key.map(WebProblem.isUsable) == true ? nil : .wrongKey(.gemini))
    let parts = Self.parts(of: text)
    let speaker = Self.speakers.first { $0.id == voice } ?? Self.speakers[0]
    let transport = transport
    return AsyncThrowingStream { sink in
      let task = Task {
        do {
          if let problem { throw problem }
          for part in parts {
            var hasSound = false
            var rest = Data()
            for try await sound in Self.stream(part, speaker.id, key: key ?? "", transport) {
              guard let bytes = Data(base64Encoded: sound) else { throw WritingProblem.badAnswer }
              rest.append(bytes)
              // A piece can end in the middle of a sample.
              let whole = rest.prefix(rest.count / 2 * 2)
              if whole.isEmpty { continue }
              hasSound = true
              sink.yield(Data(whole))
              rest = Data(rest.dropFirst(whole.count))
            }
            try Task.checkCancellation()
            if !hasSound { throw WritingProblem.badAnswer }
          }
          sink.finish()
        } catch {
          sink.finish(throwing: error)
        }
      }
      sink.onTermination = { _ in task.cancel() }
    }
  }

  private nonisolated static func stream(
    _ text: String, _ voice: String, key: String, _ transport: any ModelTransport
  ) -> AsyncThrowingStream<String, any Error> {
    Asking.stream(
      model: model, thinking: .unsaid, memory: ThinkingMemory(), transport: transport, events: SpeechEvents(),
      request: { _ in
        let content: JSON = ["type": "user_input", "content": [["type": "text", "text": .string(text)]]]
        return ModelRequest(
          path: "/v1beta/interactions", headers: ["x-goog-api-key": key],
          body: [
            "model": .string(model), "input": [content], "store": false, "stream": true,
            "response_format": ["type": "audio", "mime_type": "audio/l16", "sample_rate": .number(Double(sampleRate))],
            "generation_config": ["speech_config": [["voice": .string(voice)]]],
          ], limit: .seconds(30))
      },
      problem: { status, headers, body in
        InteractionEvents.problem(model, status: status, headers: headers, (body.array.first ?? body).error)
      })
  }

  // MARK: The text

  /// One answer holds about 11 minutes of sound. A part is at most about 5 minutes: 4000 letters, or 1300 characters of
  /// a script whose characters are whole syllables.
  private nonisolated static let largest = 4000
  private nonisolated static func weight(_ character: Character) -> Int {
    Script.isEastAsian(character) || Script.family(character) == "hangul" ? 3 : 1
  }

  /// `text` in parts that end with a sentence.
  nonisolated static func parts(of text: String, largest: Int = largest) -> [String] {
    var parts: [String] = []
    var part = ""
    var size = 0
    func close() {
      if part.contains(where: { $0.isLetter || $0.isNumber }) { parts.append(part) }
      (part, size) = ("", 0)
    }
    for sentence in Sentence.split(spoken(text)) {
      // A break makes a pause between two paragraphs.
      var space = sentence.startsLine ? "\n" : " "
      for piece in pieces(of: sentence.mark + sentence.text, largest: largest) {
        let more = piece.reduce(1) { $0 + weight($1) }
        if size + more > largest { close() }
        if !part.isEmpty { part += space }
        part += piece
        size += more
        space = " "
      }
    }
    close()
    return parts
  }

  /// Google reads `<…>` as a mark such as "laugh", and `|…|` as the voice of a listener.
  private nonisolated static func spoken(_ text: String) -> String {
    String(text.map { "<>|".contains($0) ? " " : $0 })
  }

  /// A sentence that is too long for one part, cut between two words, or anywhere in a script without spaces.
  private nonisolated static func pieces(of sentence: String, largest: Int) -> [String] {
    var pieces: [String] = []
    var piece = ""
    var size = 0
    for character in sentence {
      let more = weight(character)
      if size + more > largest {
        let cut = piece.lastIndex(where: \.isWhitespace) ?? piece.endIndex
        let rest = piece[cut...].drop(while: \.isWhitespace)
        pieces.append(String(piece[..<cut]))
        piece = String(rest)
        size = rest.reduce(0) { $0 + weight($1) }
      }
      piece.append(character)
      size += more
    }
    return pieces + [piece]
  }

  // MARK: The voices

  /// In the order of Google's list, with the one that Legato starts with first.
  public nonisolated static let speakers: [Speaker] = [
    ("Kore", "Firm"), ("Zephyr", "Bright"), ("Puck", "Upbeat"), ("Charon", "Informative"), ("Fenrir", "Excitable"),
    ("Leda", "Youthful"), ("Orus", "Firm"), ("Aoede", "Breezy"), ("Callirrhoe", "Easy-going"), ("Autonoe", "Bright"),
    ("Enceladus", "Breathy"), ("Iapetus", "Clear"), ("Umbriel", "Easy-going"), ("Algieba", "Smooth"),
    ("Despina", "Smooth"), ("Erinome", "Clear"), ("Algenib", "Gravelly"), ("Rasalgethi", "Informative"),
    ("Laomedeia", "Upbeat"), ("Achernar", "Soft"), ("Alnilam", "Firm"), ("Schedar", "Even"), ("Gacrux", "Mature"),
    ("Pulcherrima", "Forward"), ("Achird", "Friendly"), ("Zubenelgenubi", "Casual"), ("Vindemiatrix", "Gentle"),
    ("Sadachbia", "Lively"), ("Sadaltager", "Knowledgeable"), ("Sulafat", "Warm"),
  ].map { Speaker(id: $0.0, detail: $0.1) }
}

/// The events of a spoken answer. The text of ``read(_:)`` is the sound of one event, in Base64.
struct SpeechEvents: AnswerEvents {
  private(set) var isWhole = false

  mutating func read(_ event: ServerEvent) throws(WritingProblem) -> String? {
    guard let json = try? JSON(text: event.data) else { return nil }
    switch json.event_type.string {
    case "step.delta": return json.delta.type.string == "audio" ? json.delta.data.string : nil
    case "interaction.completed":
      switch json.interaction.status.string {
      case "completed", nil: isWhole = true
      case "incomplete": throw .textTooLong
      default: throw .badAnswer
      }
    case "error":
      throw InteractionEvents.problem(NaturalVoice.model, status: 200, headers: [:], json.error)
    default: break
    }
    return nil
  }
}
