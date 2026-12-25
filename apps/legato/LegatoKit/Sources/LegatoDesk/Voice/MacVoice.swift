#if os(macOS)
  import Foundation
  import LegatoKit
  import Observation

  /// Reads a text aloud, with a voice of the Mac or a natural one.
  @MainActor @Observable
  public final class MacVoice: Voice {
    public private(set) var speaking: String?
    public private(set) var isWaiting = false
    public private(set) var word: NSRange?
    public private(set) var problem: VoiceProblem?

    @ObservationIgnored private let settings: () -> VoiceSettings
    @ObservationIgnored private let system: any Speaker
    @ObservationIgnored private let natural: (any Speaker)?
    @ObservationIgnored private var active: (any Speaker)?
    /// The events of an older text do not count.
    @ObservationIgnored private var turn = 0

    /// `settings` is read before each text. Without `natural` each text gets a voice of the Mac.
    public convenience init(settings: @escaping () -> VoiceSettings, natural: (any SpeechSource)? = nil) {
      self.init(
        settings: settings, system: SystemSpeaker(),
        natural: natural.map { NaturalSpeaker($0, player: EnginePlayer()) })
    }

    init(settings: @escaping () -> VoiceSettings, system: any Speaker, natural: (any Speaker)?) {
      self.settings = settings
      self.system = system
      self.natural = natural
    }

    public func speak(_ text: String, language: String?, id: String) {
      speak(text, language: language, id: id, by: settings().source)
    }

    public func speak(_ text: String, language: String?, id: String, by source: VoiceSettings.Source) {
      let isSame = speaking == id
      stop()
      guard !isSame, text.contains(where: { !$0.isWhitespace }) else { return }
      let language = language ?? Languages.detect(text) ?? Locale.preferredLanguages.first ?? "en"
      let speaker = source == .gemini ? natural ?? system : system
      active = speaker
      speaking = id
      isWaiting = true
      let mine = turn
      speaker.speak(SpeechJob(text: text, language: language, settings: settings())) { [weak self] event in
        guard let self, turn == mine else { return }
        take(event)
      }
    }

    public func stop() {
      turn += 1
      active?.stop()
      active = nil
      clear()
    }

    private func take(_ event: SpeechEvent) {
      switch event {
      case .started: isWaiting = false
      case .word(let range):
        isWaiting = false
        word = range
      case .ended: finish(nil)
      case .failed(let problem): finish(problem)
      }
    }

    private func finish(_ problem: VoiceProblem?) {
      turn += 1
      active = nil
      clear()
      self.problem = problem
    }

    private func clear() {
      speaking = nil
      isWaiting = false
      word = nil
      problem = nil
    }
  }
#endif
