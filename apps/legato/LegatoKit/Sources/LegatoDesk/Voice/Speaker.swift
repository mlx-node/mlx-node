#if os(macOS)
  import AVFoundation
  import LegatoKit

  /// One text to speak.
  struct SpeechJob: Sendable {
    var text: String
    var language: String
    var settings: VoiceSettings
  }

  enum SpeechEvent: Sendable, Equatable {
    /// The first sound.
    case started
    case word(NSRange)
    case ended
    case failed(VoiceProblem)
  }

  /// Something that can speak. ``MacVoice`` has one for the Mac voices and one for the natural ones.
  @MainActor
  protocol Speaker: AnyObject {
    /// Stops the job before. Late events of an old job can still come to its own `report`.
    func speak(_ job: SpeechJob, report: @escaping (SpeechEvent) -> Void)
    func stop()
  }

  extension VoiceSettings.Speed {
    /// How many times the normal speed.
    var factor: Double {
      switch self {
      case .slow: 0.84
      case .normal: 1
      case .fast: 1.3
      case .faster: 1.6
      }
    }

    /// The rate of `AVSpeechUtterance` for ``factor``, as it was measured: 0.3 is 0.84 times the speed of 0.5, 0.55 is
    /// 1.3 times, 0.6 is 1.6 times and 1.0 is 4 times.
    var systemRate: Float {
      switch self {
      case .slow: 0.3
      case .normal: 0.5
      case .fast: 0.55
      case .faster: 0.6
      }
    }
  }

  /// The voices of the Mac.
  @MainActor
  final class SystemSpeaker: Speaker {
    private let synthesizer = AVSpeechSynthesizer()
    private let ears = Ears()
    /// For a test that nobody should hear.
    var volume: Float = 1

    init() { synthesizer.delegate = ears }

    func speak(_ job: SpeechJob, report: @escaping (SpeechEvent) -> Void) {
      stop()
      let key = SystemVoices.key(for: job.language)
      let voice = SystemVoices.pick(
        for: job.language, picked: job.settings.systemVoices[key], device: Locale.preferredLanguages,
        voices: SystemVoices.installed, named: SystemVoices.named(_:), standard: SystemVoices.standard(of:))
      guard let voice, let real = AVSpeechSynthesisVoice(identifier: voice.id) else {
        return report(.failed(.noVoice(job.language)))
      }
      let utterance = AVSpeechUtterance(string: job.text)
      utterance.voice = real
      utterance.rate = job.settings.speed.systemRate
      utterance.volume = volume
      ears.now = (utterance, report)
      synthesizer.speak(utterance)
    }

    func stop() {
      ears.now = nil
      synthesizer.stopSpeaking(at: .immediate)
    }

    /// The events tell their utterance. A stopped one can still send "cancelled" and "finished", in any order.
    @MainActor
    private final class Ears: NSObject, @preconcurrency AVSpeechSynthesizerDelegate {
      var now: (utterance: AVSpeechUtterance, report: (SpeechEvent) -> Void)?

      private func tell(_ event: SpeechEvent, _ utterance: AVSpeechUtterance) {
        guard let now, now.utterance === utterance else { return }
        if event == .ended { self.now = nil }
        now.report(event)
      }

      func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didStart utterance: AVSpeechUtterance) {
        tell(.started, utterance)
      }
      func speechSynthesizer(
        _ synthesizer: AVSpeechSynthesizer, willSpeakRangeOfSpeechString range: NSRange, utterance: AVSpeechUtterance
      ) {
        tell(.word(range), utterance)
      }
      func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didFinish utterance: AVSpeechUtterance) {
        tell(.ended, utterance)
      }
      func speechSynthesizer(_ synthesizer: AVSpeechSynthesizer, didCancel utterance: AVSpeechUtterance) {
        tell(.ended, utterance)
      }
    }
  }
#endif
