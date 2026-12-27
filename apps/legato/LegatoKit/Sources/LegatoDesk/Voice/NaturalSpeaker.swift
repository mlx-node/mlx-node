#if os(macOS)
  import AVFoundation
  import LegatoKit

  /// Turns chunks of 16 bit samples into the numbers of an audio buffer.
  struct SampleReader {
    // A chunk of the network can end between the two bytes of a sample.
    private var half: UInt8?

    mutating func read(_ chunk: Data) -> [Float] {
      var samples: [Float] = []
      samples.reserveCapacity(chunk.count / 2 + 1)
      for byte in chunk {
        guard let low = half else {
          half = byte
          continue
        }
        samples.append(Float(Int16(bitPattern: UInt16(low) | UInt16(byte) << 8)) / 32768)
        half = nil
      }
      return samples
    }
  }

  extension NaturalVoice: SpeechSource {
    public var samplesPerSecond: Double { Double(Self.sampleRate) }
    /// Google finds the language in the text.
    public func speech(of text: String, language: String?, voice: String) -> AsyncThrowingStream<Data, any Error> {
      speech(text, voice: voice)
    }
  }

  /// Plays samples as they come.
  @MainActor
  protocol SamplePlayer: AnyObject {
    func start(sampleRate: Double, speed: Double) throws
    /// `played` comes when the sound of these samples is over.
    func add(_ samples: [Float], played: @escaping @MainActor @Sendable () -> Void)
    func play()
    func stop()
  }

  /// A voice from the network.
  @MainActor
  final class NaturalSpeaker: Speaker {
    /// Seconds of sound before the first one is heard, so that a slow chunk makes no hole.
    static let ahead = 0.25
    private let voice: any SpeechSource
    private let player: any SamplePlayer
    private var work: Task<Void, Never>?
    private var job = 0

    init(_ voice: any SpeechSource, player: any SamplePlayer) {
      self.voice = voice
      self.player = player
    }

    func speak(_ job: SpeechJob, report: @escaping (SpeechEvent) -> Void) {
      stop()
      let mine = self.job
      let chunks = voice.speech(of: job.text, language: job.language, voice: job.settings.geminiVoice)
      let sampleRate = voice.samplesPerSecond
      let sound = Sound(needed: Int(sampleRate * Self.ahead))
      let tell: (SpeechEvent) -> Void = { [weak self] event in
        guard let self, self.job == mine else { return }
        // Stopped first, so that `report` can start the next one.
        if event != .started { stop() }
        report(event)
      }
      work = Task { [weak self] in
        var problem: VoiceProblem?
        do {
          var reader = SampleReader()
          for try await chunk in chunks {
            guard let self, self.job == mine else { return }
            let samples = reader.read(chunk)
            guard !samples.isEmpty else { continue }
            if sound.added == 0 { try player.start(sampleRate: sampleRate, speed: job.settings.speed.factor) }
            // Only the number goes into the closure: it lives until the sound was heard, and the player has a copy.
            let count = samples.count
            sound.added += count
            player.add(samples) {
              sound.played += count
              if let end = sound.end { tell(end) }
            }
            begin(sound, report: tell)
          }
        } catch let error as WritingProblem { problem = .model(error) } catch {
          problem = .model(Self.problem(error))
        }
        guard let self, self.job == mine else { return }
        if sound.added == 0, problem == nil { problem = .model(.badAnswer) }
        sound.isComplete = true
        sound.problem = problem
        begin(sound, report: tell)
        if let end = sound.end { tell(end) }
      }
    }

    func stop() {
      job += 1
      work?.cancel()
      work = nil
      player.stop()
    }

    private func begin(_ sound: Sound, report: (SpeechEvent) -> Void) {
      guard !sound.isPlaying, sound.added > 0, sound.isComplete || sound.added >= sound.needed else { return }
      sound.isPlaying = true
      player.play()
      report(.started)
    }

    private static func problem(_ error: any Error) -> WritingProblem {
      switch (error as? URLError)?.code {
      case .notConnectedToInternet, .networkConnectionLost, .cannotFindHost, .cannotConnectToHost: .offline
      case .timedOut: .timeout
      default: .other(error.localizedDescription)
      }
    }

    /// What is known of the sound of one job, in samples.
    @MainActor
    private final class Sound {
      let needed: Int
      var added = 0
      var played = 0
      var isPlaying = false
      var isComplete = false
      var problem: VoiceProblem?
      init(needed: Int) { self.needed = needed }

      /// Nil while there is something to hear or to come. What came before a problem is still heard.
      var end: SpeechEvent? {
        guard isComplete, played >= added else { return nil }
        return problem.map(SpeechEvent.failed) ?? .ended
      }
    }
  }

  /// Plays through the audio engine. The speed changes without the pitch.
  @MainActor
  final class EnginePlayer: SamplePlayer {
    private struct Parts {
      let engine = AVAudioEngine()
      let node = AVAudioPlayerNode()
      let format: AVAudioFormat
      var watch: (any NSObjectProtocol)?
    }
    private var parts: Parts?
    private var isPlaying = false
    /// For a test that nobody should hear.
    var volume: Float = 1

    func start(sampleRate: Double, speed: Double) throws {
      stop()
      guard let format = AVAudioFormat(standardFormatWithSampleRate: sampleRate, channels: 1) else {
        throw WritingProblem.badAnswer
      }
      var parts = Parts(format: format)
      let pitch = AVAudioUnitTimePitch()
      pitch.rate = Float(speed)
      parts.engine.attach(parts.node)
      parts.engine.attach(pitch)
      parts.engine.connect(parts.node, to: pitch, format: format)
      parts.engine.connect(pitch, to: parts.engine.mainMixerNode, format: format)
      parts.engine.mainMixerNode.outputVolume = volume
      try parts.engine.start()
      // The engine stops when the person puts on headphones.
      parts.watch = NotificationCenter.default.addObserver(
        forName: .AVAudioEngineConfigurationChange, object: parts.engine, queue: .main
      ) { [weak self] _ in MainActor.assumeIsolated { self?.goOn() } }
      self.parts = parts
    }

    func add(_ samples: [Float], played: @escaping @MainActor @Sendable () -> Void) {
      guard let parts, let buffer = AVAudioPCMBuffer(pcmFormat: parts.format, frameCapacity: UInt32(samples.count))
      else { return }
      buffer.frameLength = UInt32(samples.count)
      samples.withUnsafeBufferPointer { buffer.floatChannelData?[0].update(from: $0.baseAddress!, count: $0.count) }
      // It comes on a thread of the engine, so the closure must not belong to the main actor.
      parts.node.scheduleBuffer(buffer, completionCallbackType: .dataPlayedBack) { @Sendable _ in
        Task { @MainActor in played() }
      }
    }

    func play() {
      isPlaying = true
      parts?.node.play()
    }

    private func goOn() {
      guard let parts, !parts.engine.isRunning, (try? parts.engine.start()) != nil, isPlaying else { return }
      parts.node.play()
    }

    func stop() {
      isPlaying = false
      guard let parts else { return }
      self.parts = nil
      if let watch = parts.watch { NotificationCenter.default.removeObserver(watch) }
      parts.node.stop()
      parts.engine.stop()
    }
  }
#endif
