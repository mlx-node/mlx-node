#if os(macOS)
  import Foundation
  import LegatoKit
  import Testing

  @testable import LegatoDesk

  @MainActor
  private final class FakeSpeaker: Speaker {
    var jobs: [SpeechJob] = []
    var reports: [(SpeechEvent) -> Void] = []
    var stops = 0
    func speak(_ job: SpeechJob, report: @escaping (SpeechEvent) -> Void) {
      jobs.append(job)
      reports.append(report)
    }
    func stop() { stops += 1 }
  }

  @MainActor
  struct MacVoiceTests {
    private let mac = FakeSpeaker()
    private let natural = FakeSpeaker()
    private func voice(_ source: VoiceSettings.Source = .system) -> MacVoice {
      MacVoice(settings: { VoiceSettings(source: source) }, system: mac, natural: natural)
    }

    @Test func aTextWaitsSpeaksAndEnds() {
      let voice = voice()
      voice.speak("Bring a warm coat.", language: "en", id: "one")
      #expect(voice.speaking == "one" && voice.isWaiting)
      mac.reports[0](.started)
      #expect(!voice.isWaiting)
      mac.reports[0](.word(NSRange(location: 6, length: 1)))
      #expect(voice.word == NSRange(location: 6, length: 1))
      mac.reports[0](.ended)
      #expect(voice.speaking == nil && voice.word == nil && voice.problem == nil)
    }

    @Test func theSameIdOnlyStops() {
      let voice = voice()
      voice.speak("a coat", language: "en", id: "one")
      voice.speak("a coat", language: "en", id: "one")
      #expect(voice.speaking == nil && mac.jobs.count == 1 && mac.stops == 1)
    }

    @Test func theLateEndOfAnOldTextDoesNotStopTheNewOne() {
      let voice = voice()
      voice.speak("one", language: "en", id: "one")
      voice.speak("two", language: "en", id: "two")
      // The system can send both for a text that was stopped.
      mac.reports[0](.ended)
      mac.reports[0](.word(NSRange(location: 0, length: 3)))
      #expect(voice.speaking == "two" && voice.isWaiting && voice.word == nil)
    }

    @Test func aProblemOfTheNaturalVoiceLeavesTheMacVoice() {
      let voice = voice(.gemini)
      voice.speak("a coat", language: nil, id: "one")
      natural.reports[0](.failed(.model(.offline)))
      #expect(voice.speaking == nil && voice.problem == .model(.offline))
      voice.speak("a coat", language: nil, id: "one", by: .system)
      #expect(voice.speaking == "one" && voice.problem == nil && mac.jobs.count == 1)
    }

    @Test func aProblemGoesWithTheNextStop() {
      let voice = voice(.gemini)
      voice.speak("a coat", language: nil, id: "one")
      natural.reports[0](.failed(.model(.offline)))
      voice.stop()
      #expect(voice.problem == nil)
    }

    @Test func theLanguageIsFoundInTheText() {
      voice().speak("Bitte bringen Sie einen warmen Mantel mit.", language: nil, id: "one")
      #expect(mac.jobs.first?.language == "de")
    }
  }

  struct SystemVoicesTests {
    private let voices = [
      SystemVoice(id: "tw", name: "Meijia", language: "zh-TW"),
      SystemVoice(id: "hk", name: "Sinji", language: "yue-HK"),
      SystemVoice(id: "cn", name: "Tingting", language: "zh-CN"),
      SystemVoice(id: "us", name: "Samantha", language: "en-US"),
      SystemVoice(id: "gb", name: "Daniel", language: "en-GB"),
      SystemVoice(id: "au", name: "Karen", language: "en-AU", quality: .premium),
    ]

    private func pick(
      _ language: String, picked: String? = nil, device: [String] = ["en-US"], asked: () -> Void = {}
    ) -> String? {
      func all() -> [SystemVoice] {
        asked()
        return voices
      }
      func named(_ id: String?) -> SystemVoice? { voices.first { $0.id == id } }
      // As the system answers.
      let standard = ["zh-TW": "tw", "zh-HK": "hk", "zh-CN": "cn", "zh-Hant": "cn", "en-US": "us", "en": "gb"]
      let voice = SystemVoices.pick(
        for: language, picked: picked, device: device, voices: all(), named: named, standard: { named(standard[$0]) })
      return voice?.id
    }

    @Test func traditionalChineseNeverGetsAVoiceOfTheMainland() {
      #expect(pick("zh-Hant") == "tw")
      #expect(pick("zh-Hant", device: ["zh-Hant-HK"]) == "hk")
      #expect(pick("zh-Hant-TW", device: ["zh-Hant-HK"]) == "tw")
      #expect(pick("yue-Hant") == "hk")
      #expect(pick("zh-Hans") == "cn")
      // The answer of a Mac that lost its Taiwan voice.
      let voice = SystemVoices.pick(
        for: "zh-Hant", picked: nil, device: [], voices: voices, named: { _ in nil }, standard: { _ in voices[2] })
      #expect(voice?.language != "zh-CN")
    }

    @Test func thePickedVoiceComesFirstWhileItIsInstalled() {
      #expect(pick("en", picked: "au") == "au")
      #expect(pick("en", picked: "gone") == "us")
      #expect(pick("en", device: ["de-DE"]) == "gb")
      #expect(pick("ko") == nil)
    }

    /// The system needs a moment for it, and the panel stands still meanwhile.
    @Test func theListOfAllVoicesIsTheLastWay() {
      var count = 0
      _ = pick("en", picked: "au") { count += 1 }
      _ = pick("en") { count += 1 }
      #expect(count == 0)
      _ = pick("ko") { count += 1 }
      #expect(count == 1)
    }

    @Test func theListHasTheBestVoicesFirst() {
      let english = SystemVoices.sorted(voices, for: "en", device: ["de-DE", "en-US"]).map(\.id)
      #expect(english == ["au", "us", "gb"])
      #expect(SystemVoices.sorted(voices, for: "zh-Hant", device: ["zh-Hant-HK"]).map(\.id) == ["hk", "tw"])
    }
  }

  @MainActor
  struct NaturalSpeakerTests {
    @MainActor
    private final class Player: SamplePlayer {
      var added = 0
      var speed = 0.0
      var isPlaying = false
      var played: [@MainActor @Sendable () -> Void] = []
      /// The memory of what came last.
      private(set) weak var memory: AnyObject?
      func start(sampleRate: Double, speed: Double) throws { self.speed = speed }
      func add(_ samples: [Float], played: @escaping @MainActor @Sendable () -> Void) {
        added += samples.count
        // An array is one reference to an object with its elements, and nothing else can tell when that is gone.
        memory = unsafeBitCast(samples, to: AnyObject.self)
        self.played.append(played)
      }
      func play() { isPlaying = true }
      func stop() { isPlaying = false }
      func playAll() {
        let all = played
        played = []
        all.forEach { $0() }
      }
    }

    private struct Source: SpeechSource {
      var chunks: AsyncThrowingStream<Data, any Error>
      var samplesPerSecond: Double { 100 }
      func speech(of text: String, language: String?, voice: String) -> AsyncThrowingStream<Data, any Error> { chunks }
    }

    private let player = Player()
    private let sound = AsyncThrowingStream<Data, any Error>.makeStream()
    private var sink: AsyncThrowingStream<Data, any Error>.Continuation { sound.continuation }

    @MainActor private final class Log { var events: [SpeechEvent] = [] }
    private let log = Log()

    private func speak() -> NaturalSpeaker {
      let speaker = NaturalSpeaker(Source(chunks: sound.stream), player: player)
      let settings = VoiceSettings(source: .gemini, speed: .fast)
      speaker.speak(SpeechJob(text: "a coat", language: "en", settings: settings)) { [log] in log.events.append($0) }
      return speaker
    }

    private func wait(_ isDone: () -> Bool) async {
      for _ in 0..<400 where !isDone() { try? await Task.sleep(for: .milliseconds(5)) }
    }

    @Test func itStartsWithEnoughSoundAndEndsWhenItWasHeard() async {
      let speaker = speak()
      sink.yield(Data(count: 41))
      await wait { player.added == 20 }
      #expect(!player.isPlaying && log.events.isEmpty)
      // The first byte belongs to the sample that was cut.
      sink.yield(Data(count: 19))
      await wait { player.added == 30 }
      #expect(player.isPlaying && player.speed == 1.3 && log.events == [.started])
      sink.finish()
      player.playAll()
      await wait { log.events.count == 2 }
      #expect(log.events == [.started, .ended])
      _ = speaker
    }

    /// The player made its own copy, and a long text is many minutes ahead of what is heard.
    @Test func theSoundIsNotKeptUntilItWasHeard() async {
      let speaker = speak()
      sink.yield(Data(count: 100))
      await wait { player.isPlaying }
      await wait { player.memory == nil }
      #expect(player.memory == nil && player.played.count == 1)
      _ = speaker
    }

    @Test func aProblemComesAfterTheSoundBeforeIt() async {
      let speaker = speak()
      sink.yield(Data(count: 100))
      sink.finish(throwing: WritingProblem.offline)
      await wait { player.isPlaying }
      try? await Task.sleep(for: .milliseconds(20))
      #expect(log.events == [.started])
      player.playAll()
      #expect(log.events == [.started, .failed(.model(.offline))])
      _ = speaker
    }

    @Test func noSoundAtAllIsAProblem() async {
      let speaker = speak()
      sink.finish()
      await wait { !log.events.isEmpty }
      #expect(log.events == [.failed(.model(.badAnswer))])
      _ = speaker
    }

    @Test func aStoppedTextSaysNothingMore() async {
      let speaker = speak()
      sink.yield(Data(count: 100))
      await wait { player.isPlaying }
      speaker.stop()
      sink.finish()
      player.playAll()
      try? await Task.sleep(for: .milliseconds(20))
      #expect(log.events == [.started] && !player.isPlaying)
    }

    @Test func samplesKeepTheirValuesAcrossChunks() {
      var reader = SampleReader()
      #expect(reader.read(Data([0x00, 0x40, 0x00])) == [0.5])
      #expect(reader.read(Data([0xC0, 0xFF, 0x7F])) == [-0.5, 32767.0 / 32768])
    }
  }
#endif
