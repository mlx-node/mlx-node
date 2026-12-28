#if os(macOS)
  import AVFoundation
  import LegatoKit

  /// A voice of the Mac, for the settings.
  public struct SystemVoice: Sendable, Hashable, Identifiable {
    public enum Quality: Int, Sendable, Comparable {
      case normal, enhanced, premium
      public static func < (one: Self, other: Self) -> Bool { one.rawValue < other.rawValue }
    }
    public var id: String
    public var name: String
    /// Its BCP 47 tag, such as "en-GB". Two voices can have the same name in two regions.
    public var language: String
    public var quality: Quality

    public init(id: String, name: String, language: String, quality: Quality = .normal) {
      self.id = id
      self.name = name
      self.language = language
      self.quality = quality
    }
  }

  @MainActor
  public enum SystemVoices {
    /// The key of ``VoiceSettings/systemVoices`` for a language: no region, and a script for Chinese only.
    public nonisolated static func key(for language: String) -> String {
      let parts = Locale.Language(identifier: language)
      guard let code = parts.languageCode?.identifier else { return language }
      if code == "zh" || code == "yue" {
        let script = parts.script ?? Locale.Language(identifier: parts.maximalIdentifier).script
        return script?.identifier == "Hant" ? "zh-Hant" : "zh-Hans"
      }
      return code == "no" ? "nb" : code
    }

    /// What the settings show for one language.
    public struct Choice: Sendable, Equatable {
      /// The best ones first.
      public var voices: [SystemVoice]
      /// The one that speaks when the person picked none, for the line "Automatic".
      public var standard: SystemVoice?
    }

    /// The voices of each language, without the ones that are a joke. Read it again after
    /// `AVSpeechSynthesizer.availableVoicesDidChangeNotification`. The system needs about 0.1 s, and more for its first
    /// answer, so it is not asked on the main thread.
    @concurrent
    public nonisolated static func choices(for languages: [String]) async -> [String: Choice] {
      let (all, device) = (installed, Locale.preferredLanguages)
      return languages.reduce(into: [:]) { choices, language in
        choices[language] = Choice(
          voices: sorted(all, for: language, device: device),
          standard: pick(
            for: language, picked: nil, device: device, voices: all, named: named(_:), standard: standard(of:)))
      }
    }

    nonisolated static var installed: [SystemVoice] {
      AVSpeechSynthesisVoice.speechVoices().filter { !$0.voiceTraits.contains(.isNoveltyVoice) }.map(SystemVoice.init)
    }

    /// Nil when it is not installed.
    nonisolated static func named(_ id: String) -> SystemVoice? {
      AVSpeechSynthesisVoice(identifier: id).map(SystemVoice.init)
    }

    /// The voice of System Settings for a language. An installed one of a better quality comes first.
    nonisolated static func standard(of tag: String) -> SystemVoice? {
      AVSpeechSynthesisVoice(language: tag).map(SystemVoice.init)
    }

    nonisolated static func sorted(_ voices: [SystemVoice], for language: String, device: [String]) -> [SystemVoice] {
      let key = key(for: language)
      let own = device.first { self.key(for: $0) == key }.flatMap(region)
      return voices.filter { self.key(for: $0.language) == key }.sorted { one, other in
        if one.quality != other.quality { return one.quality > other.quality }
        let (isOwn, isOtherOwn) = (region(one.language) == own, region(other.language) == own)
        if isOwn != isOtherOwn { return isOwn }
        return (one.language, one.name, one.id) < (other.language, other.name, other.id)
      }
    }

    /// `voices` is only asked for when nothing else fits: the system needs a moment for the list.
    nonisolated static func pick(
      for language: String, picked: String?, device: [String], voices: @autoclosure () -> [SystemVoice],
      named: (String) -> SystemVoice?, standard: (String) -> SystemVoice?
    ) -> SystemVoice? {
      if let voice = picked.flatMap(named) { return voice }
      let key = key(for: language)
      for tag in tags(for: language, device: device) {
        // The system answers with another language when it has none: "zh-Hant" gives a voice of the mainland.
        if let voice = standard(tag), self.key(for: voice.language) == key { return voice }
      }
      return sorted(voices(), for: language, device: device).first
    }

    /// The tags to ask for, the best first.
    nonisolated static func tags(for language: String, device: [String]) -> [String] {
      let key = key(for: language)
      let own = device.filter { self.key(for: $0) == key }
      if key == "zh-Hant" {
        // Only the regions have a voice.
        let isCantonese = Locale.Language(identifier: language).languageCode?.identifier == "yue"
        let place = region(language) ?? own.lazy.compactMap(region).first
        let isHongKong = isCantonese || place == "HK" || place == "MO"
        return isHongKong ? ["zh-HK", "zh-TW"] : ["zh-TW", "zh-HK"]
      }
      if key == "zh-Hans" { return ["zh-CN"] }
      return (region(language) == nil ? own + [language] : [language] + own) + [key]
    }

    private nonisolated static func region(_ tag: String) -> String? {
      Locale.Language(identifier: tag).region?.identifier
    }
  }

  extension SystemVoice {
    init(_ voice: AVSpeechSynthesisVoice) {
      let quality: Quality =
        switch voice.quality {
        case .premium: .premium
        case .enhanced: .enhanced
        default: .normal
        }
      self.init(id: voice.identifier, name: voice.name, language: voice.language, quality: quality)
    }
  }
#endif
