/// What only the Mac app has. The iPhone app keeps it as it is.
public struct MacSettings: Codable, Sendable, Hashable {
  public enum PillStyle: String, Codable, Sendable, CaseIterable { case color, plain }

  public var showsPill: Bool
  /// Seconds: 0, 0.5 or 1.
  public var pillDelay: Double
  public var pillStyle: PillStyle
  public var pillShowsNames: Bool
  /// The actions in the pill, by id, at most three. An id with no action has no place.
  public var pillActions: [String]
  public var shortcuts: Shortcuts
  /// `⌘C` twice opens the panel with the copied text.
  public var opensOnDoubleCopy: Bool
  /// The apps where Legato does nothing by itself.
  public var excludedApps: [ExcludedApp]
  /// Steps from the normal size of the text in the panel, -3 to 6.
  public var textSize: Int
  /// A text in ``WritingSettings/translateTo`` goes to ``WritingSettings/translateBack``.
  public var turnsBack: Bool
  /// The languages picked in the panel, the last one first, at most six.
  public var recentLanguages: [String]
  public var compares: Bool
  /// At most three.
  public var comparesWith: [EnginePick]
  public var copiesScreenText: Bool
  public var voice: VoiceSettings
  public var finishedSetup: Bool

  public init() {
    showsPill = true
    pillDelay = 0
    pillStyle = .color
    pillShowsNames = true
    pillActions = ["translate", "explain", "improve"]
    shortcuts = Shortcuts()
    opensOnDoubleCopy = false
    excludedApps = []
    textSize = 0
    turnsBack = true
    recentLanguages = []
    compares = false
    comparesWith = []
    copiesScreenText = false
    voice = VoiceSettings()
    finishedSetup = false
  }
}

public struct ExcludedApp: Codable, Sendable, Hashable, Identifiable {
  /// The bundle id.
  public var id: String
  public var name: String
  public init(id: String, name: String) {
    self.id = id
    self.name = name
  }
}

/// A key with its modifiers, as Carbon has them.
public struct KeyShortcut: Codable, Sendable, Hashable {
  /// The place of the key on the keyboard (`kVK_…`).
  public var keyCode: UInt32
  /// `cmdKey`, `optionKey`, `controlKey`, `shiftKey`.
  public var modifiers: UInt32
  public init(keyCode: UInt32, modifiers: UInt32) {
    self.keyCode = keyCode
    self.modifiers = modifiers
  }
}

/// Nil: no shortcut.
public struct Shortcuts: Codable, Sendable, Hashable {
  /// Opens the panel with the selection, or empty when there is none.
  public var open: KeyShortcut?
  public var screenText: KeyShortcut?

  /// Control and Option with L and with O.
  public static let openStandard = KeyShortcut(keyCode: 0x25, modifiers: 0x1800)
  public static let screenTextStandard = KeyShortcut(keyCode: 0x1F, modifiers: 0x1800)

  public init(open: KeyShortcut? = Self.openStandard, screenText: KeyShortcut? = Self.screenTextStandard) {
    self.open = open
    self.screenText = screenText
  }
}

public struct VoiceSettings: Codable, Sendable, Hashable {
  public enum Source: String, Codable, Sendable, CaseIterable { case system, gemini }
  public enum Speed: String, Codable, Sendable, CaseIterable { case slow, normal, fast, faster }
  public var source: Source
  public var speed: Speed
  /// The picked Mac voice of a language, by base language tag.
  public var systemVoices: [String: String]
  public var geminiVoice: String

  public init(
    source: Source = .system, speed: Speed = .normal, systemVoices: [String: String] = [:],
    geminiVoice: String = "Kore"
  ) {
    self.source = source
    self.speed = speed
    self.systemVoices = systemVoices
    self.geminiVoice = geminiVoice
  }
}

extension MacSettings {
  public init(from decoder: any Decoder) throws {
    let values = try decoder.container(keyedBy: CodingKeys.self)
    self.init()
    showsPill = values.value(.showsPill, or: showsPill)
    pillDelay = values.value(.pillDelay, or: pillDelay)
    pillStyle = values.value(.pillStyle, or: pillStyle)
    pillShowsNames = values.value(.pillShowsNames, or: pillShowsNames)
    pillActions = values.list(.pillActions) ?? pillActions
    shortcuts = values.value(.shortcuts, or: shortcuts)
    opensOnDoubleCopy = values.value(.opensOnDoubleCopy, or: opensOnDoubleCopy)
    excludedApps = values.list(.excludedApps) ?? excludedApps
    textSize = values.value(.textSize, or: textSize)
    turnsBack = values.value(.turnsBack, or: turnsBack)
    recentLanguages = values.list(.recentLanguages) ?? recentLanguages
    compares = values.value(.compares, or: compares)
    comparesWith = values.list(.comparesWith) ?? comparesWith
    copiesScreenText = values.value(.copiesScreenText, or: copiesScreenText)
    voice = values.value(.voice, or: voice)
    finishedSetup = values.value(.finishedSetup, or: finishedSetup)
  }
}

extension Shortcuts {
  public init(from decoder: any Decoder) throws {
    let values = try decoder.container(keyedBy: CodingKeys.self)
    // An absent one was removed by the person.
    self.init(open: values.optional(.open), screenText: values.optional(.screenText))
  }
}

extension VoiceSettings {
  public init(from decoder: any Decoder) throws {
    let values = try decoder.container(keyedBy: CodingKeys.self)
    self.init()
    source = values.value(.source, or: source)
    speed = values.value(.speed, or: speed)
    systemVoices = values.table(.systemVoices) ?? systemVoices
    geminiVoice = values.value(.geminiVoice, or: geminiVoice)
  }
}
