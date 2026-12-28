import Foundation

/// Where the model is.
public enum Provider: String, Codable, Sendable, CaseIterable, Identifiable {
  /// The person's own computer with the Portato app.
  case portato
  case claude, openAI, gemini
  public var id: String { rawValue }
  public var needsKey: Bool { self != .portato }
}

/// The models of one provider. Nil: the default, which is the model of the computer for ``Provider/portato``.
public struct ModelChoice: Codable, Sendable, Hashable {
  /// Checks run often, so this one must be fast.
  public var check: String?
  public var rewrite: String?
  public init(check: String? = nil, rewrite: String? = nil) {
    self.check = check
    self.rewrite = rewrite
  }
}

public enum CheckLevel: String, Codable, Sendable, CaseIterable {
  /// Mistakes only.
  case standard
  /// Also a clearer wording for a sentence that is hard to follow.
  case thorough
}

public enum EnglishVariant: String, Codable, Sendable, CaseIterable {
  /// As the person writes.
  case any
  case american, british, canadian, australian, indian
}

public struct KeyboardSettings: Codable, Sendable, Hashable {
  public enum Layout: String, Codable, Sendable, CaseIterable { case qwerty, qwertz, azerty, spanish }
  public var layout: Layout
  public var correctsWords: Bool
  public var capitalizes: Bool
  public var doubleSpaceIsPeriod: Bool
  public var showsKeyPreview: Bool
  public var haptics: Bool
  public var clicks: Bool

  public init(
    layout: Layout = .qwerty, correctsWords: Bool = true, capitalizes: Bool = true, doubleSpaceIsPeriod: Bool = true,
    showsKeyPreview: Bool = true, haptics: Bool = true, clicks: Bool = true
  ) {
    self.layout = layout
    self.correctsWords = correctsWords
    self.capitalizes = capitalizes
    self.doubleSpaceIsPeriod = doubleSpaceIsPeriod
    self.showsKeyPreview = showsKeyPreview
    self.haptics = haptics
    self.clicks = clicks
  }
}

/// Everything that a person can change. It has no secret: ``KeyVault`` keeps the keys.
public struct WritingSettings: Codable, Sendable, Hashable {
  /// Nil until the person picked one.
  public var provider: Provider?
  /// The paired computer (`SavedHost.id`) of ``Provider/portato``.
  public var hostId: String?
  public var models: [String: ModelChoice]
  /// The providers that the person allowed to get their text, and when.
  public var consents: [String: Date]
  public var checksWhileTyping: Bool
  public var level: CheckLevel
  public var english: EnglishVariant
  /// The language of the reasons, as a BCP 47 tag. Nil: the language of the device.
  public var explainIn: String?
  /// The language of Translate, as a BCP 47 tag, and the one for a text that is in it already. Nil: picked from the
  /// languages of the device.
  public var translateTo: String?
  public var translateBack: String?
  /// The person's own rules for each check and each action, such as "Write the numbers up to ten as words".
  public var rules: String
  public var actions: [WritingAction]
  public var words: WordList
  public var keyboard: KeyboardSettings
  public var mac: MacSettings

  public init() {
    provider = nil
    hostId = nil
    models = [:]
    consents = [:]
    checksWhileTyping = true
    level = .standard
    english = .any
    explainIn = nil
    translateTo = nil
    translateBack = nil
    rules = ""
    actions = WritingAction.defaults
    words = WordList()
    keyboard = KeyboardSettings()
    mac = MacSettings()
  }

  public func choice(for provider: Provider) -> ModelChoice { models[provider.rawValue] ?? ModelChoice() }

  /// A text that is in ``translateTo`` already goes to ``translateBack``. Only the Mac app has a switch for it.
  var turnsTranslationsBack: Bool {
    #if os(macOS)
      mac.turnsBack
    #else
      true
    #endif
  }
}

// A file can be from an older or a newer app, or from another process that broke it. One bad field takes its default
// and never costs the person the rest, such as their own actions.

/// An element that a list can lose without the others.
struct Lossy<Value: Decodable>: Decodable {
  var value: Value?
  init(from decoder: any Decoder) throws { value = try? Value(from: decoder) }
}

extension KeyedDecodingContainer {
  func value<Value: Decodable>(_ key: Key, or fallback: Value) -> Value {
    (try? decodeIfPresent(Value.self, forKey: key)) ?? fallback
  }

  /// Nil also for a value that cannot be read.
  func optional<Value: Decodable>(_ key: Key) -> Value? { (try? decodeIfPresent(Value.self, forKey: key)) ?? nil }

  func list<Value: Decodable>(_ key: Key) -> [Value]? {
    let list: [Lossy<Value>]? = optional(key)
    return list?.compactMap(\.value)
  }

  func table<Value: Decodable>(_ key: Key) -> [String: Value]? {
    let table: [String: Lossy<Value>]? = optional(key)
    return table?.compactMapValues(\.value)
  }
}

extension ModelChoice {
  public init(from decoder: any Decoder) throws {
    let values = try decoder.container(keyedBy: CodingKeys.self)
    self.init(check: values.optional(.check), rewrite: values.optional(.rewrite))
  }
}

extension KeyboardSettings {
  public init(from decoder: any Decoder) throws {
    let values = try decoder.container(keyedBy: CodingKeys.self)
    self.init()
    layout = values.value(.layout, or: layout)
    correctsWords = values.value(.correctsWords, or: correctsWords)
    capitalizes = values.value(.capitalizes, or: capitalizes)
    doubleSpaceIsPeriod = values.value(.doubleSpaceIsPeriod, or: doubleSpaceIsPeriod)
    showsKeyPreview = values.value(.showsKeyPreview, or: showsKeyPreview)
    haptics = values.value(.haptics, or: haptics)
    clicks = values.value(.clicks, or: clicks)
  }
}

extension WritingSettings {
  public init(from decoder: any Decoder) throws {
    let values = try decoder.container(keyedBy: CodingKeys.self)
    self.init()
    provider = values.optional(.provider)
    hostId = values.optional(.hostId)
    models = values.table(.models) ?? models
    consents = values.table(.consents) ?? consents
    checksWhileTyping = values.value(.checksWhileTyping, or: checksWhileTyping)
    level = values.value(.level, or: level)
    english = values.value(.english, or: english)
    explainIn = values.optional(.explainIn)
    translateTo = values.optional(.translateTo)
    translateBack = values.optional(.translateBack)
    rules = values.value(.rules, or: rules)
    actions = values.list(.actions).map(WritingAction.withEachBuiltin) ?? actions
    words = values.value(.words, or: words)
    keyboard = values.value(.keyboard, or: keyboard)
    mac = values.value(.mac, or: mac)
  }
}
