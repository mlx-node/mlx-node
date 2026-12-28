import Foundation

/// The spelling of the device. The keyboard has one on `UITextChecker`, and a test has a list.
public protocol SpellingSource {
  func isKnown(_ word: String) -> Bool
  /// The words that `word` can be, the best first.
  func guesses(for word: String) -> [String]
  /// The words that start with `part`, the best first.
  func completions(for part: String) -> [String]
}

/// What the bar shows for the word before the cursor.
public struct WordSuggestions: Sendable, Hashable {
  public struct Candidate: Sendable, Hashable, Identifiable {
    public enum Kind: Sendable { case typed, correction, completion }
    public var text: String
    public var kind: Kind
    public var id: String { "\(kind) \(text)" }
    public init(_ text: String, _ kind: Kind) {
      self.text = text
      self.kind = kind
    }
  }

  /// The word as it stands in the text.
  public var typed: String
  /// At most three: the typed word, the best one, another one.
  public var candidates: [Candidate]
  /// Takes the place of the typed word at the next space. Nil: nothing is sure enough.
  public var replacement: String?

  public init(typed: String = "", candidates: [Candidate] = [], replacement: String? = nil) {
    self.typed = typed
    self.candidates = candidates
    self.replacement = replacement
  }

  /// The replacement in front of `ending`. Nil: the typed word stays. "evtl." brings a period of its own.
  public func replacement(before ending: String) -> String? {
    guard var new = replacement else { return nil }
    if ending == ".", new.last == "." { new.removeLast() }
    return new == typed ? nil : new
  }
}

/// Finds the word that a person meant. It rather leaves a mistake than changes a right word: a wrong change is what
/// people dislike most about such a keyboard.
public struct Autocorrect: Sendable {
  /// A BCP 47 tag, for the lists of words. A person can write in two languages on the same keys.
  public var language: String { didSet { if language != oldValue { common = .of(language) } } }
  private let distance: KeyDistance
  private var common: CommonWords
  private var kept: Set<String>
  private var replacements: [String: String]
  private var shortcuts: [String: String]
  private var putBack: Set<String> = []

  /// `names`: words of the person's contacts. `shortcuts`: the text replacements of iOS Settings.
  public init(
    letters: Letters = .qwerty, language: String = "en", keep: [String] = [],
    replacements: [(from: String, to: String)] = [], names: [String] = [],
    shortcuts: [(from: String, to: String)] = []
  ) {
    self.language = language
    distance = KeyDistance(letters)
    common = CommonWords.of(language)
    // A kept term of two words also protects each of them.
    kept = Set((keep + names).flatMap { [Self.fold($0)] + $0.split(separator: " ").map { Self.fold(String($0)) } })
    self.replacements = Self.table(replacements)
    self.shortcuts = Self.table(shortcuts)
  }

  private static func table(_ pairs: [(from: String, to: String)]) -> [String: String] {
    Dictionary(pairs.map { (fold($0.from), $0.to) }, uniquingKeysWith: { first, _ in first })
  }

  private static func fold(_ word: String) -> String { word.lowercased().replacing("’", with: "'") }

  /// The person took a correction back, or picked the typed word. It stays as it is until the keyboard ends.
  public mutating func remember(_ word: String) { putBack.insert(Self.fold(word)) }

  /// `isNameLike`: the person wrote a capital where no sentence starts, so it can be a name.
  public func suggestions(
    for word: String, isNameLike: Bool = false, spelling: some SpellingSource
  ) -> WordSuggestions {
    guard !word.isEmpty else { return WordSuggestions() }
    let typed = WordSuggestions.Candidate(word, .typed)
    let key = Self.fold(word)
    guard !putBack.contains(key) else { return WordSuggestions(typed: word, candidates: [typed]) }

    // The person's own rules win over everything.
    if let own = replacements[key] ?? shortcuts[key] {
      let text = Self.match(own, to: word)
      guard text != word else { return WordSuggestions(typed: word, candidates: [typed]) }
      return WordSuggestions(typed: word, candidates: [typed, .init(text, .correction)], replacement: text)
    }
    guard !kept.contains(key), Self.isPlain(word) else { return WordSuggestions(typed: word, candidates: [typed]) }

    if let short = shortForm(key) {
      let text = Self.match(short, to: word)
      let isRight = text.replacing("’", with: "'") == word.replacing("’", with: "'")
      if !isRight {
        return WordSuggestions(typed: word, candidates: [typed, .init(text, .correction)], replacement: text)
      }
    }

    let isKnown = common.often.contains(key) || CommonWords.chat.contains(key) || spelling.isKnown(word)
    let endings = completions(of: word, spelling)
    if isKnown || word.count < 2 || Self.isStretched(key) {
      return WordSuggestions(typed: word, candidates: [typed] + endings.prefix(2))
    }
    let ranked = corrections(of: word, spelling)
    let first = ranked.first
    let isSure = !isNameLike && first.map { self.isSure($0, before: ranked.dropFirst().first, for: word) } ?? false
    // An unfinished word is no mistake yet: "tomor" shows "tomorrow" before "tumor".
    var others = ranked.map { WordSuggestions.Candidate(Self.match($0.text, to: word), .correction) }
    if !isSure { others = Self.mix(endings, others) }
    others = others.reduce(into: []) { list, one in
      if !list.contains(where: { $0.text == one.text }) { list.append(one) }
    }
    return WordSuggestions(
      typed: word, candidates: [typed] + others.prefix(2), replacement: isSure ? others.first?.text : nil)
  }

  // MARK: Which word

  private struct Ranked {
    var text: String
    var cost: Double
    /// The device has it at the first place.
    var isFirst: Bool
  }

  private func corrections(of word: String, _ spelling: some SpellingSource) -> [Ranked] {
    // For "Hte" iOS gives "tHe" before "The".
    let start = word.prefix(1).lowercased() + word.dropFirst()
    return spelling.guesses(for: start).prefix(12).enumerated().map { place, guess in
      var cost = distance(word, guess)
      if common.often.contains(Self.fold(guess)) { cost -= 0.25 }
      // "ADN" for "adn": the same letters, and rarely what a person means.
      if guess.count > 1, guess.allSatisfy(\.isUppercase) { cost += 0.6 }
      // The order of the device counts a little, because it knows how often a word is used.
      return Ranked(text: guess, cost: cost + min(0.2, Double(place) * 0.03), isFirst: place == 0)
    }
    .sorted { $0.cost < $1.cost }
  }

  private func isSure(_ first: Ranked, before second: Ranked?, for word: String) -> Bool {
    let limits: (cost: Double, lead: Double) =
      switch word.count {
      case ...2: (0, 0)
      case 3: (0.5, 0.15)
      case 4, 5: (1, 0.15)
      default: (1.7, 0.1)
      }
    guard limits.cost > 0, first.cost <= limits.cost, isPlausible(first, for: word) else { return false }
    return second.map { $0.cost - first.cost >= limits.lead } ?? true
  }

  /// The nearest word on the keys can be one that nobody uses, so something else must speak for it, too.
  private func isPlausible(_ guess: Ranked, for word: String) -> Bool {
    if Self.letters(guess.text) == Self.letters(word) {
      // An accent needs a long press, so it is on purpose.
      return !Self.hasAccent(word) || Self.hasAccent(guess.text)
    }
    if common.often.contains(Self.fold(guess.text)) { return true }
    // "Haruto" and "Naruto": the guess is a name, so the typed word can be one.
    let areNames = word.first?.isUppercase == true && guess.text.first?.isUppercase == true
    return guess.isFirst && !areNames
  }

  private static func plain(_ word: String) -> String {
    word.lowercased().folding(options: .diacriticInsensitive, locale: nil)
  }
  private static func letters(_ word: String) -> String { plain(word).filter(\.isLetter) }
  private static func hasAccent(_ word: String) -> Bool { plain(word) != word.lowercased() }

  private func shortForm(_ key: String) -> String? {
    if language.hasPrefix("en"), key == "i" { return "I" }
    return common.shortForms[key.replacing("'", with: "")]
  }

  private func completions(of word: String, _ spelling: some SpellingSource) -> [WordSuggestions.Candidate] {
    guard word.count > 1 else { return [] }
    let key = Self.fold(word)
    // iOS sorts them by how often people use them.
    return spelling.completions(for: word).lazy.filter { Self.fold($0) != key }.prefix(3)
      .map { .init(Self.match($0, to: word), .completion) }
  }

  private static func mix(
    _ endings: [WordSuggestions.Candidate], _ corrections: [WordSuggestions.Candidate]
  ) -> [WordSuggestions.Candidate] {
    guard let ending = endings.first else { return corrections }
    return [ending] + corrections.prefix(1) + endings.dropFirst()
  }

  // MARK: Which words stay

  /// Only letters, and at most one capital at the start. A code, a handle, a link, a brand such as "iPhone" and an
  /// abbreviation are not for the spelling.
  static func isPlain(_ word: String) -> Bool {
    let letters = word.filter { $0 != "'" && $0 != "’" }
    guard letters.allSatisfy(\.isLetter), !letters.contains(where: WordScanner.isIdeograph) else { return false }
    return !letters.dropFirst().contains(where: \.isUppercase)
  }

  /// "sooo" and "hahaha" are on purpose.
  private static func isStretched(_ key: String) -> Bool {
    let signs = Array(key)
    if signs.indices.dropFirst(2).contains(where: { signs[$0] == signs[$0 - 1] && signs[$0] == signs[$0 - 2] }) {
      return true
    }
    return signs.count >= 4 && Set(signs).count <= 2
  }

  /// `text` with the capital that the person wrote.
  static func match(_ text: String, to word: String) -> String {
    guard word.first?.isUppercase == true, let first = text.first, first.isLowercase,
      !text.dropFirst().contains(where: \.isUppercase)
    else { return text }
    return first.uppercased() + text.dropFirst()
  }
}

/// The last word that changed by itself, so that a delete right after it can put the typed one back.
public struct LastCorrection: Sendable, Hashable {
  public var typed: String
  public var replacement: String
  /// The space or the sign that came after it.
  public var ending: String
  public init(typed: String, replacement: String, ending: String) {
    self.typed = typed
    self.replacement = replacement
    self.ending = ending
  }

  /// "teh." became "the.", and now "c" comes: it is an address or "i.e.", so the typed word comes back.
  public func undo(for sign: String, in before: String) -> TypingRules.Change? {
    guard ending == ".", let first = sign.first, first.isLetter || first.isNumber, var change = undo(in: before) else {
      return nil
    }
    change.insert += ending
    return change
  }

  /// What a delete changes, or nil when the text before the cursor is not the one after the correction.
  public func undo(in before: String) -> TypingRules.Change? {
    let text = replacement + ending
    guard before.hasSuffix(text) else { return nil }
    return TypingRules.Change(delete: text.count, insert: typed)
  }
}
