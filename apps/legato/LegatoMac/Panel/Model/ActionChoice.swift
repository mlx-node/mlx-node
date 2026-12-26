import LegatoKit
import NaturalLanguage

/// What the panel does with a text: an action of the person, or the check.
enum ActionChoice: Hashable, Identifiable {
  case check
  case action(WritingAction)

  static let checkId = "check"

  var id: String {
    switch self {
    case .check: Self.checkId
    case .action(let action): action.id
    }
  }

  var name: String {
    switch self {
    case .check: "Check"
    case .action(let action): action.shownName
    }
  }

  var symbol: String {
    switch self {
    case .check: "text.magnifyingglass"
    case .action(let action): action.symbol
    }
  }

  /// The kind of answer that it gives, as a color.
  var tone: Tone {
    switch self {
    case .check: .success
    case .action(let action): action.tone
    }
  }

  var isTranslation: Bool { if case .action(let action) = self { action.builtin == .translate } else { false } }

  /// The languages of the panel count. Own words can name a language themselves, and then a pick does nothing.
  var takesLanguage: Bool {
    guard case .action(let action) = self else { return false }
    return isTranslation && action.instruction.contains(WritingAction.languageMark)
  }

  /// The answer can take the place of the text.
  var isReplacement: Bool { if case .action(let action) = self { action.result == .replace } else { true } }

  /// Every choice, in the order of the keys ⌘1 to ⌘9: what the person put into the pill, Check, and the others.
  static func all(_ settings: WritingSettings) -> [ActionChoice] {
    let first = inPill(settings)
    let others = settings.actions.filter(\.isOffered).map(ActionChoice.action)
    return (first + [.check] + others).reduce(into: []) { list, choice in
      if !list.contains(where: { $0.id == choice.id }) { list.append(choice) }
    }
  }

  private static func inPill(_ settings: WritingSettings) -> [ActionChoice] {
    settings.mac.pillActions.prefix(3).compactMap { id in
      if id == checkId { return .check }
      return settings.actions.first { $0.id == id && $0.isOffered }.map(ActionChoice.action)
    }
  }

  /// The places of the pill for `text`. One word or a name has a definition and no hidden meaning, so Define stands in
  /// the place of Explain.
  static func pill(_ settings: WritingSettings, for text: String) -> [ActionChoice] {
    let places = inPill(settings)
    let define = settings.actions.first { $0.builtin == .define && $0.isOffered }
    guard let define, !places.contains(.action(define)), ShortText.isTerm(text) else { return places }
    return places.map { $0.id == WritingAction.Builtin.explain.rawValue ? .action(define) : $0 }
  }
}

enum ShortText {
  /// One word, or a short name such as "Kestrel Lane".
  static func isTerm(_ text: String) -> Bool {
    let text = text.trimmingCharacters(in: .whitespacesAndNewlines)
    guard !text.isEmpty, text.count <= 40, text.contains(where: \.isLetter),
      !text.contains(where: { $0.isNewline || ".,;:!?…。、，！？；：".contains($0) })
    else { return false }
    let words = text.split(whereSeparator: \.isWhitespace)
    if words.count > 1 { return words.count <= 3 && words.allSatisfy { $0.first?.isUppercase == true } }
    // Chinese, Japanese and Thai have no spaces, so a whole sentence looks like one word there.
    let tokens = NLTokenizer(unit: .word)
    tokens.string = text
    let count = tokens.tokens(for: text.startIndex..<text.endIndex).count
    return count <= 1 || (count == 2 && text.count <= 5) || text.contains("-") || text.contains("'")
      || text.contains("’")
  }
}
