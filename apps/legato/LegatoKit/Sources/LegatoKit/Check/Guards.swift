import Foundation

/// Decides what of a model's answer is a correction. A wrong fix costs more trust than a mistake that nobody showed.
struct Guards {
  var keep: [String] = []
  /// The person's own rules can ask for other numbers, such as "three" for 3.
  var hasOwnRules = false

  /// The corrected sentence, or nil when nothing of the answer is a correction.
  func corrected(_ sentence: Sentence, _ answer: String, kind: Correction.Kind) -> String? {
    let old = sentence.text
    var new = answer.trimmingCharacters(in: .whitespacesAndNewlines)
    if new.contains(where: \.isNewline) { return nil }
    if !sentence.mark.isEmpty, Sentence.listMark(Substring(old)).isEmpty {
      new = String(new[Sentence.listMark(Substring(new)).endIndex...])
    }
    new = withSigns(of: old, unquoted(new, old))
    if sentence.isOpen { new = withoutEnd(new, old) }

    let kept = Fixed.places(of: keep + Fixed.parts(old), in: old)
    let moves = Moves(old, new)
    var isCut = false
    new = WordDiff.accepted(old, new) { step in
      if kept.contains(where: { NSIntersectionRange($0, step.range).length > 0 || isInside(step.range, $0) }) {
        return true
      }
      // The person still types here.
      if sentence.isOpen, step.isAtEnd, step.removed.allSatisfy(\.isWhitespace), !moves.bring(step.added) {
        if WordDiff.isWord(step.added) { isCut = true }
        return true
      }
      return WordDiff.plain(step.removed) == WordDiff.plain(step.added)
    }
    // The word that is gone can be in the end that was cut, in another form.
    if isCut, moves.loseWords { return nil }
    guard new != old, !new.isEmpty, keepsNumbers(old, new), keepsScripts(old, new) else { return nil }
    let links = Fixed.parts(old)
    guard links.allSatisfy(new.contains) else { return nil }
    let likeness = WordDiff.likeness(old, new)
    if kind == .mistake, likeness < 0.4 { return nil }
    // The letters, because the recognizer takes "Im hapy" for German. German and English share up to 0.86 of them.
    if likeness < 0.75, WordDiff.sharedLetters(old, new) < 0.87, isTranslated(old, new) { return nil }
    return new
  }

  /// The words that a correction takes away somewhere. A diff shows a word that moved as gone in one place and new in
  /// another one.
  private struct Moves {
    private var removed: Set<String> = []
    /// A word is gone, nothing stands in its place, and the new text does not have it.
    private(set) var loseWords = false

    init(_ old: String, _ new: String) {
      let all = Self.words(new)
      _ = WordDiff.accepted(old, new) { step in
        let gone = Self.words(step.removed)
        removed.formUnion(gone)
        if !WordDiff.isWord(step.added), !gone.isSubset(of: all) { loseWords = true }
        return false
      }
    }

    func bring(_ added: String) -> Bool { !Self.words(added).isDisjoint(with: removed) }

    private static func words(_ text: String) -> Set<String> {
      Set(WordDiff.tokens(text.lowercased()).filter(WordDiff.isWord))
    }
  }

  /// Without the closing signs that the model put after an unfinished sentence, and without the `¿` that came with
  /// them.
  private func withoutEnd(_ new: String, _ old: String) -> String {
    let core = new[...].trimmingSuffix(while: Script.isEndOfSentence)
    let end = new[core.endIndex...]
    var result = String(core)
    for (first, last) in [("¿", "?"), ("¡", "!")] where end.contains(last) && !old.contains(first) {
      if let place = result.range(of: first, options: .backwards) { result.removeSubrange(place) }
    }
    return result
  }

  /// ``keepsScripts(_:_:)`` does not see German that became English. Only for texts that share little: the recognizer
  /// can take a sentence with mistakes for another language.
  private func isTranslated(_ old: String, _ new: String) -> Bool {
    guard let before = Languages.detect(old, device: []), let after = Languages.detect(new, device: []) else {
      return false
    }
    return !Languages.isSame(before, after)
  }

  private func isInside(_ point: NSRange, _ range: NSRange) -> Bool {
    point.length == 0 && point.location > range.location && point.location < NSMaxRange(range)
  }

  private func keepsNumbers(_ old: String, _ new: String) -> Bool {
    let before = Fixed.digits(old)
    let after = Fixed.digits(new)
    if before == after { return true }
    guard hasOwnRules else { return false }
    var rest = before[...]
    return after.allSatisfy { digit in
      guard let place = rest.firstIndex(of: digit) else { return false }
      rest = rest[(place + 1)...]
      return true
    }
  }

  /// No word in another script came in, so nothing was translated.
  private func keepsScripts(_ old: String, _ new: String) -> Bool {
    guard Script.families(new).isSubset(of: Script.families(old)) else { return false }
    var isKept = true
    _ = WordDiff.accepted(old, new) { step in
      let removed = Script.families(step.removed)
      let added = Script.families(step.added)
      if !removed.isEmpty, !added.isEmpty, removed.isDisjoint(with: added) { isKept = false }
      return false
    }
    return isKept
  }

  /// Without quotes around the whole sentence that the text does not have.
  private func unquoted(_ new: String, _ old: String) -> String {
    let pairs: [Character: Character] = ["\"": "\"", "“": "”", "`": "`", "「": "」"]
    guard let first = new.first, let last = new.last, new.count > 2, pairs[first] == last, old.first != first else {
      return new
    }
    return String(new.dropFirst().dropLast())
  }

  /// The model writes straight signs, and iOS writes curly ones.
  private func withSigns(of old: String, _ new: String) -> String {
    var new = new
    for (one, other) in [("’", "'"), ("…", "...")] {
      if old.contains(one), !old.contains(other) {
        new = new.replacing(other, with: one)
      } else if !old.contains(one) {
        new = new.replacing(one, with: other)
      }
    }
    return new
  }
}
