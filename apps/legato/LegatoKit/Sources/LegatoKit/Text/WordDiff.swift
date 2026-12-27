import Foundation

/// The words that two versions of a sentence do not share. Words in a script with spaces, characters in Chinese,
/// Japanese and Thai: a diff inside a word would show single letters, and nobody can read that.
struct WordDiff {
  private struct Change {
    var old: Range<Int>
    var new: Range<Int>
  }

  var pieces: [Correction.Piece] = []
  /// The ranges are in UTF-16 units of the old text, after `offset`.
  var edits: [TextEdit] = []

  init(_ old: String, _ new: String, offset: Int = 0) {
    let before = Self.tokens(old)
    let after = Self.tokens(new)
    let changes = Self.changes(before, after)
    pieces = Self.pieces(changes, before, after)

    var starts = [offset]
    for token in before { starts.append(starts[starts.count - 1] + token.utf16.count) }
    for change in Self.readable(changes, before, after) {
      let original = before[change.old].joined()
      let replacement = after[change.new].joined()
      guard original != replacement else { continue }
      edits.append(
        TextEdit(
          range: NSRange(location: starts[change.old.lowerBound], length: original.utf16.count), original: original,
          replacement: replacement))
    }
  }

  /// One change with its place in the old text, for a rule that takes it back.
  struct Step {
    /// In UTF-16 units of the old text.
    var range: NSRange
    var removed: String
    var added: String
    /// Nothing of the old text comes after it.
    var isAtEnd: Bool
  }

  /// `new` without the changes that `refuses` names.
  static func accepted(_ old: String, _ new: String, refuses: (Step) -> Bool) -> String {
    let before = tokens(old)
    let after = tokens(new)
    var starts = [0]
    for token in before { starts.append(starts[starts.count - 1] + token.utf16.count) }
    var result = ""
    var done = 0
    // A quote that is only drawn in another way is no change, and the old one stays.
    for change in changes(before.map(plain), after.map(plain)) {
      result += before[done..<change.old.lowerBound].joined()
      let place = starts[change.old.lowerBound]
      let step = Step(
        range: NSRange(location: place, length: starts[change.old.upperBound] - place),
        removed: before[change.old].joined(), added: after[change.new].joined(),
        isAtEnd: change.old.upperBound == before.count)
      result += refuses(step) ? step.removed : step.added
      done = change.old.upperBound
    }
    return result + before[done...].joined()
  }

  /// How much of both texts is the same, from 0 to 1.
  static func likeness(_ old: String, _ new: String) -> Double {
    let words = share(tokens(old).filter(isWord), tokens(new).filter(isWord))
    // Most words of a short sentence can have a typo. In a long text the letters say nothing, and take half a second.
    return words >= 0.5 || old.utf16.count > 1000 ? words : max(words, sharedLetters(old, new) - 0.15)
  }

  static func sharedLetters(_ old: String, _ new: String) -> Double {
    share(Array(old.lowercased()), Array(new.lowercased()))
  }

  private static func share<Element: Hashable>(_ a: [Element], _ b: [Element]) -> Double {
    guard !a.isEmpty || !b.isEmpty else { return 1 }
    let removed = b.difference(from: a).removals.count
    return Double(2 * (a.count - removed)) / Double(a.count + b.count)
  }

  /// `text` without what is only a way to draw the same sign.
  static func plain(_ text: String) -> String {
    var plain = ""
    for character in text {
      switch character {
      case "“", "”", "„", "«", "»": plain.append("\"")
      case "’", "‘": plain.append("'")
      case "–", "—": plain.append("-")
      case "…": plain.append("...")
      case "\u{00A0}", "\u{202F}", "\u{3000}": plain.append(" ")
      default: plain.append(character)
      }
    }
    return plain
  }

  // MARK: Tokens

  static func tokens(_ text: String) -> [String] {
    var tokens: [String] = []
    var word = ""
    func close() {
      if !word.isEmpty { tokens.append(word) }
      word = ""
    }
    let characters = Array(text)
    for (index, character) in characters.enumerated() {
      if isPartOfWord(character) || joins(characters, at: index) {
        word.append(character)
      } else {
        close()
        tokens.append(String(character))
      }
    }
    close()
    return tokens
  }

  private static func isPartOfWord(_ character: Character) -> Bool {
    (character.isLetter || character.isNumber || character == "_") && !Script.hasNoSpaces(character)
  }

  /// A sign inside a word: `don't`, `check-in`, `3.50`, `example.com`.
  private static func joins(_ characters: [Character], at index: Int) -> Bool {
    guard "'’-.@/:".contains(characters[index]), index > 0, index + 1 < characters.count else { return false }
    return isPartOfWord(characters[index - 1]) && isPartOfWord(characters[index + 1])
  }

  static func isWord(_ token: String) -> Bool { token.contains { $0.isLetter || $0.isNumber } }
  private static func isSpace(_ token: String) -> Bool { token.allSatisfy(\.isWhitespace) }

  // MARK: Changes

  private static func changes(_ old: [String], _ new: [String]) -> [Change] {
    var start = 0
    while start < old.count, start < new.count, old[start] == new[start] { start += 1 }
    var end = 0
    while end < old.count - start, end < new.count - start, old[old.count - 1 - end] == new[new.count - 1 - end] {
      end += 1
    }
    let a = Array(old[start..<(old.count - end)])
    let b = Array(new[start..<(new.count - end)])
    if a.isEmpty, b.isEmpty { return [] }

    var removed = Set<Int>()
    var added = Set<Int>()
    for change in b.difference(from: a) {
      switch change {
      case .remove(let place, _, _): removed.insert(place)
      case .insert(let place, _, _): added.insert(place)
      }
    }
    var changes: [Change] = []
    var i = 0
    var j = 0
    while i < a.count || j < b.count {
      let from = (i, j)
      while removed.contains(i) || added.contains(j) {
        if removed.contains(i) { i += 1 } else { j += 1 }
      }
      if (i, j) != from {
        changes.append(Change(old: start + from.0..<start + i, new: start + from.1..<start + j))
      }
      if i < a.count, j < b.count {
        i += 1
        j += 1
      }
    }
    return joined(changes, old).map { tightened($0, old, new) }
  }

  /// Changes with only a space between them are one change.
  private static func joined(_ changes: [Change], _ old: [String]) -> [Change] {
    var result: [Change] = []
    for change in changes {
      if let last = result.last, old[last.old.upperBound..<change.old.lowerBound].allSatisfy(isSpace) {
        result[result.count - 1] = Change(
          old: last.old.lowerBound..<change.old.upperBound, new: last.new.lowerBound..<change.new.upperBound)
      } else {
        result.append(change)
      }
    }
    return result
  }

  /// Without what both sides have at their start and end.
  private static func tightened(_ change: Change, _ old: [String], _ new: [String]) -> Change {
    var change = change
    while !change.old.isEmpty, !change.new.isEmpty, old[change.old.lowerBound] == new[change.new.lowerBound] {
      change.old = change.old.lowerBound + 1..<change.old.upperBound
      change.new = change.new.lowerBound + 1..<change.new.upperBound
    }
    while !change.old.isEmpty, !change.new.isEmpty, old[change.old.upperBound - 1] == new[change.new.upperBound - 1] {
      change.old = change.old.lowerBound..<change.old.upperBound - 1
      change.new = change.new.lowerBound..<change.new.upperBound - 1
    }
    return change
  }

  private static func pieces(_ changes: [Change], _ old: [String], _ new: [String]) -> [Correction.Piece] {
    var pieces: [Correction.Piece] = []
    func add(_ change: Correction.Piece.Change, _ tokens: ArraySlice<String>) {
      if !tokens.isEmpty { pieces.append(Correction.Piece(change, tokens.joined())) }
    }
    var done = 0
    for change in changes {
      add(.same, old[done..<change.old.lowerBound])
      add(.removed, old[change.old])
      add(.added, new[change.new])
      done = change.old.upperBound
    }
    add(.same, old[done...])
    return pieces
  }

  /// A change that only adds or only removes takes the word beside it, so that "have went → went" can be read alone.
  private static func readable(_ changes: [Change], _ old: [String], _ new: [String]) -> [Change] {
    var result: [Change] = []
    for (index, change) in changes.enumerated() {
      var change = change
      let floor = result.last?.old.upperBound ?? 0
      let ceiling = index + 1 < changes.count ? changes[index + 1].old.lowerBound : old.count
      let side = change.old.isEmpty ? new[change.new] : old[change.old]
      if change.old.isEmpty || change.new.isEmpty || side.allSatisfy(isSpace) {
        let before = wordBefore(change.old.lowerBound, floor: floor, old)
        let after = wordAfter(change.old.upperBound, ceiling: ceiling, old)
        // A sign belongs to the word before it, and so does a character of a script without spaces.
        let first = side.first { !isSpace($0) }
        let takesBefore = first.map { !isWord($0) || $0.contains(where: Script.hasNoSpaces) } ?? false
        if let before, takesBefore || after == nil {
          change.new = change.new.lowerBound - (change.old.lowerBound - before)..<change.new.upperBound
          change.old = before..<change.old.upperBound
        } else if let after {
          change.new = change.new.lowerBound..<change.new.upperBound + (after - change.old.upperBound)
          change.old = change.old.lowerBound..<after
        }
      }
      if let last = result.last, last.old.upperBound == change.old.lowerBound {
        result[result.count - 1] = Change(
          old: last.old.lowerBound..<change.old.upperBound, new: last.new.lowerBound..<change.new.upperBound)
      } else {
        result.append(change)
      }
    }
    return result
  }

  /// The start of the word that ends before `place`, with only spaces between.
  private static func wordBefore(_ place: Int, floor: Int, _ old: [String]) -> Int? {
    var index = place - 1
    while index >= floor, isSpace(old[index]) { index -= 1 }
    return index >= floor ? index : nil
  }

  private static func wordAfter(_ place: Int, ceiling: Int, _ old: [String]) -> Int? {
    var index = place
    while index < ceiling, isSpace(old[index]) { index += 1 }
    return index < ceiling ? index + 1 : nil
  }
}

extension Correction.Piece {
  /// The runs of `new` against `old`, for a view of the changes. Empty when the two have too little in common, or are
  /// too long to compare while a person waits.
  public static func changes(from old: String, to new: String) -> [Correction.Piece] {
    guard max(old.utf16.count, new.utf16.count) <= 8000, WordDiff.likeness(old, new) >= 0.3 else { return [] }
    return WordDiff(old, new).pieces
  }
}
