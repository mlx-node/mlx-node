import Foundation

/// The text that an action works on, and that its answer takes the place of.
public struct ActionText: Sendable, Hashable {
  public enum Scope: Sendable {
    /// iOS shows the sentence around the cursor and does not say if there are others.
    case sentence
    case sentences
    case selection
    /// iOS shows only the ends of the selection, so an answer in its place would delete the middle.
    case cutSelection
  }

  public let snapshot: DocumentSnapshot
  public let scope: Scope

  public var text: String { snapshot.text }
  public var canBeReplaced: Bool { scope != .cutSelection }

  /// Nil: the app shows only a piece of one sentence, and nobody can rewrite that well.
  public init?(_ now: DocumentSnapshot, start: TextStart) {
    if now.hasSelection {
      (snapshot, scope) = (now, now.isCut ? .cutSelection : .selection)
      return
    }
    guard let text = now.wholeSentences(start: start) else { return nil }
    snapshot = text == now.visible ? now : DocumentSnapshot(id: now.id, before: text)
    scope = Sentences.starts(in: text).isEmpty ? .sentence : .sentences
  }
}

/// The text that a check reads. The model takes a word or a sentence that the app cut for a mistake.
public struct CheckText: Sendable, Hashable {
  public let text: String
  /// False: a small first letter is no mistake.
  public let startsSentence: Bool

  public init(_ now: DocumentSnapshot, start: TextStart) {
    var now = now
    // A selected piece of a sentence alone would get a capital.
    (now.before, now.selection) = (now.before + now.selection, "")
    if let sentences = now.wholeSentences(start: start) {
      (text, startsSentence) = (sentences, true)
    } else {
      (text, startsSentence) = (now.wholeWords, start.isSeen(in: now.before))
    }
  }
}

extension DocumentSnapshot {
  /// Nil: there is only a piece of one sentence.
  fileprivate func wholeSentences(start: TextStart) -> String? {
    let text = visible
    let isStart = start.isSeen(in: before)
    let isEnd = !SafariWindow.canCutEnd(of: after) || Sentences.isEnd(text)
    if isStart, isEnd { return text }
    let starts = Sentences.starts(in: text)
    guard let first = isStart ? text.startIndex : starts.first, let last = isEnd ? text.endIndex : starts.last,
      first < last
    else { return nil }
    return String(text[first..<last])
  }

  fileprivate var wholeWords: String {
    var text = visible[...]
    // Chinese has no spaces, and no half words.
    let longest = 30
    if SafariWindow.isFull(before), let space = text.prefix(longest).firstIndex(where: \.isWhitespace) {
      text = text[text.index(after: space)...]
    }
    if SafariWindow.isFull(after), let space = text.suffix(longest).lastIndex(where: \.isWhitespace) {
      text = text[..<space]
    }
    return String(text)
  }
}

/// Knows whether the visible text begins with a whole sentence. The keyboard sees it grow while a person types.
public struct TextStart: Sendable, Hashable {
  private var wasSeen = false
  private var head = ""

  public init() {}

  /// Each time the app tells its text.
  public mutating func look(at before: String) {
    wasSeen = isSeen(in: before)
    head = String(before.prefix(12))
  }

  public func isSeen(in before: String) -> Bool {
    if before.first?.isNewline == true || !SafariWindow.canCutStart(of: before) { return true }
    // An empty text says nothing about the next one: a field is often empty until the app tells its text.
    return wasSeen && !head.isEmpty && before.hasPrefix(head)
  }
}

/// A native field shows the sentence around the cursor, and often the one before. Safari does too, but before the
/// cursor it shows at least ten words, so it can begin in the middle of the sentence before. And at each side it stops
/// at 100 units, also in a word.
enum SafariWindow {
  private static let limit = 100
  /// With a little room, because it can count another way.
  private static let words = 10...12

  static func isFull(_ side: String) -> Bool { side.utf16.count == limit }
  static func canCutEnd(of after: String) -> Bool { isFull(after) }

  static func canCutStart(of before: String) -> Bool {
    if isFull(before) { return true }
    guard Sentences.canEnd(inside: before) else { return false }
    let count = count(before)
    // After a change by the keyboard Safari shows its ten words and the new ones. And what a native field shows
    // begins with a sentence.
    if count > Self.words.upperBound { return before.first(where: \.isLetter)?.isUppercase != true }
    return count >= Self.words.lowerBound
  }

  /// For Safari an emoji and the "-" of a list are words too.
  private static func count(_ text: String) -> Int {
    var words = 0
    text.enumerateSubstrings(in: text.startIndex..., options: [.byWords, .substringNotRequired]) { _, range, _, _ in
      // Beside a Chinese sign it also counts a space.
      if !text[range.lowerBound].isWhitespace { words += 1 }
    }
    let emoji = text.count { sign in
      sign.unicodeScalars.contains { $0.properties.isEmojiPresentation || $0.value == 0xFE0F }
    }
    let lines = text.split(whereSeparator: \.isWhitespace).count { $0.allSatisfy(\.isPunctuation) }
    return words + emoji + lines
  }
}

enum Sentences {
  private static let ends: Set<Character> = [".", "!", "?", "…"]
  private static let wideEnds: Set<Character> = ["。", "！", "？"]
  private static let closers: Set<Character> = ["\"", "'", "”", "’", "»", ")", "]", "」", "』", "）"]

  /// The places after the first sign where a sentence begins.
  static func starts(in text: String) -> [String.Index] {
    text.indices.dropFirst().filter { place in
      let sign = text[place]
      guard !sign.isWhitespace, !closers.contains(sign), !wideEnds.contains(sign) else { return false }
      let before = text[..<place]
      if endsWide(before) { return true }
      return before.last?.isWhitespace == true && Capitalization.sentences.wantsCapital(after: String(before))
    }
  }

  /// One end too many is better than one too few: for Safari a sentence ends after "Dr." too.
  static func canEnd(inside text: String) -> Bool {
    guard let last = text.lastIndex(where: { !$0.isWhitespace }) else { return false }
    var isAfterEnd = false
    for sign in text[..<last] {
      if sign.isNewline || wideEnds.contains(sign) || isAfterEnd && sign.isWhitespace { return true }
      isAfterEnd = ends.contains(sign) || isAfterEnd && closers.contains(sign)
    }
    return false
  }

  /// iOS shows nothing of the text before the cursor when a sentence can begin there.
  static func canBegin(after text: some StringProtocol) -> Bool {
    guard let last = text.last else { return true }
    if last.isNewline { return true }
    guard let end = text.last(where: { !$0.isWhitespace && !closers.contains($0) }) else { return false }
    return wideEnds.contains(end) || last.isWhitespace && ends.contains(end)
  }

  static func isEnd(_ text: String) -> Bool {
    endsWide(text[...]) || Capitalization.sentences.wantsCapital(after: text + " ")
  }

  /// Chinese and Japanese have no space between two sentences.
  private static func endsWide(_ text: Substring) -> Bool {
    text.last { !closers.contains($0) }.map(wideEnds.contains) ?? false
  }
}
