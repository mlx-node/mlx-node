/// Which parts of a text did not come from the keyboard. Personal takes a rule or a note only from words that the person
/// typed, and iOS does not say how a text came into a field. So each change is compared with the text before it: a long
/// piece at once is a paste or a drop. Dictation also writes long pieces, but it repeats most of the words it replaces.
struct PastedParts: Sendable, Equatable {
  /// A part counts when it is longer, in the UTF-16 units of the host.
  static let least = 80
  /// In Unicode scalars of the text.
  private(set) var ranges: [Range<Int>] = []

  mutating func change(from old: String, to new: String) {
    let a = Array(old.unicodeScalars), b = Array(new.unicodeScalars)
    var start = 0
    while start < a.count, start < b.count, a[start] == b[start] { start += 1 }
    var tail = 0
    while tail < a.count - start, tail < b.count - start, a[a.count - 1 - tail] == b[b.count - 1 - tail] { tail += 1 }
    let gone = start..<(a.count - tail), came = start..<(b.count - tail)
    guard !gone.isEmpty || !came.isEmpty else { return }
    let shift = came.count - gone.count
    ranges = ranges.flatMap { range -> [Range<Int>?] in
      if range.upperBound <= gone.lowerBound { return [range] }
      if range.lowerBound >= gone.upperBound { return [range.lowerBound + shift..<range.upperBound + shift] }
      if range.lowerBound <= gone.lowerBound, range.upperBound >= gone.upperBound {
        return [range.lowerBound..<range.upperBound + shift]
      }
      // What is left of it on either side of the new piece.
      return [
        range.lowerBound < gone.lowerBound ? range.lowerBound..<gone.lowerBound : nil,
        range.upperBound > gone.upperBound ? came.upperBound..<range.upperBound + shift : nil,
      ]
    }.compactMap { $0.flatMap { $0.isEmpty ? nil : $0 } }
    // Inside another one it is already a part of it.
    guard !ranges.contains(where: { $0.lowerBound <= came.lowerBound && $0.upperBound >= came.upperBound }) else { return }
    let piece = Self.text(b[came])
    if piece.utf16.count > Self.least, !Self.repeats(piece, Self.text(a[gone])) {
      ranges.append(came)
      ranges.sort { $0.lowerBound < $1.lowerBound }
    }
  }

  /// Marks parts of a text that came back after a failed send.
  mutating func find(_ parts: [String], in text: String) {
    ranges = []
    let whole = Array(text.unicodeScalars)
    var from = 0
    for part in parts.map({ Array($0.unicodeScalars) }) where !part.isEmpty && whole.count >= part.count {
      guard from <= whole.count - part.count,
        let start = (from...(whole.count - part.count)).first(where: { whole[$0..<$0 + part.count].elementsEqual(part) })
      else { continue }
      from = start + part.count
      ranges.append(start..<from)
    }
  }

  /// The parts exactly as they stand in `text`, without the space around them.
  func parts(of text: String) -> [String] {
    let whole = Array(text.unicodeScalars)
    return ranges.compactMap { range in
      let part = whole[range.clamped(to: whole.indices)].trimmed
      return part.reduce(0) { $0 + UTF16.width($1) } > Self.least ? Self.text(part) : nil
    }
  }

  private static func text(_ scalars: ArraySlice<Unicode.Scalar>) -> String {
    var text = String.UnicodeScalarView()
    text.append(contentsOf: scalars)
    return String(text)
  }

  /// At least half of the words of `new` are in `old`.
  private static func repeats(_ new: String, _ old: String) -> Bool {
    let words = { (text: String) in text.lowercased().split { !$0.isLetter && !$0.isNumber } }
    let known = Set(words(old)), all = words(new)
    return !all.isEmpty && all.count(where: known.contains) * 2 >= all.count
  }
}

extension ArraySlice<Unicode.Scalar> {
  fileprivate var trimmed: ArraySlice<Unicode.Scalar> {
    let isSpace = { (scalar: Unicode.Scalar) in scalar.properties.isWhitespace }
    guard let first = firstIndex(where: { !isSpace($0) }), let last = lastIndex(where: { !isSpace($0) }) else {
      return []
    }
    return self[first...last]
  }
}
