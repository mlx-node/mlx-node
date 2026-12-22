import Foundation

/// The words of code, and which of them stay from one version to the next. The desktop runs the same steps
/// (`arc-x/code-steps`), so both move the same words.
public enum UiCode {
  /// A name or a number, or one sign.
  public struct Word: Sendable, Equatable {
    public let text: String
    public let line: Int
    /// UTF-16 units from the start of the line.
    public let start: Int
    let isName: Bool
    public var length: Int { text.utf16.count }
  }

  /// Lines after each other that a version changed.
  public struct Band: Sendable, Equatable {
    public let line: Int
    public var count: Int
  }

  public struct Counts: Sendable, Equatable {
    public let added: Int
    public let removed: Int
    public init(added: Int, removed: Int) { (self.added, self.removed) = (added, removed) }
  }

  public static func words(_ code: String) -> [Word] {
    var words: [Word] = []
    for (number, line) in Array(code.utf16).split(separator: 0x0A, omittingEmptySubsequences: false).enumerated() {
      var at = line.startIndex
      while at < line.endIndex {
        guard !isBlank(line[at]) else {
          at += 1
          continue
        }
        let isName = isNamePart(line[at])
        var end = at + 1
        if isName { while end < line.endIndex, isNamePart(line[end]) { end += 1 } }
        words.append(
          Word(
            text: String(decoding: line[at..<end], as: UTF16.self), line: number, start: at - line.startIndex,
            isName: isName))
        at = end
      }
    }
    return words
  }

  /// For each word of `b`, its place in `a`, or -1 for a new one.
  public static func pairs(_ a: [Word], _ b: [Word]) -> [Int] {
    let (ta, tb) = numbered(a.map(\.text), b.map(\.text))
    var out = Array(repeating: -1, count: b.count), whole: Set<Int> = []

    // Equal lines move as one: first those with the same indent, then the others that have more than one word.
    var la = lines(a, ta), lb = lines(b, tb)
    func join(_ isIn: (Line) -> Bool, _ key: (Line) -> [Int]) {
      let fa = la.indices.filter { !la[$0].isUsed && isIn(la[$0]) }
      let fb = lb.indices.filter { !lb[$0].isUsed && isIn(lb[$0]) }
      let (ka, kb) = numbered(fa.map { key(la[$0]) }, fb.map { key(lb[$0]) })
      var found = common(ka, kb)
      nearest(ka, kb, &found) { q, k in Double(abs(la[fa[q]].number - lb[fb[k]].number)) }
      for (k, q) in found.enumerated() where q >= 0 {
        la[fa[q]].isUsed = true
        lb[fb[k]].isUsed = true
        for (old, new) in zip(la[fa[q]].words, lb[fb[k]].words) {
          out[new] = old
          whole.insert(new)
        }
      }
    }
    join({ _ in true }) { [$0.indent] + $0.key }
    join({ $0.words.count > 1 }) { $0.key }

    // The words of the other lines.
    let taken = Set(out), ra = a.indices.filter { !taken.contains($0) }, rb = b.indices.filter { out[$0] < 0 }
    let sa = ra.map { ta[$0] }, sb = rb.map { tb[$0] }
    var rest = common(sa, sb)
    nearest(sa, sb, &rest, may: { b[rb[$0]].length > 1 }) { q, k in
      let old = a[ra[q]], new = b[rb[k]]
      return Double(abs(old.line - new.line)) * 4 + Double(abs(old.start - new.start)) * 0.1
    }
    for (k, q) in rest.enumerated() where q >= 0 { out[rb[k]] = ra[q] }

    // A lone sign glides only with the word beside it.
    func isBeside(_ i: Int, _ step: Int) -> Bool {
      let p = out[i], j = i + step, q = p + step
      return b.indices.contains(j) && b[j].line == b[i].line && a.indices.contains(q) && a[q].line == a[p].line
        && out[j] == q
    }
    return b.indices.map { i in
      out[i] < 0 || whole.contains(i) || b[i].isName || isBeside(i, -1) || isBeside(i, 1) ? out[i] : -1
    }
  }

  /// The lines of `b` that have a new word.
  public static func bands(_ b: [Word], _ pairs: [Int]) -> [Band] {
    var bands: [Band] = []
    for (word, pair) in zip(b, pairs) where pair < 0 {
      if let last = bands.last, word.line < last.line + last.count { continue }
      if let last = bands.last, word.line == last.line + last.count {
        bands[bands.count - 1].count += 1
      } else {
        bands.append(Band(line: word.line, count: 1))
      }
    }
    return bands
  }

  /// Lines added and removed, whatever their indent. Empty lines do not count.
  public static func counts(_ a: String, _ b: String) -> Counts {
    func rows(_ code: String) -> [ArraySlice<UInt16>] {
      Array(code.utf16).split(separator: 0x0A).compactMap { row in
        guard let first = row.firstIndex(where: { !isBlank($0) }), let last = row.lastIndex(where: { !isBlank($0) })
        else { return nil }
        return row[first...last]
      }
    }
    var pool: [ArraySlice<UInt16>: Int] = [:], added = 0
    for row in rows(a) { pool[row, default: 0] += 1 }
    for row in rows(b) {
      if let left = pool[row], left > 0 { pool[row] = left - 1 } else { added += 1 }
    }
    return Counts(added: added, removed: pool.values.reduce(0, +))
  }

  // MARK: Parts

  private struct Line {
    let number: Int
    let indent: Int
    var words: [Int]
    var key: [Int]
    var isUsed = false
  }

  private static func lines(_ words: [Word], _ texts: [Int]) -> [Line] {
    var lines: [Line] = []
    for (index, word) in words.enumerated() {
      if lines.last?.number == word.line {
        lines[lines.count - 1].words.append(index)
        lines[lines.count - 1].key.append(texts[index])
      } else {
        lines.append(Line(number: word.line, indent: word.start, words: [index], key: [texts[index]]))
      }
    }
    return lines
  }

  /// One number for each different item, so that comparing two is cheap.
  private static func numbered<Key: Hashable>(_ a: [Key], _ b: [Key]) -> ([Int], [Int]) {
    var numbers: [Key: Int] = [:]
    func number(_ key: Key) -> Int {
      if let known = numbers[key] { return known }
      numbers[key] = numbers.count
      return numbers.count - 1
    }
    return (a.map(number), b.map(number))
  }

  /// The longest common subsequence: for each item of `b` its place in `a`, or -1. On a tie, `a` is the one that steps.
  private static func common(_ a: [Int], _ b: [Int]) -> [Int] {
    let n = a.count, m = b.count, width = m + 1
    var out = Array(repeating: -1, count: m)
    if n * m > 4_000_000 { return out }
    let table = [UInt16](unsafeUninitializedCapacity: (n + 1) * width) { table, count in
      table.initialize(repeating: 0)
      a.withUnsafeBufferPointer { a in
        b.withUnsafeBufferPointer { b in
          for i in stride(from: n - 1, through: 0, by: -1) {
            for j in stride(from: m - 1, through: 0, by: -1) {
              let at = i * width + j
              table[at] = a[i] == b[j] ? table[at + width + 1] + 1 : max(table[at + width], table[at + 1])
            }
          }
        }
      }
      count = (n + 1) * width
    }
    var i = 0, j = 0
    while i < n, j < m {
      if a[i] == b[j] {
        out[j] = i
        i += 1
        j += 1
      } else if table[(i + 1) * width + j] >= table[i * width + j + 1] {
        i += 1
      } else {
        j += 1
      }
    }
    return out
  }

  /// What `common` left over: each item of `b` in order takes the equal, free one of `a` with the least cost, on a tie
  /// the first.
  private static func nearest(
    _ a: [Int], _ b: [Int], _ out: inout [Int], may: (Int) -> Bool = { _ in true }, cost: (Int, Int) -> Double
  ) {
    let used = Set(out)
    var free: [Int: [Int]] = [:]
    for (q, key) in a.enumerated() where !used.contains(q) { free[key, default: []].append(q) }
    for (k, key) in b.enumerated() where out[k] < 0 && may(k) {
      guard let places = free[key], let best = places.indices.min(by: { cost(places[$0], k) < cost(places[$1], k) })
      else { continue }
      out[k] = places[best]
      free[key]?.remove(at: best)
    }
  }

  private static func isNamePart(_ unit: UInt16) -> Bool {
    switch unit {
    case 48...57, 65...90, 97...122, 95, 36: true
    default: unit >= 0x80 && !isBlank(unit)
    }
  }

  /// What JavaScript's `trim` takes away.
  private static func isBlank(_ unit: UInt16) -> Bool {
    switch unit {
    case 0x09...0x0D, 0x20, 0xA0, 0x1680, 0x2000...0x200A, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000, 0xFEFF: true
    default: false
    }
  }
}

// MARK: The step that shows

extension UiCode {
  /// The place of the step that shows, among the steps that are ready; nil when none is. The pick of the person counts
  /// first. A view that was seen while it streamed goes on with each step, any other one starts at the first.
  public static func shown(_ ready: [String], picked: String?, streamed: Bool) -> Int? {
    guard !ready.isEmpty else { return nil }
    return picked.flatMap(ready.firstIndex) ?? (streamed ? ready.count - 1 : 0)
  }

  /// "Step 2 of 4: Track the pending state. 2 lines added, 1 removed." `counts` is nil for the first step.
  public static func spoken(step: Int, of count: Int, title: String, counts: Counts?) -> String {
    var words = "Step \(step + 1) of \(count)"
    if !title.isEmpty { words += ": \(title)" }
    if let end = words.last, !".!?".contains(end) { words += "." }
    guard let counts else { return words }
    return "\(words) \(spoken(counts))."
  }

  /// "2 lines added, 1 removed".
  public static func spoken(_ counts: Counts) -> String {
    "\(counts.added) \(counts.added == 1 ? "line" : "lines") added, \(counts.removed) removed"
  }
}
