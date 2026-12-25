import Foundation

/// How far a typed word is from another one, for a thumb: a key beside the right one costs less than one far away, and
/// two letters in the wrong order cost less than two wrong letters.
struct KeyDistance: Sendable {
  private let places: [Character: (x: Double, y: Double)]

  init(_ letters: Letters) {
    var places: [Character: (x: Double, y: Double)] = [:]
    let columns = Double(letters.rows[0].count)
    for (y, row) in letters.rows.enumerated() {
      let start = (columns - Double(row.count)) / 2
      for (x, sign) in row.enumerated() { if let sign = sign.first { places[sign] = (start + Double(x), Double(y)) } }
    }
    self.places = places
  }

  private enum Cost {
    static let accent = 0.15
    static let neighbor = 0.45
    static let near = 0.8
    static let far = 1.1
    static let swap = 0.35
    static let missing = 0.75
    static let missingDouble = 0.4
    static let missingApostrophe = 0.15
    static let missingSpace = 0.7
    static let extra = 0.9
    static let extraDouble = 0.35
    static let extraNeighbor = 0.5
    static let otherStart = 0.4
  }

  func replace(_ typed: Character, _ meant: Character) -> Double {
    if typed == meant { return 0 }
    if Self.plain(typed) == Self.plain(meant) { return Cost.accent }
    guard let a = places[typed], let b = places[meant] else { return Cost.far }
    let distance = ((a.x - b.x) * (a.x - b.x) + (a.y - b.y) * (a.y - b.y)).squareRoot()
    return distance < 1.2 ? Cost.neighbor : distance < 2 ? Cost.near : Cost.far
  }

  /// The cost to get from `typed` to `meant`. Case does not count.
  func callAsFunction(_ typed: String, _ meant: String) -> Double {
    let a = Array(typed.lowercased().map { $0 == "’" ? "'" : $0 })
    let b = Array(meant.lowercased().map { $0 == "’" ? "'" : $0 })
    guard !a.isEmpty, !b.isEmpty else { return Double(max(a.count, b.count)) }
    var older: [Double] = []
    var old = [0.0]
    for y in b.indices { old.append(old[y] + missing(b, y)) }
    for x in a.indices {
      var new = [old[0] + extra(a, x)]
      for y in b.indices {
        var best = min(old[y] + replace(a[x], b[y]), old[y + 1] + extra(a, x), new[y] + missing(b, y))
        if x > 0, y > 0, a[x] == b[y - 1], a[x - 1] == b[y], a[x] != a[x - 1] {
          best = min(best, older[y - 1] + Cost.swap)
        }
        new.append(best)
      }
      older = old
      old = new
    }
    let isSwappedStart = a.count > 1 && b.count > 1 && a[0] == b[1] && a[1] == b[0]
    let start = isSwappedStart || replace(a[0], b[0]) <= Cost.neighbor ? 0 : Cost.otherStart
    return old[b.count] + start
  }

  /// `typed` lacks the letter at `place`.
  private func missing(_ word: [Character], _ place: Int) -> Double {
    switch word[place] {
    case "'": Cost.missingApostrophe
    case " ": Cost.missingSpace
    case let sign where place > 0 && word[place - 1] == sign: Cost.missingDouble
    default: Cost.missing
    }
  }

  /// `typed` has the letter at `place` and should not.
  private func extra(_ word: [Character], _ place: Int) -> Double {
    guard place > 0 else { return Cost.extra }
    if word[place] == word[place - 1] { return Cost.extraDouble }
    return replace(word[place], word[place - 1]) <= Cost.neighbor ? Cost.extraNeighbor : Cost.extra
  }

  private static func plain(_ sign: Character) -> String {
    let base = String(sign).decomposedStringWithCanonicalMapping.unicodeScalars.first.map(String.init) ?? String(sign)
    return base == "ı" ? "i" : base
  }
}
