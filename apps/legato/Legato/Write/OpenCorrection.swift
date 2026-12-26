import Foundation
import LegatoKit

/// A correction in a text that the person goes on writing. Its ranges follow the text.
nonisolated struct OpenCorrection: Identifiable, Hashable {
  struct Mark: Hashable, Identifiable {
    let id: String
    var edit: TextEdit
  }

  /// Two sentences with the same words have the same ``Correction/id``, so the number of the sentence is a part of it.
  let id: String
  let correction: Correction
  /// The sentence.
  private(set) var range: NSRange
  private(set) var marks: [Mark]
  /// The person changed something else in this sentence.
  private(set) var isChanged = false

  init(_ correction: Correction, number: Int) {
    let id = "\(correction.id)#\(number)"
    self.id = id
    self.correction = correction
    range = correction.range
    marks = correction.edits.enumerated().map { index, edit in Mark(id: "\(id).\(index)", edit: edit) }
  }

  var kind: Correction.Kind { correction.kind }
  var reason: String { correction.reason }
  var edits: [TextEdit] { marks.map(\.edit) }

  func pieces(in text: String) -> [Correction.Piece] {
    isChanged ? TextFixes.pieces(of: text, in: range, edits: edits) : correction.pieces
  }

  /// Follows a change of the text: `old` got `length` UTF-16 units in its place. False: nothing is left to fix here.
  mutating func follow(_ old: NSRange, length: Int) -> Bool {
    let shift = length - old.length
    if NSMaxRange(old) < range.location || (NSMaxRange(old) == range.location && old.length > 0 && length == 0) {
      range.location += shift
      for index in marks.indices { marks[index].edit.range.location += shift }
      return true
    }
    guard old.location <= NSMaxRange(range) else { return true }
    isChanged = true
    marks.removeAll { Self.touches(old, $0.edit.range) }
    for index in marks.indices where marks[index].edit.range.location >= NSMaxRange(old) {
      marks[index].edit.range.location += shift
    }
    let start = min(range.location, old.location)
    range = NSRange(location: start, length: max(0, max(NSMaxRange(range), NSMaxRange(old)) + shift - start))
    return !marks.isEmpty
  }

  /// A letter right before or behind a word belongs to the word.
  private static func touches(_ change: NSRange, _ words: NSRange) -> Bool {
    change.location <= NSMaxRange(words) && NSMaxRange(change) >= words.location
  }
}

/// The open corrections of a text, in its order.
nonisolated struct OpenCorrections: Equatable {
  private(set) var all: [OpenCorrection] = []

  var isEmpty: Bool { all.isEmpty }
  var count: Int { all.count }

  subscript(id: OpenCorrection.ID) -> OpenCorrection? { all.first { $0.id == id } }

  mutating func follow(_ old: NSRange, length: Int) {
    all = all.compactMap { correction in
      var correction = correction
      return correction.follow(old, length: length) ? correction : nil
    }
  }

  /// Takes the result of a check. Until it is complete, a correction from the last check stays where the new one says
  /// nothing yet: otherwise the lines go out and come back at each pause of the typing.
  mutating func take(_ result: CheckResult) {
    var numbers: [String: Int] = [:]
    let new = result.corrections.map { correction in
      let number = numbers[correction.id, default: 0]
      numbers[correction.id] = number + 1
      return OpenCorrection(correction, number: number)
    }
    guard !result.isComplete else { return all = new }
    let ids = Set(new.map(\.id))
    let kept = all.filter { old in
      !ids.contains(old.id) && !new.contains { NSIntersectionRange($0.range, old.range).length > 0 }
    }
    all = (new + kept).sorted { $0.range.location < $1.range.location }
  }

  mutating func remove(_ id: OpenCorrection.ID) { all.removeAll { $0.id == id } }

  /// The correction behind `id`, or the first one.
  func next(after id: OpenCorrection.ID) -> OpenCorrection? {
    guard let index = all.firstIndex(where: { $0.id == id }) else { return all.first }
    return index + 1 < all.count ? all[index + 1] : all.first { $0.id != id }
  }
}
