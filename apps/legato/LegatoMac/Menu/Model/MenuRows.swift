import SwiftUI

/// One row of a ``DeskMenu``.
struct MenuRow: Identifiable {
  let id: AnyHashable
  let title: String
  /// A second line under the title.
  var note: String?
  var icon: String?
  /// The bundle id of an app, for its own icon.
  var app: String?
  var tone = Tone.neutral
  /// Its keys, which work without the menu too.
  var keys: String?
  var isPicked = false
  var isOn = true
  /// Other words that find it in a menu with a search field.
  var also = ""
  let pick: () -> Void
}

extension MenuRow {
  /// A language. A person also looks for the name that it has in itself.
  static func language(_ tag: String, _ name: String, isPicked: Bool, pick: @escaping () -> Void) -> MenuRow {
    let own = Locale(identifier: tag).localizedString(forIdentifier: tag) ?? ""
    return MenuRow(id: tag, title: name, isPicked: isPicked, also: own, pick: pick)
  }
}

/// Rows that belong together. A line parts them from the other ones.
struct MenuGroup {
  var title: String?
  var rows: [MenuRow]

  init(_ title: String, _ rows: [MenuRow]) { (self.title, self.rows) = (title, rows) }
  init(_ rows: [MenuRow]) { self.rows = rows }
}

/// The rows of an open menu, and the one that has the highlight.
@Observable
final class MenuModel {
  /// From so many rows on, a menu that can be searched has a field for it.
  static let manyRows = 9

  let title: String
  private(set) var groups: [MenuGroup]
  /// The words in the empty search field. Nil: no field.
  let prompt: String?
  /// The line under the rows while more of them are on their way.
  private(set) var looking: String?
  /// It has the room for them from the start, so it does not grow under the pointer.
  let keepsRoom: Bool
  var query = "" { didSet { if query != oldValue { found() } } }
  private(set) var highlighted: AnyHashable?
  /// The keys moved the highlight, so the list follows it.
  private(set) var isByKey = false
  /// The way of the last key: down is 1.
  @ObservationIgnored private var way = 1
  /// Where the rows are in the menu, from its top. The first ones can be under the search field, which ends at `top`.
  @ObservationIgnored var frames: [AnyHashable: CGRect] = [:]
  @ObservationIgnored var top: CGFloat = 0
  /// The keys are at another row now.
  @ObservationIgnored var onMove: () -> Void = {}
  @ObservationIgnored private var typed = TypedLetters()

  init(title: String, groups: [MenuGroup], prompt: String? = nil, looking: String? = nil) {
    self.title = title
    self.groups = groups.filter { !$0.rows.isEmpty }
    self.looking = looking
    keepsRoom = looking != nil
    // A field that comes later would push the rows down.
    self.prompt = keepsRoom || groups.map(\.rows.count).reduce(0, +) >= Self.manyRows ? prompt : nil
  }

  /// The rows that came later. They stand after the ones that a person sees already.
  func add(_ new: [MenuGroup]) {
    looking = nil
    let known = Set(groups.flatMap(\.rows).map(\.id))
    for var group in new {
      group.rows.removeAll { known.contains($0.id) }
      guard !group.rows.isEmpty else { continue }
      if let last = groups.indices.last, groups[last].title == group.title {
        groups[last].rows += group.rows
      } else {
        groups.append(group)
      }
    }
    if !query.isEmpty, row == nil { found() }
  }

  var shown: [MenuGroup] { MenuFinder.filter(groups, by: query) }
  var row: MenuRow? { rows.first { $0.id == highlighted } }
  private var rows: [MenuRow] { shown.flatMap(\.rows).filter(\.isOn) }

  /// For a menu that the keyboard opened, and for the search field: the picked row, else the first one.
  func highlightFirst() { highlight((rows.first(where: \.isPicked) ?? rows.first)?.id, isByKey: true) }

  func point(at id: AnyHashable?) { highlight(id, isByKey: false) }

  /// The row that a person sees at `point`, if it can be picked.
  func row(at point: CGPoint) -> MenuRow? {
    point.y < top ? nil : rows.first { frames[$0.id]?.contains(point) == true }
  }

  /// The row that a person sees first when the menu opens.
  var start: AnyHashable? { highlighted ?? rows.first(where: \.isPicked)?.id }

  /// The row after the highlighted one on the way of the keys, or that one at an end. Nil: the pointer moved it.
  var beyond: AnyHashable? {
    let ids = shown.flatMap(\.rows).map(\.id)
    guard isByKey, let place = highlighted.flatMap(ids.firstIndex) else { return nil }
    return ids[min(max(place + way, 0), ids.count - 1)]
  }

  /// Past an end it goes on at the other one.
  func move(by steps: Int) {
    let ids = rows.map(\.id)
    guard !ids.isEmpty else { return }
    guard let place = highlighted.flatMap(ids.firstIndex) else {
      let picked = rows.firstIndex(where: \.isPicked)
      return highlight(ids[picked ?? (steps > 0 ? 0 : ids.count - 1)], isByKey: true)
    }
    highlight(ids[(place + steps + ids.count) % ids.count], isByKey: true)
  }

  func moveToEnd(_ edge: VerticalEdge) { highlight((edge == .top ? rows.first : rows.last)?.id, isByKey: true) }

  /// The next row that begins with what the person types.
  func find(_ letters: String, at time: TimeInterval) {
    let word = typed.add(letters, at: time)
    let rows = rows
    guard let place = MenuFinder.next(word, in: rows.map(\.title), after: rows.firstIndex { $0.id == highlighted })
    else { return }
    highlight(rows[place].id, isByKey: true)
  }

  private func found() { highlight(query.isEmpty ? nil : rows.first?.id, isByKey: true) }

  private func highlight(_ id: AnyHashable?, isByKey: Bool) {
    let ids = rows.map(\.id)
    if let old = highlighted.flatMap(ids.firstIndex), let new = id.flatMap(ids.firstIndex) { way = new < old ? -1 : 1 }
    (highlighted, self.isByKey) = (id, isByKey)
    if isByKey { onMove() }
  }
}

/// The letters of a word that a person types to find a row. After a pause a new word begins.
struct TypedLetters {
  static let pause: TimeInterval = 1
  private var word = ""
  private var last: TimeInterval = 0

  mutating func add(_ letters: String, at time: TimeInterval) -> String {
    word = time - last < Self.pause ? word + letters : letters
    last = time
    return word
  }
}

enum MenuFinder {
  /// The rows that match, without their groups: first those that begin with the words, then those with a word that
  /// does, then the others.
  static func filter(_ groups: [MenuGroup], by query: String) -> [MenuGroup] {
    let query = plain(query.trimmingCharacters(in: .whitespaces))
    guard !query.isEmpty else { return groups }
    let rows = groups.flatMap(\.rows).map { (row: $0, rank: rank(query, in: $0)) }
    return [MenuGroup((0...3).flatMap { rank in rows.filter { $0.rank == rank }.map(\.row) })]
  }

  private static func rank(_ query: String, in row: MenuRow) -> Int? {
    let (title, also) = (plain(row.title), plain(row.also))
    if title.hasPrefix(query) { return 0 }
    if title.split(whereSeparator: { !$0.isLetter && !$0.isNumber }).contains(where: { $0.hasPrefix(query) }) {
      return 1
    }
    return also.hasPrefix(query) ? 2 : title.contains(query) || also.contains(query) ? 3 : nil
  }

  /// The place of the next title that begins with `word`. The same letter again and again goes from one to the next.
  static func next(_ word: String, in titles: [String], after place: Int?) -> Int? {
    let word = plain(word)
    guard let first = word.first, !titles.isEmpty else { return nil }
    let isOneLetter = word.allSatisfy { $0 == first }
    let start = isOneLetter ? String(first) : word
    // A longer word can still mean the row that has the highlight.
    let from = place.map { isOneLetter ? $0 + 1 : $0 } ?? 0
    return titles.indices.map { ($0 + from) % titles.count }.first { plain(titles[$0]).hasPrefix(start) }
  }

  private static func plain(_ text: String) -> String {
    text.folding(options: [.caseInsensitive, .diacriticInsensitive, .widthInsensitive], locale: nil)
  }
}
