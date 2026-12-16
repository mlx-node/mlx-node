import Foundation

/// A part of the conversation list: Chat by day and Work by folder. The folder rules are those of the desktop app
/// (`packages/dashboard/ui/src/lib/conversations.ts`).
public struct ConversationGroup: Sendable, Equatable, Identifiable {
  public enum Kind: Sendable, Hashable {
    /// These wait for the person. They come first.
    case waiting
    case today, yesterday, week, older
    case folder(String)
    case noFolder
  }

  public var kind: Kind
  /// Newest first.
  public var items: [Conversation]
  /// The parent folders that tell this folder from another one with the same name.
  public var hint: String?
  public var id: Kind { kind }

  public static func make(
    _ all: [Conversation], mode: ChatMode, waiting: Set<String>, now: Date = .now, calendar: Calendar = .current
  ) -> [ConversationGroup] {
    let sorted = all.sorted { $0.updatedAt > $1.updatedAt }
    let first = sorted.filter { waiting.contains($0.id) }
    let rest = sorted.filter { !waiting.contains($0.id) }
    let groups = mode == .chat ? byDay(rest, now: now, calendar: calendar) : byFolder(rest, calendar: calendar)
    return (first.isEmpty ? [] : [ConversationGroup(kind: .waiting, items: first)]) + groups
  }

  private static func byDay(_ all: [Conversation], now: Date, calendar: Calendar) -> [ConversationGroup] {
    let today = calendar.startOfDay(for: now)
    let yesterday = calendar.date(byAdding: .day, value: -1, to: today) ?? today
    let week = calendar.date(byAdding: .day, value: -7, to: today) ?? today
    var groups: [ConversationGroup] = []
    for item in all {
      let at = item.updatedAt
      let kind: Kind = at >= today ? .today : at >= yesterday ? .yesterday : at >= week ? .week : .older
      if groups.last?.kind == kind {
        groups[groups.count - 1].items.append(item)
      } else {
        groups.append(ConversationGroup(kind: kind, items: [item]))
      }
    }
    return groups
  }

  /// By the day of the newest row. In one day the folders go by name, and "No folder" is the last.
  private static func byFolder(_ all: [Conversation], calendar: Calendar) -> [ConversationGroup] {
    var items: [Kind: [Conversation]] = [:]
    for item in all {
      let kind: Kind = item.noFolder ? .noFolder : item.cwd.map(Kind.folder) ?? .noFolder
      items[kind, default: []].append(item)
    }
    let hints = hints(for: items.keys.compactMap { if case .folder(let path) = $0 { path } else { nil } })
    let groups = items.map { kind, items in
      var group = ConversationGroup(kind: kind, items: items)
      if case .folder(let path) = kind { group.hint = hints[path] }
      return (day: calendar.startOfDay(for: items[0].updatedAt), group: group)
    }
    return groups.sorted { a, b in
      if a.day != b.day { return a.day > b.day }
      guard case .folder(let left) = a.group.kind else { return false }
      guard case .folder(let right) = b.group.kind else { return true }
      let order = name(left).localizedStandardCompare(name(right))
      return order == .orderedSame ? left < right : order == .orderedAscending
    }.map(\.group)
  }

  /// The rows that show before "Show all": the newest `cap`, and each row in `keep`.
  public func shown(cap: Int = 5, keep: Set<String>) -> [Conversation] {
    items.enumerated().filter { $0.offset < cap || keep.contains($0.element.id) }.map(\.element)
  }

  private static func parts(_ path: String) -> [Substring] { path.split(separator: "/") }
  private static func name(_ path: String) -> String { parts(path).last.map(String.init) ?? path }

  /// The fewest parent folders that tell the folders of one name apart.
  static func hints(for paths: [String]) -> [String: String] {
    var hints: [String: String] = [:]
    for same in Dictionary(grouping: Set(paths), by: name).values where same.count > 1 {
      let deepest = same.map { parts($0).count }.max() ?? 1
      for depth in 1...max(1, deepest) {
        let words = same.map { path in
          let parents = parts(path).dropLast().suffix(depth).joined(separator: "/")
          return parents.isEmpty ? "/" : parents
        }
        for (path, word) in zip(same, words) { hints[path] = word }
        if Set(words).count == same.count { break }
      }
    }
    return hints
  }
}
