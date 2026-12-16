import Foundation
import Testing

@testable import PortatoKit

@Suite struct ConversationGroupTests {
  private static let calendar: Calendar = {
    var calendar = Calendar(identifier: .gregorian)
    calendar.timeZone = .gmt
    return calendar
  }()
  /// 12:00 on a day.
  private static let now = Date(timeIntervalSince1970: 1_797_422_400)

  private func item(_ id: String, hoursAgo: Double, in folder: String? = nil, _ mode: String = "work") -> Conversation {
    let at = JSON.number((Self.now.timeIntervalSince1970 - hoursAgo * 3_600) * 1_000)
    return Conversation([
      "id": .string(id), "mode": .string(mode), "title": .string(id), "cwd": .string(folder ?? "/home/Portato/x"),
      "noFolder": .bool(folder == nil), "modelId": "m", "createdAt": at, "updatedAt": at,
    ])!
  }

  private func groups(_ all: [Conversation], _ mode: ChatMode, waiting: Set<String> = []) -> [ConversationGroup] {
    ConversationGroup.make(all, mode: mode, waiting: waiting, now: Self.now, calendar: Self.calendar)
  }

  @Test func chatGoesByDay() {
    let all = [("a", 1.0), ("b", 11), ("c", 13), ("d", 37), ("e", 24 * 7 + 13)].map { item($0, hoursAgo: $1, "chat") }
    let made = groups(all.shuffled(), .chat)
    #expect(made.map(\.kind) == [.today, .yesterday, .week, .older])
    #expect(made.map { $0.items.map(\.id) } == [["a", "b"], ["c"], ["d"], ["e"]])
  }

  @Test func aWaitingConversationIsOnlyInTheFirstGroup() {
    let made = groups([item("a", hoursAgo: 1, in: "/w/app"), item("b", hoursAgo: 40, in: "/w/app")], .work, waiting: ["b"])
    #expect(made.map(\.kind) == [.waiting, .folder("/w/app")])
    #expect(made.map { $0.items.map(\.id) } == [["b"], ["a"]])
  }

  @Test func workGoesByFolderNewestDayFirst() {
    let made = groups(
      [
        item("a", hoursAgo: 1), item("b", hoursAgo: 2, in: "/w/site10"), item("c", hoursAgo: 3, in: "/w/site9"),
        item("d", hoursAgo: 30, in: "/w/app"), item("e", hoursAgo: 50, in: "/w/site9"),
      ], .work)
    #expect(made.map(\.kind) == [.folder("/w/site9"), .folder("/w/site10"), .noFolder, .folder("/w/app")])
    #expect(made[0].items.map(\.id) == ["c", "e"])
  }

  @Test func sameNamesGetTheirParents() {
    #expect(ConversationGroup.hints(for: ["/a/x/app", "/b/x/app", "/b/site"]) == ["/a/x/app": "a/x", "/b/x/app": "b/x"])
    #expect(ConversationGroup.hints(for: ["/app", "/b/app"]) == ["/app": "/", "/b/app": "b"])
  }

  @Test func aLongGroupKeepsTheRowsThatCount() {
    let group = ConversationGroup(kind: .noFolder, items: (0..<8).map { item("\($0)", hoursAgo: Double($0)) })
    #expect(group.shown(keep: ["6"]).map(\.id) == ["0", "1", "2", "3", "4", "6"])
  }
}
