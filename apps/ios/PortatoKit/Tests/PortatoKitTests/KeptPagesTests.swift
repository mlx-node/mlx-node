import Foundation
import Testing

@testable import PortatoKit

@MainActor @Suite final class KeptPagesTests {
  private let folder = URL.temporaryDirectory.appending(path: "KeptPagesTests-\(UUID().uuidString)")

  deinit { try? FileManager.default.removeItem(at: folder) }

  private func store() -> KeptPages { KeptPages(files: KeptPageFiles(folder: folder)) }
  private func files() -> [String] { (try? FileManager.default.contentsOfDirectory(atPath: folder.path)) ?? [] }

  private func host(_ id: String = "h1") -> SavedHost {
    SavedHost(
      id: id, name: "Mac", addresses: [], port: 1, fingerprint: "", identityPublicKeyPem: "", deviceKind: nil,
      hasRelay: false, pairedAt: .distantPast)
  }

  private func fence(_ key: String = "k1", reads: [String] = ["days"], nodes: [JSON]? = nil) throws -> UiFenceState {
    let nodes: [JSON] =
      nodes ?? [
        ["id": "0", "tag": "Card", "props": ["title": "Trip"], "kids": ["0/0", "0/1"]],
        ["id": "0/0", "tag": "Check", "props": ["label": "Passport", "bind": "passport"]],
        ["id": "0/1", "tag": "Slider", "props": ["label": "Days", "bind": "days"]],
      ]
    return try #require(
      UiFenceState([
        "f": 0, "nodes": .array(nodes), "live": ["values": ["passport": false, "days": 3], "sent": []],
        "meta": [
          "kind": "inline", "status": "settled", "head": "<Card", "roots": ["0"], "errors": [], "key": .string(key),
          "reads": .array(reads.map(JSON.string)),
        ],
      ]))
  }

  @Test func aKeptPageIsThereAfterARestart() throws {
    let first = store()
    let page = try first.keep(fence(), conversation: "c1", host: host())
    #expect(page.title == "Trip" && page.hostName == "Mac" && files() == ["\(page.id).json"])
    let second = store()
    #expect(second.pages.map(\.id) == [page.id] && second.pages[0].fence == page.fence)
    #expect(second.pages[0].fence.meta.reads == ["days"])
    second.remove(page.id)
    #expect(second.pages.isEmpty && files().isEmpty && store().pages.isEmpty)
  }

  @Test func oneViewIsKeptOnce() throws {
    let pages = store(), fence = try fence()
    let page = try pages.keep(fence, conversation: "c1", host: host())
    #expect(try pages.keep(fence, conversation: "c1", host: host()).id == page.id)
    #expect(pages.copy(of: fence, conversation: "c1", host: host())?.id == page.id)
    #expect(pages.copy(of: fence, conversation: "c2", host: host()) == nil)
    let other = try pages.keep(fence, conversation: "c2", host: host())
    #expect(pages.pages.map(\.id) == [other.id, page.id])
  }

  @Test func aTickStaysAndAValueThatOthersReadDoesNotMove() throws {
    let pages = store()
    let id = try pages.keep(fence(), conversation: "c1", host: host()).id
    #expect(pages.pages[0].canSet("passport") && !pages.pages[0].canSet("days") && pages.pages[0].needsChat)
    pages.set(id, "passport", true)
    pages.set(id, "days", 9)
    #expect(pages.pages[0].fence.live?.values == ["passport": true, "days": 3])
    #expect(store().pages[0].fence.live?.values["passport"] == false)
    pages.save()
    #expect(store().pages[0].fence.live?.values == ["passport": true, "days": 3])
  }

  @Test func onlyAControlThatWaitsForTheChatNeedsIt() throws {
    let pages = store()
    #expect(try !pages.keep(fence(reads: []), conversation: "c1", host: host()).needsChat)
    let button: [JSON] = [["id": "0", "tag": "Button", "props": ["send": "Book"], "text": "Book"]]
    #expect(try pages.keep(fence("k2", reads: [], nodes: button), conversation: "c1", host: host()).needsChat)
    let hidden: [JSON] = [
      ["id": "0", "tag": "Text", "text": "a", "kids": ["0/0"]], ["id": "0/0", "tag": "Button", "hidden": true],
    ]
    #expect(try !pages.keep(fence("k3", reads: [], nodes: hidden), conversation: "c1", host: host()).needsChat)
  }

  @Test func thePagesOfAComputerGoWithIt() throws {
    let pages = store()
    try pages.keep(fence(), conversation: "c1", host: host())
    let other = try pages.keep(fence(), conversation: "c1", host: host("h2"))
    try pages.keep(fence(), conversation: "c1", host: .demo)
    pages.forget("h1")
    #expect(pages.pages.count == 2)
    // The demo is over when the app starts again.
    #expect(store().pages.map(\.id) == [other.id] && files() == ["\(other.id).json"])
  }

  @Test func aFileThatCannotBeReadIsLeftAlone() throws {
    let page = try store().keep(fence(), conversation: "c1", host: host())
    try Data("{".utf8).write(to: folder.appending(path: "broken.json"))
    let newer = page.json.object.map { JSON.object($0.merging(["version": 2]) { $1 }) } ?? .null
    try newer.encodedData().write(to: folder.appending(path: "newer.json"))
    #expect(store().pages.map(\.id) == [page.id] && files().count == 3)
  }

  @Test func aPageThatCannotBeWrittenIsNotKept() throws {
    try Data().write(to: folder)
    let pages = store(), fence = try fence()
    #expect(throws: KeptPages.Failure.self) { try pages.keep(fence, conversation: "c1", host: self.host()) }
    #expect(pages.pages.isEmpty)
  }

  @Test func theTitleOfAPage() throws {
    func title(_ nodes: [JSON]) throws -> String { try fence(nodes: nodes).pageTitle }
    let kids: JSON = ["0/0", "0/1", "0/2"]
    #expect(
      try title([
        ["id": "0", "tag": "Card", "props": ["title": "Card"], "kids": kids],
        ["id": "0/0", "tag": "Heading", "text": "Heading"], ["id": "0/1", "tag": "Cover", "props": ["title": "Tokyo"]],
        ["id": "0/2", "tag": "Text", "text": "a"],
      ]) == "Tokyo")
    func mixed(_ order: JSON) throws -> String {
      try title([
        ["id": "0", "tag": "Stack", "kids": order], ["id": "0/0", "tag": "Route", "props": ["title": " "]],
        ["id": "0/1", "tag": "Heading", "text": " Days "], ["id": "0/2", "tag": "Card", "props": ["title": "Card"]],
      ])
    }
    #expect(try mixed(["0/0", "0/1", "0/2"]) == "Days" && mixed(["0/0", "0/2", "0/1"]) == "Card")
    #expect(try title([["id": "0", "tag": "Route", "props": ["title": "The walk"]]]) == "The walk")
    #expect(try title([["id": "0", "tag": "Text", "text": "a"]]) == "View")
    #expect(try !fence().isMadeForPage && fence().opensAsPage)
  }
}
