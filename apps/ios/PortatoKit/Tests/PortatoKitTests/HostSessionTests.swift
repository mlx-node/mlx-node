import Foundation
import Synchronization
import Testing

@testable import PortatoKit

/// Keeps the calls and answers each from a table.
private final class FakeChannel: HostChannel {
  private let answers: [String: JSON]
  private let sent = Mutex<[(path: String, body: JSON?)]>([])
  private let host: AsyncStream<JSON>
  let hostEvents: AsyncStream<JSON>.Continuation

  private let sync: JSON?
  let isOffline = Mutex(false)

  /// `sync` is the first event of each conversation.
  init(_ answers: [String: JSON], sync: JSON? = nil) {
    self.answers = answers
    self.sync = sync
    (host, hostEvents) = AsyncStream<JSON>.makeStream()
  }

  var calls: [(path: String, body: JSON?)] { sent.withLock { $0 } }

  func states() async -> AsyncStream<LinkState> { AsyncStream { $0.finish() } }
  func start() async {}
  func pause() async {}
  func stop() async {}
  func wake() async {}
  func call(_ method: String, _ path: String, _ body: JSON?) async throws(RemoteError) -> JSON {
    if isOffline.withLock({ $0 }) { throw .disconnected }
    sent.withLock { $0.append((path, body)) }
    for (suffix, answer) in answers where path.hasSuffix(suffix) { return answer }
    throw .refused(message: "No such route.", code: "E_NOT_FOUND", reason: nil, status: 404)
  }
  func stream(_ topic: StreamTopic) async -> AsyncStream<JSON> {
    guard topic != .host else { return host }
    return AsyncStream { events in if let sync { events.yield(sync) } else { events.finish() } }
  }
}

@MainActor @Suite struct HostSessionTests {
  private static let host = SavedHost(
    id: "h", name: "Mac", addresses: [], port: 1, fingerprint: "f", identityPublicKeyPem: "",
    deviceKind: nil, hasRelay: false, pairedAt: .now)

  /// Creates the conversation on a host whose Settings have `start` and returns the bodies of its calls.
  private func create(_ new: NewConversation, start: PermissionMode) async throws -> [(path: String, body: JSON?)] {
    let channel = FakeChannel([
      "/permission-mode": ["mode": .string(new.permissionMode.rawValue)],
      "/conversations": ["conversation": ["id": "c", "mode": "work"]],
    ])
    let session = HostSession(host: Self.host, channel: channel)
    session.start()
    channel.hostEvents.yield(["type": "state", "state": ["permissionDefault": .string(start.rawValue)]])
    for _ in 0..<2_000 where session.state == nil { try await Task.sleep(for: .milliseconds(1)) }
    #expect(session.state?.permissionDefault == start)
    _ = try await session.create(new)
    await session.stop()
    return channel.calls
  }

  @Test func aChatHasNoPermissionMode() async throws {
    let calls = try await create(NewConversation(place: .chat, text: "Hi"), start: .auto)
    #expect(calls.count == 1)
    #expect(calls[0].body == ["mode": "chat", "text": "Hi"])
  }

  @Test func theDefaultModeNeedsNoPick() async throws {
    let calls = try await create(
      NewConversation(place: .folder("/a"), text: "Go", permissionMode: .auto), start: .auto)
    #expect(calls.count == 1)
    #expect(calls[0].body?.shownMode == "auto")
    #expect(calls[0].body?.draft.string != nil)
  }

  @Test func aHigherModeNamesItsPlace() async throws {
    let calls = try await create(
      NewConversation(place: .folder("/a"), text: "Go", permissionMode: .auto, temp: "/tmp"), start: .ask)
    #expect(calls.count == 2)
    #expect(calls[0].body == ["mode": "auto", "up": true, "cwd": "/a", "temp": "/tmp"])
    let draft = try #require(calls[1].body?.draft.string)
    #expect(calls[0].path == "/api/chat/drafts/\(draft)/permission-mode")
    #expect(
      calls[1].body
        == ["mode": "work", "text": "Go", "cwd": "/a", "draft": .string(draft), "shownMode": "auto"])
  }

  @Test func bypassWithoutAFolder() async throws {
    let calls = try await create(
      NewConversation(place: .noFolder, text: "Go", permissionMode: .bypass, temp: "/tmp"), start: .ask)
    #expect(calls[0].body == ["mode": "bypass", "up": true, "noFolder": true])
  }

  @Test func aLowerModeNamesNoPlace() async throws {
    let calls = try await create(
      NewConversation(place: .folder("/a"), text: "Go", permissionMode: .ask, temp: "/tmp"), start: .bypass)
    #expect(calls[0].body == ["mode": "ask", "up": false])
    #expect(calls[1].body?.shownMode == "ask")
  }

  /// The host keeps what became of an email with the original, so the copy must ask there too.
  @Test func aCopyKnowsTheEmailsOfItsOriginal() async throws {
    let channel = FakeChannel(
      [
        "/first/drafts": ["drafts": ["a": ["state": "sent", "at": 1], "b": ["state": "unknown", "at": 1]]],
        "/copy/drafts": ["drafts": ["c": ["state": "discarded", "at": 1]]],
        "/not-sent": [:],
      ],
      sync: [
        "type": "sync", "seq": 0, "entries": [],
        "conversation": ["id": "copy", "mode": "chat", "forkOf": ["id": "first", "title": "First"]],
      ])
    let session = HostSession(host: Self.host, channel: channel)
    let thread = session.thread("copy")
    let following = Task { await thread.follow() }
    for _ in 0..<2_000 where !thread.state.isLoaded { try await Task.sleep(for: .milliseconds(1)) }
    #expect(await thread.refreshMail())
    #expect(thread.mail?.mapValues(\.state) == ["a": .sent, "b": .unknown, "c": .discarded])
    try await thread.markMailNotSent("b")
    #expect(channel.calls.last?.path == "/api/gmail/conversations/first/drafts/b/not-sent")
    #expect(thread.mail?["b"] == nil)
    following.cancel()
  }

  /// The host drops the hold of an edit when the phone sleeps.
  @Test func anOpenEditHoldsTheQueueAgain() async throws {
    let channel = FakeChannel(
      ["/queue/q1": [:]],
      sync: [
        "type": "sync", "seq": 0, "entries": [], "conversation": ["id": "c", "mode": "work"],
        "queue": ["items": [["id": "q1", "text": "Go", "files": [], "queuedAt": 1, "editing": false]], "count": 1],
      ])
    let thread = HostSession(host: Self.host, channel: channel).thread("c")
    try await thread.startEdit("q1")
    let following = Task { await thread.follow() }
    for _ in 0..<2_000 where channel.calls.count < 2 { try await Task.sleep(for: .milliseconds(1)) }
    #expect(channel.calls.map(\.body) == [["editing": true], ["editing": true]])
    following.cancel()
  }

  @Test func anEditThatEndsOfflineReleasesTheQueueLater() async throws {
    let channel = FakeChannel(["/queue/q1": [:]])
    let thread = HostSession(host: Self.host, channel: channel).thread("c")
    try await thread.startEdit("q1")
    channel.isOffline.withLock { $0 = true }
    await thread.endEdit("q1")
    await thread.releaseEdits()
    channel.isOffline.withLock { $0 = false }
    await thread.releaseEdits()
    await thread.releaseEdits()
    #expect(channel.calls.map(\.body) == [["editing": true], ["editing": false]])
  }

  /// Send again must not drop the files or "Plan first".
  @Test func aSentMessageIsKept() async throws {
    let channel = FakeChannel([
      "/conversations": ["conversation": ["id": "c", "mode": "work"]], "/prompt": [:],
    ])
    let session = HostSession(host: Self.host, channel: channel)
    let file = PortatoKit.Attachment(.text(name: "a.txt", text: "a"))
    _ = try await session.create(NewConversation(place: .noFolder, text: "Plan it", plan: true, attachments: [file]))
    let thread = session.thread("c")
    #expect(thread.sent("Plan it ")?.plan == true && thread.sent("Plan it")?.attachments == [file])
    try await thread.send("Go", plan: false)
    #expect(thread.sent("Go")?.plan == false && thread.sent("Other") == nil)
  }
}
