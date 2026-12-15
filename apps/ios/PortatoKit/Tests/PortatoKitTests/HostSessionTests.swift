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

  init(_ answers: [String: JSON]) {
    self.answers = answers
    (host, hostEvents) = AsyncStream<JSON>.makeStream()
  }

  var calls: [(path: String, body: JSON?)] { sent.withLock { $0 } }

  func states() async -> AsyncStream<LinkState> { AsyncStream { $0.finish() } }
  func start() async {}
  func pause() async {}
  func stop() async {}
  func wake() async {}
  func call(_ method: String, _ path: String, _ body: JSON?) async throws(RemoteError) -> JSON {
    sent.withLock { $0.append((path, body)) }
    for (suffix, answer) in answers where path.hasSuffix(suffix) { return answer }
    throw .refused(message: "No such route.", code: "E_NOT_FOUND", reason: nil, status: 404)
  }
  func stream(_ topic: StreamTopic) async -> AsyncStream<JSON> { topic == .host ? host : AsyncStream { $0.finish() } }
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
}
