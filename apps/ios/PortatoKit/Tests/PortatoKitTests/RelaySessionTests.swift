import Foundation
import Network
import Testing

@testable import PortatoKit

@Suite struct RelaySessionTests {
  private func opened() async throws -> (link: FakeLink, session: RelaySession, door: NWEndpoint) {
    let link = FakeLink()
    let session = RelaySession(link: link)
    await session.start()
    return (link, session, .hostPort(host: .ipv4(.loopback), port: try await RelayBridge.open(into: session)))
  }

  @Test func lostRelayEndsItsStreams() async throws {
    let (link, session, door) = try await opened()
    let dial = Task {
      try await within(.seconds(5)) { _ = try await Wire.host(door, fingerprint: nil) }
    }
    try await eventually("the handshake in the stream") { !link.sent.isEmpty }
    link.end()
    await #expect(throws: DialError.unreachable) { try await dial.value }
    #expect(await !session.isOpen)
  }

  @Test func theBridgeTakesOneConnection() async throws {
    let (link, session, door) = try await opened()
    let first = try await Wire.plain(door, tls: nil)
    first.post(Data("hello".utf8))
    try await eventually("the bytes in the stream") { !link.sent.isEmpty }
    await #expect(throws: DialError.self) { _ = try await within(.seconds(5)) { try await Wire.plain(door, tls: nil) } }
    await session.close()
  }
}
