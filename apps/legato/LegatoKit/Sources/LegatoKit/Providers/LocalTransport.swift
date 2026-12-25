import Foundation
import PortatoKit
import Synchronization

/// Requests to the engine of Portato on this Mac. It reads the file for each one, because an engine that starts again
/// has another port and another token.
final class LocalTransport: ModelTransport {
  private let portato: LocalPortato
  private let web: @Sendable (_ address: String) -> any ModelTransport
  private let known = Mutex<(address: String, web: any ModelTransport)?>(nil)

  init(
    portato: LocalPortato,
    web: @escaping @Sendable (_ address: String) -> any ModelTransport = { WebTransport(ofThisMac: $0) }
  ) {
    self.portato = portato
    self.web = web
  }

  func send(_ request: ModelRequest) async throws -> ModelReply { try await send(request) { _ in true } }

  /// The way for one work. Its text never goes to another computer than the one that the person saw at the start.
  func way(to computer: String?) -> any ModelTransport { Way(all: self, computer: computer) }

  private struct Way: ModelTransport {
    let all: LocalTransport
    let computer: String?
    func send(_ request: ModelRequest) async throws -> ModelReply {
      try await all.send(request) { $0.remoteName == computer }
    }
    func told(_ error: any Error) -> any Error { all.told(error) }
  }

  private func send(
    _ request: ModelRequest, onlyWhen isRight: (LocalPortato.Endpoint) -> Bool
  ) async throws -> ModelReply {
    // The second time is for an engine that started again after the file was read.
    for _ in 1...2 {
      try Task.checkCancellation()
      guard let endpoint = portato.endpoint() else { break }
      guard isRight(endpoint) else { throw WritingProblem.other("Portato changed to another computer. Try again.") }
      if let reply = try await answer(request, endpoint) { return reply }
    }
    throw portato.closed
  }

  /// Nil: nobody answers there, or whoever does has another token.
  private func answer(_ request: ModelRequest, _ endpoint: LocalPortato.Endpoint) async throws -> ModelReply? {
    var request = request
    request.headers["x-api-key"] = endpoint.token
    var reply: ModelReply
    do {
      reply = try await transport(endpoint.address).send(request)
    } catch WritingProblem.offline {
      return nil
    }
    guard [401, 403, 502, 503].contains(reply.status) else { return reply }
    let body = try await reply.json()
    if let problem = Self.problem(reply.status, body.error, endpoint) { throw problem }
    if reply.status == 401 { return nil }
    let (pieces, sink) = AsyncThrowingStream.makeStream(of: Data.self, throwing: (any Error).self)
    sink.yield(body.encodedData())
    sink.finish()
    reply.body = pieces
    return reply
  }

  /// What the other computer says when Portato uses its engine. An engine of this Mac gives none of these.
  private static func problem(_ status: Int, _ error: JSON, _ endpoint: LocalPortato.Endpoint) -> WritingProblem? {
    switch (status, error.type.string) {
    case (401, "unauthorized"):
      .other("\(endpoint.appName) does not know this Mac any more. Pair them again in Portato.")
    case (502, _): .hostAway(name: endpoint.appName)
    case (403, "sharing_disabled"): .sharingOff(name: endpoint.placeName)
    case (503, "engine_unavailable"):
      error.engine.string == "starting"
        ? .engineStarting(name: endpoint.placeName) : .engineOff(name: endpoint.placeName)
    default: nil
    }
  }

  private func transport(_ address: String) -> any ModelTransport {
    known.withLock { known in
      if let known, known.address == address { return known.web }
      let new = web(address)
      known = (address, new)
      return new
    }
  }

  /// The answer broke off.
  func told(_ error: any Error) -> any Error {
    guard error as? WritingProblem == .offline else { return error }
    return portato.endpoint().map { .hostAway(name: $0.appName) } ?? portato.closed
  }
}
