import Foundation
import Network

/// Where a host is before this device has a pairing with it.
enum PairingPlace: Sendable {
  /// The Bonjour service of a host id.
  case service(String)
  case address(HostAddress)
  /// The addresses and the relay of a pairing code.
  case code(HostDialer)
}

struct PairingAnswer: Sendable {
  var response: HTTPResponse
  /// The certificate of the connection.
  var leaf: String?
  /// Nil over a relay.
  var address: HostAddress?
}

protocol PairingTransport: Sendable {
  /// One request over a new connection. `fingerprint` nil takes any certificate: only for `/remote/info`.
  func send(_ request: HTTPRequest, to place: PairingPlace, fingerprint: String?, limit: Duration) async throws
    -> PairingAnswer
}

struct NetworkPairingTransport: PairingTransport {
  /// Long enough for the person to answer the system's question about the local network.
  private static let dialLimit = Duration.seconds(10)

  func send(_ request: HTTPRequest, to place: PairingPlace, fingerprint: String?, limit: Duration) async throws
    -> PairingAnswer
  {
    let wire: Wire
    let address: HostAddress?
    let host: String
    switch place {
    case .service(let id):
      guard let service = await BonjourHosts.find(id, limit: .seconds(5)) else { throw DialError.unreachable }
      wire = try await within(Self.dialLimit) { try await HostDialer.dial(service: service, fingerprint: fingerprint) }
      address = wire.remoteAddress
      host = address?.header ?? HostDialer.Route.unnamedHost
    case .address(let known):
      guard let endpoint = known.endpoint else { throw DialError.unreachable }
      wire = try await within(Self.dialLimit) { try await Wire.host(endpoint, fingerprint: fingerprint) }
      address = known
      host = known.header
    case .code(let dialer):
      let reached = try await dialer.reach()
      wire = reached.wire
      if case .direct(let direct) = reached.route { address = direct } else { address = nil }
      host = reached.route.hostHeader
    }
    let response = try await HTTPLink(wire: wire, host: host).send(
      request, maxBody: HostIdentity.maxBody, keepsAlive: false, limit: limit)
    return PairingAnswer(response: response, leaf: wire.leaf, address: address)
  }
}
