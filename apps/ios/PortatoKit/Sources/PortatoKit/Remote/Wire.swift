import CryptoKit
import Foundation
import Network
import Synchronization

/// Why a connection did not open.
enum DialError: Error, Equatable {
  case unreachable
  /// The host has another certificate than the pinned one.
  case wrongCertificate
  case cancelled
}

/// The certificate of one TLS connection: the one that came, and the one that must come.
final class CertificateCheck: Sendable {
  private struct State {
    var leaf: String?
    var isRefused = false
  }
  private let expected: String?
  private let state = Mutex(State())

  init(expected: String?) { self.expected = expected }

  var leaf: String? { state.withLock { $0.leaf } }
  var isRefused: Bool { state.withLock { $0.isRefused } }

  func accepts(_ trust: sec_trust_t) -> Bool {
    let trust = sec_trust_copy_ref(trust).takeRetainedValue()
    guard let chain = SecTrustCopyCertificateChain(trust) as? [SecCertificate], let first = chain.first else {
      return false
    }
    let leaf = HostProof.fingerprint(ofCertificate: SecCertificateCopyData(first) as Data)
    return state.withLock { state in
      state.leaf = leaf
      state.isRefused = expected != nil && expected != leaf
      return !state.isRefused
    }
  }
}

/// One open connection with async calls. A cancelled call leaves it unusable: close it then.
final class Wire: Sendable {
  let connection: NWConnection
  /// The certificate that the host showed. Nil without a ``CertificateCheck``.
  let leaf: String?

  private init(connection: NWConnection, leaf: String?) {
    self.connection = connection
    self.leaf = leaf
  }

  /// TLS 1.3 to a host. `fingerprint` nil takes any certificate, and the caller checks ``leaf``.
  /// The host takes X25519MLKEM768 only, so a finished handshake used it: Network.framework cannot tell the group.
  static func host(
    _ endpoint: NWEndpoint, fingerprint: String?, webSocket: NWProtocolWebSocket.Options? = nil,
    version: NWProtocolIP.Options.Version = .any
  ) async throws(DialError) -> Wire {
    let check = CertificateCheck(expected: fingerprint)
    let tls = NWProtocolTLS.Options()
    let security = tls.securityProtocolOptions
    sec_protocol_options_set_min_tls_protocol_version(security, .TLSv13)
    // A resumed session skips the verify block, and with it the pin.
    sec_protocol_options_set_tls_resumption_enabled(security, false)
    sec_protocol_options_set_tls_tickets_enabled(security, false)
    sec_protocol_options_set_verify_block(
      security, { _, trust, done in done(check.accepts(trust)) }, DispatchQueue(label: "portato.pin"))
    return try await open(endpoint, tls: tls, webSocket: webSocket, version: version, check: check)
  }

  /// A connection without a pin: the relay with the system's trust, or plain TCP on loopback.
  static func plain(
    _ endpoint: NWEndpoint, tls: NWProtocolTLS.Options?, webSocket: NWProtocolWebSocket.Options? = nil
  ) async throws(DialError) -> Wire {
    try await open(endpoint, tls: tls, webSocket: webSocket, version: .any, check: nil)
  }

  /// A connection that a listener of ours took.
  static func accepted(_ connection: NWConnection) async throws(DialError) -> Wire {
    try await ready(connection, check: nil)
    return Wire(connection: connection, leaf: nil)
  }

  private static func open(
    _ endpoint: NWEndpoint, tls: NWProtocolTLS.Options?, webSocket: NWProtocolWebSocket.Options?,
    version: NWProtocolIP.Options.Version, check: CertificateCheck?
  ) async throws(DialError) -> Wire {
    let tcp = NWProtocolTCP.Options()
    tcp.noDelay = true
    let parameters = NWParameters(tls: tls, tcp: tcp)
    // A pinned connection goes to the host itself and never through a proxy.
    if check != nil { parameters.preferNoProxies = true }
    let stack = parameters.defaultProtocolStack
    if let webSocket { stack.applicationProtocols.insert(webSocket, at: 0) }
    if let ip = stack.internetProtocol as? NWProtocolIP.Options { ip.version = version }

    let connection = NWConnection(to: endpoint, using: parameters)
    try await ready(connection, check: check)
    guard let check else { return Wire(connection: connection, leaf: nil) }
    guard let leaf = check.leaf else {
      connection.cancel()
      throw .wrongCertificate
    }
    return Wire(connection: connection, leaf: leaf)
  }

  private static func ready(_ connection: NWConnection, check: CertificateCheck?) async throws(DialError) {
    let ready = Latch<Void>()
    connection.stateUpdateHandler = { [weak connection] state in
      switch state {
      case .ready: ready.set(.success(()))
      case .waiting:
        // The person may still answer the system's question about the local network.
        if connection?.currentPath?.unsatisfiedReason == .localNetworkDenied { return }
        ready.set(.failure(DialError.unreachable))
      case .failed: ready.set(.failure(DialError.unreachable))
      case .cancelled: ready.set(.failure(DialError.cancelled))
      default: break
      }
    }
    connection.start(queue: DispatchQueue(label: "portato.wire"))
    do {
      try await ready.value()
    } catch {
      connection.cancel()
      if check?.isRefused == true { throw .wrongCertificate }
      throw error is CancellationError ? .cancelled : (error as? DialError ?? .unreachable)
    }
  }

  func close() { connection.cancel() }

  /// The IP address and port at the other end.
  var remoteAddress: HostAddress? {
    guard case .hostPort(let host, let port) = connection.currentPath?.remoteEndpoint else { return nil }
    switch host {
    // The text of an address can end in `%` and its interface.
    case .ipv4(let address):
      return HostAddress(host: String("\(address)".prefix { $0 != "%" }), port: Int(port.rawValue))
    case .ipv6(let address):
      return HostAddress(
        host: String("\(address)".prefix { $0 != "%" }), port: Int(port.rawValue), isScoped: address.isLinkLocal)
    case .name(let name, _): return HostAddress(host: name, port: Int(port.rawValue))
    @unknown default: return nil
    }
  }

  /// Sends in the order of the calls. A failure shows at the next receive.
  func post(_ data: Data, context: NWConnection.ContentContext = .defaultMessage) {
    connection.send(
      content: data, contentContext: context, isComplete: true,
      completion: .contentProcessed { [connection] error in if error != nil { connection.cancel() } })
  }

  func send(_ data: Data) async throws {
    let sent = Latch<Void>()
    connection.send(
      content: data,
      completion: .contentProcessed { error in sent.set(error.map { .failure($0) } ?? .success(())) })
    try await sent.value()
  }

  /// Ends the sending side.
  func finish() {
    connection.send(content: nil, contentContext: .finalMessage, isComplete: true, completion: .idempotent)
  }

  /// The next bytes, or nil at the end.
  func receive(max: Int = 64 * 1024) async throws -> Data? {
    let received = Latch<Data?>()
    connection.receive(minimumIncompleteLength: 1, maximumLength: max) { data, _, isComplete, error in
      if let data, !data.isEmpty {
        received.set(.success(data))
      } else if let error {
        received.set(.failure(error))
      } else {
        received.set(isComplete ? .success(nil) : .failure(DialError.unreachable))
      }
    }
    return try await received.value()
  }
}

struct HostAddress: Sendable, Hashable {
  var host: String
  var port: Int
  /// A link-local IPv6 address: it means nothing without its interface, so no URL can hold it.
  var isScoped = false

  var isIPv6: Bool { host.contains(":") }
  var urlHost: String { isIPv6 ? "[\(host)]" : host }
  var header: String { port == 443 ? urlHost : "\(urlHost):\(port)" }
  var endpoint: NWEndpoint? {
    guard !host.isEmpty, let port = UInt16(exactly: port).flatMap(NWEndpoint.Port.init(rawValue:)) else { return nil }
    return .hostPort(host: NWEndpoint.Host(host), port: port)
  }
}

/// HTTP requests over one wire, one after the other.
actor HTTPLink {
  private let wire: Wire
  private let host: String
  private(set) var isOpen = true

  init(wire: Wire, host: String) {
    self.wire = wire
    self.host = host
  }

  nonisolated func close() { wire.close() }

  func send(_ request: HTTPRequest, maxBody: Int = 1024 * 1024, keepsAlive: Bool = true, limit: Duration)
    async throws -> HTTPResponse
  {
    isOpen = false
    let data = request.encoded(host: host, keepsAlive: keepsAlive)
    do {
      let response = try await within(limit) { [wire] in
        try await wire.send(data)
        var parser = HTTPResponseParser(maxBody: maxBody, method: request.method)
        while let piece = try await wire.receive() {
          if let response = try parser.feed(piece) { return response }
        }
        return try parser.end()
      }
      isOpen = keepsAlive && response.keepsAlive
      if !isOpen { wire.close() }
      return response
    } catch {
      wire.close()
      throw error
    }
  }
}
