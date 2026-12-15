import Foundation
import Network

/// Network.framework runs TLS over a real connection only. So each stream gets one on loopback: a listener that takes
/// one connection and then closes. The pinned TLS goes through it to the host.
///
/// Another app on this device could connect first. It then has a plain stream to the host's TLS port, as each device on
/// the host's network has, and our own try fails. A check of the source port would stop that, but the simulator does
/// not keep `requiredLocalEndpoint`, and with `acceptLocalOnly` its listener refuses every connection.
enum RelayBridge {
  /// The loopback port that leads into one new stream of `session`.
  static func open(into session: RelaySession) async throws -> NWEndpoint.Port {
    let parameters = NWParameters.tcp
    parameters.requiredInterfaceType = .loopback
    parameters.requiredLocalEndpoint = .hostPort(host: .ipv4(.loopback), port: .any)
    let listener = try NWListener(using: parameters)
    listener.newConnectionLimit = 1
    let ready = Latch<NWEndpoint.Port>()
    listener.stateUpdateHandler = { [weak listener] state in
      switch state {
      case .ready: ready.set(listener?.port.map { .success($0) } ?? .failure(DialError.unreachable))
      case .failed, .cancelled, .waiting: ready.set(.failure(DialError.unreachable))
      default: break
      }
    }
    listener.newConnectionHandler = { [weak listener] connection in
      listener?.cancel()
      Task {
        guard let wire = try? await Wire.accepted(connection) else { return }
        await session.carry(wire)
      }
    }
    listener.start(queue: DispatchQueue(label: "portato.bridge"))
    // The handlers above hold the listener weakly, so this keeps it until its time is over.
    DispatchQueue.global().asyncAfter(deadline: .now() + 10) { listener.cancel() }
    return try await ready.value()
  }
}
