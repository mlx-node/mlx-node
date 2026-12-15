import Foundation
import Network

/// One open message connection. Messages arrive in order from one reader.
protocol MessageLink: AnyObject, Sendable {
  /// Sends in the order of the calls. A failure shows at the next ``receive()``.
  func post(_ message: Data)
  /// Throws ``SocketClosed`` at the end.
  func receive() async throws -> Data
  /// Returns when the other side answered.
  func ping() async throws
  func close()
  /// Closes a connection that does not answer, without a word to the other side.
  func abort()
}

struct SocketClosed: Error, Equatable {
  /// The close code of the other side; nil when the connection broke.
  var code: Int?
}

final class WebSocketLink: MessageLink {
  enum Content { case text, binary }

  private let wire: Wire
  private let content: Content

  init(wire: Wire, content: Content) {
    self.wire = wire
    self.content = content
  }

  static func options(headers: [(String, String)], maxMessage: Int) -> NWProtocolWebSocket.Options {
    let options = NWProtocolWebSocket.Options(.version13)
    options.autoReplyPing = true
    options.maximumMessageSize = maxMessage
    options.setAdditionalHeaders(headers.map { (name: $0.0, value: $0.1) })
    return options
  }

  /// A header of the upgrade answer. `name` in lowercase.
  func serverHeader(_ name: String) -> String? {
    let metadata = wire.connection.metadata(definition: NWProtocolWebSocket.definition) as? NWProtocolWebSocket.Metadata
    return metadata?.additionalServerHeaders?.first { $0.0.lowercased() == name }?.1
  }

  func post(_ message: Data) {
    let metadata = NWProtocolWebSocket.Metadata(opcode: content == .text ? .text : .binary)
    wire.post(message, context: NWConnection.ContentContext(identifier: "message", metadata: [metadata]))
  }

  func receive() async throws -> Data {
    while true {
      let next = Latch<Data?>()
      wire.connection.receiveMessage { data, context, isComplete, error in
        let metadata =
          context?.protocolMetadata(definition: NWProtocolWebSocket.definition) as? NWProtocolWebSocket.Metadata
        switch metadata?.opcode {
        case .close: next.set(.failure(SocketClosed(code: metadata.flatMap { Self.number($0.closeCode) })))
        case .text, .binary: next.set(error == nil ? .success(data ?? Data()) : .failure(SocketClosed()))
        case .ping, .pong, .cont: next.set(.success(nil))
        default: next.set(.failure(SocketClosed()))
        }
      }
      do {
        if let message = try await next.value() { return message }
      } catch {
        wire.close()
        throw error
      }
    }
  }

  func ping() async throws {
    let answered = Latch<Void>()
    let metadata = NWProtocolWebSocket.Metadata(opcode: .ping)
    metadata.setPongHandler(.global()) { error in
      answered.set(error.map { .failure($0) } ?? .success(()))
    }
    wire.post(Data(), context: NWConnection.ContentContext(identifier: "ping", metadata: [metadata]))
    try await answered.value()
  }

  func abort() { wire.close() }

  func close() {
    let metadata = NWProtocolWebSocket.Metadata(opcode: .close)
    metadata.closeCode = .protocolCode(.normalClosure)
    wire.connection.send(
      content: nil, contentContext: NWConnection.ContentContext(identifier: "close", metadata: [metadata]),
      isComplete: true, completion: .contentProcessed { [wire] _ in wire.close() })
    // A dead connection never takes the close frame.
    DispatchQueue.global().asyncAfter(deadline: .now() + 1) { [wire] in wire.close() }
  }

  private static func number(_ code: NWProtocolWebSocket.CloseCode) -> Int? {
    switch code {
    case .protocolCode(let code): Int(code.rawValue)
    case .applicationCode(let code), .privateCode(let code): Int(code)
    @unknown default: nil
    }
  }
}
