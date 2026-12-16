import Foundation

/// The frames of `packages/desktop/src/remote/relay/protocol.ts` on the client leg:
/// `[length u32][type u8][stream u32][payload]`, big endian, `length` counts the bytes after itself.
struct RelayFrame: Sendable, Equatable {
  enum Kind: UInt8, Sendable { case open = 1, data, window, fin, reset }

  static let headBytes = 9
  static let maxData = 64 * 1024
  static let maxReason = 256
  static let maxMessage = 1024 * 1024
  static let maxFrames = 256

  var kind: Kind
  var stream: UInt32
  var payload = Data()

  static func window(_ stream: UInt32, credit: Int) -> RelayFrame {
    var payload = Data()
    payload.append(bigEndian: UInt32(clamping: credit))
    return RelayFrame(kind: .window, stream: stream, payload: payload)
  }

  static func reset(_ stream: UInt32, _ reason: String) -> RelayFrame {
    var payload = Data(reason.utf8.prefix(maxReason))
    while String(data: payload, encoding: .utf8) == nil { payload.removeLast() }
    return RelayFrame(kind: .reset, stream: stream, payload: payload)
  }

  var byteCount: Int { Self.headBytes + payload.count }
  var credit: Int { Int(payload.bigEndian(at: 0)) }
  var reason: String { String(decoding: payload, as: UTF8.self) }

  func append(to message: inout Data) {
    message.append(bigEndian: UInt32(5 + payload.count))
    message.append(kind.rawValue)
    message.append(bigEndian: stream)
    message.append(payload)
  }

  struct Malformed: Error {}

  static func frames(in message: Data) throws(Malformed) -> [RelayFrame] {
    guard !message.isEmpty, message.count <= maxMessage else { throw Malformed() }
    var frames: [RelayFrame] = []
    var offset = 0
    while offset < message.count {
      guard frames.count < maxFrames, message.count - offset >= headBytes else { throw Malformed() }
      let length = Int(message.bigEndian(at: offset))
      guard length >= 5, length - 5 <= maxData, message.count - offset - 4 >= length,
        let kind = Kind(rawValue: message[message.startIndex + offset + 4])
      else { throw Malformed() }
      let stream = message.bigEndian(at: offset + 5)
      let start = message.startIndex + offset + headBytes
      let payload = Data(message[start..<(start + length - 5)])
      let isValid =
        switch kind {
        case .open, .fin: payload.isEmpty
        case .data: true
        case .window: payload.count == 4
        case .reset: payload.count <= maxReason
        }
      guard isValid, stream != 0 else { throw Malformed() }
      frames.append(RelayFrame(kind: kind, stream: stream, payload: payload))
      offset += 4 + length
    }
    return frames
  }
}

extension Data {
  mutating func append(bigEndian value: UInt32) {
    append(contentsOf: [UInt8(value >> 24), UInt8(value >> 16 & 0xff), UInt8(value >> 8 & 0xff), UInt8(value & 0xff)])
  }

  func bigEndian(at offset: Int) -> UInt32 {
    dropFirst(offset).prefix(4).reduce(0) { $0 << 8 | UInt32($1) }
  }
}
