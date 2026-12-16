import Foundation

/// The client side of `packages/desktop/src/remote/relay/mux.ts`: streams over one message connection, each with its
/// own window both ways. It holds no clock and no socket.
struct RelayMux {
  static let window = 256 * 1024
  static let maxStreams = 256

  enum Event: Equatable {
    case data(UInt32, Data)
    case end(UInt32)
    case reset(UInt32, String)
    /// The host gave more window.
    case writable(UInt32)
  }

  private struct Stream {
    var sendWindow = RelayMux.window
    var received = 0
    var uncredited = 0
    var sentEnd = false
    var gotEnd = false
  }

  private var streams: [UInt32: Stream] = [:]
  private var nextId: UInt32 = 1
  private var queue: [RelayFrame] = []
  private var queueHead = 0
  private(set) var queuedBytes = 0

  var streamCount: Int { streams.count }
  var hasOutput: Bool { queueHead < queue.count }
  /// Enough output for a message now instead of at the next flush.
  var isFull: Bool { queuedBytes >= RelayFrame.maxData || queue.count - queueHead >= RelayFrame.maxFrames }

  mutating func open() -> UInt32? {
    guard streams.count < Self.maxStreams, nextId <= UInt32.max - 2 else { return nil }
    let id = nextId
    nextId += 2
    streams[id] = Stream()
    push(RelayFrame(kind: .open, stream: id))
    return id
  }

  /// Takes as much of `data` as the window allows, and returns that count. Nil when the stream is gone.
  mutating func write(_ id: UInt32, _ data: Data) -> Int? {
    guard var stream = streams[id], !stream.sentEnd else { return nil }
    let count = min(data.count, stream.sendWindow)
    var rest = data.prefix(count)
    while !rest.isEmpty {
      push(RelayFrame(kind: .data, stream: id, payload: Data(rest.prefix(RelayFrame.maxData))))
      rest = rest.dropFirst(RelayFrame.maxData)
    }
    stream.sendWindow -= count
    streams[id] = stream
    return count
  }

  mutating func finish(_ id: UInt32) {
    guard var stream = streams[id], !stream.sentEnd else { return }
    stream.sentEnd = true
    push(RelayFrame(kind: .fin, stream: id))
    streams[id] = stream.gotEnd ? nil : stream
  }

  mutating func reset(_ id: UInt32, _ reason: String) {
    guard streams.removeValue(forKey: id) != nil else { return }
    push(.reset(id, reason))
  }

  /// The reader took `count` bytes. The host gets them back in half windows.
  mutating func consumed(_ id: UInt32, _ count: Int) {
    guard var stream = streams[id] else { return }
    stream.uncredited += count
    if stream.uncredited >= Self.window / 2, !stream.gotEnd {
      push(.window(id, credit: stream.uncredited))
      stream.received -= stream.uncredited
      stream.uncredited = 0
    }
    streams[id] = stream
  }

  mutating func receive(_ message: Data) throws(RelayFrame.Malformed) -> [Event] {
    var events: [Event] = []
    for frame in try RelayFrame.frames(in: message) {
      let id = frame.stream
      guard var stream = streams[id] else {
        if frame.kind == .open { push(.reset(id, "Bad relay OPEN")) }
        if frame.kind == .data { push(.reset(id, "Relay stream is closed")) }
        continue
      }
      switch frame.kind {
      case .open: fail(id, "Bad relay OPEN", &events)
      case .data:
        stream.received += frame.payload.count
        if stream.gotEnd {
          fail(id, "DATA after FIN", &events)
        } else if stream.received > Self.window {
          fail(id, "Relay window exceeded", &events)
        } else {
          streams[id] = stream
          if !frame.payload.isEmpty { events.append(.data(id, frame.payload)) }
        }
      case .window:
        stream.sendWindow = min(stream.sendWindow + frame.credit, 0x7fff_ffff)
        streams[id] = stream
        events.append(.writable(id))
      case .fin:
        guard !stream.gotEnd else { continue }
        stream.gotEnd = true
        streams[id] = stream.sentEnd ? nil : stream
        events.append(.end(id))
      case .reset:
        streams[id] = nil
        events.append(.reset(id, frame.reason))
      }
    }
    return events
  }

  /// The next message to send, with as many queued frames as one message holds.
  mutating func nextMessage() -> Data? {
    guard hasOutput else { return nil }
    var message = Data()
    var count = 0
    while queueHead < queue.count, count < RelayFrame.maxFrames,
      message.isEmpty || message.count + queue[queueHead].byteCount <= RelayFrame.maxMessage
    {
      queue[queueHead].append(to: &message)
      queueHead += 1
      count += 1
    }
    queuedBytes -= message.count
    if queueHead == queue.count {
      queue.removeAll()
      queueHead = 0
    }
    return message
  }

  private mutating func fail(_ id: UInt32, _ reason: String, _ events: inout [Event]) {
    reset(id, reason)
    events.append(.reset(id, reason))
  }

  private mutating func push(_ frame: RelayFrame) {
    queue.append(frame)
    queuedBytes += frame.byteCount
  }
}
