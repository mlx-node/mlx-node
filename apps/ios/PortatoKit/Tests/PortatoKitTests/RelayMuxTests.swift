import Foundation
import Testing

@testable import PortatoKit

/// The test macros cannot call a mutating method.
private final class Mux {
  private var core = RelayMux()
  var hasOutput: Bool { core.hasOutput }
  var isFull: Bool { core.isFull }
  var streamCount: Int { core.streamCount }
  var queuedBytes: Int { core.queuedBytes }
  func open() -> UInt32? { core.open() }
  func write(_ id: UInt32, _ data: Data) -> Int? { core.write(id, data) }
  func finish(_ id: UInt32) { core.finish(id) }
  func consumed(_ id: UInt32, _ count: Int) { core.consumed(id, count) }
  func receive(_ message: Data) throws -> [RelayMux.Event] { try core.receive(message) }
  func nextMessage() -> Data? { core.nextMessage() }
}

@Suite struct RelayMuxTests {
  /// OPEN 1, DATA 1 "hello", WINDOW 3 131072, FIN 1, RESET 3 "Stream closed", from `encodeFrame` in `relay/protocol.ts`.
  private static let desktop =
    "0000000501000000010000000a020000000168656c6c6f0000000903000000030002000000000005040000000100000012"
    + "050000000353747265616d20636c6f736564"

  private func message(_ frames: RelayFrame...) -> Data {
    frames.reduce(into: Data()) { $1.append(to: &$0) }
  }

  private func sent(_ mux: Mux) throws -> [RelayFrame] {
    var frames: [RelayFrame] = []
    while let message = mux.nextMessage() { frames += try RelayFrame.frames(in: message) }
    return frames
  }

  @Test func framesOfTheDesktop() throws {
    let frames = [
      RelayFrame(kind: .open, stream: 1), RelayFrame(kind: .data, stream: 1, payload: Data("hello".utf8)),
      .window(3, credit: 131072), RelayFrame(kind: .fin, stream: 1), .reset(3, "Stream closed"),
    ]
    let bytes = frames.reduce(into: Data()) { $1.append(to: &$0) }
    #expect(bytes.map { String(format: "%02x", $0) }.joined() == Self.desktop)
    #expect(try RelayFrame.frames(in: bytes) == frames)
  }

  @Test func badFrames() {
    let good = message(RelayFrame(kind: .data, stream: 1, payload: Data("hello".utf8)))
    for bad in [
      Data(), Data(good.dropLast()), good + Data([0]), message(RelayFrame(kind: .open, stream: 1, payload: Data([1]))),
      message(RelayFrame(kind: .window, stream: 1, payload: Data([1]))), message(RelayFrame(kind: .fin, stream: 0)),
      message(RelayFrame(kind: .data, stream: 1, payload: Data(count: RelayFrame.maxData + 1))),
      Data([0, 0, 0, 5, 9, 0, 0, 0, 1]), Data([0, 0, 0, 4, 1, 0, 0, 0]),
    ] {
      #expect(throws: RelayFrame.Malformed.self) { try RelayFrame.frames(in: bad) }
    }
  }

  @Test func resetReasonStaysText() {
    let frame = RelayFrame.reset(1, String(repeating: "é", count: 200))
    #expect(frame.payload.count == 256)
    #expect(RelayFrame.reset(1, "a" + String(repeating: "é", count: 200)).payload.count == 255)
  }

  @Test func sendWindow() throws {
    let mux = Mux()
    let id = try #require(mux.open())
    #expect(mux.write(id, Data(count: 300 * 1024)) == RelayMux.window)
    #expect(mux.write(id, Data(count: 10)) == 0)
    let frames = try sent(mux)
    #expect(frames.map(\.kind) == [.open, .data, .data, .data, .data])
    #expect(frames.dropFirst().allSatisfy { $0.payload.count == RelayFrame.maxData })
    #expect(try mux.receive(message(.window(id, credit: 1000))) == [.writable(id)])
    #expect(mux.write(id, Data(count: 5000)) == 1000)
    #expect(try mux.receive(message(.window(id, credit: .max))) == [.writable(id)])
    #expect(mux.write(id, Data(count: 5000)) == 5000)
  }

  @Test func receiveWindow() throws {
    let mux = Mux()
    let id = try #require(mux.open())
    _ = try sent(mux)
    let piece = RelayFrame(kind: .data, stream: id, payload: Data(count: RelayFrame.maxData))
    #expect(try mux.receive(message(piece, piece)).count == 2)
    mux.consumed(id, RelayFrame.maxData)
    #expect(!mux.hasOutput)
    mux.consumed(id, RelayFrame.maxData)
    #expect(try sent(mux) == [.window(id, credit: 128 * 1024)])
    #expect(try mux.receive(message(piece, piece, piece, piece)).count == 4)
    let over = try mux.receive(message(RelayFrame(kind: .data, stream: id, payload: Data([1]))))
    #expect(over == [.reset(id, "Relay window exceeded")])
    #expect(try sent(mux).map(\.kind) == [.reset])
    #expect(mux.streamCount == 0)
  }

  @Test func ends() throws {
    let mux = Mux()
    let first = try #require(mux.open())
    let second = try #require(mux.open())
    #expect([first, second] == [1, 3])
    mux.finish(first)
    #expect(mux.write(first, Data([1])) == nil)
    #expect(try mux.receive(message(RelayFrame(kind: .fin, stream: first))) == [.end(first)])
    #expect(try mux.receive(message(.reset(second, "bye"))) == [.reset(second, "bye")])
    #expect(mux.streamCount == 0)
    _ = try sent(mux)
    let late = message(
      RelayFrame(kind: .data, stream: first, payload: Data([1])), RelayFrame(kind: .fin, stream: first),
      RelayFrame(kind: .open, stream: 2))
    #expect(try mux.receive(late) == [])
    #expect(try sent(mux) == [.reset(first, "Relay stream is closed"), .reset(2, "Bad relay OPEN")])
  }

  @Test func messageLimits() throws {
    let mux = Mux()
    let ids = (0..<RelayMux.maxStreams).compactMap { _ in mux.open() }
    #expect(ids.count == RelayMux.maxStreams)
    #expect(mux.open() == nil)
    #expect(mux.isFull)
    for id in ids.prefix(8) { _ = mux.write(id, Data(count: RelayMux.window)) }
    var sizes: [(bytes: Int, frames: Int)] = []
    while let message = mux.nextMessage() { sizes.append((message.count, try RelayFrame.frames(in: message).count)) }
    #expect(sizes.allSatisfy { $0.bytes <= RelayFrame.maxMessage && $0.frames <= RelayFrame.maxFrames })
    #expect(sizes.map(\.frames).reduce(0, +) == RelayMux.maxStreams + 32)
    #expect(mux.queuedBytes == 0)
  }
}
