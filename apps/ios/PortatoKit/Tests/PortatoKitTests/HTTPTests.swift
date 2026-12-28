import Foundation
import Testing

@testable import PortatoKit

@Suite struct HTTPTests {
  /// Feeds `text` in pieces of `size` bytes.
  private func parse(_ text: String, by size: Int = .max, max: Int = 1024, closes: Bool = false) throws
    -> HTTPResponse?
  {
    var parser = HTTPResponseParser(maxBody: max)
    var rest = Data(text.utf8)
    while !rest.isEmpty {
      let piece = rest.prefix(min(size, rest.count))
      if let response = try parser.feed(Data(piece)) { return response }
      rest = Data(rest.dropFirst(piece.count))
    }
    return closes ? try parser.end() : nil
  }

  @Test(arguments: [1, 2, 7, .max]) func sizedBody(size: Int) throws {
    let response = try parse(
      "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\ncontent-length: 11\r\n\r\n{\"ok\":true}", by: size)
    #expect(response?.status == 200)
    #expect(response?.json.ok.bool == true)
    #expect(response?.keepsAlive == true)
  }

  @Test(arguments: [1, 3, .max]) func chunkedBody(size: Int) throws {
    let response = try parse(
      "HTTP/1.1 201 Created\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n"
        + "5\r\nhello\r\nB;x=1\r\n, two lines\r\n0\r\nTrailer: 1\r\n\r\n", by: size)
    #expect(response.map { String(decoding: $0.body, as: UTF8.self) } == "hello, two lines")
    #expect(response?.keepsAlive == false)
  }

  @Test func bodyUntilTheEnd() throws {
    let response = try parse("HTTP/1.0 404 Not Found\r\n\r\nnothing here", closes: true)
    #expect(response?.status == 404)
    #expect(response?.body.count == 12)
    #expect(response?.keepsAlive == false)
  }

  @Test func noBody() throws {
    #expect(try parse("HTTP/1.1 100 Continue\r\n\r\nHTTP/1.1 204 No Content\r\n\r\n")?.status == 204)
  }

  @Test(arguments: [
    "HTTP/2 200\r\n\r\n", "HTTP/1.1 20 OK\r\n\r\n", "HTTP/1.1 200 OK\r\nno colon\r\n\r\n",
    "HTTP/1.1 200 OK\r\nContent-Length: -1\r\n\r\n",
    "HTTP/1.1 200 OK\r\nContent-Length: 1\r\nContent-Length: 2\r\n\r\n",
    "HTTP/1.1 200 OK\r\nContent-Length: 1\r\nTransfer-Encoding: chunked\r\n\r\n",
    "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\nzz\r\n",
    "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n1\r\nab\r\n", "HTTP/1.1 101 Switching Protocols\r\n\r\n",
  ])
  func badAnswers(text: String) { #expect(throws: HTTPError.malformed) { try parse(text) } }

  @Test func limits() {
    #expect(throws: HTTPError.tooLarge) { try parse("HTTP/1.1 200 OK\r\nContent-Length: 1025\r\n\r\n") }
    #expect(throws: HTTPError.tooLarge) {
      try parse("HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n401\r\n")
    }
    #expect(throws: HTTPError.tooLarge) { try parse("HTTP/1.1 200 OK\r\n\r\n" + String(repeating: "x", count: 1025)) }
    #expect(throws: HTTPError.tooLarge) {
      try parse("HTTP/1.1 200 OK\r\nx: " + String(repeating: "x", count: HTTPResponseParser.maxHead))
    }
    #expect(throws: HTTPError.cut) { try parse("HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nab", closes: true) }
  }

  @Test(arguments: [1, 4, .max]) func aStreamGivesItsBodyAsItComes(size: Int) throws {
    let text =
      "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\nKeep-Alive: timeout=5\r\n\r\n6\r\nfirst \r\n6\r\nsecond\r\n0\r\n\r\n"
    var reader = HTTPReader()
    var events: [HTTPReader.Event] = []
    var rest = Data(text.utf8)
    while !rest.isEmpty {
      let piece = Data(rest.prefix(min(size, rest.count)))
      events += try reader.feed(piece)
      rest = Data(rest.dropFirst(piece.count))
    }
    #expect(
      events.first == .head(status: 200, headers: ["transfer-encoding": "chunked", "keep-alive": "timeout=5"]))
    #expect(events.last == .end(keepsAlive: true))
    let body = events.reduce(into: Data()) { if case .body(let data) = $1 { $0.append(data) } }
    #expect(String(decoding: body, as: UTF8.self) == "first second")
    #expect(try reader.feed(Data("more".utf8)).isEmpty)
  }

  @Test func aLongStreamOfSmallChunksIsNoLongHead() throws {
    var reader = HTTPReader()
    _ = try reader.feed(Data("HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n".utf8))
    var bytes = 0
    for _ in 0..<(HTTPReader.maxHead / 3) {
      for piece in ["2\r", "\nab\r\n"] {
        for case .body(let data) in try reader.feed(Data(piece.utf8)) { bytes += data.count }
      }
    }
    #expect(bytes == HTTPReader.maxHead / 3 * 2)
  }

  @Test func request() {
    let request = HTTPRequest.json("POST", "/remote/pair", headers: [("x-a", "b")], body: ["pin": true])
    #expect(
      String(decoding: request.encoded(host: "[fd00::5]:18443", keepsAlive: false), as: UTF8.self)
        == "POST /remote/pair HTTP/1.1\r\nHost: [fd00::5]:18443\r\nAccept: application/json\r\nConnection: close\r\n"
        + "x-a: b\r\nContent-Type: application/json\r\nContent-Length: 12\r\n\r\n{\"pin\":true}")
    let bare = HTTPRequest(method: "POST", path: "/x").encoded(host: "h", keepsAlive: true)
    #expect(!String(decoding: bare, as: UTF8.self).contains("Content-Length"))
  }
}
