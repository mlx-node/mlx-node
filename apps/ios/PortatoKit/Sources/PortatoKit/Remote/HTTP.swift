import Foundation

struct HTTPRequest: Sendable {
  var method: String
  var path: String
  var headers: [(String, String)] = []
  var body: Data?

  static func json(_ method: String, _ path: String, headers: [(String, String)] = [], body: JSON?) -> HTTPRequest {
    var headers = headers
    if body != nil { headers.append(("Content-Type", "application/json")) }
    return HTTPRequest(method: method, path: path, headers: headers, body: body?.encodedData())
  }

  func encoded(host: String, keepsAlive: Bool) -> Data {
    var head = "\(method) \(path) HTTP/1.1\r\nHost: \(host)\r\nAccept: application/json\r\n"
    head += "Connection: \(keepsAlive ? "keep-alive" : "close")\r\n"
    for (name, value) in headers { head += "\(name): \(value)\r\n" }
    if let body { head += "Content-Length: \(body.count)\r\n" }
    return Data((head + "\r\n").utf8) + (body ?? Data())
  }
}

struct HTTPResponse: Sendable, Equatable {
  var status: Int
  /// Lowercase names.
  var headers: [String: String]
  var body: Data
  /// The connection can take one more request.
  var keepsAlive: Bool

  var json: JSON { (try? JSON(data: body)) ?? .null }
  var isOK: Bool { (200..<300).contains(status) }
}

enum HTTPError: Error, Equatable { case malformed, tooLarge, cut }

/// Reads one HTTP/1.1 response from pieces of any size, and gives the body as it comes.
struct HTTPReader {
  enum Event: Equatable {
    /// `headers` has lowercase names.
    case head(status: Int, headers: [String: String])
    case body(Data)
    /// `keepsAlive`: the connection can take one more request.
    case end(keepsAlive: Bool)
  }

  static let maxHead = 64 * 1024

  private enum Part {
    case head
    case sized(Int)
    case chunkSize
    case chunk(Int)
    case chunkEnd
    case trailer
    case untilClose
    case over
  }

  private let maxBody: Int
  private let isHead: Bool
  private var part = Part.head
  private var buffer = Data()
  private var headBytes = 0
  private var bodyBytes = 0
  private var status = 0
  private var headers: [String: String] = [:]
  private var isOld = false

  init(maxBody: Int = .max, method: String = "GET") {
    self.maxBody = maxBody
    isHead = method == "HEAD"
  }

  /// What `data` completes. Nothing comes after ``Event/end(keepsAlive:)``.
  mutating func feed(_ data: Data) throws(HTTPError) -> [Event] {
    buffer.append(data)
    var events: [Event] = []
    while true {
      switch part {
      case .head:
        guard let line = try line() else { return events }
        try head(line, &events)
      case .sized(let left):
        guard take(left, &events) else { return events }
        finish(&events)
      case .chunkSize:
        guard let line = try line() else { return events }
        let digits = line.prefix { $0 != ";" }.trimmingCharacters(in: .whitespaces)
        guard !digits.isEmpty, digits.utf8.count <= 8, HostProof.isHex(digits, count: digits.utf8.count),
          let size = Int(digits, radix: 16)
        else { throw .malformed }
        guard size <= maxBody - bodyBytes else { throw .tooLarge }
        part = size == 0 ? .trailer : .chunk(size)
      case .chunk(let left):
        guard take(left, &events) else { return events }
        part = .chunkEnd
      case .chunkEnd:
        guard let line = try line() else { return events }
        guard line.isEmpty else { throw .malformed }
        part = .chunkSize
      case .trailer:
        guard let line = try line() else { return events }
        if line.isEmpty { finish(&events) }
      case .untilClose:
        guard buffer.count <= maxBody - bodyBytes else { throw .tooLarge }
        _ = take(buffer.count, &events)
        return events
      case .over: return events
      }
    }
  }

  /// The connection closed.
  mutating func end() throws(HTTPError) -> Event {
    guard case .untilClose = part else { throw .cut }
    part = .over
    return .end(keepsAlive: false)
  }

  private mutating func finish(_ events: inout [Event]) {
    let closes = (headers["connection"] ?? "").lowercased().split(separator: ",").contains {
      $0.trimmingCharacters(in: .whitespaces) == "close"
    }
    part = .over
    events.append(.end(keepsAlive: !closes && !isOld && buffer.isEmpty))
  }

  /// Moves `count` more body bytes; false when the buffer ran out first.
  private mutating func take(_ count: Int, _ events: inout [Event]) -> Bool {
    let piece = Data(buffer.prefix(count))
    if !piece.isEmpty {
      events.append(.body(piece))
      bodyBytes += piece.count
      buffer = Data(buffer.dropFirst(piece.count))
    }
    if piece.count == count { return true }
    if case .chunk = part { part = .chunk(count - piece.count) } else { part = .sized(count - piece.count) }
    return false
  }

  private mutating func line() throws(HTTPError) -> String? {
    guard let end = buffer.firstIndex(of: 10) else {
      if headBytes + buffer.count > Self.maxHead { throw .tooLarge }
      return nil
    }
    headBytes += buffer.distance(from: buffer.startIndex, to: end) + 1
    if isInBody {
      // A long stream has many chunks: their size lines are no head.
      headBytes = 0
    } else if headBytes > Self.maxHead {
      throw .tooLarge
    }
    var bytes = buffer[..<end]
    if bytes.last == 13 { bytes.removeLast() }
    guard let line = String(data: Data(bytes), encoding: .utf8) else { throw .malformed }
    buffer = Data(buffer[buffer.index(after: end)...])
    return line
  }

  private var isInBody: Bool {
    switch part {
    case .chunkSize, .chunkEnd: true
    default: false
    }
  }

  /// Takes one line of the head. The response is over here when it has no body.
  private mutating func head(_ line: String, _ events: inout [Event]) throws(HTTPError) {
    if status == 0 {
      let words = line.split(separator: " ", maxSplits: 2, omittingEmptySubsequences: false)
      guard words.count >= 2, words[0] == "HTTP/1.1" || words[0] == "HTTP/1.0", words[1].utf8.count == 3,
        let code = Int(words[1]), (100..<600).contains(code)
      else { throw .malformed }
      isOld = words[0] == "HTTP/1.0"
      status = code
      return
    }
    if !line.isEmpty {
      guard let colon = line.firstIndex(of: ":"), colon != line.startIndex else { throw .malformed }
      let name = line[..<colon].lowercased()
      let value = line[line.index(after: colon)...].trimmingCharacters(in: .whitespaces)
      guard !name.contains(where: \.isWhitespace) else { throw .malformed }
      if name == "content-length", let old = headers[name], old != value { throw .malformed }
      headers[name] = value
      return
    }
    headBytes = 0
    if status < 200 {
      guard status != 101 else { throw .malformed }
      status = 0
      headers = [:]
      return
    }
    let next: Part?
    if isHead || status == 204 || status == 304 {
      next = nil
    } else if let coding = headers["transfer-encoding"] {
      guard coding.lowercased() == "chunked", headers["content-length"] == nil else { throw .malformed }
      next = .chunkSize
    } else if let length = headers["content-length"] {
      guard !length.isEmpty, length.utf8.allSatisfy({ (48...57).contains($0) }), let count = Int(length) else {
        throw .malformed
      }
      guard count <= maxBody else { throw .tooLarge }
      next = .sized(count)
    } else {
      next = .untilClose
    }
    events.append(.head(status: status, headers: headers))
    if let next { part = next } else { finish(&events) }
  }
}

/// Collects one whole response of an ``HTTPReader``.
struct HTTPResponseParser {
  static let maxHead = HTTPReader.maxHead
  private var reader: HTTPReader
  private var response = HTTPResponse(status: 0, headers: [:], body: Data(), keepsAlive: false)

  init(maxBody: Int, method: String = "GET") { reader = HTTPReader(maxBody: maxBody, method: method) }

  /// The response once it is complete.
  mutating func feed(_ data: Data) throws(HTTPError) -> HTTPResponse? { collect(try reader.feed(data)) }

  /// The connection closed.
  mutating func end() throws(HTTPError) -> HTTPResponse {
    guard let response = collect([try reader.end()]) else { throw .cut }
    return response
  }

  private mutating func collect(_ events: [HTTPReader.Event]) -> HTTPResponse? {
    for event in events {
      switch event {
      case .head(let status, let headers):
        response.status = status
        response.headers = headers
      case .body(let data): response.body.append(data)
      case .end(let keepsAlive):
        response.keepsAlive = keepsAlive
        return response
      }
    }
    return nil
  }
}
