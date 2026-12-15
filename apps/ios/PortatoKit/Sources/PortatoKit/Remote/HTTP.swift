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

/// Reads one HTTP/1.1 response from pieces of any size.
struct HTTPResponseParser {
  static let maxHead = 64 * 1024

  private enum Part {
    case head
    case sized(Int)
    case chunkSize
    case chunk(Int)
    case chunkEnd
    case trailer
    case untilClose
  }

  private let maxBody: Int
  private let isHead: Bool
  private var part = Part.head
  private var buffer = Data()
  private var headBytes = 0
  private var status = 0
  private var headers: [String: String] = [:]
  private var isOld = false
  private var body = Data()

  init(maxBody: Int, method: String = "GET") {
    self.maxBody = maxBody
    isHead = method == "HEAD"
  }

  /// The response once it is complete.
  mutating func feed(_ data: Data) throws(HTTPError) -> HTTPResponse? {
    buffer.append(data)
    while true {
      switch part {
      case .head:
        guard let line = try line() else { return nil }
        if let done = try head(line) { return done }
      case .sized(let left):
        guard try take(left) else { return nil }
        return finished(keepsAlive: true)
      case .chunkSize:
        guard let line = try line() else { return nil }
        let digits = line.prefix { $0 != ";" }.trimmingCharacters(in: .whitespaces)
        guard !digits.isEmpty, digits.utf8.count <= 8, HostProof.isHex(digits, count: digits.utf8.count),
          let size = Int(digits, radix: 16)
        else { throw .malformed }
        guard body.count + size <= maxBody else { throw .tooLarge }
        part = size == 0 ? .trailer : .chunk(size)
      case .chunk(let left):
        guard try take(left) else { return nil }
        part = .chunkEnd
      case .chunkEnd:
        guard let line = try line() else { return nil }
        guard line.isEmpty else { throw .malformed }
        part = .chunkSize
      case .trailer:
        guard let line = try line() else { return nil }
        if line.isEmpty { return finished(keepsAlive: true) }
      case .untilClose:
        guard body.count + buffer.count <= maxBody else { throw .tooLarge }
        body.append(buffer)
        buffer.removeAll()
        return nil
      }
    }
  }

  /// The connection closed.
  mutating func end() throws(HTTPError) -> HTTPResponse {
    guard case .untilClose = part else { throw .cut }
    return finished(keepsAlive: false)
  }

  private func finished(keepsAlive: Bool) -> HTTPResponse {
    let closes = (headers["connection"] ?? "").lowercased().split(separator: ",").contains {
      $0.trimmingCharacters(in: .whitespaces) == "close"
    }
    return HTTPResponse(
      status: status, headers: headers, body: body, keepsAlive: keepsAlive && !closes && !isOld && buffer.isEmpty)
  }

  /// Moves `count` more body bytes; false when the buffer ran out first.
  private mutating func take(_ count: Int) throws(HTTPError) -> Bool {
    let part = buffer.prefix(count)
    body.append(part)
    buffer = Data(buffer.dropFirst(part.count))
    if part.count == count { return true }
    if case .chunk = self.part {
      self.part = .chunk(count - part.count)
    } else {
      self.part = .sized(count - part.count)
    }
    return false
  }

  private mutating func line() throws(HTTPError) -> String? {
    guard let end = buffer.firstIndex(of: 10) else {
      if headBytes + buffer.count > Self.maxHead { throw .tooLarge }
      return nil
    }
    headBytes += buffer.distance(from: buffer.startIndex, to: end) + 1
    if headBytes > Self.maxHead, !isInBody { throw .tooLarge }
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

  /// Takes one line of the head. The response is complete here when it has no body.
  private mutating func head(_ line: String) throws(HTTPError) -> HTTPResponse? {
    if status == 0 {
      let words = line.split(separator: " ", maxSplits: 2, omittingEmptySubsequences: false)
      guard words.count >= 2, words[0] == "HTTP/1.1" || words[0] == "HTTP/1.0", words[1].utf8.count == 3,
        let code = Int(words[1]), (100..<600).contains(code)
      else { throw .malformed }
      isOld = words[0] == "HTTP/1.0"
      status = code
      return nil
    }
    if !line.isEmpty {
      guard let colon = line.firstIndex(of: ":"), colon != line.startIndex else { throw .malformed }
      let name = line[..<colon].lowercased()
      let value = line[line.index(after: colon)...].trimmingCharacters(in: .whitespaces)
      guard !name.contains(where: \.isWhitespace) else { throw .malformed }
      if name == "content-length", let old = headers[name], old != value { throw .malformed }
      headers[name] = value
      return nil
    }
    headBytes = 0
    if status < 200 {
      guard status != 101 else { throw .malformed }
      status = 0
      headers = [:]
      return nil
    }
    if isHead || status == 204 || status == 304 { return finished(keepsAlive: true) }
    if let coding = headers["transfer-encoding"] {
      guard coding.lowercased() == "chunked", headers["content-length"] == nil else { throw .malformed }
      part = .chunkSize
    } else if let length = headers["content-length"] {
      guard !length.isEmpty, length.utf8.allSatisfy({ (48...57).contains($0) }), let count = Int(length) else {
        throw .malformed
      }
      guard count <= maxBody else { throw .tooLarge }
      part = .sized(count)
    } else {
      part = .untilClose
    }
    return nil
  }
}
