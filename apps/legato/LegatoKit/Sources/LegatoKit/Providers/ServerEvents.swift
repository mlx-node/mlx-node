import Foundation

struct ServerEvent: Sendable, Equatable {
  /// Empty when the server named none.
  var name: String
  var data: String
}

/// Reads server-sent events from pieces of any size: a piece can end inside a line or inside a character.
struct ServerEventParser: Sendable {
  private var line: [UInt8] = []
  private var endedWithReturn = false
  private var isFirstLine = true
  private var name = ""
  private var data: [String] = []

  mutating func feed(_ bytes: Data) -> [ServerEvent] {
    var events: [ServerEvent] = []
    for byte in bytes {
      let isSecondHalf = endedWithReturn && byte == 10
      endedWithReturn = byte == 13
      if isSecondHalf { continue }
      if byte == 10 || byte == 13 {
        if let event = close() { events.append(event) }
      } else {
        line.append(byte)
      }
    }
    return events
  }

  private mutating func close() -> ServerEvent? {
    var text = Substring(String(decoding: line, as: UTF8.self))
    line = []
    if isFirstLine, text.first == "\u{FEFF}" { text.removeFirst() }
    isFirstLine = false
    if text.isEmpty {
      defer {
        name = ""
        data = []
      }
      return data.isEmpty ? nil : ServerEvent(name: name, data: data.joined(separator: "\n"))
    }
    let colon = text.firstIndex(of: ":") ?? text.endIndex
    var value = colon < text.endIndex ? text[text.index(after: colon)...] : ""
    if value.first == " " { value.removeFirst() }
    switch text[..<colon] {
    case "event": name = String(value)
    case "data": data.append(String(value))
    default: break
    }
    return nil
  }
}
