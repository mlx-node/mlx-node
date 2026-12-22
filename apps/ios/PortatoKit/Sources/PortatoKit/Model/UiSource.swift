import Foundation

/// The `ui` and `ui-request` fences of an answer text, found by the rules of the host.
public enum UiSource {
  /// The host builds a view from at most this many fences of one answer.
  static let maxFences = 16
  private static let maxWord = 16

  /// The text without its view fences: what Copy and Share give. The blank lines around a fence become one.
  public static func strip(_ text: String) -> String {
    var segments: [[Substring]] = [[]]
    var state = State.top
    var found = 0
    // "\r\n" is one Character, so a split on "\n" would keep a text with Windows line ends whole.
    for bytes in text.utf8.split(separator: 0x0A, omittingEmptySubsequences: false) {
      let line = Substring(bytes.last == 0x0D ? bytes.dropLast() : bytes)
      let plain = visible(line)
      switch state {
      case .top:
        guard let opener = Opener(plain) else {
          segments[segments.count - 1].append(line)
          continue
        }
        if found < maxFences, opener.indent == 0, kind(info: opener.info) != nil {
          found += 1
          state = .view(opener.mark, opener.count)
          segments.append([])
        } else {
          state = .other(opener.mark, opener.count)
          segments[segments.count - 1].append(line)
        }
      case .other(let mark, let count):
        if isCloser(plain, mark, count) { state = .top }
        segments[segments.count - 1].append(line)
      case .view(let mark, let count):
        if isCloser(plain, mark, count) { state = .top }
      }
    }
    guard segments.count > 1 else { return text }
    let last = segments.count - 1
    let parts = segments.indices.compactMap { index -> String? in
      var lines = segments[index][...]
      if index > 0 { lines = lines.drop { $0.allSatisfy(\.isWhitespace) } }
      if index < last { while lines.last?.allSatisfy(\.isWhitespace) == true { lines = lines.dropLast() } }
      return lines.isEmpty ? nil : lines.joined(separator: "\n")
    }
    return parts.joined(separator: "\n\n")
  }

  /// The view a fence's info string asks for; nil for any other fence.
  public static func kind(info: some StringProtocol) -> UiFenceMeta.Kind? {
    switch fenceWord(info) {
    case "ui": .inline
    case "ui-request": .pass
    default: nil
    }
  }

  /// A code block of the answer as the phone parses it: its place among the blocks, the info string of its fence and
  /// its text.
  public struct CodeBlock: Sendable {
    public let place: Int
    public let info: String
    public let text: String
    /// The columns before the opener of its fence.
    public let indent: Int

    public init(place: Int, info: String, text: String, indent: Int = 0) {
      (self.place, self.info, self.text, self.indent) = (place, info, text, indent)
    }
  }

  /// Which fence each code block draws, by place. A fence that the phone parser does not see is skipped; a code block
  /// whose fence the host does not have stays code, and so does one whose opener does not start its line.
  public static func align(_ blocks: [CodeBlock], _ fences: [UiFenceState]) -> [Int: Int] {
    var found: [Int: Int] = [:]
    var next = 0
    for block in blocks where block.indent == 0 {
      guard let kind = kind(info: block.info) else { continue }
      let head = Array(block.text.utf16.prefix(32))
      var at = next
      while at < fences.count, !matches(fences[at].meta, kind, head) { at += 1 }
      guard at < fences.count else { continue }
      found[block.place] = at
      next = at + 1
    }
    return found
  }

  private static func matches(_ meta: UiFenceMeta, _ kind: UiFenceMeta.Kind, _ head: [UInt16]) -> Bool {
    guard meta.kind == kind else { return false }
    let other = Array(meta.head.utf16)
    return head.starts(with: other) || other.starts(with: head)
  }

  // MARK: The rules of the host

  private enum State {
    case top
    case other(UInt8, Int)
    case view(UInt8, Int)
  }

  private struct Opener {
    let mark: UInt8
    let count: Int
    let info: String
    let indent: Int

    init?(_ line: String) {
      let bytes = Array(line.utf8)
      let indent = bytes.prefix { $0 == 0x20 }.count
      guard indent <= 3, indent < bytes.count, bytes[indent] == 0x60 || bytes[indent] == 0x7E else { return nil }
      let mark = bytes[indent]
      let count = bytes[indent...].prefix { $0 == mark }.count
      let info = bytes[(indent + count)...]
      guard count >= 3, !(mark == 0x60 && info.contains(0x60)) else { return nil }
      (self.mark, self.count, self.info, self.indent) = (mark, count, String(decoding: info, as: UTF8.self), indent)
    }
  }

  private static func isCloser(_ line: String, _ mark: UInt8, _ count: Int) -> Bool {
    let bytes = Array(line.utf8)
    let indent = bytes.prefix { $0 == 0x20 }.count
    guard indent <= 3 else { return false }
    let run = bytes[indent...].prefix { $0 == mark }.count
    return run >= count && bytes[(indent + run)...].allSatisfy { $0 == 0x20 || $0 == 0x09 || $0 == 0x0D }
  }

  /// The lower-case first word of an info string, as the page's `fenceWord` reads it.
  static func fenceWord(_ info: some StringProtocol) -> String? {
    let bytes = Array(info.utf8)
    func isSpace(_ byte: UInt8) -> Bool { byte == 0x20 || (0x09...0x0D).contains(byte) }
    func isWord(_ byte: UInt8) -> Bool {
      (0x30...0x39).contains(byte) || (0x41...0x5A).contains(byte) || (0x61...0x7A).contains(byte) || byte == 0x2B
        || byte == 0x23 || byte == 0x2D || byte == 0x5F
    }
    func isBreak(_ byte: UInt8) -> Bool { [0x7B, 0x7D, 0x2C, 0x3A, 0x3D, 0x3B].contains(byte) }
    var at = 0
    while at < bytes.count, isSpace(bytes[at]) { at += 1 }
    if at < bytes.count, bytes[at] == 0x7B {
      at += 1
      while at < bytes.count, isSpace(bytes[at]) { at += 1 }
    }
    if at < bytes.count, bytes[at] == 0x2E { at += 1 }
    let start = at
    while at < bytes.count, isWord(bytes[at]) {
      at += 1
      if at - start > maxWord { return nil }
    }
    guard at > start, at == bytes.count || isSpace(bytes[at]) || isBreak(bytes[at]) else { return nil }
    return String(decoding: bytes[start..<at], as: UTF8.self).lowercased()
  }

  /// The line without the bidi controls that the host removes before it reads the text.
  private static func visible(_ line: Substring) -> String {
    String(String.UnicodeScalarView(line.unicodeScalars.filter { !isBidi($0.value) }))
  }

  private static func isBidi(_ value: UInt32) -> Bool {
    (0x202A...0x202E).contains(value) || (0x2066...0x2069).contains(value) || value == 0x200E || value == 0x200F
      || value == 0x061C
  }
}
