#if os(macOS)
  import Foundation

  /// Lines of a picture that belong together. The analyzer joins most of them; it breaks a paragraph before a short
  /// last line, and between the lines of some Japanese texts. It joins only where the signs are clear: two lines that
  /// stay apart cost a model nothing, and a menu in one line cannot be read.
  enum Paragraphs {
    /// Shorter lines are more often a title, a button or an item of a menu than a line of a text.
    private static let shortest = 25
    private static let shortestEastAsian = 12

    /// `isWord` knows the words of the language of the text.
    static func join(_ text: String, isWord: (String) -> Bool) -> String {
      let lines = text.split(whereSeparator: \.isNewline).filter { $0.contains { !$0.isWhitespace } }
      if lines.contains(where: isCode) { return lines.joined(separator: "\n") }
      var parts: [String] = []
      // The line before, as it stands in the picture. `parts` has it with all that was joined to it.
      var before = ""
      for line in lines {
        let line = line.trimmingCharacters(in: .whitespaces)
        if let part = parts.last, let glue = glue(before, line, isWord) {
          let head = glue == .hyphen ? String(part.dropLast()) : part
          parts[parts.count - 1] = head + (glue == .space ? " " : "") + line
        } else {
          parts.append(line)
        }
        before = line
      }
      return parts.joined(separator: "\n")
    }

    /// Code, a command or an address: there each line stands for itself, and nobody repairs a copied command.
    private static func isCode(_ line: Substring) -> Bool {
      if line.contains(where: { "{}<>=|\\_`".contains($0) }) || line.last == ";" { return true }
      if ["://", "--", "()"].contains(where: { line.contains($0) }) { return true }
      // "example.com" and "coats.first", but not "e.g." or a sentence without its space.
      let signs = Array(line)
      return signs.indices.dropFirst(2).dropLast().contains {
        signs[$0] == "." && signs[$0 - 2...$0 - 1].allSatisfy { $0.isASCII && $0.isLetter }
          && signs[$0 + 1].isASCII && signs[$0 + 1].isLowercase
      }
    }

    private enum Glue { case space, nothing, hyphen }

    /// Nil: the lines stay apart.
    private static func glue(_ line: String, _ next: String, _ isWord: (String) -> Bool) -> Glue? {
      guard let last = line.last, let first = next.first, !isItem(next) else { return nil }
      if hasNoSpaces(last) || hasNoSpaces(first) {
        // These signs never stand at the begin of a line, so the line before goes on.
        if ",、，。．）」』】》ー々っゃゅょッャュョ".contains(first) { return .nothing }
        guard isOpen(line), isFull(line, before: next, at: shortestEastAsian) else { return nil }
        return hasNoSpaces(last) && hasNoSpaces(first) || !(last.isLetter && first.isLetter) ? .nothing : .space
      }
      guard isOpen(line) else { return nil }
      if last == "-", line.dropLast().last?.isLetter == true, first.isLowercase {
        // "long-" and "term" are a compound, "infor-" and "mation" one word. The whole word says nothing: the lists of
        // the system know "longterm".
        let head = String(line.dropLast().reversed().prefix(while: \.isLetter).reversed())
        return isWord(head) && isWord(String(next.prefix(while: \.isLetter))) ? .nothing : .hyphen
      }
      // Hangul has no capitals, and one of its signs is a syllable.
      if isHangul(first), isHangul(last) { return isFull(line, before: next, at: shortestEastAsian) ? .space : nil }
      guard isFull(line, before: next, at: shortest) else { return nil }
      if first.isLowercase || last == "," { return .space }
      // A last word that begins with a capital, as in German. A title is mostly followed by more than that.
      return next.count <= shortest && isEnded(next) ? .space : nil
    }

    private static func isOpen(_ line: String) -> Bool { !isEnded(line) && line.last != ":" && line.last != "：" }

    private static func isEnded(_ line: String) -> Bool {
      let closing = "\"'”’»)]）」』】"
      guard let last = line.last(where: { !closing.contains($0) }) else { return false }
      return ".!?。！？…؟।".contains(last)
    }

    /// The line goes to the edge of its paragraph. A title is short, and the text under it is long.
    private static func isFull(_ line: String, before next: String, at least: Int) -> Bool {
      line.count >= least && Double(line.count) >= 0.6 * Double(next.count)
    }

    /// "• Tickets", "- Tickets", "2. Tickets", "(3) Tickets", "4、Tickets"
    private static func isItem(_ line: String) -> Bool {
      guard let first = line.first else { return false }
      if "•◦▪‣●○■□·*–—-・※→".contains(first) { return true }
      let inside = line.drop { "(（".contains($0) }
      let number = inside.prefix { $0.isNumber }
      guard !number.isEmpty, number.count <= 3, let sign = inside.dropFirst(number.count).first else { return false }
      return ".)）、．".contains(sign)
    }

    /// Han, kana and the signs of these texts.
    private static func hasNoSpaces(_ character: Character) -> Bool {
      guard let value = character.unicodeScalars.first?.value else { return false }
      return switch value {
      case 0x2E80...0x30FF, 0x31F0...0x31FF, 0x3400...0x4DBF, 0x4E00...0x9FFF, 0xF900...0xFAFF, 0xFF01...0xFF9F,
        0x20000...0x3FFFF:
        true
      default: false
      }
    }

    private static func isHangul(_ character: Character) -> Bool {
      guard let value = character.unicodeScalars.first?.value else { return false }
      return (0xAC00...0xD7AF).contains(value) || (0x1100...0x11FF).contains(value) || (0x3130...0x318F).contains(value)
    }
  }
#endif
