import Foundation

/// The text field of another app, as `UITextDocumentProxy` shows it. A test has a field of its own.
@MainActor public protocol TextDocument: AnyObject {
  var id: UUID { get }
  /// iOS gives only the sentence around the cursor. Safari: see ``SafariWindow``.
  var before: String? { get }
  var selected: String? { get }
  var after: String? { get }
  /// Some apps count UTF-16 units and some count characters.
  func moveCursor(by offset: Int)
  func insert(_ text: String)
  func deleteBackward()
  /// How often the app told what its text is. After a change the proxy shows its own guess until the app does.
  var states: Int { get }
}

/// What the keyboard sees of a text at one moment.
public struct DocumentSnapshot: Sendable, Hashable {
  public var id: UUID
  public var before: String
  public var selection: String
  public var after: String

  public init(id: UUID, before: String, selection: String = "", after: String = "") {
    self.id = id
    self.before = before
    self.selection = selection
    self.after = after
  }

  /// The selection, or all that is visible.
  public var text: String { selection.isEmpty ? before + after : selection }
  public var hasSelection: Bool { !selection.isEmpty }
  public var visible: String { before + selection + after }

  /// The cursor did not go to another field, as far as its line tells. A web page has spaces and line breaks of its own.
  /// An app can show more or less of the same text, but then the shorter one begins with a sentence or has ten words,
  /// see ``SafariWindow``.
  public func isAtPlace(of old: DocumentSnapshot) -> Bool {
    let lines = [before, old.before].map { text in
      String(text.reversed().prefix { !$0.isNewline }.prefix(40).reversed().map { $0.isWhitespace ? " " : $0 })
    }.sorted { $0.count < $1.count }
    let (short, long) = (lines[0], lines[1])
    guard short.count < long.count else { return short == long }
    return !short.isEmpty && long.hasSuffix(short)
      && (short.count >= 20 || Sentences.canBegin(after: long.dropLast(short.count) + " "))
  }

  /// Of a long selection iOS shows only the first and the last sentence, with two spaces between them. They can be
  /// short, so the length says nothing: 102 units came as "Hi Ana.  See you." One of them can be an empty line, so the
  /// two spaces can stand at the start, or before a line break. Only the indent of a later line looks another way.
  public var isCut: Bool {
    var spaces: Int? = 0
    for sign in selection {
      if let spaces, spaces > 1 { return true }
      spaces = sign == " " ? spaces.map { $0 + 1 } : sign.isNewline ? nil : 0
    }
    return false
  }

  /// `part` stands in the visible text, and the person did not write on in its last word.
  public func has(_ part: String) -> Bool {
    let text = visible
    let endsInWord = part.last.map { $0.isLetter || $0.isNumber } ?? false
    return text.ranges(of: part).contains { range in
      guard endsInWord, range.upperBound < text.endIndex else { return true }
      let next = text[range.upperBound]
      return !next.isLetter && !next.isNumber
    }
  }
}

/// One change of a text. `range` is in UTF-16 units of the text that the change was made for.
public struct DocumentEdit: Sendable, Hashable {
  public var range: Range<Int>
  public var original: String
  public var replacement: String
  public init(range: Range<Int>, original: String, replacement: String) {
    self.range = range
    self.original = original
    self.replacement = replacement
  }

  /// Only a capital for the first letter of the text. When the text is a part and starts in the middle of a sentence,
  /// that is no mistake. "i" is one.
  public func isCapitalAtStart(of text: String) -> Bool {
    guard range.lowerBound == 0, let old = original.first, let new = replacement.first else { return false }
    return old.isLowercase && new.isUppercase && original.lowercased() == replacement.lowercased()
      && text.prefix(while: \.isLetter) != "i"
  }
}

extension [DocumentEdit] {
  /// The text with the edits in it, or nil when an edit does not fit.
  public func applied(to text: String) -> String? {
    var units = Array<UInt16>(text.utf16)
    for edit in sorted(by: { $0.range.lowerBound > $1.range.lowerBound }) {
      guard edit.range.upperBound <= units.count, units[edit.range].elementsEqual(edit.original.utf16) else {
        return nil
      }
      units.replaceSubrange(edit.range, with: edit.replacement.utf16)
    }
    return String(decoding: units, as: UTF16.self)
  }

  /// Where a range of the old text is after the edits. Nil: an edit changed a part of it.
  public func moved(_ range: Range<Int>) -> Range<Int>? {
    var shift = 0
    for edit in self {
      let isBefore = edit.range.upperBound <= range.lowerBound && edit.range != range
      if isBefore {
        shift += edit.replacement.utf16.count - edit.range.count
      } else if edit.range.lowerBound < range.upperBound {
        return nil
      }
    }
    return range.lowerBound + shift..<range.upperBound + shift
  }
}

public enum DocumentError: Error, Sendable, Equatable {
  /// The text is not the one that the change was made for, or it is there more than once.
  case changed
  /// The app did not take the change.
  case refused
  /// The app did not take the change, and the old text is back.
  case putBack
}
