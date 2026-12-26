import Foundation

/// The smallest change of a text. `range` is in UTF-16 units of the checked text.
public struct TextEdit: Sendable, Hashable {
  public var range: NSRange
  public var original: String
  public var replacement: String
  public init(range: NSRange, original: String, replacement: String) {
    self.range = range
    self.original = original
    self.replacement = replacement
  }
}

/// One sentence with something to fix.
public struct Correction: Sendable, Identifiable, Hashable {
  public enum Kind: String, Sendable {
    /// Grammar, spelling or punctuation, from the model.
    case mistake
    /// A clearer wording, from the model.
    case clarity
    /// A word that the spelling list of iOS does not know.
    case spelling
    /// One of the person's own ``WordList/replacements``.
    case ownWord
  }
  /// A run of the sentence before or after the change, for a view that shows both.
  public struct Piece: Sendable, Hashable {
    public enum Change: Sendable { case same, removed, added }
    public var change: Change
    public var text: String
    public init(_ change: Change, _ text: String) {
      self.change = change
      self.text = text
    }
  }

  /// The same for the same sentence and the same fix, wherever it stands and whenever it is checked.
  public var id: String
  public var kind: Kind
  /// The sentence without the space around it, in UTF-16 units of the checked text.
  public var range: NSRange
  public var original: String
  public var corrected: String
  /// Why, in one short line. It can be empty.
  public var reason: String
  public var pieces: [Piece]
  /// In the order of the text. They do not overlap.
  public var edits: [TextEdit]

  public init(
    id: String, kind: Kind, range: NSRange, original: String, corrected: String, reason: String, pieces: [Piece],
    edits: [TextEdit]
  ) {
    self.id = id
    self.kind = kind
    self.range = range
    self.original = original
    self.corrected = corrected
    self.reason = reason
    self.pieces = pieces
    self.edits = edits
  }
}

public struct CheckResult: Sendable, Equatable {
  /// The text that was checked. The ranges mean nothing in another one.
  public var text: String
  /// In the order of the text.
  public var corrections: [Correction]
  /// False while parts of the text are still on their way.
  public var isComplete: Bool

  public init(text: String, corrections: [Correction], isComplete: Bool) {
    self.text = text
    self.corrections = corrections
    self.isComplete = isComplete
  }
}
