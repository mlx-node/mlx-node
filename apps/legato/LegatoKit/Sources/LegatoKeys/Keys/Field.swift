/// What the text field of the app takes. The keyboard learns it from the traits of the field.
public struct Field: Sendable, Hashable {
  public enum Kind: Sendable, Hashable {
    case text
    case email, url, social, search
    /// These get a number pad.
    case number, decimal, phone
  }
  /// The words or the sign on the return key.
  public enum Return: Sendable, Hashable { case enter, go, search, send, next, done, join, route, `continue`, call }

  public var kind: Kind
  public var returnKey: Return
  /// The letters come second, as for a street number.
  public var startsWithNumbers: Bool
  /// The field holds a name, a code, an address or a secret, and no writing.
  public var isPrivate: Bool
  /// The app does not want changed words, as in a field for code.
  public var refusesCorrection: Bool
  /// The app does not want marked words.
  public var refusesSpelling: Bool

  public init(
    kind: Kind = .text, returnKey: Return = .enter, startsWithNumbers: Bool = false, isPrivate: Bool = false,
    refusesCorrection: Bool = false, refusesSpelling: Bool = false
  ) {
    self.kind = kind
    self.returnKey = returnKey
    self.startsWithNumbers = startsWithNumbers
    self.isPrivate = isPrivate
    self.refusesCorrection = refusesCorrection
    self.refusesSpelling = refusesSpelling
  }

  public var isPad: Bool { kind == .number || kind == .decimal || kind == .phone }

  /// A person writes sentences here, so the assistant may read them.
  public var isWriting: Bool {
    guard !isPrivate, returnKey != .search, returnKey != .route else { return false }
    return kind == .text || kind == .social
  }
  /// The check starts without a tap.
  public var isChecked: Bool { isWriting && !refusesSpelling }
  public var corrects: Bool { isWriting && !refusesCorrection }

  /// The content types (`UITextContentType`) of a field with sentences. A type that is not here is a name, an
  /// address, a code or a card, and it is private.
  public static func isPrivate(contentType: String?) -> Bool {
    guard let contentType, !contentType.isEmpty else { return false }
    return true
  }
}
