/// Decides when the text goes to the check: after a pause, when there is something to check, and only once.
public struct CheckGate: Sendable {
  public static let pause = Duration.milliseconds(900)

  private var lastKey: ContinuousClock.Instant?
  private var checked: String?

  public init() {}

  /// The person typed or moved. The check waits again.
  public mutating func touched(at now: ContinuousClock.Instant) { lastKey = now }

  /// How long to wait before ``wants(_:in:)`` is worth asking. Zero: now.
  public func wait(at now: ContinuousClock.Instant) -> Duration {
    guard let lastKey else { return .zero }
    return max(.zero, Self.pause - lastKey.duration(to: now))
  }

  public func wants(_ text: String, in field: Field) -> Bool {
    field.isChecked && Self.isEnough(text) && Self.core(text) != checked
  }

  /// The check of `text` started.
  public mutating func started(_ text: String) { checked = Self.core(text) }

  /// All corrections are in the text that the check saw, and that is `text` now. False: the person wrote on after the
  /// check, so the text needs the next one.
  public mutating func finished(_ text: String, now: String, in field: Field) -> Bool {
    started(text)
    return !wants(now, in: field)
  }

  /// The check did not end, or the person asks again.
  public mutating func forget() { checked = nil }

  /// Three words, or six signs of Chinese or Japanese.
  public static func isEnough(_ text: String) -> Bool {
    let (words, ideographs) = WordScanner.count(text)
    return words >= 3 || ideographs >= 6
  }

  /// A space at the end is no new text.
  private static func core(_ text: String) -> String {
    String(text.drop(while: \.isWhitespace).reversed().drop(while: \.isWhitespace).reversed())
  }
}
