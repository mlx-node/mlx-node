/// Whether what the last keys did still stands before the cursor. A web page tells nothing of a tap into another field,
/// and no app tells the keyboard of a key. But that tap needs a pause between two keys.
public struct KeyTrail: Sendable {
  /// Shorter than any tap into a field and back to the keys, and longer than the gap between two quick letters.
  public static let pause = Duration.milliseconds(600)

  private var last: ContinuousClock.Instant?
  /// After a pause no key may change older text before the app told its text, see ``DocumentEditor/prove()``.
  public private(set) var isCold = false

  public init() {}

  public mutating func key(at now: ContinuousClock.Instant) {
    if let last, last.duration(to: now) >= Self.pause { isCold = true }
    last = now
  }

  /// The app told its text, or a new word began and nothing older is left to change.
  public mutating func warm(at now: ContinuousClock.Instant) { (last, isCold) = (now, false) }
}
