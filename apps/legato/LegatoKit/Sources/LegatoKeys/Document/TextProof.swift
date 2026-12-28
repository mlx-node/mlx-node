/// Whether the app confirmed the text and the field that the keyboard sees. No text leaves the keyboard before that.
///
/// In a web page a tap into another field tells the keyboard nothing: the next letters seem to stand after the old
/// text, also in a field for an address. After the arrows of Safari the text is the new one, but the kind of the field
/// is still the old one. Only a step of the cursor makes the page tell both, see ``DocumentEditor/prove()``.
public struct TextProof: Sendable {
  private enum State { case confirmed, changed, elsewhere, silent }

  private var state = State.elsewhere
  private var before = ""
  private var after = ""
  /// When the text or the cursor became another one.
  private var time: ContinuousClock.Instant?
  /// An app tells a key in this time, often twice. The same text once more is no echo of it.
  private static let echo = Duration.milliseconds(400)

  public init() {}

  public var isConfirmed: Bool { state == .confirmed }

  /// A step of the cursor closes the menu of the app. After a tap one can be open, but not after a key or a paste.
  public var canStep: Bool { state == .changed }

  /// The app answered nothing to a step, see ``giveUp()``.
  public var isSilent: Bool { state == .silent }

  /// The app told this text after a step, or the keyboard came to a new field.
  public mutating func confirm(_ now: DocumentSnapshot) { set(.confirmed, now, at: .now) }

  /// The keyboard changed the text. Nobody confirms that.
  public mutating func change(_ now: DocumentSnapshot, at time: ContinuousClock.Instant = .now) {
    set(state == .silent ? .silent : .changed, now, at: time)
  }

  /// The app told a text by itself.
  public mutating func hear(_ now: DocumentSnapshot, at time: ContinuousClock.Instant = .now) {
    if state == .changed, now.before + now.selection == before, now.after == after {
      // A tap on the cursor changes nothing, and it opens the menu with Paste.
      if let last = self.time, last.duration(to: time) > Self.echo { state = .elsewhere }
      return
    }
    let isSame = now.visible == before + after
    // A paste or a cut. All text begins with an empty one.
    let isChange = now.after == after && (now.before.hasPrefix(before) || before.hasPrefix(now.before))
    set(isSame && state != .silent ? state : isChange ? .changed : .elsewhere, now, at: time)
  }

  /// The app answered nothing to a step, so more steps only disturb it.
  public mutating func giveUp() { state = .silent }

  private mutating func set(_ state: State, _ now: DocumentSnapshot, at time: ContinuousClock.Instant) {
    (self.state, self.time) = (state, time)
    (before, after) = (now.before + now.selection, now.after)
  }
}
