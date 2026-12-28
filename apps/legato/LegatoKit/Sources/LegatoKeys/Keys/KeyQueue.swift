/// Keys that a person pressed while the editor works. They come into the text in their order.
@MainActor public final class KeyQueue {
  private var keys: [() -> Void] = []

  public init() {}

  /// True: the key waits for ``run()``. The editor can be free some moments before that, and a new key must not
  /// overtake the older ones.
  public func holds(_ isBusy: Bool, _ key: @escaping () -> Void) -> Bool {
    guard isBusy || !keys.isEmpty else { return false }
    keys.append(key)
    return true
  }

  public func run() {
    let waiting = keys
    // A key can make the editor busy again. Then the ones after it wait once more.
    keys = []
    for key in waiting { key() }
  }

  public func clear() { keys = [] }
}
