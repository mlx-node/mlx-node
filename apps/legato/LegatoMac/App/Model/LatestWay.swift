/// The person can take another way into Legato while the text of the last one is still on its way. That text comes too
/// late then: its panel would take the keys, and the place of the newer one.
final class LatestWay {
  private var turn = 0

  /// The person takes another way.
  func begin() { turn += 1 }

  /// `show` gets what `read` brings, if no newer way began meanwhile.
  func open<Text>(_ read: () async -> Text, _ show: (Text) -> Void) async {
    begin()
    let mine = turn
    let text = await read()
    if turn == mine { show(text) }
  }
}
