/// The sentences of one request: those to check, and a few around them so that the model sees what they belong to.
struct CheckWindow: Equatable {
  /// Places in the list of sentences, in order.
  var places: [Int]
  /// The numbers to check, from 1, in ``places``.
  var asked: [Int]

  static let maxSentences = 40
  static let maxCharacters = 4000
  private static let before = 2
  private static let after = 1

  /// `lengths` has the length of each sentence.
  static func windows(for missing: [Int], lengths: [Int]) -> [CheckWindow] {
    var windows: [CheckWindow] = []
    var asked: [Int] = []
    var size = 0
    func close() {
      guard let first = asked.first else { return }
      var places: [Int] = []
      for place in asked {
        for near in max(0, place - before)...min(lengths.count - 1, place + after)
        where near > (places.last ?? -1) && (asked.contains(near) || lengths[near] <= maxCharacters / 4) {
          places.append(near)
        }
      }
      assert(places.contains(first))
      windows.append(
        CheckWindow(places: places, asked: places.indices.filter { asked.contains(places[$0]) }.map { $0 + 1 }))
      asked = []
      size = 0
    }
    for place in missing {
      if !asked.isEmpty, asked.count >= maxSentences || size + lengths[place] > maxCharacters { close() }
      asked.append(place)
      size += lengths[place]
    }
    close()
    return windows
  }
}
