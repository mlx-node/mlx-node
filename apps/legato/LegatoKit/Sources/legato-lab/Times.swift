/// The times of the cases, in seconds.
struct Times {
  private var all: [Double] = []
  mutating func add(_ time: Duration) { all.append(time / .seconds(1)) }

  var words: String {
    let sorted = all.sorted()
    guard let last = sorted.last else { return "no times" }
    return "median \(Self.text(sorted[sorted.count / 2])), worst \(Self.text(last))"
  }

  static func text(_ seconds: Double) -> String { "\((seconds * 100).rounded() / 100) s" }
}
