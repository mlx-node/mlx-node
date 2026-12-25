import LegatoKeys
import Testing

struct KeyTrailTests {
  private let start = ContinuousClock.now

  /// The gaps between the keys, in milliseconds.
  @Test(arguments: [([Int](), false), ([120, 300, 590], false), ([700], true), ([700, 120, 120], true)])
  func isColdAfterAPause(_ gaps: [Int], _ isCold: Bool) {
    var trail = KeyTrail()
    var time = start
    trail.key(at: time)
    for gap in gaps {
      time += .milliseconds(gap)
      trail.key(at: time)
    }
    #expect(trail.isCold == isCold)
  }

  @Test func isWarmAgainAfterTheAppToldItsText() {
    var trail = KeyTrail()
    trail.key(at: start)
    trail.key(at: start + .seconds(1))
    trail.warm(at: start + .seconds(2))
    #expect(!trail.isCold)
    // The key that waited for the text comes right after it.
    trail.key(at: start + .seconds(2) + .milliseconds(5))
    #expect(!trail.isCold)
    trail.key(at: start + .seconds(3))
    #expect(trail.isCold)
  }
}
