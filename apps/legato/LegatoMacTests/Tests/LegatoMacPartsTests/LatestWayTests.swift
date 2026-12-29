import Testing

@testable import LegatoMacParts

struct LatestWayTests {
  /// A text that comes when the test says so.
  private final class Text {
    private var waiting: CheckedContinuation<String, Never>?
    var isAsked: Bool { waiting != nil }
    func read() async -> String { await withCheckedContinuation { waiting = $0 } }
    func come(_ text: String) {
      waiting?.resume(returning: text)
      waiting = nil
    }
  }

  @Test func aTextOfAnOlderSelectionOpensNothing() async {
    let (way, old, new) = (LatestWay(), Text(), Text())
    var opened: [String] = []
    let first = Task { await way.open(old.read) { opened.append($0) } }
    while !old.isAsked { await Task.yield() }
    let second = Task { await way.open(new.read) { opened.append($0) } }
    while !new.isAsked { await Task.yield() }
    old.come("old")
    await first.value
    #expect(opened.isEmpty)
    new.come("new")
    await second.value
    #expect(opened == ["new"])
  }

  @Test func aNewerPillAlsoEndsTheWait() async {
    let (way, text) = (LatestWay(), Text())
    var opened: [String] = []
    let first = Task { await way.open(text.read) { opened.append($0) } }
    while !text.isAsked { await Task.yield() }
    way.begin()
    text.come("old")
    await first.value
    #expect(opened.isEmpty)
  }

  @Test func theLastWayOpens() async {
    let way = LatestWay()
    var opened: [String] = []
    way.begin()
    await way.open({ "text" }) { opened.append($0) }
    #expect(opened == ["text"])
  }
}
