import Testing

@testable import LegatoKeys

@MainActor struct KeyQueueTests {
  @Test func aNewKeyDoesNotOvertakeTheOnesThatWait() {
    let queue = KeyQueue()
    var text = ""
    func type(_ key: String, isBusy: Bool = false) {
      if queue.holds(isBusy, { type(key) }) { return }
      text += key
    }
    type("a")
    type("b", isBusy: true)
    // The editor is free, but "b" is not in the text yet.
    type("c")
    #expect(text == "a")
    queue.run()
    type("d")
    #expect(text == "abcd")
  }

  @Test func aKeyThatMakesTheEditorBusyHoldsTheNextOnes() {
    let queue = KeyQueue()
    var (text, isBusy) = ("", true)
    func type(_ key: String) {
      if queue.holds(isBusy, { type(key) }) { return }
      text += key
      isBusy = key == "1"
    }
    for key in ["1", "2", "3"] { type(key) }
    isBusy = false
    queue.run()
    #expect(text == "1")
    isBusy = false
    queue.run()
    #expect(text == "123")
    isBusy = true
    type("4")
    queue.clear()
    queue.run()
    #expect(text == "123")
  }
}
