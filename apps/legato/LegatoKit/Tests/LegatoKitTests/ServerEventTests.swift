import Foundation
import Testing

@testable import LegatoKit

struct ServerEventTests {
  @Test(arguments: [1, 2, 3, 5, 1000], ["\n", "\r\n", "\r"])
  func readsPiecesOfEachSize(_ size: Int, _ line: String) {
    let text = ["\u{FEFF}: hello", "event: one", "data: {\"a\":", "data:\"é 你\"}", "id: 7", "", "", "data: [DONE]", "", ""]
      .joined(separator: line)
    let bytes = Data(text.utf8)
    var parser = ServerEventParser()
    var events: [ServerEvent] = []
    for start in stride(from: 0, to: bytes.count, by: size) {
      events += parser.feed(bytes[start..<min(start + size, bytes.count)])
    }
    #expect(events == [ServerEvent(name: "one", data: "{\"a\":\n\"é 你\"}"), ServerEvent(name: "", data: "[DONE]")])
  }

  @Test func anEventWithoutItsBlankLineIsNotWhole() {
    var parser = ServerEventParser()
    #expect(parser.feed(Data("data: half\n".utf8)).isEmpty)
  }
}
