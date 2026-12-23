import Foundation
import Testing

@testable import PortatoKit

@Suite struct UiTravelTests {
  private func spans(_ days: [(Double?, Double?)]) -> [UiForecast.Span?] {
    UiForecast.spans(days.map { (low: $0.0, high: $0.1) })
  }

  /// The cases of the desktop's `daySpans`.
  @Test func theScaleOfAForecast() {
    #expect(
      spans([(-6, 0), (-3, 4), (2, 14)]) == [
        .init(from: 0, to: 0.3), .init(from: 0.15, to: 0.5), .init(from: 0.4, to: 1),
      ])
    #expect(
      spans([(nil, 0), (nil, 10), (5, nil), (nil, nil)]) == [
        .init(from: 0, to: 0), .init(from: 1, to: 1), .init(from: 0.5, to: 0.5), nil,
      ])
    #expect(spans([(-1, 8)]) == [.init(from: 0, to: 1)] && spans([(10, 0)]) == [.init(from: 0, to: 1)])
    #expect(spans([(nil, 8)]) == [nil] && spans([(3, 3), (3, nil)]) == [nil, nil] && spans([]).isEmpty)
  }

  @Test func theAddressOfAMapKeepsAnyNameWhole() throws {
    let find = "Café & Bar #2+, 東京 100%"
    for url in [UiMaps.google(find), UiMaps.apple(find)] {
      let parts = try #require(url.flatMap { URLComponents(url: $0, resolvingAgainstBaseURL: false) })
      #expect(parts.queryItems == [URLQueryItem(name: "q", value: find)])
      #expect(parts.percentEncodedQuery?.contains("+") == false)
    }
    #expect(UiMaps.google("a")?.absoluteString == "comgooglemaps://?q=a")
    #expect(UiMaps.apple("35.1,139.2")?.absoluteString == "https://maps.apple.com/?q=35.1%2C139.2")
  }

  @Test func aSignIsDrawnAsText() {
    #expect(UiSigns.text("京都 ↔ 大阪") == "京都 ↔\u{FE0E} 大阪")
    #expect(UiSigns.text("[a ↔](https://a.b/↔) ↔") == "[a ↔\u{FE0E}](https://a.b/↔) ↔\u{FE0E}")
    #expect(UiSigns.text("↔") == "↔\u{FE0E}" && UiSigns.text("☀☎") == "☀\u{FE0E}☎\u{FE0E}")
    let same = ["", "A → B", "晴れ、雨。", "☀️ sun", "☀\u{FE0E} sun", "1️⃣ 2#*", "👩‍❤️‍👨 ❤️‍🔥 🧑‍✈️ ✌🏽", "🏔 🥾 ⭐ © ®"]
    for text in same { #expect(UiSigns.text(text).unicodeScalars.elementsEqual(text.unicodeScalars), "\(text)") }
    #expect(UiSigns.text("🧑‍✈ ❤‍🔥").unicodeScalars.elementsEqual("🧑‍✈ ❤‍🔥".unicodeScalars))
  }

  @Test func whatIsCopiedAndSentKeepsItsSigns() {
    let node = UiNode(
      id: "0", tag: "Button",
      props: [
        "send": "A ↔ B", "find": "A ↔ B", "code": "A ↔ B", "options": ["A ↔ B"], "label": "A ↔ B",
        "cells": ["A ↔ B", 2, nil], "columns": [["label": "↔", "unit": "km"]],
      ], kids: ["0/0"], text: "A ↔ B")
    let drawn = node.drawn
    for exact in ["send", "find", "code", "options"] { #expect(drawn.props[exact] == node.props[exact]) }
    #expect(drawn.props["label"] == "A ↔\u{FE0E} B" && drawn.text == "A ↔\u{FE0E} B" && drawn.kids == ["0/0"])
    #expect(drawn.props["cells"] == ["A ↔\u{FE0E} B", 2, nil])
    #expect(drawn.props["columns"] == [["label": "↔\u{FE0E}", "unit": "km"]])
  }
}
