import Foundation
import Testing

@testable import PortatoKit

@Suite struct RequestBodyTests {
  /// `interactionInput` in `packages/dashboard/src/chat/route-input.ts` takes each of these bodies.
  static let answers: [(InteractionAnswer, String)] = [
    (.option("allow-once"), #"{"optionId":"allow-once"}"#),
    (.deny(note: "Use pnpm"), #"{"optionId":"reject-once","note":"Use pnpm"}"#),
    (.neverAllow(exact: false), #"{"never":"short"}"#),
    (.neverAllow(exact: true), #"{"never":"exact"}"#),
    (.plan(approved: true, feedback: nil), #"{"decision":"approved"}"#),
    (.plan(approved: false, feedback: "Smaller"), #"{"decision":"rejected","feedback":"Smaller"}"#),
    (.answers([.init(picks: [0, 2]), nil]), #"{"answers":[{"picks":[0,2]},null]}"#),
    (.answers([.init(picks: [], other: "Both")]), #"{"answers":[{"picks":[],"other":"Both"}]}"#),
    (.skipQuestions, #"{"reply":"skip"}"#),
    (.discuss([.init(picks: [1])]), #"{"reply":"discuss","answers":[{"picks":[1]}]}"#),
    (.planNow([nil, .init(picks: [0])]), #"{"reply":"plan-now","answers":[null,{"picks":[0]}]}"#),
    (.web(.always), #"{"web":"always"}"#),
    (.browser(allow: true), #"{"browser":"allow"}"#),
    (.browser(allow: false), #"{"browser":"deny"}"#),
    (
      .mcpAccept([.none, .text("a@b.c"), .toggle(true), .pick(1), .picks([0, 2])]),
      #"{"mcp":"accept","values":[null,"a@b.c",true,1,[0,2]]}"#
    ),
    (.mcpDecline, #"{"mcp":"decline"}"#),
  ]

  @Test(arguments: answers.indices)
  func answerBodies(_ index: Int) throws {
    let (answer, text) = Self.answers[index]
    #expect(answer.body == (try JSON(text: text)))
  }

  /// Made by `tempFor` in `packages/dashboard/ui/src/lib/permission-text.ts`.
  @Test(arguments: [
    ("/tmp", "/private/tmp", "/Users/me/app", "/tmp"), ("/tmp", "/private/tmp", "/private/tmp", nil),
    ("/tmp", "/private/tmp", "/private", nil), ("/tmp", "/private/tmp", "/private/", nil),
    ("/tmp", "/private/tmp", "/", nil), ("/tmp", "/private/tmp", "/priv", "/tmp"),
    ("/tmp", "/private/tmp", "/private/tmp/work", "/tmp"), ("/tmp", "/private/tmp", nil, "/tmp"),
    ("/tmp", nil, "/private/tmp", "/tmp"), (nil, nil, "/Users/me/app", nil),
  ] as [(String?, String?, String?, String?)])
  func tempFolder(root: String?, top: String?, folder: String?, result: String?) {
    let json = JSON.object(["tempRoot": root.map(JSON.string) ?? .null, "tempTop": top.map(JSON.string) ?? .null])
    #expect(HostState(json).tempFolder(for: folder) == result)
  }

  @Test func paths() {
    var parts = URLComponents()
    parts.path = "/api/chat/folders"
    #expect(parts.portatoPath == "/api/chat/folders")
    parts.queryItems = [URLQueryItem(name: "path", value: "/Users/me/C++ & more/ä")]
    #expect(parts.portatoPath == "/api/chat/folders?path=/Users/me/C%2B%2B%20%26%20more/%C3%A4")
  }
}
