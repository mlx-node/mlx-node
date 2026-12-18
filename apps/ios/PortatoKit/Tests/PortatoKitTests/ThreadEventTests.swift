import CoreGraphics
import Foundation
import Testing

@testable import PortatoKit

@Suite struct ThreadEventTests {
  private func state(_ events: [[String: JSON]]) -> ThreadState {
    var state = ThreadState()
    var seq = 0
    let sync: [String: JSON] = [
      "type": "sync", "conversation": ["id": "c1", "mode": "work", "modelId": "qwen"], "entries": [], "runs": [],
      "commands": [["name": "goal", "kind": "builtin", "description": "Work on a goal", "hint": "<goal>"]],
    ]
    for var event in [sync] + events {
      event["seq"] = .number(Double(seq))
      let isApplied = state.apply(.object(event))
      #expect(isApplied)
      seq += 1
    }
    return state
  }

  @Test func liveWorkReplacesTheOldOne() {
    let state = state([
      ["type": "activity", "live": ["stoppedByYou": ["old"]]],
      ["type": "activity", "live": [
        "helpers": [["childId": "a", "turns": 2, "toolCalls": 5, "contextPct": 41.5, "at": 1000, "now": ["kind": "tool", "title": "ls"]]],
        "agents": [["childId": "a2", "run": nil, "attempts": ["a"], "stopping": true, "messages": "no-address"]],
      ]],
    ])
    #expect(state.live.helpers["a"]?.doing == .tool("ls"))
    #expect(state.live.agent("a")?.childId == "a2" && state.live.agent("a2")?.messages == .noAddress)
    #expect(state.live.stoppedByPerson.isEmpty)
  }

  @Test func commandsGoWithTheAgent() {
    #expect(state([]).commands?.map(\.name) == ["goal"])
    #expect(state([["type": "commands", "commands": nil]]).commands == nil)
  }

  @Test func historyWorkStartsAndEnds() {
    let running = state([
      ["type": "compaction", "compaction": ["phase": "running", "startedAt": 5000]],
      ["type": "recap", "recap": ["startedAt": 6000]],
    ])
    #expect(running.compacting == Date(timeIntervalSince1970: 5) && running.recapping == Date(timeIntervalSince1970: 6))
    #expect(running.historyEnd == nil)
    let ended = state([
      ["type": "compaction", "compaction": ["phase": "running", "startedAt": 5000]],
      ["type": "compaction", "compaction": nil, "end": "stopped"],
      ["type": "rewind", "n": 3, "end": ["outcome": "partial", "mode": "all", "restored": 2, "entry": 4, "failed": ["a.txt"], "failedMore": 1]],
    ])
    #expect(!ended.isCompacting && ended.historyEnd == HistoryEnd(work: .compact, outcome: "stopped", seq: 2))
    #expect(ended.rewindEnd?.number == 3 && ended.rewindEnd?.failed == ["a.txt"] && ended.rewindEnd?.mode == .all)
  }

  @Test func anAgentViewWaitsForItsList() {
    var feed = AgentFeed(childId: "a")
    feed.receive(["ops": [["op": "push", "entry": ["kind": "assistant", "ts": 2, "text": "second"]]]])
    #expect(feed.entries.isEmpty && feed.phase == .loading)
    feed.begin([TranscriptEntry(["kind": "user", "ts": 1, "text": "first"])], isLive: true)
    #expect(feed.entries.count == 2 && feed.phase == .live)
    feed.receive(["ops": [["op": "text", "index": 1, "append": "!"]]])
    #expect(feed.entries[1].body == .assistant(text: "second!"))
    feed.receive(["ops": [], "stored": [["kind": "user", "ts": 1, "text": "first"]]])
    #expect(feed.entries.count == 1 && feed.phase == .ended)
  }

  // MARK: Attachments

  @Test func textFiles() async throws {
    #expect(Attachment.numberedBytes("") == 0)
    #expect(Attachment.numberedBytes("ab\r\nc\n") == (2 + 4) + (1 + 4) + 1)
    #expect(Attachment.numberedBytes("ab\nc") == (2 + 4) + (1 + 4) + 1)
    #expect(Attachment.safeName("/a/b \"c\".txt") == "b _c_.txt" && Attachment.safeName("..") == "file")
    let read = try await Attachment.fit(Data("\u{FEFF}hello".utf8), name: "a.txt", seesImages: false)
    #expect(read == .inside(.text(name: "a.txt", text: "hello")))
    for (data, reason) in [
      (Data([0x61, 0, 0x62]), Upload.Reason.kind), (Data([0xFF, 0xFE, 0x61]), .kind),
      (Data(repeating: 0x61, count: 20_000), .long),
    ] {
      #expect(try await Attachment.fit(data, name: "a", seesImages: true) == .outside(reason))
    }
  }

  private func pdf(pages: Int) -> Data {
    let data = NSMutableData()
    var box = CGRect(x: 0, y: 0, width: 600, height: 800)
    let context = CGContext(consumer: CGDataConsumer(data: data)!, mediaBox: &box, nil)!
    for _ in 0..<pages {
      context.beginPDFPage(nil)
      context.fill(CGRect(x: 10, y: 10, width: 100, height: 100))
      context.endPDFPage()
    }
    context.closePDF()
    return data as Data
  }

  @Test func pdfPagesGoAsPictures() async throws {
    let read = try await Attachment.fit(pdf(pages: 2), name: "a.pdf", seesImages: true)
    guard case .inside(.pdf(let name, let pages)) = read else { return #expect(Bool(false), "not a PDF") }
    #expect(name == "a.pdf" && pages.count == 2 && pages.allSatisfy { $0.starts(with: [0xFF, 0xD8]) })
    #expect(Attachment.pageSize(600, 800) == CGSize(width: 886, height: 1182))
    #expect(try await Attachment.fit(pdf(pages: 20), name: "a.pdf", seesImages: true) != .outside(.long))
    #expect(try await Attachment.fit(pdf(pages: 21), name: "a.pdf", seesImages: true) == .outside(.long))
    await #expect(throws: AttachRefusal.self) {
      try await Attachment.fit(pdf(pages: 1), name: "a.pdf", seesImages: false)
    }
  }
}
