import Foundation
import Testing

@testable import PortatoKit

/// The words, pairs and seconds of code that moves. The first cases are the reference of both apps: a number changed
/// here changes on the desktop too.
@Suite struct UiCodeTests {
  // MARK: Words and pairs

  private struct Case {
    let a: String, b: String, words: String, pairs: [Int], bands: [[Int]], added: Int, removed: Int
  }

  private let cases = [
    Case(
      a: "const total = 1;", b: "const total = price * 2;",
      words: "0:0:const 0:6:total 0:12:= 0:14:price 0:20:* 0:22:2 0:23:;", pairs: [0, 1, 2, -1, -1, -1, -1],
      bands: [[0, 1]], added: 1, removed: 1),
    Case(
      a: "a();\nload(user);\nb();", b: "load(user);\na();\nb();",
      words: "0:0:load 0:4:( 0:5:user 0:9:) 0:10:; 1:0:a 1:1:( 1:2:) 1:3:; 2:0:b 2:1:( 2:2:) 2:3:;",
      pairs: [4, 5, 6, 7, 8, 0, 1, 2, 3, 9, 10, 11, 12], bands: [], added: 0, removed: 0),
    Case(
      a: "let 名前 = \"x\"; // 日本 test", b: "let 名前 = \"xy\";\n// 日本 test",
      words: "0:0:let 0:4:名前 0:7:= 0:9:\" 0:10:xy 0:12:\" 0:13:; 1:0:/ 1:1:/ 1:3:日本 1:6:test",
      pairs: [0, 1, 2, 3, -1, 5, 6, 7, 8, 9, 10], bands: [[0, 1]], added: 2, removed: 1),
    Case(
      a: "return <b>Save</b>;", b: "return (\n  <b on={save}>Save</b>\n);",
      words:
        "0:0:return 0:7:( 1:2:< 1:3:b 1:5:on 1:7:= 1:8:{ 1:9:save 1:13:} 1:14:> 1:15:Save 1:19:< 1:20:/ 1:21:b 1:22:> 2:0:) 2:1:;",
      pairs: [0, -1, 1, 2, -1, -1, -1, -1, -1, 3, 4, 5, 6, 7, 8, -1, -1], bands: [[0, 3]], added: 3, removed: 1),
    Case(
      a: "function f() {\n  go();\n}",
      b: "async function f() {\n  try {\n    go();\n  } catch (e) {\n    log(e);\n  }\n}",
      words:
        "0:0:async 0:6:function 0:15:f 0:16:( 0:17:) 0:19:{ 1:2:try 1:6:{ 2:4:go 2:6:( 2:7:) 2:8:; 3:2:} 3:4:catch 3:10:( 3:11:e 3:12:) 3:14:{ 4:4:log 4:7:( 4:8:e 4:9:) 4:10:; 5:2:} 6:0:}",
      pairs: [-1, 0, 1, 2, 3, 4, -1, -1, 5, 6, 7, 8, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 9],
      bands: [[0, 2], [3, 3]], added: 5, removed: 1),
  ]

  @Test func bothAppsMoveTheSameWords() {
    for one in cases {
      let words = UiCode.words(one.b), pairs = UiCode.pairs(UiCode.words(one.a), words)
      #expect(words.map { "\($0.line):\($0.start):\($0.text)" }.joined(separator: " ") == one.words)
      #expect(pairs == one.pairs, "\(one.b)")
      #expect(UiCode.bands(words, pairs).map { [$0.line, $0.count] } == one.bands, "\(one.b)")
      #expect(UiCode.counts(one.a, one.b) == UiCode.Counts(added: one.added, removed: one.removed), "\(one.b)")
    }
  }

  @Test func emptyAndVeryLongCodeHavePairsToo() {
    #expect(UiCode.words(" \n\n").isEmpty && UiCode.pairs([], []).isEmpty)
    #expect(UiCode.pairs([], UiCode.words("a")) == [-1])
    #expect(UiCode.counts("a\n\n  b", "b\n\n") == UiCode.Counts(added: 0, removed: 1))
    // Too much to compare word by word: only the equal lines move.
    let long = (0..<2100).map { "a\($0)" }.joined(separator: " ")
    let pairs = UiCode.pairs(UiCode.words("x(1)\n" + long + " a"), UiCode.words(long + " b\nx(1)"))
    #expect(Array(pairs.suffix(4)) == [0, 1, 2, 3])
  }

  // MARK: The step that shows

  @Test func thePickCountsThenTheStreamThenTheFirst() {
    let steps = ["a", "b", "c"]
    #expect(UiCode.shown(steps, picked: nil, streamed: false) == 0)
    #expect(UiCode.shown(steps, picked: nil, streamed: true) == 2)
    #expect(UiCode.shown(steps, picked: "b", streamed: true) == 1)
    #expect(UiCode.shown(steps, picked: "gone", streamed: true) == 2)
    #expect(UiCode.shown([], picked: "b", streamed: true) == nil)
  }

  @Test func aStepIsSaidInOneSentence() {
    let counts = UiCode.Counts(added: 2, removed: 1)
    #expect(
      UiCode.spoken(step: 1, of: 4, title: "Track the pending state", counts: counts)
        == "Step 2 of 4: Track the pending state. 2 lines added, 1 removed.")
    #expect(UiCode.spoken(step: 0, of: 2, title: "Why?", counts: nil) == "Step 1 of 2: Why?")
    #expect(UiCode.spoken(step: 0, of: 2, title: "", counts: nil) == "Step 1 of 2.")
    #expect(UiCode.spoken(UiCode.Counts(added: 1, removed: 0)) == "1 line added, 0 removed")
  }

  // MARK: Seconds

  private let timing = UiCodeTiming(
    glide: 0.6, leave: 0.18, lift: 0.28, typing: 0.24, character: 0.012, shortest: 0.16, longest: 0.9, band: 0.16,
    caret: 0.2, back: 1.6)

  /// Every character is as wide as half the font. Keywords have a color of their own.
  private func sheet(_ place: Int, _ code: String, after: String? = nil, paint: Int = 0, widest: Double = 20)
    -> UiCodeSheet
  {
    let words = UiCode.words(code)
    return UiCodeSheet(
      step: "s\(place)", place: place, code: code, text: AttributedString(code), words: words,
      starts: words.map { Double($0.start) / 2 }, paints: words.map { $0.text == "let" ? paint : 0 },
      lines: code.split(separator: "\n", omittingEmptySubsequences: false).count,
      bands: after.map { UiCode.bands(words, UiCode.pairs(UiCode.words($0), words)) } ?? [],
      extent: .init(widest: widest, digits: 1))
  }

  private func move(_ a: UiCodeSheet, _ b: UiCodeSheet) -> UiCodeMove {
    UiCodeMove(a.rest, a, b, lines: Double(a.lines), resizes: false, hasBands: !a.bands.isEmpty, timing)
  }

  @Test func newWordsAreTypedInReadingOrder() {
    let move = move(sheet(0, "a();"), sheet(1, "a();\nlog(e);", after: "a();"))
    // 7 characters take less than the shortest time.
    #expect(move.glides == 0.6 && move.typeStart == 0.24 && isNear(move.typeEnd, 0.4) && isNear(move.length, 0.6))
    #expect(move.bandStarts == [0.24])
    #expect(move.pose(new: 4, move.moment(0.24)).typed == 0 && move.caret(move.moment(0.24)) == nil)
    let half = move.moment(0.24 + 0.16 * 1.5 / 7)
    #expect(isNear(move.pose(new: 4, half).typed, 0.5) && move.pose(new: 5, half).typed == 0)
    #expect(move.caret(half)?.word == 4 && move.caret(move.moment(0.39))?.word == 8)
    #expect(move.caret(move.moment(0.5)).map { ($0.opacity * 100).rounded() } == 50)
    #expect(isNear(move.band(new: 0, move.moment(0.32)), 0.5))
  }

  @Test func aLongTextIsTypedInAtMostTheLongestTime() {
    let long = "a\n" + String(repeating: "x", count: 200)
    let move = move(sheet(0, "a"), sheet(1, long))
    #expect(isNear(move.typeEnd, 1.14) && isNear(move.length, 1.34))
  }

  @Test func nothingWaitsWhenNothingMoves() {
    let add = move(sheet(0, "a"), sheet(1, "a bcd"))
    #expect(add.glides == 0 && add.typeStart == 0 && add.typeEnd == 0.16)
    let gone = move(sheet(0, "a bcd"), sheet(1, "a"))
    #expect(gone.glides == 0 && gone.length == 0.18)
    let swap = move(sheet(0, "a bcd"), sheet(1, "a efg"))
    #expect(swap.glides == 0 && swap.typeStart == 0.24)
    #expect(move(sheet(0, "a"), sheet(1, "a")).length == 0)
  }

  @Test func aWordChangesItsColorWithoutAGap() {
    let move = move(sheet(0, "let a", paint: 1), sheet(1, "let a", paint: 2))
    #expect(move.glides == 0 && move.length == 0.6)
    let (start, middle, end) = (move.moment(0), move.moment(0.3), move.moment(0.6))
    #expect(move.paint(new: 0, start) == (0, 1) && move.paint(new: 0, end) == (1, 0))
    #expect(move.paint(new: 0, middle).new > 0.999 && move.paint(new: 0, middle).old > 0.999)
    #expect(move.paint(new: 1, start) == (1, 0))
  }

  // MARK: The track

  /// What is drawn, by its text: words that are not there count as gone.
  private func looks(_ track: UiCodeTrack, _ now: Double) -> [String: UiCodePose] {
    var looks: [String: UiCodePose] = [:]
    for layer in track.scene(at: now).layers {
      let poses = layer.words ?? layer.sheet.rest.map(Optional.some)
      for (word, pose) in zip(layer.sheet.words, poses) { if let pose, pose.opacity > 0 { looks[word.text] = pose } }
    }
    return looks
  }

  private func isNear(_ a: Double, _ b: Double) -> Bool { abs(a - b) < 1e-6 }

  private func isNear(_ a: [String: UiCodePose], _ b: [String: UiCodePose]) -> Bool {
    a.keys == b.keys
      && a.allSatisfy { key, one in
        guard let two = b[key] else { return false }
        return isNear(one.x, two.x) && isNear(one.y, two.y) && isNear(one.opacity, two.opacity)
          && isNear(one.typed, two.typed)
      }
  }

  private var three: [UiCodeSheet] {
    [sheet(0, "one\ntwo"), sheet(1, "zero\none\n  two", after: "one\ntwo"), sheet(2, "two\nthree\none")]
  }

  @Test func aMoveStartsAndEndsOnTheText() {
    let steps = three
    var track = UiCodeTrack(steps[0], timing: timing)
    let rest = looks(track, 0)
    track.go(to: steps[1], at: 10)
    #expect(isNear(looks(track, 10), rest) && track.scene(at: 10).lines == 2 && !track.isStill)
    let end = looks(track, 12)
    track.settle(at: 12)
    #expect(track.isAtRest && track.isStill && track.target.step == "s1" && isNear(looks(track, 12), end))
    #expect(track.scene(at: 12).layers.map(\.words?.count) == [nil] && track.scene(at: 12).lines == 3)
    #expect(track.scene(at: 12).bands.map(\.opacity) == [1])
  }

  @Test func anotherStepStartsWhereTheWordsAre() {
    let steps = three
    for t in [0.05, 0.2, 0.3, 0.45, 0.59] {
      var track = UiCodeTrack(steps[0], timing: timing)
      track.go(to: steps[1], at: 0)
      let before = looks(track, t), lines = track.scene(at: t).lines
      track.go(to: steps[2], at: t)
      #expect(isNear(looks(track, t), before) && isNear(track.scene(at: t).lines, lines), "\(t)")
      // Back to the step that this move began at: it did not start at rest, so it is a new move.
      let later = looks(track, t + 0.1)
      track.go(to: steps[1], at: t + 0.1)
      #expect(isNear(looks(track, t + 0.1), later), "\(t)")
      track.settle(at: t + 3)
      #expect(track.isAtRest && track.isStill && track.target.step == "s1")
      #expect(isNear(looks(track, t + 3), looks(UiCodeTrack(steps[1], timing: timing), 0)))
    }
  }

  @Test func straightBackIsTheSameMoveBackwards() {
    let steps = three
    var track = UiCodeTrack(steps[0], timing: timing)
    track.go(to: steps[1], at: 0)
    let early = looks(track, 0.1), now = looks(track, 0.26)
    track.go(to: steps[0], at: 0.26)
    #expect(isNear(looks(track, 0.26), now) && track.target.step == "s0")
    #expect(isNear(looks(track, 0.36), early))
    // And forward again.
    track.go(to: steps[1], at: 0.36)
    #expect(track.target.step == "s1" && isNear(looks(track, 0.52), now))
    track.go(to: steps[0], at: 0.52)
    track.settle(at: 0.9)
    #expect(track.isAtRest && track.target.step == "s0")
  }

  @Test func aStepThatGrowsDoesNotMove() {
    var track = UiCodeTrack(sheet(0, "one"), timing: timing)
    track.go(to: sheet(0, "one two"), at: 0)
    #expect(track.isAtRest && track.target.code == "one two")
    track.go(to: sheet(1, "two"), at: 1, animated: false)
    #expect(track.isAtRest && track.target.step == "s1")
    // A wider step came: the same code in a smaller font.
    track.go(to: sheet(1, "two", widest: 40), at: 2)
    #expect(!track.isAtRest && track.scene(at: 2).extents.map(\.share) == [1, 0])
    #expect(track.scene(at: 2.6).extents.map(\.share) == [0, 1])
  }

  // MARK: Finger

  private func drag(_ track: inout UiCodeTrack, _ way: Double, _ now: Double) -> Double {
    let steps = three
    return track.drag(to: way, at: now) { steps.indices.contains($0) ? steps[$0] : nil }
  }

  @Test func theCodeFollowsTheFinger() {
    var track = UiCodeTrack(three[0], timing: timing)
    #expect(drag(&track, 0, 0) == 0 && drag(&track, -0.2, 0) == -0.2 && track.isAtRest)
    #expect(drag(&track, 0.5, 1) == 0 && track.isStill && !track.isAtRest && track.target.step == "s0")
    #expect(isNear(looks(track, 1), looks(track, 9)))
    #expect(drag(&track, 0.3, 2) == 0)
    // Not far enough: it goes back, also with a flick to the other side.
    var back = track
    #expect(back.release(flick: -1, at: 2) == "s0")
    back.settle(at: 4)
    #expect(back.isAtRest && back.target.step == "s0")
    #expect(track.release(flick: 1, at: 2) == "s1" && track.target.step == "s1")
    // A finger takes a move on its way, and can bring it back.
    let now = looks(track, 2.1)
    #expect(drag(&track, 0.1, 2.1) == 0 && isNear(looks(track, 2.1), now))
    // Past its start there is no step: the finger pulls.
    #expect(drag(&track, -0.8, 2.2) < 0 && track.isAtRest)
    #expect(track.release(flick: 0, at: 2.3) == nil && track.target.step == "s0")
  }

  @Test func aFingerPastAThirdMovesOn() {
    var track = UiCodeTrack(three[1], timing: timing)
    _ = drag(&track, 0, 0)
    _ = drag(&track, -0.4, 0)
    #expect(track.release(flick: 0, at: 0) == "s0")
    track.settle(at: 2)
    #expect(track.isAtRest && track.target.step == "s0")
  }

  @Test func aFingerOnATakenOverMoveEndsAtAStep() {
    let steps = three
    var track = UiCodeTrack(steps[0], timing: timing)
    track.go(to: steps[1], at: 0)
    track.go(to: steps[2], at: 0.2)
    _ = drag(&track, 0, 0.25)
    _ = drag(&track, -2, 0.3)
    let now = looks(track, 0.3)
    #expect(track.release(flick: 0, at: 0.3) == "s1" && isNear(looks(track, 0.3), now))
    track.settle(at: 3)
    #expect(track.isAtRest && isNear(looks(track, 3), looks(UiCodeTrack(steps[1], timing: timing), 0)))
  }
}
