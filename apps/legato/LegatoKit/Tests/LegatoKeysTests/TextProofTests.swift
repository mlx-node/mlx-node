import Foundation
import Testing

@testable import LegatoKeys

struct TextProofTests {
  private let id = UUID()

  private func text(_ before: String, _ after: String = "", selection: String = "") -> DocumentSnapshot {
    DocumentSnapshot(id: id, before: before, selection: selection, after: after)
  }

  @Test func aKeyNeedsANewProof() {
    var proof = TextProof()
    #expect(!proof.isConfirmed)
    proof.confirm(text("He go"))
    #expect(proof.isConfirmed)
    proof.change(text("He goe"))
    #expect(!proof.isConfirmed)
    #expect(proof.canStep)
  }

  @Test(arguments: [
    // The cursor moved in the text that is known, or a part of it is selected.
    ("He go", " home", "He", "", " go home", true, false),
    ("He go", " home", "", "He", " go home", true, false),
    // A paste, also into an empty field, and a cut.
    ("He go", " home", "He go to my", "", " home", false, true),
    ("", "", "my address", "", "", false, true),
    ("He go home", "", "He", "", "", false, true),
    // Another sentence, or another field.
    ("He go", " home", "She have", "", " a dog", false, false),
    ("He go home", "", "my address", "", "", false, false),
  ])
  func whatTheAppTells(
    _ before: String, _ after: String, _ newBefore: String, _ selection: String, _ newAfter: String,
    _ isConfirmed: Bool, _ canStep: Bool
  ) {
    var proof = TextProof()
    proof.confirm(text(before, after))
    proof.hear(text(newBefore, newAfter, selection: selection))
    #expect(proof.isConfirmed == isConfirmed)
    #expect(proof.canStep == canStep)
  }

  @Test func whatTheAppTellsIsNoProofForAKey() {
    var proof = TextProof()
    proof.confirm(text("He go"))
    proof.change(text("He goe"))
    proof.hear(text("He goe"))
    #expect(!proof.isConfirmed)
    #expect(proof.canStep)
  }

  /// `later`: ms after the last key. An app can tell a key twice, but a tap on the cursor opens a menu.
  @Test(arguments: [(30, "He goe", true), (390, "He goe", true), (500, "He goe", false), (500, "He goe to", true)])
  func theSameTextOnceMoreIsATap(_ later: Int, _ told: String, _ canStep: Bool) {
    var proof = TextProof()
    let key = ContinuousClock.now
    proof.change(text("He goe"), at: key)
    let tap = key + .milliseconds(later)
    proof.hear(text(told), at: tap)
    proof.hear(text(told), at: tap + .milliseconds(5))
    #expect(proof.canStep == canStep)
    proof.change(text(told + "s"), at: tap + .seconds(1))
    #expect(proof.canStep)
  }

  @Test func anAppThatTellsNothingIsLeftAlone() {
    var proof = TextProof()
    proof.change(text("He goe"))
    proof.giveUp()
    proof.change(text("He goes"))
    #expect(!proof.canStep)
    // It tells something after all.
    proof.hear(text("He goes"))
    #expect(proof.canStep)
  }

  // MARK: The place of the cursor

  /// What iOS shows after a step is not always as long as what the keyboard had.
  @Test(arguments: [
    ("See yuo", "See yuo"), ("See you ", "See you\u{A0}"), ("It is late. See yuo", "See yuo"),
    ("See yuo", "It is late. See yuo"), ("Hello\nyuo", "Hello\n\nyuo"), ("Hello\nyuo", "yuo"), ("Hello\n", ""),
    ("As I said to him in the car on the way yuo", "to him in the car on the way yuo"),
  ]) func theSameLineIsTheSamePlace(_ old: String, _ new: String) {
    #expect(text(new).isAtPlace(of: text(old)))
  }

  @Test(arguments: [
    ("See yuo", "yuo"), ("yuo", "The label says yuo"), ("See yuo", "The label says yuo"), ("See you ", "Hello "),
    ("See you ", ""), ("", "Hello"), ("See yuo", "See yuo now"),
  ]) func anotherLineIsAnotherPlace(_ old: String, _ new: String) {
    #expect(!text(new).isAtPlace(of: text(old)))
  }
}
