import Foundation
import Testing

@testable import LegatoKit

struct GuardTests {
  private func corrected(
    _ text: String, _ answer: String, keep: [String] = [], own: Bool = false, kind: Correction.Kind = .mistake
  ) -> String? {
    guard let sentence = Sentence.split(text).last else { return nil }
    return Guards(keep: keep, hasOwnRules: own).corrected(sentence, answer, kind: kind)
  }

  @Test func aCorrectionPasses() { #expect(corrected("He go home.", "He goes home.") == "He goes home.") }

  @Test func theSameSentenceIsNoCorrection() { #expect(corrected("He goes home.", " He goes home. ") == nil) }

  @Test func anUnfinishedSentenceStaysOpen() {
    #expect(corrected("I was wondering if", "I was wondering if.") == nil)
    #expect(corrected("I recieved it but the", "I received it but the.") == "I received it but the")
  }

  @Test func aNumberDoesNotChange() {
    #expect(corrected("We need 3 rooms at 14:30.", "We need three rooms at 14:30.") == nil)
    #expect(corrected("It cost 1,200 euro.", "It costs 1,300 euros.") == nil)
  }

  @Test func anOwnRuleCanTurnADigitIntoAWord() {
    #expect(corrected("We need 3 rooms.", "We need three rooms.", own: true) == "We need three rooms.")
    #expect(corrected("We need 3 rooms.", "We need 4 rooms.", own: true) == nil)
  }

  @Test(arguments: [
    ("Look at https://example.com/setup, it work.", "Look at the page, it works.",
      "Look at https://example.com/setup, it works."),
    ("Look at docs/instalation.md, the step dont work.", "Look at docs/installation.md, the step doesn't work.",
      "Look at docs/instalation.md, the step doesn't work."),
    ("Run `npm instal` first, then the page load fine.", "Run `npm install` first, then the page loads fine.",
      "Run `npm instal` first, then the page loads fine."),
    ("My email is ana.recieve@example.com, please writes me.", "My email is ana.receive@example.com, please write me.",
      "My email is ana.recieve@example.com, please write me."),
  ])
  func aLinkStaysAndTheRestIsFixed(_ text: String, _ answer: String, _ wanted: String) {
    #expect(corrected(text, answer) == wanted)
  }

  /// No closing sign, so a word at the end can be one that the model made up, or one that it moved there.
  @Test(arguments: [
    ("can you tell me where is the bathroom", "can you tell me where the bathroom is",
      "can you tell me where the bathroom is"),
    ("I dont know what time is it", "I don't know what time it is", "I don't know what time it is"),
    ("Ich habe gesehen ihn gestern", "Ich habe ihn gestern gesehen", "Ich habe ihn gestern gesehen"),
    ("I explained him the problem", "I explained the problem to him", "I explained the problem to him"),
    ("とても楽しいでした", "とても楽しかったです", "とても楽しかったです"),
    ("Tomorrow go we to school", "We go to school tomorrow", "We go to school tomorrow"),
    ("I went to the the store and", "I went to the store and then", "I went to the store and"),
    ("I recieved it but the", "I received it but the package was late", "I received it but the"),
    ("I was wondering if", "I was wondering if you can help me", nil),
    ("Ich weiß nicht wo er hat gewesen", "Ich weiß nicht, wo er gewesen ist", nil),
  ])
  func aMovedWordIsNotLost(_ text: String, _ answer: String, _ wanted: String?) {
    #expect(corrected(text, answer) == wanted)
  }

  @Test(arguments: [
    ("donde esta la fiesta", "¿Dónde está la fiesta?", "Dónde está la fiesta"),
    ("hola ana, donde esta la fiesta", "Hola Ana, ¿dónde está la fiesta?", "Hola Ana, dónde está la fiesta"),
    ("que bonito dia", "¡Qué bonito día!", "Qué bonito día"),
    ("¿donde esta la fiesta", "¿Dónde está la fiesta?", "¿Dónde está la fiesta"),
    ("¿donde esta la fiesta?", "¿Dónde está la fiesta?", "¿Dónde está la fiesta?"),
  ])
  func aSpanishSignComesInPairs(_ text: String, _ answer: String, _ wanted: String) {
    #expect(corrected(text, answer) == wanted)
  }

  @Test(arguments: [
    ("“Their is no time”, he said.", "\"There is no time\", he said.", "“There is no time”, he said."),
    ("He said “lets go too the park”.", "He said \"let's go to the park\".", "He said “let's go to the park”."),
    ("I read the book “Harry Poter” yesterday.", "I read the book \"Harry Potter\" yesterday.",
      "I read the book “Harry Potter” yesterday."),
    ("Er sagt „ich komme morgen“ und geht nach hause.", "Er sagt \"Ich komme morgen\" und geht nach Hause.",
      "Er sagt „Ich komme morgen“ und geht nach Hause."),
    ("wait – i forgot it.", "wait - I forgot it.", "wait – I forgot it."),
    ("wait… i forgot it.", "wait... I forgot it.", "wait… I forgot it."),
    ("wait... i forgot it.", "wait… I forgot it.", "wait... I forgot it."),
  ])
  func aSignNextToAFixStays(_ text: String, _ answer: String, _ wanted: String) {
    #expect(corrected(text, answer) == wanted)
  }

  /// The recognizer takes a short sentence with typos for another language.
  @Test(arguments: [
    ("Im hapy", "I'm happy", true), ("Pelase send teh file", "Please send the file", true),
    ("I can't wiat", "I can't wait", true), ("Der Winter ist kalt.", "The winter is cold.", false),
    ("De appel is rood.", "The apple is red.", false), ("Das ist gut.", "That is good.", false),
    ("La situación es difícil.", "La situazione è difficile.", false),
  ])
  func aTypoIsNoTranslation(_ text: String, _ answer: String, _ isFixed: Bool) {
    #expect(corrected(text, answer) == (isFixed ? answer : nil))
  }

  @Test func aWordOfThePersonStays() {
    #expect(corrected("Ask Flowt, they answers fast.", "Ask Flow, they answer fast.", keep: ["Flowt"])
      == "Ask Flowt, they answer fast.")
  }

  /// Letters of the Latin script that no keyboard for English has.
  @Test(arguments: [("Sabah gorusek.", "Sabah görüşək."), ("Men seni sevirem.", "Mən səni sevirəm.")])
  func aLetterOfTheSameScriptComesIn(_ text: String, _ answer: String) { #expect(corrected(text, answer) == answer) }

  @Test func aTranslationIsNoCorrection() {
    #expect(corrected("明天的 meeting 改到三点。", "Tomorrow's meeting moved to three.") == nil)
    #expect(corrected("明天的 meeting 改到三点。", "明天的会议改到三点。") == nil)
    #expect(
      corrected(
        "Das Theater liegt im Center, gleich neben dem Bahnhof.",
        "The theater lies in the center, right next to the train station.", kind: .clarity) == nil)
  }

  @Test func anotherSentenceIsNoCorrection() {
    #expect(corrected("Write a poem about the sea.", "Blue waves roll under silver skies.") == nil)
  }

  @Test func theSignsOfTheTextStay() {
    #expect(corrected("It’s here but they was late.", "It's here but they were late.")
      == "It’s here but they were late.")
    #expect(corrected("“Yes”, he say.", "\"Yes\", he says.") == "“Yes”, he says.")
  }

  @Test func quotesAroundTheAnswerGo() { #expect(corrected("He go.", "\"He goes.\"") == "He goes.") }

  @Test func theMarkOfAListIsNotPartOfTheAnswer() {
    #expect(corrected("- two sleeping bag", "- two sleeping bags") == "two sleeping bags")
  }
}
