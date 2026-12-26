import Foundation
import Testing

@testable import LegatoKeys

struct ActionTextTests {
  private func action(
    _ before: String, _ selection: String = "", _ after: String = "", start: TextStart = TextStart()
  ) -> ActionText? {
    ActionText(DocumentSnapshot(id: UUID(), before: before, selection: selection, after: after), start: start)
  }

  /// Safari shows at least ten words before the cursor, also from the middle of the sentence before.
  @Test(arguments: [
    ("and it goes on for a while. See you tom", "orow", "See you tomorow"),
    (
      "for a while. See you tomorow and definately bring a ", "lot of 🙂 food",
      "See you tomorow and definately bring a lot of 🙂 food"
    ),
    (
      "goes on for a while. See you tomorow and defina", "tely bring a lot",
      "See you tomorow and definately bring a lot"
    ),
    ("need it. 今天天气很好。我们去公园。Bye", "", "今天天气很好。我们去公园。Bye"),
    ("file for Dr. Weber today at ten\nSee you there", "", "See you there"),
    ("day because of the snow. Nobody was there. See you.", "", "Nobody was there. See you."),
    (
      "went to the shop yesterday and nobody was there. Please bring some food with you and call Ana", "",
      "Please bring some food with you and call Ana"
    ),
    // It counts an emoji and the signs of a list.
    ("was cold and it rained. See you there soon 🙂", "", "See you there soon 🙂"),
    (
      "the file. It is good.\n- Bread\n- Milk and eggs", " for the breakfast",
      "It is good.\n- Bread\n- Milk and eggs for the breakfast"
    ),
  ]) func startsWithAWholeSentence(_ before: String, _ after: String, _ text: String) {
    #expect(action(before, "", after)?.text == text)
  }

  /// 100 units, and the sentence is longer.
  private static let full =
    "he meeting with the customer and i am not sure if the version that i have is the last one also tell "
  private static let fullAfter =
    "me if you come to the lunch on friday because i have to tell the people there how many we are and wh"

  @Test(arguments: [
    (full, ""), ("hey ana ", fullAfter), (full, fullAfter),
    // For Safari a sentence can begin after "Dr.".
    ("I met Dr. Weber and we go to the old lake", ""),
  ]) func aPieceOfOneSentenceIsNoText(_ before: String, _ after: String) {
    #expect(action(before, "", after) == nil)
  }

  /// What native fields and Safari give when the text begins with a sentence.
  @Test(arguments: [
    "hey can u send me the file", "hey can u send me the file i need it for the meeting with them",
    "because I need the file for the meeting with him",
    "I will call Ana and Tom tonight to tell them about the plan for ",
    "hey ana i wanted to ask you if you can maybe send me the file that ", full + "me",
    "Can you bring the big tent? I will buy the food for all of us.",
    "\n I need the file. It is for the meeting with him today", "", "Hi Ana", "Hi Ana. See you.",
    "He go home. She have a dog. They was",
    // The spaces beside these signs are no words.
    "Hi. 我 们 去 公园 吧",
  ]) func otherTextIsWhole(_ before: String) {
    #expect(action(before)?.text == before)
  }

  @Test func theEndCanBeCutToo() {
    let after = Self.fullAfter
    #expect(action("See you there. Bring it ", "", after)?.text == "See you there. ")
    #expect(action("Bring it ", "", after.dropLast() + ".")?.text == "Bring it " + after.dropLast() + ".")
    #expect(action("Bring it ", "", String(after.dropLast()))?.text == "Bring it " + after.dropLast())
  }

  @Test func aSelectionIsOnPurpose() {
    let part = action("I need ", "the file for the meeting with him today or tomorrow", " and")
    #expect(part?.scope == .selection && part?.canBeReplaced == true)
    let cut = action("One. ", "Hi Ana.  See you.", " Two.")
    #expect(cut?.scope == .cutSelection && cut?.canBeReplaced == false)
  }

  @Test func saysHowMuchItIs() {
    #expect(action("Hi Ana, are you there")?.scope == .sentence)
    #expect(action("Hi Ana. Are you there?")?.scope == .sentences)
  }

  /// The person writes ten words from the first one on, so nothing is cut.
  @Test func remembersTheStartOfATextThatGrows() {
    let ten = "Hi Ana. I need the file for the next meeting"
    var start = TextStart()
    start.look(at: ten)
    #expect(!start.isSeen(in: ten))
    start.look(at: "Hi Ana. I need the")
    start.look(at: ten)
    #expect(start.isSeen(in: ten))
    #expect(action(ten, start: start)?.text == ten)
    // The eleventh word sends the first one away.
    start.look(at: "Ana. I need the file for the next meeting today")
    #expect(!start.isSeen(in: "Ana. I need the file for the next meeting today"))
  }

  /// A field is empty until the app tells its text, and after a selection.
  @Test func anEmptyTextProvesNothing() {
    let cut = "day because of the snow. Nobody was there. See you."
    var start = TextStart()
    start.look(at: "")
    start.look(at: cut)
    #expect(!start.isSeen(in: cut))
  }

  @Test(arguments: [
    ("", true), ("Hi Ana.", false), ("Hi Ana. ", true), ("Hi Ana.\n", true), ("\"Come!\" ", true), ("你好。", true),
    ("Hi Ana, ", false), ("Hi Ana", false), (" ", false),
  ]) func aSentenceCanBegin(_ after: String, _ can: Bool) {
    #expect(Sentences.canBegin(after: after) == can)
  }

  private func check(_ before: String, _ selection: String = "", _ after: String = "") -> CheckText {
    CheckText(DocumentSnapshot(id: UUID(), before: before, selection: selection, after: after), start: TextStart())
  }

  @Test(arguments: [
    ("hey ana i need the file", "", "", "hey ana i need the file", true),
    ("I need ", "the file", " today", "I need the file today", true),
    ("whole day because of the snow. Nobody was there. See ", "", "you.", "Nobody was there. See you.", true),
    // "he" is the end of "the".
    (full, "", "", String(full.dropFirst(3)), false),
    ("hey ana ", "", fullAfter, "hey ana " + fullAfter.dropLast(3), true),
    // No spaces, so no half words.
    (String(repeating: "天", count: 100), "", "", String(repeating: "天", count: 100), false),
  ]) func aCheckReadsNoHalfWords(
    _ before: String, _ selection: String, _ after: String, _ text: String, _ startsSentence: Bool
  ) {
    let check = check(before, selection, after)
    #expect(check.text == text)
    #expect(check.startsSentence == startsSentence)
  }
}
