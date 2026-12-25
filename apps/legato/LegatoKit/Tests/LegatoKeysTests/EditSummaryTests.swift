import Testing

@testable import LegatoKeys

struct EditSummaryTests {
  private func summary(_ original: String, _ replacement: String, _ text: String) -> EditSummary {
    .of(edit(original, replacement, in: text), in: text)
  }

  @Test func showsTheWordsOfTheChange() {
    #expect(summary("have went", "went", "I have went home") == EditSummary(old: "have went", new: "went"))
    #expect(summary("teh ", "the ", "I saw teh dog") == EditSummary(old: "teh", new: "the"))
  }

  @Test func showsTheWordBesideASign() {
    let comma = DocumentEdit(range: 5..<5, original: "", replacement: ",")
    #expect(EditSummary.of(comma, in: "Hello Ana") == EditSummary(old: "Hello", new: "Hello,"))
    let word = DocumentEdit(range: 2..<2, original: "", replacement: "the ")
    #expect(EditSummary.of(word, in: "I saw") == EditSummary(old: "saw", new: "the saw"))
    #expect(summary(" ,", ",", "Hello , Ana") == EditSummary(old: "Hello ,", new: "Hello,"))
  }

  @Test func knowsACapitalThatOnlyACutTextAsksFor() {
    let text = "the store was closed"
    #expect(DocumentEdit(range: 0..<1, original: "t", replacement: "T").isCapitalAtStart(of: text))
    #expect(edit("the", "The", in: text).isCapitalAtStart(of: text))
    #expect(!edit("the", "This", in: text).isCapitalAtStart(of: text))
    #expect(!edit("store", "Store", in: text).isCapitalAtStart(of: text))
    #expect(!edit("i", "I", in: "i went home").isCapitalAtStart(of: "i went home"))
    #expect(!edit("iphone", "iPhone", in: "iphone").isCapitalAtStart(of: "iphone"))
  }
}
