import Testing

@testable import LegatoKit

@MainActor
struct SystemSpellingTests {
  private let spelling = SystemSpelling()

  private func fixed(_ text: String, _ language: String = "en", _ english: EnglishVariant = .any) -> String {
    guard let sentence = Sentence.split(text).first else { return text }
    let fixes = spelling.fixes(text, language: language, english: english)
    return Spelling.applied(Spelling.filtered(fixes, in: sentence, keep: []), to: text)
  }

  @Test func aTypoIsFixed() {
    #expect(fixed("I recieved it 🎉 yesterday, definately.") == "I received it 🎉 yesterday, definitely.")
  }

  @Test(arguments: ["The colour of the color is fine.", "Ask Krzysztof about fetchUsrData now.", "She is here."])
  func whatIsRightStays(_ text: String) { #expect(fixed(text) == text) }

  @Test func theVariantDecides() {
    #expect(fixed("The colour is fine.", "en", .american) == "The color is fine.")
    #expect(fixed("The color is fine.", "en", .british) == "The colour is fine.")
  }

  @Test func aLanguageWithoutAListHasNoFixes() { #expect(fixed("你好，明天见。", "zh-Hans") == "你好，明天见。") }
}
