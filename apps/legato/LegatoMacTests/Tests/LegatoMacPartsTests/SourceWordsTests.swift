import LegatoDesk
import LegatoKit
import Testing

@testable import LegatoMacParts

struct SourceWordsTests {
  @Test func aCompanyIsNamedAndIsACloud() {
    let source = AnswerSource(provider: .claude, model: "Claude Sonnet 5.6")
    #expect(source.words == "Claude Sonnet 5.6, Anthropic")
    #expect(source.symbol == "cloud")
    #expect(source.sentence == "Anthropic got your text")
  }

  @Test func theOwnComputerIsNamed() {
    let here = AnswerSource(provider: .portato, model: "Qwen4-35B-A3B")
    #expect(here.words == "Qwen4-35B-A3B, this Mac")
    #expect(here.symbol == "desktopcomputer")
    #expect(here.sentence == "Your text stayed on this Mac")
    let there = AnswerSource(provider: .portato, model: "Qwen4-35B-A3B", computer: "Studio Mac")
    #expect(there.words == "Qwen4-35B-A3B, Studio Mac")
    #expect(there.sentence == "Your text went to Studio Mac")
    let through = AnswerSource(
      provider: .portato, model: "Qwen4-35B-A3B", computer: "Studio Mac", isByWayOfThisMac: true)
    #expect(through.words == "Qwen4-35B-A3B, by way of Studio Mac")
  }

  @Test func aModelWithoutANameHasTheOneOfItsProvider() {
    #expect(AnswerSource(provider: .gemini, model: "").words == "Gemini, Google")
  }

  /// The line that says who got the text must not stand under a text that nobody got.
  @Test func consentAndNetworkComeBeforeSending() {
    for problem in [WritingProblem.needsConsent(.gemini), .offline, .notSetUp, .hostAway(name: "Studio Mac")] {
      #expect(problem.isBeforeSending)
    }
    for problem in [WritingProblem.declined, .badAnswer, .noCredit(.openAI), .timeout] {
      #expect(!problem.isBeforeSending)
    }
  }

  @Test func replaceNamesTheAppAndOnlySuccessIsGreen() {
    #expect(ReplaceOutcome.changed.words(in: "Letters").text.contains(" in Letters now"))
    #expect(ReplaceOutcome.refused.words(in: nil).text.hasPrefix("Legato cannot change the text"))
    #expect(ReplaceOutcome.replaced.words(in: nil).tone == .success)
    #expect(ReplaceOutcome.clipboardNotSaved.words(in: "Letters").text.hasPrefix("Nothing was replaced"))
    for outcome in [ReplaceOutcome.pasted, .changed, .refused, .clipboardNotSaved] {
      #expect(outcome.words(in: nil).tone == .warning)
    }
  }
}
