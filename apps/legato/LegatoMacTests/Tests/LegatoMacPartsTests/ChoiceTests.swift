import AppKit
import Carbon
import LegatoDesk
import LegatoKit
import Testing

@testable import LegatoMacParts

struct ChoiceTests {
  @Test func pillComesFirstThenCheckThenTheOthers() {
    var settings = WritingSettings()
    settings.mac.pillActions = ["explain", "gone", "shorten", "translate"]
    settings.actions[0].isOn = false
    let ids = ActionChoice.all(settings).map(\.id)
    // The fourth has no place in the pill.
    #expect(Array(ids.prefix(4)) == ["explain", "shorten", "check", "friendly"])
    #expect(!ids.contains("improve"))
    #expect(Set(ids).count == ids.count)
  }

  @Test func oneWordIsDefinedAndASentenceExplained() {
    let settings = WritingSettings()
    #expect(ActionChoice.pill(settings, for: " brisk ").map(\.id) == ["translate", "define", "improve"])
    #expect(ActionChoice.pill(settings, for: "The wind is brisk.").map(\.id) == ["translate", "explain", "improve"])
    var without = settings
    without.actions.removeAll { $0.builtin == .define }
    #expect(ActionChoice.pill(without, for: "brisk").map(\.id) == ["translate", "explain", "improve"])
  }

  @Test(arguments: ["Kestrel Lane", "New York City", "mother-in-law", "天気", "Windschutzscheibe", "l’avenir"])
  func isATerm(_ text: String) { #expect(ShortText.isTerm(text)) }

  @Test(arguments: ["I am late", "Wait!", "one\ntwo", "明日は風が強いので", "Bring a warm coat", "2026", ""])
  func isNoTerm(_ text: String) { #expect(!ShortText.isTerm(text)) }

  @Test func ownWordsOfATranslationNameTheLanguage() {
    var action = WritingAction.standard(.translate)
    #expect(ActionChoice.action(action).takesLanguage)
    action.instruction = "Translate the text into the dialect of Bern."
    #expect(!ActionChoice.action(action).takesLanguage)
  }

  // MARK: Keys

  private func command(_ letters: String..., key: Int = 0, held: NSEvent.ModifierFlags = .command) -> PanelCommand? {
    PanelCommand(letters: letters, key: key, held: held)
  }

  @Test func keysOfThePanel() {
    #expect(command("c") == .copy)
    #expect(command("r") == .replace)
    #expect(command("9") == .pick(8))
    #expect(command("0") == .normalSize)
    #expect(command("=") == .larger)
    #expect(command("+", "=", held: [.command, .shift]) == .larger)
    #expect(command("\u{1B}", key: kVK_Escape, held: []) == .close)
    #expect(command("c", held: [.command, .shift]) == nil)
    #expect(command("c", held: []) == nil)
    #expect(command("c", held: [.command, .option]) == nil)
  }

  /// The menu bar shows another app, so these are not for the whole of Legato, whose last texts are only in memory.
  @Test(arguments: ["q", "h", "w"]) func keysOfAWindowOnlyCloseThePanel(letter: String) {
    #expect(command(letter) == .close)
  }

  @Test func keysOfOtherKeyboards() {
    // Russian: the letter alone is "с", and "c" with Command. French: 1 is behind Shift.
    #expect(command("c", "с") == .copy)
    #expect(command("&", key: kVK_ANSI_1) == .pick(0))
    // "Dvorak – QWERTY ⌘": Cut stays Cut.
    #expect(command("x", "q") == nil)
  }
}
