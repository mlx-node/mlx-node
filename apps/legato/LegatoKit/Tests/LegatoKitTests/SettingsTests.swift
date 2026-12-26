import Foundation
import Testing

@testable import LegatoKit

@MainActor
struct SettingsTests {
  private func read(_ json: String) throws -> WritingSettings {
    try JSONDecoder().decode(WritingSettings.self, from: Data(json.utf8))
  }

  @Test func whatIsStoredComesBack() throws {
    var settings = WritingSettings()
    settings.provider = .claude
    settings.models["claude"] = ModelChoice(check: "a", rewrite: "b")
    settings.consents["claude"] = Date(timeIntervalSince1970: 1000)
    settings.words.keep = ["Flowt"]
    settings.actions.append(WritingAction(name: "Rhyme", instruction: "Make it rhyme."))
    settings.actions.swapAt(0, 1)
    let copy = try JSONDecoder().decode(WritingSettings.self, from: JSONEncoder().encode(settings))
    #expect(copy == settings)
  }

  @Test func anEmptyFileIsTheDefault() throws { #expect(try read("{}") == WritingSettings()) }

  @Test func oneBadFieldCostsNothingElse() throws {
    let settings = try read(
      #"{"provider":"later","level":7,"rules":"No dashes.","keyboard":{"layout":"dvorak","haptics":false},"new":1}"#)
    #expect(settings.provider == nil)
    #expect(settings.level == .standard)
    #expect(settings.rules == "No dashes.")
    #expect(settings.keyboard.layout == .qwerty)
    #expect(!settings.keyboard.haptics)
  }

  @Test func aNewBuiltinActionComesToItsPlace() throws {
    var stored = WritingSettings()
    let missing = stored.actions.remove(at: 1)
    let copy = try JSONDecoder().decode(WritingSettings.self, from: JSONEncoder().encode(stored))
    #expect(copy.actions.count == WritingAction.defaults.count)
    #expect(copy.actions[1].builtin == missing.builtin)
  }

  /// A file from before Explain and Define. The person moved and changed actions.
  @Test func theNewActionsComeAfterHowItSounds() throws {
    var stored = WritingSettings()
    stored.actions.removeAll(where: \.isForReading)
    stored.actions.insert(stored.actions.removeLast(), at: 0)
    let copy = try JSONDecoder().decode(WritingSettings.self, from: JSONEncoder().encode(stored))
    #expect(copy.actions.prefix(4).map(\.id) == ["tone", "explain", "define", "improve"])
  }

  #if os(macOS)
    @Test func theMacKeepsItsFileInAFolderOfItsOwn() throws {
      let folder = FileManager.default.temporaryDirectory.appending(path: "legato-\(UUID().uuidString)/Legato")
      defer { try? FileManager.default.removeItem(at: folder.deletingLastPathComponent()) }
      SettingsStore.shared(in: folder).settings.mac.textSize = 2
      #expect(SettingsStore.shared(in: folder).settings.mac.textSize == 2)
    }
  #endif

  /// The keychain of this device, with a name that nothing else has. On a Mac it can ask the person for a password, so
  /// it runs only on demand: `LEGATO_KEYCHAIN_TEST=1 swift test --filter theKeychainKeepsAKey`.
  @Test(.enabled(if: ProcessInfo.processInfo.environment["LEGATO_KEYCHAIN_TEST"] != nil))
  func theKeychainKeepsAKey() {
    let store = KeychainKeys(service: "ai.mlxnode.test.\(UUID().uuidString)")
    defer { for provider in Provider.allCases { store.remove(provider.rawValue) } }
    let vault = KeyVault(store: store)
    #expect(!vault.has(.claude) && vault.write("one", for: .claude) && vault.write("two", for: .claude))
    let other = KeyVault(store: store)
    #expect(other.has(.claude) && !other.has(.gemini) && other.read(.claude) == "two")
    vault.remove(.claude)
    other.reload()
    #expect(!other.has(.claude) && other.read(.claude) == nil)
  }

  @Test func readingAFileDoesNotWriteIt() throws {
    let file = FileManager.default.temporaryDirectory.appending(path: "legato-\(UUID().uuidString).json")
    defer { try? FileManager.default.removeItem(at: file) }
    let app = SettingsStore(file: file)
    app.settings.rules = "One"
    let keyboard = SettingsStore(file: file)
    app.settings.rules = "Two"
    let past = Date(timeIntervalSince1970: 1000)
    try FileManager.default.setAttributes([.modificationDate: past], ofItemAtPath: file.path)
    keyboard.reload()
    #expect(keyboard.settings.rules == "Two")
    let date = try FileManager.default.attributesOfItem(atPath: file.path)[.modificationDate] as? Date
    #expect(date == past)
  }

  @Test func theVaultKeepsAKeyOfEachProvider() {
    let vault = KeyVault.memory([.claude: "one"])
    #expect(vault.has(.claude) && !vault.has(.openAI))
    #expect(vault.write("two", for: .openAI))
    #expect(vault.read(.openAI) == "two")
    #expect(!vault.write("", for: .gemini) && !vault.has(.gemini))
    vault.remove(.claude)
    #expect(vault.read(.claude) == nil && !vault.has(.claude))
  }

  @Test func ownReplacementsKeepTheCapital() {
    let words = WordList(keep: [], replacements: [WordList.Replacement(from: "omw", to: "on my way")])
    #expect(Spelling.applied(words.ownFixes(in: "Omw, omw!"), to: "Omw, omw!") == "On my way, on my way!")
    #expect(words.ownFixes(in: "homework tomw").isEmpty)
  }

  private nonisolated static let short = [("u", "you"), ("r", "are"), ("hw", "homework"), ("im", "I'm"), ("t", "tea")]

  /// `wanted` nil: nothing changes.
  @Test(arguments: [
    (short, "See https://reddit.com/r/swift and https://example.com/u/ana.", nil),
    (short, "Mail ana.hw@example.com and run `git log --format=r u` now.", nil),
    (short, "Hi @im and #im and im here.", "Hi @im and #im and I'm here."),
    (short, "The U.S. team, the R&D group, IM-4 and a u-turn don't.", nil),
    (short, "how r u?", "how are you?"), (short, "thank u...ok (im here)", "thank you...ok (I'm here)"),
    (short, "u've done it", "you've done it"), ([("@@", "ana@example.com")], "Mail @@ now", "Mail ana@example.com now"),
    ([("regards", "Kind regards")], "Kind regards, Tom", nil),
    ([("regards", "Kind regards")], "regards, Tom", "Kind regards, Tom"),
    ([("müller", "Müller GmbH")], "Wir sind die Müller GmbH.", nil),
    ([("portato", "Portato app")], "portato is the Portato app", "Portato app is the Portato app"),
    ([("github", "GitHub")], "my github and GITHUB", "my GitHub and GitHub"), ([("teh", "the")], "Teh cat", "The cat"),
  ] as [([(String, String)], String, String?)])
  func anOwnReplacementHitsWholeWordsOnly(_ pairs: [(String, String)], _ text: String, _ wanted: String?) {
    let words = WordList(keep: [], replacements: pairs.map { WordList.Replacement(from: $0.0, to: $0.1) })
    #expect(Spelling.applied(words.ownFixes(in: text), to: text) == wanted ?? text)
  }
}
