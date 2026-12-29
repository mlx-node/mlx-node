import Carbon
import Foundation
import LegatoDesk
import LegatoKit
import Testing

@testable import LegatoMacParts

struct PillPlaceTests {
  private func settings(_ ids: [String]) -> WritingSettings {
    var settings = WritingSettings()
    settings.mac.pillActions = ids
    return settings
  }

  @Test func onlyWhatExistsHasAPlace() {
    #expect(settings(["gone", "explain", "check", "improve", "shorten"]).pillPlaces == ["explain", "check", "improve"])
  }

  @Test func aSecondPlaceForAnActionSwapsTheTwo() {
    var settings = settings(["translate", "explain", "improve"])
    settings.setPill("improve", at: 0)
    #expect(settings.mac.pillActions == ["improve", "explain", "translate"])
    settings.setPill("check", at: 1)
    #expect(settings.mac.pillActions == ["improve", "check", "translate"])
  }

  @Test func anEmptyPlaceIsAtTheEnd() {
    var settings = settings(["translate", "explain", "improve"])
    settings.setPill(nil, at: 0)
    #expect(settings.mac.pillActions == ["explain", "improve"])
    settings.setPill(nil, at: 2)
    #expect(settings.mac.pillActions == ["explain", "improve"])
    settings.setPill("shorten", at: 2)
    #expect(settings.mac.pillActions == ["explain", "improve", "shorten"])
  }
}

struct ActionEditTests {
  private let own = WritingAction(id: "crew", name: "For the crew", instruction: "Write it for the crew.")

  @Test func aDraggedRowLandsAfterHalfOfTheNextOne() {
    let heights = [40.0, 40, 60, 40]
    #expect(landing(from: 0, by: 19, heights: heights) == (0, 0))
    #expect(landing(from: 0, by: 21, heights: heights) == (1, 40))
    #expect(landing(from: 0, by: 71, heights: heights) == (2, 100))
    #expect(landing(from: 3, by: -29, heights: heights) == (3, 0))
    #expect(landing(from: 3, by: -31, heights: heights) == (2, -60))
    #expect(landing(from: 2, by: 900, heights: heights) == (3, 40))
    #expect(landing(from: 2, by: -900, heights: heights) == (0, -80))
  }

  @Test func movesToItsPlaceAfterTheMove() {
    var settings = WritingSettings()
    let ids = settings.actions.map(\.id)
    settings.move(ids[0], to: 2)
    #expect(settings.actions.prefix(3).map(\.id) == [ids[1], ids[2], ids[0]])
    settings.move(ids[0], to: -4)
    #expect(settings.actions.map(\.id) == ids)
  }

  @Test func onlyAnOwnActionGoesAway() {
    var settings = WritingSettings()
    let count = settings.actions.count
    settings.save(own)
    settings.setPill("crew", at: 0)
    settings.remove("improve")
    #expect(settings.actions.count == count + 1)
    settings.remove("crew")
    #expect(settings.actions.count == count)
    #expect(!settings.mac.pillActions.contains("crew"))
  }

  @Test func aCopyHasItsOwnId() throws {
    var settings = WritingSettings()
    settings.save(own)
    settings.save(WritingAction(id: "last", name: "Last", instruction: "x"))
    let new = settings.duplicate("crew")
    let copy = try #require(new)
    #expect(copy.id != "crew" && copy.instruction == own.instruction)
    #expect(settings.actions.suffix(3).map(\.id) == ["crew", copy.id, "last"])
  }

  @Test func aSwitchIsNoChangeOfABuiltInAction() {
    var action = WritingAction.standard(.shorten)
    action.isOn = false
    #expect(action.original == nil)
    action.instruction = "Cut it in half."
    #expect(action.original?.instruction == WritingAction.standard(.shorten).instruction)
    #expect(action.original?.isOn == false)
    #expect(own.original == nil)
  }
}

struct SourceTests {
  @Test func followsTheRuleOfTheEngine() {
    var settings = WritingSettings()
    settings.provider = nil
    #expect(settings.source(hosts: ["studio"]) == nil)
    settings.provider = .portato
    settings.hostId = nil
    #expect(settings.source(hosts: []) == .thisMac)
    #expect(settings.source(hosts: ["studio"]) == .paired("studio"))
    #expect(settings.source(hosts: ["studio", "attic"]) == nil)
    settings.hostId = "gone"
    #expect(settings.source(hosts: ["studio"]) == nil)
    settings.pick(.company(.gemini))
    #expect(settings.source(hosts: ["studio"]) == .company(.gemini))
  }

  @Test func anotherComputerForgetsTheModelOfTheLastOne() {
    var settings = WritingSettings()
    settings.pick(.paired("studio"))
    settings.models = ["portato": ModelChoice(rewrite: "big-model"), "claude": ModelChoice(rewrite: "sonnet")]
    settings.pick(.paired("studio"))
    #expect(settings.models["portato"]?.rewrite == "big-model")
    settings.pick(.thisMac)
    #expect(settings.models["portato"] == nil)
    #expect(settings.models["claude"]?.rewrite == "sonnet")
  }
}

struct WordTests {
  @Test func aPastedListHasOneWordOnEachLine() {
    let long = String(repeating: "x", count: 61)
    #expect(WordList.new(in: " Ines \n\nKestrel Lane\nInes\nLegato\n\(long)", known: ["Legato"]) == ["Ines", "Kestrel Lane"])
  }

  @Test func aNewReplacementTakesThePlaceOfTheOldOne() {
    let rows = [WordList.Replacement(from: "KL", to: "Kestrel"), .init(from: "asap", to: "soon")]
    #expect(WordList.adding(" kl", "Kestrel Lane ", to: rows)?.map(\.to) == ["Kestrel Lane", "soon"])
    #expect(WordList.adding("KL", "KL", to: rows) == nil)
    #expect(WordList.adding("KL", " ", to: rows) == nil)
  }
}

struct ShortcutWordTests {
  @Test func saysWhatIsWrongWithNewKeys() {
    let shortcuts = Shortcuts()
    let own = Shortcuts.standard(.screenText)
    #expect(ShortcutProblemWords.problem(of: own, for: .screenText, in: shortcuts) == nil)
    #expect(ShortcutProblemWords.problem(of: own, for: .open, in: shortcuts)?.contains("Read text") == true)
    let copy = KeyShortcut(keyCode: UInt32(kVK_ANSI_C), modifiers: UInt32(cmdKey))
    #expect(ShortcutProblemWords.problem(of: copy, for: .open, in: shortcuts)?.contains("Command alone") == true)
    let free = KeyShortcut(keyCode: UInt32(kVK_ANSI_C), modifiers: UInt32(cmdKey | controlKey))
    #expect(ShortcutProblemWords.problem(of: free, for: .open, in: shortcuts) == nil)
  }

  @Test func eachKeyHasItsCap() {
    let keys = KeyShortcut(keyCode: UInt32(kVK_Space), modifiers: UInt32(controlKey | shiftKey))
    #expect(keys.caps.count == 3)
    #expect(keys.caps.prefix(2) == ["⌃", "⇧"])
    #expect(keys.spoken.hasPrefix("Control Shift "))
  }
}

struct PermissionTests {
  @Test func aPermissionWaitsOnlyUntilItIsAllowed() {
    #expect(PermissionState(isAllowed: false, hasAsked: false) == .needed)
    #expect(PermissionState(isAllowed: false, hasAsked: true) == .waits)
    #expect(PermissionState(isAllowed: true, hasAsked: true) == .allowed)
  }
}

struct AppListTests {
  /// An app with nothing in it but its name and id.
  private func make(_ name: String, _ id: String, in folder: URL) throws {
    let contents = folder.appending(path: "\(name).app/Contents")
    try FileManager.default.createDirectory(at: contents, withIntermediateDirectories: true)
    let info = ["CFBundleIdentifier": id, "CFBundleName": name, "CFBundlePackageType": "APPL"]
    try PropertyListEncoder().encode(info).write(to: contents.appending(path: "Info.plist"))
  }

  @Test func findsAppsAlsoInTheFolderOfAMaker() async throws {
    let folder = URL.temporaryDirectory.appending(path: UUID().uuidString)
    defer { try? FileManager.default.removeItem(at: folder) }
    try make("Letters", "com.example.letters", in: folder)
    try make("Atlas", "com.example.atlas", in: folder.appending(path: "Kestrel"))
    try make("Letters 2", "com.example.letters", in: folder.appending(path: "Kestrel"))
    try make("Helper", "com.example.helper", in: folder.appending(path: "Letters.app/Contents"))
    try make("Deep", "com.example.deep", in: folder.appending(path: "Kestrel/Old"))
    let apps = await AppList.installed(in: [folder])
    #expect(apps.map(\.id) == ["com.example.atlas", "com.example.letters"])
    #expect(apps.map(\.name) == ["Atlas", "Letters"])
  }

  /// Neither is in a folder that a program can list.
  @Test func finderAndSafariAreThereWithoutRunning() async {
    let ids = await AppList.installed().map(\.id)
    #expect(ids.contains("com.apple.finder") && ids.contains("com.apple.Safari"))
  }

  @Test func eachAppIsOfferedOnceAndNotWhenItIsThere() {
    let apps = { (names: [String]) in names.map { ExcludedApp(id: $0, name: $0) } }
    let (open, others) = AppList.offers(
      apps(["Letters", "Ledger"]), apps(["Atlas", "Ledger", "Letters", "Vault"]), without: ["Ledger", "Vault"])
    #expect(open.map(\.id) == ["Letters"])
    #expect(others.map(\.id) == ["Atlas"])
  }

  @Test func anAppIsExcludedOnce() {
    var mac = MacSettings()
    for name in ["Letters", "Atlas", "Letters"] { mac.exclude(ExcludedApp(id: name, name: name)) }
    #expect(mac.excludedApps.map(\.name) == ["Atlas", "Letters"])
  }
}

struct VoiceLanguageTests {
  @Test func eachLanguageComesOnceAndTheOwnOnesFirst() {
    var settings = WritingSettings()
    (settings.translateTo, settings.translateBack, settings.explainIn) = ("de", "en-GB", nil)
    settings.mac.recentLanguages = ["ja"]
    settings.mac.voice.systemVoices = ["it": "voice"]
    #expect(settings.voiceLanguages(more: ["ko", "de"], device: ["de-AT", "en-US"]) == ["de", "en", "ja", "it", "ko"])
  }
}

struct KeyAnswerTests {
  @Test func aKeyThatTheCompanyKnowsIsSaved() {
    #expect(KeyAnswer(nil, of: .claude) == .good(note: nil))
    #expect(KeyAnswer(.noCredit(.claude), of: .claude).note?.contains("no credit") == true)
    #expect(KeyAnswer(.overloaded(.openAI), of: .openAI).note != nil)
    for problem in [WritingProblem.wrongKey(.gemini), .offline, .timeout] {
      guard case .refused = KeyAnswer(problem, of: .gemini) else {
        Issue.record("\(problem) must not save the key")
        continue
      }
    }
  }

  @Test func aProblemWithoutANameSaysWhatItIs() {
    let words = "The key has no access to this model."
    #expect(KeyAnswer(.other(words), of: .claude) == .refused(words + " The key was not saved."))
    #expect(KeyAnswer(.other(words), of: .claude, isSaved: true) == .refused(words))
  }

  /// "Test" on a key that stays in the keychain, whatever the answer is.
  @Test func aSavedKeyIsNotCalledLost() {
    for problem in [WritingProblem.offline, .timeout, .hostAway(name: "x")] {
      guard case .refused(let new) = KeyAnswer(problem, of: .claude),
        case .refused(let saved) = KeyAnswer(problem, of: .claude, isSaved: true)
      else {
        Issue.record("\(problem) is no good answer")
        continue
      }
      #expect(new.hasSuffix("not saved.") && !saved.contains("saved"))
    }
  }
}
