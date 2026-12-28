import Foundation
import LegatoKit
import Observation

enum SetupStep: Int, CaseIterable, Identifiable, Hashable {
  case model, keyboard, translate
  var id: Int { rawValue }

  var title: String {
    switch self {
    case .model: "Pick the model"
    case .keyboard: "Add the keyboard"
    case .translate: "Use it on selected text"
    }
  }
}

/// What the setup found out. The keyboard and the Translate sheet leave a file in the app group when they open: iOS
/// does not tell the app which keyboards and which translation app the person picked.
@MainActor @Observable
final class SetupState {
  enum Keyboard {
    /// Not seen yet.
    case missing
    /// It is in the list of keyboards, and it never told that it has Full Access.
    case added
    case ready
    /// It was ready, and it did not open for a long time. It cannot tell when Full Access goes off.
    case old
  }

  private(set) var keyboard = Keyboard.missing
  /// The Translate sheet opened, so Legato was the translation app at least once.
  private(set) var isTranslateSeen = false
  /// The person said that Legato is the translation app. Nothing proves it.
  private(set) var isTranslatePicked = false
  /// The first run ended, by its last page or by a skip.
  private(set) var isFirstRunOver: Bool

  @ObservationIgnored private let defaults: UserDefaults
  @ObservationIgnored private let folder: URL?
  @ObservationIgnored private let firstRun: InstallMark?
  private static let translateKey = "translateIsSet"
  private static let listedKey = "keyboardWasListed"
  private static let stepKey = "setupStep"
  private static let keyboardId = "ai.mlxnode.legato.keyboard"

  private static let freshDays = 14.0

  private struct KeyboardNote: Decodable {
    var hasFullAccess: Bool
    /// Seconds since 1970.
    var seenAt: Double
  }

  init(defaults: UserDefaults = .standard, folder: URL?, firstRun: InstallMark) {
    self.defaults = defaults
    self.folder = folder
    self.firstRun = firstRun
    isFirstRunOver = firstRun.isSet
    refresh()
  }

  /// Fixed values, for the fixed screens of a debug build.
  init(keyboard: Keyboard, isTranslateSeen: Bool, isFirstRunOver: Bool) {
    defaults = UserDefaults(suiteName: "legato.demo") ?? .standard
    folder = nil
    firstRun = nil
    self.keyboard = keyboard
    self.isTranslateSeen = isTranslateSeen
    self.isFirstRunOver = isFirstRunOver
  }

  /// Where the first run is. iOS closes the app when the person turns on Full Access, in the middle of it.
  var reached: SetupStep {
    get { SetupStep(rawValue: defaults.integer(forKey: Self.stepKey)) ?? .model }
    set { if folder != nil { defaults.set(newValue.rawValue, forKey: Self.stepKey) } }
  }

  func endFirstRun() {
    isFirstRunOver = true
    firstRun?.set()
  }

  func refresh() {
    if !isFirstRunOver, firstRun?.isSet == true { isFirstRunOver = true }
    guard let folder else { return }
    let file = folder.appending(path: "keyboard.json")
    let list = UserDefaults.standard.stringArray(forKey: "AppleKeyboards")
    let added = list?.contains(Self.keyboardId) ?? false
    let wasListed = defaults.bool(forKey: Self.listedKey)
    // The person removed the keyboard. It can come back without Full Access, so its note goes too. Only after the list
    // had it once: Apple does not document this list, and one that never names the keyboard proves nothing.
    if list != nil, !added, wasListed { try? FileManager.default.removeItem(at: file) }
    if list != nil, added != wasListed { defaults.set(added, forKey: Self.listedKey) }
    let note = (try? Data(contentsOf: file)).flatMap { try? JSONDecoder().decode(KeyboardNote.self, from: $0) }
    let now: Keyboard
    if let note, note.hasFullAccess {
      now = Date.now.timeIntervalSince1970 - note.seenAt < Self.freshDays * 86_400 ? .ready : .old
    } else {
      now = added || note != nil ? .added : .missing
    }
    if keyboard != now { keyboard = now }
    let isSeen = FileManager.default.fileExists(atPath: folder.appending(path: TranslateNote.file).path)
    if isTranslateSeen != isSeen { isTranslateSeen = isSeen }
    let isPicked = defaults.bool(forKey: Self.translateKey)
    if isTranslatePicked != isPicked { isTranslatePicked = isPicked }
  }

  /// The person says that Legato is the translation app now.
  func markTranslate() {
    defaults.set(true, forKey: Self.translateKey)
    isTranslatePicked = true
  }

  func isDone(_ step: SetupStep, _ app: AppModel) -> Bool {
    switch step {
    case .model: app.isModelReady
    case .keyboard: keyboard == .ready
    case .translate: isTranslateSeen || isTranslatePicked
    }
  }

  func next(_ app: AppModel) -> SetupStep? { SetupStep.allCases.first { !isDone($0, app) } }
}
