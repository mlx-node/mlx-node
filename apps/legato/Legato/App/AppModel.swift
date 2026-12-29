import LegatoKit
import PortatoKit
import SwiftUI

enum AppTab: Hashable { case write, actions, words, settings }

enum SettingsRoute: Hashable { case model, provider(Provider), checking, rules, keyboard, privacy, licenses }

/// What the whole app shares: the settings, the engine, the drafts, and which page is open.
@MainActor @Observable
final class AppModel {
  let store: SettingsStore
  let keys: KeyVault
  let vault: HostVault
  let engine: any WritingEngine
  let drafts: DraftStore
  let setup: SetupState

  var tab = AppTab.write
  var writePath: [Draft.ID] = []
  var settingsPath: [SettingsRoute] = []
  /// The step that the setup pages start with. Nil: they are closed.
  var setupStep: SetupStep?
  /// Portato is on this device too.
  private(set) var hasPortato: Bool
  /// The last computer that came from there. An open ``PairSheet`` shows it.
  private(set) var given: SavedHost?
  /// Nil: nothing goes to Portato, as in a preview.
  @ObservationIgnored private let portato: PortatoAccess?
  /// The keys in the Keychain are of this install. Nil: nothing is ever removed, as in a preview.
  @ObservationIgnored private let ownsKeys: InstallMark?
  @ObservationIgnored private var hasBegun = false

  init(
    store: SettingsStore, keys: KeyVault, vault: HostVault, engine: any WritingEngine, drafts: DraftStore,
    setup: SetupState, ownsKeys: InstallMark? = nil, portato: PortatoAccess? = nil, hasPortato: Bool = false
  ) {
    self.store = store
    self.keys = keys
    self.vault = vault
    self.engine = engine
    self.drafts = drafts
    self.setup = setup
    self.ownsKeys = ownsKeys
    self.portato = portato
    self.hasPortato = hasPortato
  }

  #if DEBUG
    static let isDemo = Demo.isOn
  #else
    static let isDemo = false
  #endif

  static func live() -> AppModel {
    let store = SettingsStore.shared(), keys = KeyVault(), vault = HostVault.legato()
    #if DEBUG
      if DebugEngine.address != nil { store.settings.provider = .portato }
    #endif
    let group = FileManager.default.containerURL(forSecurityApplicationGroupIdentifier: LegatoGroup.id)
    return AppModel(
      store: store, keys: keys, vault: vault, engine: LiveWritingEngine(settings: store, keys: keys, vault: vault),
      drafts: .own(), setup: SetupState(folder: group, firstRun: InstallMark("first-run-over")),
      ownsKeys: InstallMark("owns-keys"), portato: PortatoAccess(vault: vault))
  }

  var settings: WritingSettings {
    get { store.settings }
    set { store.settings = newValue }
  }

  /// Reads what an extension or an earlier run of this app stored.
  func refresh() {
    store.reload()
    keys.reload()
    vault.reload()
    setup.refresh()
  }

  /// The first page is on the screen. Nothing happens on a locked device, so call it again after the unlock.
  func begin(isUnlocked: Bool) {
    guard isUnlocked, !hasBegun else { return }
    hasBegun = true
    removeOldKeys()
    setup.refresh()
    if !setup.isFirstRunOver { setupStep = setup.reached }
  }

  /// iOS keeps the Keychain when a person deletes the app, and the keys must not come back with a new install. The mark
  /// comes first: a company shows a key only once, so an old key that stays is better than a new one that goes.
  private func removeOldKeys() {
    guard let ownsKeys, !ownsKeys.isSet, ownsKeys.set() else { return }
    for provider in Provider.allCases { keys.remove(provider) }
  }

  /// False when the key is not stored.
  func save(_ key: String, for provider: Provider) -> Bool {
    ownsKeys?.set()
    return keys.write(key, for: provider)
  }

  // MARK: Pages

  func write(_ text: String = "") {
    let draft = drafts.add(text)
    (tab, writePath) = (.write, [draft.id])
  }

  // MARK: Words

  func keep(_ word: String) {
    let word = word.trimmingCharacters(in: .whitespacesAndNewlines)
    guard !word.isEmpty, !settings.words.keep.contains(word) else { return }
    settings.words.keep.append(word)
  }

  // MARK: The model

  /// Only for a tap of the person on `provider`, and only when ``isAllowed(_:)`` says yes: the next text goes there.
  func pick(_ provider: Provider) {
    settings.provider = provider
    engine.warmUp()
  }

  /// Takes the OK away too. A new key can be there for another account, and it must not make the company the model
  /// without a question.
  func removeKey(of provider: Provider) {
    keys.remove(provider)
    allow(provider, false)
  }

  func allow(_ provider: Provider, _ isAllowed: Bool = true) {
    settings.consents[provider.rawValue] = isAllowed ? .now : nil
  }

  /// The computer that ``Provider/portato`` uses, by the rule of the engine.
  var host: SavedHost? {
    if let id = settings.hostId { return vault.hosts.first { $0.id == id } }
    return vault.hosts.count == 1 ? vault.hosts.first : nil
  }

  /// A model is picked by its name on one computer. The next one starts with the model that runs there.
  func use(_ host: SavedHost?) {
    guard settings.hostId != host?.id else { return }
    settings.models[Provider.portato.rawValue] = nil
    settings.hostId = host?.id
    engine.warmUp()
  }

  func canUse(_ provider: Provider) -> Bool {
    #if DEBUG
      if provider == .portato, DebugEngine.address != nil { return true }
    #endif
    return provider.needsKey ? keys.has(provider) : host.map { vault.hasToken(for: $0.id) } ?? false
  }

  /// The person's own computer is no company, so there is nothing to allow.
  func isAllowed(_ provider: Provider) -> Bool { !provider.needsKey || settings.consents[provider.rawValue] != nil }

  func paired(_ host: SavedHost) {
    use(host)
    pick(.portato)
    portato?.withdraw()
  }

  /// Leaves a request and opens Portato. False when that did not work.
  func askPortato() async -> Bool {
    guard let portato, let url = AppLink.portato, portato.ask() else { return false }
    return await UIApplication.shared.open(url)
  }

  /// Takes the computer that the person gave in Portato. iOS can have closed this app meanwhile, so it needs no page
  /// that waits for it.
  func lookAtPortato() {
    guard let portato else { return }
    hasPortato = AppLink.portato.map(UIApplication.shared.canOpenURL) ?? false
    guard let host = portato.take() else { return }
    paired(host)
    given = host
  }

  /// Ends the pairing on the computer too, when it answers.
  func forget(_ host: SavedHost) {
    let engine = vault.engine(for: host)
    Task { _ = try? await engine.send("DELETE", "/remote/pair") }
    vault.forget(host.id)
    if settings.hostId == host.id { use(vault.hosts.first) }
  }

  /// The person has done all that a check needs.
  var isModelReady: Bool {
    settings.provider.map { canUse($0) && isAllowed($0) } ?? false
  }

  /// The model of the person's computer, and nil as long as the computer did not name it.
  var ownModel: AnswerSource? {
    let picked = settings.choice(for: .portato).rewrite
    return engine.source(of: EnginePick(provider: .portato, model: picked)).flatMap { $0.model == nil ? nil : $0 }
  }

  var modelLine: String {
    guard let provider = settings.provider else { return "Not picked yet" }
    if provider == .portato {
      guard canUse(provider) else { return host == nil ? "No computer paired" : "Not connected" }
      return ownModel?.model ?? provider.name
    }
    return canUse(provider) ? provider.name : "\(provider.name), no key"
  }
}
