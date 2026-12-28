import Foundation
import Observation
import PortatoPush

/// The app's state: the paired hosts and the one that is open.
@MainActor @Observable
public final class Portato {
  public let vault: HostVault
  public let push: PushRegistration
  public let legato: LegatoAccess
  public let pages: KeptPages
  public private(set) var session: HostSession?

  @ObservationIgnored private let defaults: UserDefaults
  /// By host, so that a change of computer loses no words, no run and no upload.
  @ObservationIgnored private var images: [String: ImagesStore] = [:]
  @ObservationIgnored private var uploads: [String: Uploads] = [:]
  @ObservationIgnored private var personal: [String: PersonalStore] = [:]
  @ObservationIgnored private let copies: URL?
  private static let openKey = "openHost"

  /// Without a `system` there are no notifications. `copies` is the folder of the last known lists of Personal.
  public init(
    vault: HostVault = HostVault(), defaults: UserDefaults = .standard, system: (any PushSystem)? = nil,
    service: PushServiceClient = PushServiceClient(), pages: KeptPages = KeptPages(),
    copies: URL? = PersonalStore.copies
  ) {
    self.vault = vault
    legato = LegatoAccess(vault: vault)
    self.pages = pages
    self.defaults = defaults
    self.copies = copies
    push = PushRegistration(
      defaults: defaults, keys: PushKeychain(), service: service, system: system, environment: .current(),
      hosts: { vault.hosts }, computer: { vault.client(for: $0) })
    vault.heard = { [weak push] ping, id in push?.heard(ping, from: id) }
    let last = defaults.string(forKey: Self.openKey)
    if let host = vault.hosts.first(where: { $0.id == last }) ?? vault.hosts.first { open(host) }
  }

  #if DEBUG
    /// Opens a session that is not in the vault: a debug screen.
    public init(demo session: HostSession, defaults: UserDefaults = .standard) {
      vault = HostVault()
      legato = LegatoAccess(vault: vault)
      pages = KeptPages()
      self.defaults = defaults
      copies = nil
      push = PushRegistration(
        defaults: defaults, keys: PushKeychain(), service: PushServiceClient(), system: nil, environment: .sandbox,
        hosts: { [] }, computer: { [vault] in vault.client(for: $0) })
      self.session = session
      session.start()
    }
  #endif

  public func open(_ host: SavedHost) {
    if session?.isPaired(as: host) == true { return }
    close()
    guard let channel = vault.channel(for: host) else { return }
    defaults.set(host.id, forKey: Self.openKey)
    let images = images[host.id] ?? ImagesStore()
    self.images[host.id] = images
    let uploads = uploads[host.id] ?? Uploads()
    self.uploads[host.id] = uploads
    let personal = personal[host.id] ?? PersonalStore(outbox: TellOutbox(defaults: defaults), copies: copies)
    self.personal[host.id] = personal
    let session = HostSession(
      host: host, channel: channel, vault: vault, images: images, uploads: uploads, personal: personal)
    self.session = session
    session.start()
  }

  /// Opens the demo. It has no entry in the vault, and the app does not open it again at its next start.
  /// `picture` is the one that a conversation of the demo shows.
  public func openDemo(picture: Data) {
    guard session == nil, vault.hosts.isEmpty else { return }
    let session = HostSession(host: .demo, channel: DemoChannel(picture: picture), isDemo: true)
    self.session = session
    session.start()
  }

  public func leaveDemo() {
    guard session?.isDemo == true else { return }
    close()
    pages.forget(SavedHost.demo.id)
  }

  public func forget(_ host: SavedHost) {
    if session?.id == host.id { close() }
    // Made first: it needs the token that the vault drops.
    let client = vault.client(for: host)
    vault.forget(host.id)
    push.forget(host.id)
    pages.forget(host.id)
    images[host.id] = nil
    uploads[host.id] = nil
    // Stops a copy that is on its way to the disk.
    personal.removeValue(forKey: host.id)?.forget()
    PersonalCopy(host: host.id, folder: copies)?.remove()
    PersonalExport.remove()
    TellOutbox(defaults: defaults).forget(host: host.id)
    Task { await client.unpair() }
    if session == nil, let next = vault.hosts.first { open(next) }
  }

  public func enterBackground() async {
    pages.save()
    await session?.pause()
  }
  public func enterForeground() async {
    pages.readAgain()
    await session?.resume()
    await push.begin()
  }

  private func close() {
    let old = session
    session = nil
    Task { await old?.stop() }
  }
}
