import Foundation

/// Gmail on the host. A sign-in is possible on the host only.
public struct GmailState: Sendable, Equatable {
  public struct Account: Sendable, Equatable, Identifiable {
    public var email: String
    public var isConnected: Bool
    public var canRead: Bool
    public var canSend: Bool
    public var useInChat: Bool
    public var useInWork: Bool
    public var useInPersonal: Bool
    public var id: String { email }

    public func isOn(_ mode: ChatMode) -> Bool {
      switch mode {
      case .chat: useInChat
      case .work: useInWork
      case .personal: useInPersonal
      }
    }
  }
  public var accounts: [Account]
  /// How many Sends ended. The drafts of a conversation are read again when it changes.
  public var sendsEnded: Int

  init(_ json: JSON) {
    accounts = json.accounts.array.compactMap { account in
      guard let email = account.email.string else { return nil }
      return Account(
        email: email, isConnected: account.status.string == "connected", canRead: account.canRead.bool ?? false,
        canSend: account.canSend.bool ?? false, useInChat: account.useInChat.bool ?? false,
        useInWork: account.useInWork.bool ?? false, useInPersonal: account.useInPersonal.bool ?? false)
    }
    sendsEnded = json.sendsEnded.int ?? 0
  }
}

/// The fields of an email that the person sends.
public struct MailDraft: Sendable, Equatable {
  public var account: String
  public var to: String
  public var cc: String
  public var subject: String
  public var body: String
  public var threadId: String?

  public init(account: String, to: String, cc: String, subject: String, body: String, threadId: String?) {
    self.account = account
    self.to = to
    self.cc = cc
    self.subject = subject
    self.body = body
    self.threadId = threadId
  }

  var json: JSON {
    var fields: [String: JSON] = [
      "account": .string(account), "to": .string(to), "subject": .string(subject), "body": .string(body),
    ]
    if !cc.isEmpty { fields["cc"] = .string(cc) }
    if let threadId, !threadId.isEmpty { fields["threadId"] = .string(threadId) }
    return .object(fields)
  }
}

/// What became of one `gmail_draft` call.
public struct MailRecord: Sendable, Equatable {
  public enum State: String, Sendable {
    case sent, sending, discarded
    /// Send was pressed and no answer came: the mail can be out.
    case unknown
  }
  public var state: State
  public var at: Date
  public var account: String?
  public var to: String?
  public var cc: String?
  public var subject: String?
  public var body: String?

  init?(_ json: JSON) {
    guard let state = json.state.string.flatMap(State.init) else { return nil }
    self.state = state
    at = json.at.date ?? .now
    account = json.account.string
    to = json.to.string
    cc = json.cc.string
    subject = json.subject.string
    body = json.body.string
  }
}

/// The web search that Chat and Work use on the host.
public struct WebProviders: Sendable, Equatable {
  public struct Provider: Sendable, Equatable, Identifiable {
    /// What the last check of the key said.
    public enum Check: String, Sendable {
      case ok, unverified, rejected
      case noCredit = "no-credit"
    }
    public var id: String
    public var isSearch: Bool
    public var needsKey: Bool
    /// A key is there, or the provider needs none.
    public var isConfigured: Bool
    /// The key comes from 1Password on the host, so only the host changes it.
    public var isLinked: Bool
    public var check: Check?
    public var checkedAt: Date?

    init?(_ json: JSON) {
      guard let id = json.id.string else { return nil }
      self.id = id
      isSearch = json.role.string == "search"
      needsKey = json.auth.string == "key"
      isConfigured = json.configured.bool ?? false
      isLinked = json.linked.bool ?? false
      check = json.check.string.flatMap(Check.init)
      checkedAt = json.checkedAt.date
    }
  }
  public var picked: String?
  public var usesFirecrawl: Bool
  /// Firecrawl has a key.
  public var canFirecrawl: Bool
  public var searches: [Provider]
  /// The providers that take a key, in the host's order.
  public var keyed: [Provider]
  /// The host cannot reach its key store, so no key can be saved.
  public var isKeyStoreDown: Bool

  init(_ json: JSON) {
    let providers = json.providers.array.compactMap(Provider.init)
    picked = json.search.string
    usesFirecrawl = json.firecrawl.bool ?? false
    canFirecrawl = providers.contains { $0.id == "firecrawl" && $0.isConfigured }
    searches = providers.filter(\.isSearch)
    keyed = providers.filter(\.needsKey)
    isKeyStoreDown = json.keychain.string == "unavailable"
  }

  public func provider(_ id: String) -> Provider? { keyed.first { $0.id == id } ?? searches.first { $0.id == id } }
}

/// The answer to a new key. A rejected key is not saved, and the earlier key stays.
public struct KeySave: Sendable, Equatable {
  public var isSaved: Bool
  public var check: WebProviders.Provider.Check?
  public var providers: WebProviders

  init(_ json: JSON) {
    isSaved = json.saved.bool ?? false
    check = json.check.string.flatMap(WebProviders.Provider.Check.init)
    providers = WebProviders(json.providers)
  }
}
