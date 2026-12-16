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
    public var id: String { email }

    public func isOn(_ mode: ChatMode) -> Bool { mode == .chat ? useInChat : useInWork }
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
        useInWork: account.useInWork.bool ?? false)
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
  public struct Search: Sendable, Equatable, Identifiable {
    public var id: String
    /// A key is there, or the provider needs none.
    public var isConfigured: Bool
  }
  public var picked: String?
  public var usesFirecrawl: Bool
  /// Firecrawl has a key.
  public var canFirecrawl: Bool
  public var searches: [Search]

  init(_ json: JSON) {
    picked = json.search.string
    usesFirecrawl = json.firecrawl.bool ?? false
    canFirecrawl = json.providers.array.contains { $0.id.string == "firecrawl" && $0.configured.bool == true }
    searches = json.providers.array.compactMap { provider in
      guard let id = provider.id.string, provider.role.string == "search" else { return nil }
      return Search(id: id, isConfigured: provider.configured.bool ?? false)
    }
  }
}
