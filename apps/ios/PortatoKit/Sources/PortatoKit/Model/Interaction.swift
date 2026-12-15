import Foundation

/// An open request of the agent that waits for the person.
public struct Interaction: Sendable, Equatable, Identifiable {
  public enum Body: Sendable, Equatable {
    case permission(PermissionAsk)
    /// Markdown.
    case plan(String)
    case question(QuestionAsk)
    case mcp(McpAsk)
    case web(WebAsk)
    case browser(BrowserAsk)
    /// The password stays on the host, so only the host can answer this one.
    case login(LoginAsk)
    case unknown(String)
  }
  public var id: String
  public var toolCallId: String
  public var openedAt: Date
  /// The helper agent that asks; nil for the conversation's own agent.
  public var from: String?
  /// The workflow run of that helper.
  public var fromRun: String?
  /// The folder of that helper when it is not the Work folder.
  public var fromFolder: String?
  public var body: Body

  public init?(_ json: JSON) {
    guard let id = json.id.string else { return nil }
    self.id = id
    toolCallId = json.toolCallId.string ?? ""
    openedAt = json.openedAt.date ?? .now
    from = json.from.label.string
    fromRun = json.from.run.string
    fromFolder = json.from.cwd.string
    switch json.kind.string {
    case "permission": body = .permission(PermissionAsk(json))
    case "plan": body = .plan(json.plan.string ?? "")
    case "question": body = .question(QuestionAsk(json))
    case "mcp-input": body = .mcp(McpAsk(json))
    case "web": body = .web(WebAsk(json))
    case "browser": body = .browser(BrowserAsk(json))
    case "login": body = .login(LoginAsk(json))
    default: body = .unknown(json.kind.string ?? "")
    }
  }
}

public struct PermissionAsk: Sendable, Equatable {
  public enum Access: String, Sendable { case bash, edit, mcp, other }
  public struct Option: Sendable, Equatable, Identifiable {
    public enum Kind: String, Sendable { case allowOnce = "allow_once", allowAlways = "allow_always", rejectOnce = "reject_once" }
    public var id: String
    public var kind: Kind
    public var name: String
  }
  /// The part of a call that asks in Auto. `part` is empty when the cause names none.
  public struct AutoAskDetail: Sendable, Equatable {
    public var part: String
    /// Other commands of the call that ask too.
    public var more: Int
    public var cause: String?
  }
  /// The call starts the PDF tool on a PDF of this conversation.
  public struct PdfRead: Sendable, Equatable {
    public var name: String
    public var pages: Int
    public var readers: Int
  }
  public var toolName: String
  public var access: Access
  public var title: String
  public var titleCut: Bool
  public var input: String
  public var command: String?
  public var path: String?
  public var resolvedPath: String?
  public var landingUnknown: Bool
  public var options: [Option]
  /// `installs`, `credentials`, `prints-secrets`, `deletes`, `elevated`, `outside-folder`, `provider-jobs`, `unchecked`.
  public var flags: [String]
  /// Why a call still asks in Auto.
  public var autoAsk: String?
  public var autoAskDetail: AutoAskDetail?
  /// The card opened in Bypass: the app cannot read the command, and the folder has never-allow rules.
  public var neverUnread: Bool
  public var pdfRead: PdfRead?
  /// The words that a never-allow rule would keep.
  public var neverShort: String?
  public var neverExact: String?

  init(_ json: JSON) {
    toolName = json.toolName.string ?? ""
    access = json.access.string.flatMap(Access.init) ?? .other
    title = json.title.string ?? ""
    titleCut = json.titleCut.bool ?? false
    input = json.input.string ?? ""
    command = json.command.string
    path = json.path.string
    resolvedPath = json.resolvedPath.string
    landingUnknown = json.landingUnknown.bool ?? false
    options = json.options.array.compactMap { option in
      guard let id = option.optionId.string, let kind = option.kind.string.flatMap(Option.Kind.init) else { return nil }
      return Option(id: id, kind: kind, name: option.name.string ?? "")
    }
    flags = json.flags.array.compactMap(\.string)
    autoAsk = json.autoAsk.string
    let detail = json.autoAskDetail
    autoAskDetail = detail.object.map { _ in
      AutoAskDetail(part: detail.part.string ?? "", more: detail.more.int ?? 0, cause: detail.cause.string)
    }
    neverUnread = json.neverUnread.bool ?? false
    pdfRead = json.pdfRead.name.string.map {
      PdfRead(name: $0, pages: json.pdfRead.pages.int ?? 0, readers: json.pdfRead.readers.int ?? 0)
    }
    neverShort = json.never.short.string
    neverExact = json.never.exact.string
  }

  public func option(_ kind: Option.Kind) -> Option? { options.first { $0.kind == kind } }
}

public struct QuestionAsk: Sendable, Equatable {
  public struct Question: Sendable, Equatable {
    public struct Option: Sendable, Equatable {
      public var label: String
      public var description: String
      public var preview: String?
    }
    public var text: String
    public var multi: Bool
    public var options: [Option]
  }
  public var planMode: Bool
  public var questions: [Question]

  init(_ json: JSON) {
    planMode = json.planMode.bool ?? false
    questions = json.questions.array.map { question in
      Question(
        text: question.text.string ?? "", multi: question.multi.bool ?? false,
        options: question.options.array.map {
          Question.Option(
            label: $0.label.string ?? "", description: $0.description.string ?? "", preview: $0.preview.string)
        })
    }
  }
}

public struct McpAsk: Sendable, Equatable {
  public struct Field: Sendable, Equatable, Identifiable {
    public enum Kind: Sendable, Equatable {
      /// `format`: `email`, `uri`, `date`, `date-time`.
      case text(format: String?, initial: String)
      case number(isInteger: Bool, initial: String)
      case toggle(initial: Bool)
      case choice(options: [String], initial: Int?)
      case choices(options: [String], initial: [Int])
    }
    public var id: Int
    public var title: String
    public var description: String?
    public var required: Bool
    public var kind: Kind
  }
  public enum Content: Sendable, Equatable {
    case form(fields: [Field], leftOut: Int)
    case link(url: String, host: String, secure: Bool, lookalike: Bool)
    /// The request cannot be shown, so only Decline is offered.
    case unusable
  }
  public var server: String
  public var message: String
  public var content: Content
  /// Why the request is unusable: `schema`, `field` or `address`.
  public var unusableReason: String?
  /// The workflow run that the request belongs to.
  public var run: String?

  init(_ json: JSON) {
    server = json.server.string ?? ""
    message = json.message.string ?? ""
    unusableReason = json.unusable.string
    run = json.run.string
    if let url = json.link.url.string {
      content = .link(
        url: url, host: json.link.host.string ?? "", secure: json.link.secure.bool ?? false,
        lookalike: json.link.lookalike.bool ?? false)
      return
    }
    guard json.unusable.isNull, json.form.object != nil else {
      content = .unusable
      return
    }
    var fields: [Field] = []
    for (index, field) in json.form.fields.array.enumerated() {
      let labels = field.options.array.map { $0.label.string ?? "" }
      let kind: Field.Kind
      switch field.type.string {
      case "text": kind = .text(format: field.format.string, initial: field.initial.string ?? "")
      case "number": kind = .number(isInteger: false, initial: field.initial.string ?? "")
      case "integer": kind = .number(isInteger: true, initial: field.initial.string ?? "")
      case "boolean": kind = .toggle(initial: field.initial.bool ?? false)
      case "choice": kind = .choice(options: labels, initial: field.initial.int)
      case "choices": kind = .choices(options: labels, initial: field.initial.array.compactMap(\.int))
      default:
        content = .unusable
        return
      }
      fields.append(
        Field(
          id: index, title: field.title.string ?? field.name.string ?? "", description: field.description.string,
          required: field.required.bool ?? false, kind: kind))
    }
    content = .form(fields: fields, leftOut: json.form.leftOut.int ?? 0)
  }
}

public struct WebAsk: Sendable, Equatable {
  public struct Argument: Sendable, Equatable {
    public var name: String
    public var value: String
  }
  public var isSearch: Bool
  public var provider: String
  public var host: String?
  /// The search words or the address.
  public var main: String?
  public var other: [Argument]

  init(_ json: JSON) {
    isSearch = json.tool.string == "search"
    provider = json.provider.string ?? ""
    host = json.host.string
    main = json.main.string
    other = json.other.array.map { Argument(name: $0.name.string ?? "", value: $0.value.string ?? "") }
  }
}

public struct BrowserAsk: Sendable, Equatable {
  public enum Ask: String, Sendable { case act, open, type }
  public var ask: Ask
  public var origin: String
  public var action: String
  public var exact: String?

  init(_ json: JSON) {
    ask = json.ask.string.flatMap(Ask.init) ?? .act
    origin = json.origin.string ?? ""
    action = json.action.string ?? ""
    exact = json.exact.string
  }
}

public struct LoginAsk: Sendable, Equatable {
  public var site: String
  public var title: String
  public var username: String?

  init(_ json: JSON) {
    site = json.site.string ?? ""
    title = json.title.string ?? ""
    username = json.username.string
  }
}

public enum InteractionAnswer: Sendable, Equatable {
  public enum McpValue: Sendable, Equatable {
    case none
    case text(String)
    case toggle(Bool)
    case pick(Int)
    case picks([Int])
  }
  public struct Picks: Sendable, Equatable {
    public var picks: [Int]
    public var other: String?
    public init(picks: [Int], other: String? = nil) {
      self.picks = picks
      self.other = other
    }
  }
  public enum Web: String, Sendable { case allow, always, deny }

  case option(String)
  /// Denies the call and lets the agent go on with the note.
  case deny(note: String)
  case neverAllow(exact: Bool)
  case plan(approved: Bool, feedback: String?)
  /// One item per question; nil for a question without an answer.
  case answers([Picks?])
  case skipQuestions
  /// Plan mode: the agent talks about the questions before it goes on.
  case discuss([Picks?])
  /// Plan mode: the agent writes the plan with the answers that it has.
  case planNow([Picks?])
  case web(Web)
  case browser(allow: Bool)
  case mcpAccept([McpValue])
  case mcpDecline

  private static func json(_ answers: [Picks?]) -> JSON {
    .array(
      answers.map { answer in
        guard let answer else { return .null }
        var item: [String: JSON] = ["picks": .array(answer.picks.map { .number(Double($0)) })]
        if let other = answer.other { item["other"] = .string(other) }
        return .object(item)
      })
  }

  /// The host refuses a body with any other field.
  public var body: JSON {
    switch self {
    case .option(let id): return ["optionId": .string(id)]
    case .deny(let note): return ["optionId": "reject-once", "note": .string(note)]
    case .neverAllow(let exact): return ["never": exact ? "exact" : "short"]
    case .plan(let approved, let feedback):
      var body: [String: JSON] = ["decision": approved ? "approved" : "rejected"]
      if let feedback { body["feedback"] = .string(feedback) }
      return .object(body)
    case .answers(let answers): return ["answers": Self.json(answers)]
    case .discuss(let answers): return ["reply": "discuss", "answers": Self.json(answers)]
    case .planNow(let answers): return ["reply": "plan-now", "answers": Self.json(answers)]
    case .skipQuestions: return ["reply": "skip"]
    case .web(let answer): return ["web": .string(answer.rawValue)]
    case .browser(let allow): return ["browser": allow ? "allow" : "deny"]
    case .mcpDecline: return ["mcp": "decline"]
    case .mcpAccept(let values):
      return [
        "mcp": "accept",
        "values": .array(
          values.map { value in
            switch value {
            case .none: .null
            case .text(let text): .string(text)
            case .toggle(let on): .bool(on)
            case .pick(let index): .number(Double(index))
            case .picks(let indexes): .array(indexes.map { .number(Double($0)) })
            }
          }),
      ]
    }
  }
}

/// What the host said to an answer.
public struct AnswerResult: Sendable, Equatable {
  /// Why the host refused one value of an MCP form. `bound` is the number that a limit names.
  public struct FieldError: Sendable, Equatable {
    /// `required`, `integer`, `number`, `email`, `uri`, `date`, `dateTime`, `minLength`, `maxLength`, `min`, `max`,
    /// `minItems`, `maxItems`.
    public var code: String
    public var bound: Double?
  }
  /// The refused fields by their index. The card stays open while there is one.
  public var fieldErrors: [Int: FieldError] = [:]
  /// After a never-allow answer: whether the host kept the rule. It denied the call in both cases.
  public var neverSaved: Bool?

  init(_ json: JSON) {
    for (index, field) in json.fields.array.enumerated() {
      guard let code = field.code.string else { continue }
      fieldErrors[index] = FieldError(code: code, bound: field.n.double)
    }
    neverSaved = json.never.saved.bool
  }
}
