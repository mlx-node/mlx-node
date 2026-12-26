import Foundation

/// One thing that a person can do with a text: a built-in one that they can change, or one of their own.
public struct WritingAction: Codable, Sendable, Identifiable, Hashable {
  public enum Result: String, Codable, Sendable {
    /// The new text takes the place of the old one.
    case replace
    /// The answer is about the text. It shows, and it never goes into the message.
    case note
  }

  /// The id of a built-in action (``Builtin``), or a UUID.
  public var id: String
  public var name: String
  /// An SF Symbol.
  public var symbol: String
  /// What the model must do, in the words of the person.
  public var instruction: String
  /// A word such as `/short`. When it stands before the cursor, the keyboard offers the action first.
  public var keyword: String?
  public var result: Result
  public var isOn: Bool

  public init(
    id: String = UUID().uuidString, name: String, symbol: String = "sparkles", instruction: String,
    keyword: String? = nil, result: Result = .replace, isOn: Bool = true
  ) {
    self.id = id
    self.name = name
    self.symbol = symbol
    self.instruction = instruction
    self.keyword = keyword
    self.result = result
    self.isOn = isOn
  }

  public enum Builtin: String, CaseIterable, Sendable {
    case improve, shorten, friendly, formal, confident, simple, write, translate, tone, explain, define
  }
  public var builtin: Builtin? { Builtin(rawValue: id) }
  /// For a text that the person reads and did not write. It has no place where they write, such as the keyboard.
  public var isForReading: Bool { builtin == .explain || builtin == .define }
  /// It is on, and it says what to do. A new action has no instruction until the person writes one.
  public var isOffered: Bool { isOn && !instruction.allSatisfy(\.isWhitespace) }

  /// Offered in a place where the person writes a text of their own.
  public var isOfferedForWriting: Bool { isOffered && !isForReading }
}

/// The words that a person cares about.
public struct WordList: Codable, Sendable, Hashable {
  public struct Replacement: Codable, Sendable, Hashable, Identifiable {
    public var id: String
    /// What the person writes by mistake, or a short form. Compared without case.
    public var from: String
    public var to: String
    public init(id: String = UUID().uuidString, from: String, to: String) {
      self.id = id
      self.from = from
      self.to = to
    }
  }

  /// Names and terms that nothing changes and no check marks.
  public var keep: [String]
  public var replacements: [Replacement]

  public init(keep: [String] = [], replacements: [Replacement] = []) {
    self.keep = keep
    self.replacements = replacements
  }
}

extension WritingAction {
  public init(from decoder: any Decoder) throws {
    let values = try decoder.container(keyedBy: CodingKeys.self)
    let id: String = try values.decode(String.self, forKey: .id)
    let standard = Builtin(rawValue: id).map(Self.standard)
    // An own action without its words does nothing, so the list drops it.
    let instruction = try standard?.instruction ?? values.decode(String.self, forKey: .instruction)
    // An absent keyword is one that the person removed.
    self.init(
      id: id, name: values.value(.name, or: standard?.name ?? instruction),
      symbol: values.value(.symbol, or: standard?.symbol ?? "sparkles"),
      instruction: values.value(.instruction, or: instruction), keyword: values.optional(.keyword),
      result: values.value(.result, or: standard?.result ?? .replace), isOn: values.value(.isOn, or: true))
  }

  /// `saved` with the built-in actions that it does not know yet, each one after the one that ships before it.
  static func withEachBuiltin(_ saved: [WritingAction]) -> [WritingAction] {
    var ids: Set<String> = []
    var actions = saved.filter { ids.insert($0.id).inserted }
    var place = 0
    for builtin in Builtin.allCases {
      if let known = actions.firstIndex(where: { $0.id == builtin.rawValue }) {
        place = known + 1
      } else {
        actions.insert(standard(builtin), at: place)
        place += 1
      }
    }
    return actions
  }
}

extension WordList {
  public init(from decoder: any Decoder) throws {
    let values = try decoder.container(keyedBy: CodingKeys.self)
    self.init(keep: values.list(.keep) ?? [], replacements: values.list(.replacements) ?? [])
  }
}

extension WordList.Replacement {
  public init(from decoder: any Decoder) throws {
    let values = try decoder.container(keyedBy: CodingKeys.self)
    self.init(
      id: values.value(.id, or: UUID().uuidString), from: try values.decode(String.self, forKey: .from),
      to: try values.decode(String.self, forKey: .to))
  }
}
