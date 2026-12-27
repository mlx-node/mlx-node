import Foundation
import LegatoKit

/// What a person needs to know about a company before it gets their text or gives them a key.
extension Provider {
  var keyPage: URL? {
    switch self {
    case .portato: nil
    case .claude: URL(string: "https://platform.claude.com/settings/keys")
    case .openAI: URL(string: "https://platform.openai.com/api-keys")
    case .gemini: URL(string: "https://aistudio.google.com/apikey")
    }
  }

  var policyPage: URL? {
    switch self {
    case .portato: nil
    case .claude: URL(
        string: "https://privacy.claude.com/en/articles/7996866-how-long-do-you-store-my-organization-s-data")
    case .openAI: URL(string: "https://openai.com/enterprise-privacy/")
    case .gemini: URL(string: "https://ai.google.dev/gemini-api/terms")
    }
  }

  /// What goes to a company, for the question on the iPhone and on the Mac.
  static let sentWords = """
    The text that you work on, what you ask for, your rules, and your words to keep. A check also sends what \
    “Write it this way” puts in, such as an address for its short form.
    """

  /// Without numbers of days, because they change.
  var keptWords: String {
    let words = "\(company) can keep a text for some weeks, to look for abuse."
    return self == .claude
      ? "\(words) One that seems to break its rules can stay for years, and people there can look at it."
      : "\(words) People there can look at a text that stands out."
  }

  /// Nil: all keys of the company are the same in this.
  var freeKeyWords: String? {
    guard self == .gemini else { return nil }
    return """
      Google can use the texts to improve its products, and people can read them for that. With a paid key it does not.
      """
  }

  /// What is wrong with a key that the person types or pastes. Nil: it can be one.
  func hint(for key: String) -> String? {
    if key.isEmpty { return nil }
    if key.contains(where: \.isWhitespace) { return "A key has no space in it." }
    if let owner = Provider.allCases.first(where: { $0 != self && $0.isOwner(of: key) }) {
      return "This looks like a key of \(owner.name)."
    }
    switch self {
    case .claude where !isStart("sk-ant-", of: key): return "A key of Claude starts with sk-ant-."
    case .openAI where !isStart("sk-", of: key): return "A key of OpenAI starts with sk-."
    default: return nil
    }
  }

  func canBeKey(_ key: String) -> Bool { key.count >= 20 && hint(for: key) == nil }

  private func isOwner(of key: String) -> Bool {
    switch self {
    case .portato: false
    case .claude: key.hasPrefix("sk-ant-")
    case .openAI: key.hasPrefix("sk-") && !key.hasPrefix("sk-ant-") && key.count > 7
    case .gemini: key.hasPrefix("AIza")
    }
  }

  /// Also for a key of which only the first letters are typed.
  private func isStart(_ start: String, of key: String) -> Bool { key.hasPrefix(start) || start.hasPrefix(key) }
}
