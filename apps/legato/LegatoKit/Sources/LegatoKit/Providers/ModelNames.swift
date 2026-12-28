import Foundation

extension Provider {
  /// A name that a person can read for the id of a model, such as "Claude Sonnet 5.6" for `claude-sonnet-5-6`. For the
  /// time before the list of the models came: it has the real names.
  func modelName(_ id: String) -> String {
    switch self {
    case .portato: return id
    case .openAI: return OpenAIModel.info(id)?.name ?? id
    case .claude, .gemini: break
    }
    var words: [String] = []
    for part in id.split(separator: "-").map(String.init) {
      let isNumber = part.allSatisfy(\.isNumber)
      // The day of a version.
      if isNumber, part.count > 4 { continue }
      if isNumber, let last = words.last, last.allSatisfy(\.isNumber) {
        words[words.count - 1] = "\(last).\(part)"
      } else if part == "lite", words.last == "Flash" {
        words[words.count - 1] = "Flash-Lite"
      } else {
        words.append(part.prefix(1).uppercased() + part.dropFirst())
      }
    }
    return words.joined(separator: " ")
  }
}
