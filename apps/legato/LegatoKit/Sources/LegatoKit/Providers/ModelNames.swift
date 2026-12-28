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

/// The name of an open model for a person.
enum ModelTitle {
  /// "Qwen 4 35B-A3B" for `Qwen4-35B-A3B`, and "Hy 4 Flash" for `hy4-flash`. The sizes stay together.
  static func words(_ base: String) -> String {
    var words: [String] = []
    var endsWithSize = false
    for part in (base.split(separator: "/").last ?? "").split(separator: "-").map(String.init) {
      if isSize(part) {
        if endsWithSize { words[words.count - 1] += "-\(part.uppercased())" } else { words.append(part.uppercased()) }
        endsWithSize = true
        continue
      }
      endsWithSize = false
      // A short word such as "it" is no name.
      words += words.isEmpty ? family(part) : [part.count > 2 ? capital(part) : part]
    }
    return words.isEmpty ? base : words.joined(separator: " ")
  }

  /// "Qwen", "3.8" for `Qwen3.8`.
  private static func family(_ word: String) -> [String] {
    let name = word.prefix { !$0.isNumber }, version = word.dropFirst(name.count)
    let isVersion = !version.isEmpty && version.allSatisfy { $0.isNumber || $0 == "." }
    return name.isEmpty || !isVersion ? [capital(word)] : [capital(String(name)), String(version)]
  }

  /// How many parameters: `35B`, `a3b`, `1.2B`, `E4B`, `270M`.
  private static func isSize(_ word: String) -> Bool {
    let word = word.lowercased()
    guard word.hasSuffix("b") || word.hasSuffix("m") else { return false }
    let number = word.dropFirst(word.hasPrefix("a") || word.hasPrefix("e") ? 1 : 0).dropLast()
    return number.first?.isNumber == true && number.allSatisfy { $0.isNumber || $0 == "." }
  }

  private static func capital(_ word: String) -> String { word.prefix(1).uppercased() + word.dropFirst() }
}
