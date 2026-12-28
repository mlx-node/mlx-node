/// Finds the keyword of an action, such as `/short`, before the cursor.
public enum KeywordTrigger {
  /// The place in `keywords` of the one that stands before the cursor as a word of its own.
  public static func match(_ keywords: [String?], before: String) -> Int? {
    let word = String(before.reversed().prefix { !$0.isWhitespace }.reversed()).lowercased()
    guard !word.isEmpty else { return nil }
    return keywords.firstIndex { keyword in
      guard let keyword = keyword?.lowercased(), !keyword.isEmpty else { return false }
      if keyword == word { return true }
      // Chinese and Japanese have no space before it. A keyword that starts with a letter needs one.
      guard word.hasSuffix(keyword), keyword.first?.isLetter == false else { return false }
      return word.dropLast(keyword.count).last.map(WordScanner.isIdeograph) ?? false
    }
  }

  /// How many characters go out of the text before the action runs: the keyword and the space before it.
  public static func length(of keyword: String, before: String) -> Int {
    let rest = before.dropLast(keyword.count)
    return keyword.count + (rest.last == " " ? 1 : 0)
  }
}
