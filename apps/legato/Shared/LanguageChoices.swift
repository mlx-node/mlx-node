import LegatoKit
import SwiftUI

/// The languages that a picker offers, by their English name.
nonisolated enum LanguageChoices {
  static let all: [(tag: String, name: String)] = [
    "ar", "bg", "ca", "cs", "da", "de", "el", "en", "es", "fi", "fr", "he", "hi", "hr", "hu", "id", "it", "ja", "ko",
    "ms", "nb", "nl", "pl", "pt-BR", "pt-PT", "ro", "ru", "sk", "sv", "th", "tr", "uk", "vi", "zh-Hans", "zh-Hant",
  ].map { ($0, Languages.englishName($0)) }.sorted { $0.1 < $1.1 }

  /// The tag of the list that `tag` means, such as "en" for "en-US".
  static func known(_ tag: String) -> String? {
    if all.contains(where: { $0.tag == tag }) { return tag }
    let language = Locale.Language(identifier: tag)
    guard let code = language.languageCode?.identifier else { return nil }
    let full = Locale.Language(identifier: language.maximalIdentifier)
    let names = [code, "\(code)-\(full.region?.identifier ?? "")", "\(code)-\(full.script?.identifier ?? "")"]
    return names.first { name in all.contains { $0.tag == name } }
  }
}

#if os(iOS)
  /// The rows of a language picker. `none` is the title of the row for "no language picked".
  struct LanguageRows: View {
    var none: String?

    var body: some View {
      if let none {
        Text(none).tag(String?.none)
        Divider()
      }
      ForEach(LanguageChoices.all, id: \.tag) { language in Text(language.name).tag(String?.some(language.tag)) }
    }
  }
#endif
