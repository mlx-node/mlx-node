import LegatoDesk
import LegatoKit
import SwiftUI

struct LanguagesPage: View {
  @Environment(DeskModel.self) private var app

  var body: some View {
    @Bindable var app = app
    let settings = app.settings
    let mac = Locale.preferredLanguages.first ?? "en"
    let first = settings.translateTo ?? mac
    SettingsPageBody(
      intro: "The panel starts with these languages. For one text, you can pick other ones there."
    ) {
      RowGroup("Translate") {
        LanguageRow(
          title: "First language", detail: "Texts are translated into it.",
          none: "Language of the Mac, \(Languages.englishName(mac))", picked: $app.settings.translateTo)
        RowLine()
        SwitchRow(
          title: "Turn back",
          detail: settings.mac.turnsBack
            ? "A text that is in \(Languages.englishName(first)) already goes to the second language."
            : "A text that is in \(Languages.englishName(first)) already stays in it.",
          isOn: $app.settings.mac.turnsBack)
        if settings.mac.turnsBack {
          RowLine()
          LanguageRow(
            title: "Second language", detail: nil, none: "Automatic, \(Languages.englishName(back(settings, first)))",
            picked: $app.settings.translateBack
          )
          .transition(.opacity)
        }
      } note: {
        if settings.mac.turnsBack, let picked = settings.translateBack, isSame(picked, first) {
          ProblemLine(text: "Both languages are the same. Legato picks another second one.", tone: .warning)
        }
      }
      RowGroup("Explanations") {
        LanguageRow(
          title: "Explain in", detail: "Also for Define and for the reasons of Check.",
          none: "Language of the Mac, \(Languages.englishName(mac))", picked: $app.settings.explainIn)
      }
    }
    .motion(Motion.smooth, value: settings.mac.turnsBack)
  }

  /// The second language as the engine finds it, for a text in the first one.
  private func back(_ settings: WritingSettings, _ first: String) -> String {
    var settings = settings
    settings.translateBack = nil
    return Languages.target(for: "", from: first, settings: settings, turnsBack: true)
  }

  /// As the engine sees it: two kinds of English are one language, and two kinds of Chinese are two.
  private func isSame(_ one: String, _ other: String) -> Bool {
    SystemVoices.key(for: one) == SystemVoices.key(for: other)
  }
}

private struct LanguageRow: View {
  let title: String
  let detail: String?
  let none: String
  @Binding var picked: String?

  var body: some View {
    SettingRow(title: title, detail: detail) {
      SelectField(title: title, value: picked.map(Languages.englishName) ?? none, search: "Find a language") {
        [
          MenuGroup([MenuRow(id: "", title: none, isPicked: picked == nil) { picked = nil }]),
          MenuGroup(
            LanguageChoices.all.map { language in
              MenuRow.language(language.tag, language.name, isPicked: language.tag == picked) { picked = language.tag }
            }),
        ]
      }
    }
  }
}
