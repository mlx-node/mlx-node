import LegatoKit
import SwiftUI

struct CheckingPage: View {
  @Environment(AppModel.self) private var app

  var body: some View {
    @Bindable var store = app.store
    GroupPage(title: "Checking") {
      RowGroup {
        SwitchRow(
          title: "Check while I type", detail: "Off: you tap the mark for a check. While its cards are open, a tap in another sentence checks that one.",
          isOn: $store.settings.checksWhileTyping)
      }
      RowGroup("How much") {
        ForEach(CheckLevel.allCases, id: \.self) { level in
          if level != CheckLevel.allCases.first { RowLine() }
          LevelRow(level: level, isPicked: store.settings.level == level) { store.settings.level = level }
        }
      }
      .sensoryFeedback(.selection, trigger: store.settings.level)
      RowGroup("Languages") {
        MenuRow(title: "English", value: store.settings.english.name, picked: $store.settings.english) {
          ForEach(EnglishVariant.allCases, id: \.self) { Text($0.name) }
        }
        RowLine()
        LanguageRow(title: "Reasons in", none: "Device language", picked: $store.settings.explainIn)
      } note: {
        Text("A check works in every language that the model knows. It finds the language of each text by itself.")
      }
      RowGroup("Translate") {
        LanguageRow(title: "Into", none: "Device language", picked: $store.settings.translateTo)
        RowLine()
        LanguageRow(title: "The way back", none: "Automatic", picked: $store.settings.translateBack)
      } note: {
        Text("A text that is in the first language already goes into the second one.")
      }
    }
  }
}

private struct LanguageRow: View {
  let title: String
  let none: String
  @Binding var picked: String?

  var body: some View {
    MenuRow(title: title, value: picked.map(Languages.englishName) ?? none, picked: $picked) {
      LanguageRows(none: none)
    }
  }
}

/// A level with a sentence that shows what it does.
private struct LevelRow: View {
  let level: CheckLevel
  let isPicked: Bool
  let pick: () -> Void

  private var pieces: [Correction.Piece] {
    switch level {
    case .standard:
      [.init(.same, "She "), .init(.removed, "dont"), .init(.added, "doesn't"), .init(.same, " know it yet.")]
    case .thorough:
      [
        .init(.removed, "Due to the fact that"), .init(.added, "Because"), .init(.same, " the train was late, we "),
        .init(.removed, "was"), .init(.added, "were"), .init(.same, " late too."),
      ]
    }
  }

  var body: some View {
    Button(action: pick) {
      VStack(alignment: .leading, spacing: 10) {
        HStack(alignment: .firstTextBaseline, spacing: 12) {
          Image(systemName: isPicked ? "largecircle.fill.circle" : "circle").iconColumn(22)
            .contentTransition(.symbolEffect(.replace))
            .foregroundStyle(isPicked ? Theme.foreground : Theme.tertiary)
          VStack(alignment: .leading, spacing: 2) {
            Text(level.name).font(.ui(.subheadline, .medium))
            Text(
              level == .standard
                ? "Mistakes only." : "Mistakes, and a clearer wording where a sentence is hard to follow."
            )
              .font(.ui(.footnote)).foregroundStyle(Theme.secondary)
          }
        }
        DiffText(pieces: pieces).font(.ui(.subheadline)).lineSpacing(3)
          .padding(12)
          .frame(maxWidth: .infinity, alignment: .leading)
          .well()
      }
      .multilineTextAlignment(.leading)
      .padding(16)
      .contentShape(.rect)
    }
    .buttonStyle(.plain)
    .accessibilityAddTraits(isPicked ? .isSelected : [])
  }
}

struct RulesPage: View {
  @Environment(AppModel.self) private var app

  private static let examples = ["Write the numbers up to ten as words.", "Say “you”, and never “one”."]

  var body: some View {
    @Bindable var store = app.store
    GroupPage(title: "Your rules") {
      Text("Rules for every check and every action, in your own words. One on each line reads best.")
        .foregroundStyle(Theme.secondary)
      TextBox(
        label: "Your rules", prompt: "Write a rule", text: $store.settings.rules, lines: 7...20)
      RowGroup("For example") {
        ForEach(Self.examples, id: \.self) { example in
          if example != Self.examples.first { RowLine() }
          let isIn = store.settings.rules.contains(example)
          Button {
            let rules = store.settings.rules.trimmingCharacters(in: .whitespacesAndNewlines)
            store.settings.rules = rules.isEmpty ? example : rules + "\n" + example
          } label: {
            HStack(spacing: 12) {
              Text(example).multilineTextAlignment(.leading).frame(maxWidth: .infinity, alignment: .leading)
              Image(systemName: isIn ? "checkmark" : "plus").foregroundStyle(Theme.tertiary)
                .contentTransition(.symbolEffect(.replace))
            }
            .row()
          }
          .buttonStyle(.row)
          .disabled(isIn)
          .accessibilityHint(isIn ? "" : "Adds the rule")
        }
      }
    }
  }
}

struct KeyboardPage: View {
  @Environment(AppModel.self) private var app

  var body: some View {
    @Bindable var store = app.store
    GroupPage(title: "Keyboard") {
      RowGroup {
        MenuRow(
          title: "Layout", value: store.settings.keyboard.layout.name, picked: $store.settings.keyboard.layout
        ) {
          ForEach(KeyboardSettings.Layout.allCases, id: \.self) { Text($0.name) }
        }
      }
      RowGroup("While you type") {
        SwitchRow(title: "Correct words", isOn: $store.settings.keyboard.correctsWords)
        RowLine()
        SwitchRow(title: "Capital at the start of a sentence", isOn: $store.settings.keyboard.capitalizes)
        RowLine()
        SwitchRow(title: "Two spaces make a period", isOn: $store.settings.keyboard.doubleSpaceIsPeriod)
      }
      RowGroup("Under your finger") {
        SwitchRow(title: "Show the letter above the key", isOn: $store.settings.keyboard.showsKeyPreview)
        RowLine()
        SwitchRow(title: "Vibration", isOn: $store.settings.keyboard.haptics)
        RowLine()
        SwitchRow(title: "Clicks", isOn: $store.settings.keyboard.clicks)
      } note: {
        Text(
          """
          Vibration and clicks need Full Access. Clicks also follow Settings › Sounds & Haptics › Keyboard Feedback.
          """)
      }
    }
  }
}

struct PrivacyPage: View {
  private let facts: [(symbol: String, title: String, text: String)] = [
    ("key", "Your keys", "In the Keychain of this device. No backup and no other device gets them."),
    ("slider.horizontal.3", "Settings, actions and words", "In one file that the app and its keyboard share."),
    (
      "doc.text", "Your texts",
      "In the app's own folder, closed while the device is locked. The keyboard cannot read them."
    ),
    (
      "keyboard", "What you type in other apps",
      "Legato keeps none of it. A checked sentence stays in memory until the keyboard closes."
    ),
    (
      "arrow.up.forward", "What leaves the device",
      """
      Only the text that you check or rewrite, with your rules and words. It goes straight to the model that you \
      picked.
      """
    ),
  ]

  var body: some View {
    GroupPage(title: "Privacy") {
      Text("Legato has no account and no server, and it collects nothing about you.").foregroundStyle(Theme.secondary)
      RowGroup {
        ForEach(facts, id: \.title) { fact in
          if fact.title != facts.first?.title { RowLine().padding(.leading, 52) }
          HStack(alignment: .firstTextBaseline, spacing: 12) {
            Image(systemName: fact.symbol).iconColumn(24).foregroundStyle(Theme.secondary).accessibilityHidden(true)
            VStack(alignment: .leading, spacing: 3) {
              Text(fact.title).font(.ui(.subheadline, .medium))
              Text(fact.text).font(.ui(.footnote)).foregroundStyle(Theme.secondary)
                .fixedSize(horizontal: false, vertical: true)
            }
          }
          .row()
          .accessibilityElement(children: .combine)
        }
      }
    }
  }
}
