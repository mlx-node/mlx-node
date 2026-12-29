import LegatoKit
import SwiftUI

/// The person's own words and rules, and how much a check does.
struct WordsPage: View {
  @Environment(DeskModel.self) private var app

  var body: some View {
    @Bindable var app = app
    SettingsPageBody(intro: "They count for every action, with every model.") {
      KeepSection(words: $app.settings.words.keep)
      ReplaceSection(rows: $app.settings.words.replacements)
      RulesSection(rules: $app.settings.rules)
      RowGroup("Check") {
        ForEach(CheckLevel.allCases, id: \.self) { level in
          if level != CheckLevel.allCases.first { RowLine() }
          ChoiceRow(
            title: level.name,
            detail: level == .standard
              ? "Mistakes only." : "Mistakes, and a clearer wording where a sentence is hard to follow.",
            isPicked: app.settings.level == level, presses: true
          ) { app.settings.level = level }
        }
        RowLine()
        SettingRow(title: "English") {
          SelectField(title: "English", value: app.settings.english.name) {
            [
              MenuGroup(
                EnglishVariant.allCases.map { kind in
                  MenuRow(id: kind, title: kind.name, isPicked: kind == app.settings.english) {
                    app.settings.english = kind
                  }
                })
            ]
          }
        }
      }
    }
  }
}

private struct KeepSection: View {
  @Binding var words: [String]
  @State private var draft = ""
  @FocusState private var isFocused: Bool

  var body: some View {
    VStack(alignment: .leading, spacing: 10) {
      GroupLabel(title: "Words to keep").padding(.horizontal, 4)
      FieldBox {
        TextField("Word", text: $draft, prompt: Text("Add a name or a term").foregroundStyle(Theme.tertiary))
          .autocorrectionDisabled()
          .focused($isFocused)
          .onSubmit(add)
          // A pasted list has one word on each line.
          .onChange(of: draft) { if draft.contains(where: \.isNewline) { add() } }
      } end: {
        Button("Add", action: add).buttonStyle(.portato(.plain, wide: false, scales: true))
          .disabled(draft.allSatisfy(\.isWhitespace))
      }
      if !words.isEmpty {
        FlowLayout(spacing: 6) {
          ForEach(words, id: \.self) { word in
            WordChip(word: word) { words.removeAll { $0 == word } }
              .transition(.scale(scale: 0.9).combined(with: .opacity))
          }
        }
      }
      Text("Names and terms that no check marks and no action changes. A pasted list has one word on each line.")
        .font(.ui(.footnote)).foregroundStyle(Theme.secondary).padding(.horizontal, 4)
        .fixedSize(horizontal: false, vertical: true)
    }
    .motion(Motion.press, value: words)
  }

  private func add() {
    let new = WordList.new(in: draft, known: words)
    if !new.isEmpty { words = new + words }
    draft = ""
    isFocused = true
  }
}

private struct WordChip: View {
  let word: String
  let remove: () -> Void

  var body: some View {
    HStack(spacing: 2) {
      Text(word).padding(.leading, 10).padding(.vertical, 5)
      Button(action: remove) {
        LegatoIcon("xmark", size: 13).foregroundStyle(Theme.tertiary)
          .frame(minWidth: 26, minHeight: Theme.reach).contentShape(.rect)
      }
      .buttonStyle(.row)
      .accessibilityLabel("Remove \(word)")
    }
    .card(radius: Theme.wellRadius)
  }
}

private struct ReplaceSection: View {
  @Binding var rows: [WordList.Replacement]
  @State private var from = ""
  @State private var to = ""
  @FocusState private var field: Field?

  private enum Field { case from, to }

  var body: some View {
    RowGroup("Write it this way") {
      HStack(spacing: 10) {
        input("You write", label: "What you write", text: $from, field: .from)
        LegatoIcon("arrow.forward", size: 14).foregroundStyle(Theme.tertiary)
        input("It becomes", label: "What it becomes", text: $to, field: .to)
        Button("Add", action: add).buttonStyle(.portato(.plain, wide: false, scales: true))
          .disabled(WordList.adding(from, to, to: rows) == nil)
      }
      .padding(.leading, 14)
      .padding(.trailing, 4)
      .frame(minHeight: 42)
      ForEach(rows) { row in
        RowLine()
        ReplaceRow(row: row) { rows.removeAll { $0.id == row.id } }.transition(.opacity)
      }
    } note: {
      Text("When you write the first one, Check offers the second one.")
    }
    .motion(Motion.smooth, value: rows)
  }

  private func input(_ prompt: String, label: String, text: Binding<String>, field own: Field) -> some View {
    TextField(label, text: text, prompt: Text(prompt).foregroundStyle(Theme.tertiary))
      .textFieldStyle(.plain)
      .autocorrectionDisabled()
      .focused($field, equals: own)
      .onSubmit { if own == .from { field = .to } else { add() } }
  }

  private func add() {
    guard let new = WordList.adding(from, to, to: rows) else { return }
    rows = new
    (from, to, field) = ("", "", .from)
  }
}

private struct ReplaceRow: View {
  let row: WordList.Replacement
  let remove: () -> Void

  var body: some View {
    HStack(spacing: 10) {
      HStack(alignment: .firstTextBaseline, spacing: 8) {
        Text(row.from).foregroundStyle(Theme.secondary)
        LegatoIcon("arrow.forward", size: 13).foregroundStyle(Theme.tertiary)
        Text(row.to).accessibilityLabel("becomes \(row.to)")
      }
      .fixedSize(horizontal: false, vertical: true)
      .frame(maxWidth: .infinity, alignment: .leading)
      .accessibilityElement(children: .combine)
      IconButton("Remove \(row.from)", icon: "xmark", action: remove)
        .environment(\.markSize, 14).foregroundStyle(Theme.tertiary)
    }
    .padding(.leading, 14)
    .padding(.trailing, 6)
    .padding(.vertical, 5)
  }
}

private struct RulesSection: View {
  @Binding var rules: String

  private static let examples = ["Write the numbers up to ten as words.", "Say “you”, and never “one”."]

  var body: some View {
    VStack(alignment: .leading, spacing: 8) {
      GroupLabel(title: "Your rules").padding(.horizontal, 4)
      TextArea(label: "Your rules", prompt: "One rule on each line, in your own words", text: $rules)
      let left = Self.examples.filter { !rules.contains($0) }
      if !left.isEmpty {
        FlowLayout(spacing: 6) {
          ForEach(left, id: \.self) { example in
            Button {
              let old = rules.trimmingCharacters(in: .whitespacesAndNewlines)
              rules = old.isEmpty ? example : "\(old)\n\(example)"
            } label: {
              HStack(spacing: 6) {
                LegatoIcon("plus", size: 13).foregroundStyle(Theme.tertiary)
                Text(example).multilineTextAlignment(.leading)
              }
              .font(.ui(.footnote))
              .padding(.horizontal, 10)
              .frame(minHeight: Theme.reach)
              .hoverGround(radius: Theme.wellRadius)
              .card(radius: Theme.wellRadius)
            }
            .plainButton()
            .accessibilityHint("Adds the rule")
          }
        }
      }
    }
    .motion(Motion.fast, value: rules.isEmpty)
  }
}
