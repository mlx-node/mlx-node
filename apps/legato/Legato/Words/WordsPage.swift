import LegatoKit
import SwiftUI

/// The person's own words: the ones that nothing changes, and the ones that always change.
struct WordsPage: View {
  @Environment(AppModel.self) private var app

  var body: some View {
    @Bindable var store = app.store
    NavigationStack {
      GroupPage(title: "Words", mode: .large) {
        KeepSection(words: $store.settings.words.keep)
        ReplaceSection(rows: $store.settings.words.replacements)
      }
    }
  }
}

private struct SectionHead: View {
  let title: String
  let text: String

  var body: some View {
    VStack(alignment: .leading, spacing: 4) {
      Text(title).font(.display(.title3)).accessibilityAddTraits(.isHeader)
      Text(text).font(.ui(.subheadline)).foregroundStyle(Theme.secondary)
        .fixedSize(horizontal: false, vertical: true)
    }
  }
}

private struct KeepSection: View {
  @Binding var words: [String]
  @State private var draft = ""
  @FocusState private var isFocused: Bool

  var body: some View {
    VStack(alignment: .leading, spacing: 14) {
      SectionHead(title: "Words to keep", text: "Names and terms that no check marks and no action changes.")
      HStack(spacing: 4) {
        TextField("Word", text: $draft, prompt: Text("Add a name or a term").foregroundStyle(Theme.tertiary))
          .font(.ui(.body))
          .autocorrectionDisabled()
          .submitLabel(.done)
          .focused($isFocused)
          .onSubmit {
            // Return on the empty field ends it, else the keyboard hides the second part of the page.
            guard !draft.isEmpty else { return isFocused = false }
            add([draft])
            draft = ""
            isFocused = true
          }
          .padding(.leading, 16)
          .frame(minHeight: 52)
        if draft.isEmpty {
          PasteButton(payloadType: String.self) { texts in
            let lines = texts.flatMap { $0.split(whereSeparator: \.isNewline).map(String.init) }
            Task { @MainActor in add(lines) }
          }
          .labelStyle(.iconOnly)
          .buttonBorderShape(.capsule)
          .pasteTint()
          .accessibilityLabel("Paste a list")
          .padding(.trailing, 8)
        } else {
          Button("Add") {
            add([draft])
            draft = ""
          }
          .font(.ui(.subheadline, .medium))
          .frame(minWidth: 56, minHeight: 52)
          .contentShape(.rect)
          .buttonStyle(.row)
          .padding(.trailing, 6)
        }
      }
      .card(radius: Theme.panelRadius, border: Theme.borderStrong)
      if words.isEmpty {
        Text("To add many at once, copy a list with one word on each line and tap the paste button.")
          .font(.ui(.footnote)).foregroundStyle(Theme.secondary)
      } else {
        FlowLayout(spacing: 8) {
          ForEach(words, id: \.self) { word in
            WordChip(word: word) { words.removeAll { $0 == word } }
              .transition(.scale(scale: 0.9).combined(with: .opacity))
          }
        }
      }
    }
    .motion(Motion.snappy, value: words)
  }

  private func add(_ lines: [String]) {
    var known = Set(words)
    let new = lines.map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
      .filter { !$0.isEmpty && $0.count <= 60 && known.insert($0).inserted }
    if !new.isEmpty { words = new + words }
  }
}

private struct WordChip: View {
  let word: String
  let remove: () -> Void

  var body: some View {
    HStack(spacing: 0) {
      Text(word).font(.ui(.subheadline)).lines(1).padding(.leading, 12).padding(.vertical, 8)
      Button(action: remove) {
        Image(systemName: "xmark").font(.ui(.caption2, .medium)).foregroundStyle(Theme.tertiary)
          .padding(.horizontal, 10).frame(minWidth: 34, minHeight: 40).contentShape(.rect)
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
  @Environment(\.dynamicTypeSize) private var type

  private enum Field { case from, to }
  private var canAdd: Bool { !clean(from).isEmpty && !clean(to).isEmpty && clean(from) != clean(to) }

  var body: some View {
    let fields =
      type.isAccessibilitySize
      ? AnyLayout(VStackLayout(alignment: .leading, spacing: 4)) : AnyLayout(HStackLayout(spacing: 10))
    VStack(alignment: .leading, spacing: 14) {
      SectionHead(title: "Write it this way", text: "When you write the first one, Legato offers the second one.")
      VStack(spacing: 0) {
        HStack(spacing: 10) {
          fields {
            input("You write", label: "What you write", text: $from, field: .from)
            if !type.isAccessibilitySize {
              Image(systemName: "arrow.right").font(.ui(.footnote)).foregroundStyle(Theme.tertiary)
                .accessibilityHidden(true)
            }
            input("It becomes", label: "What it becomes", text: $to, field: .to)
          }
          Button(action: add) {
            Image(systemName: "plus").font(.ui(.subheadline, .medium))
              .foregroundStyle(canAdd ? Theme.background : Theme.tertiary)
              .frame(width: 32, height: 32)
              .background(canAdd ? Theme.foreground : Theme.muted, in: .circle)
              .frame(width: 44, height: 44)
              .contentShape(.rect)
          }
          .buttonStyle(.press)
          .disabled(!canAdd)
          .accessibilityLabel("Add")
        }
        .padding(.leading, 16)
        .padding(.trailing, 6)
        .padding(.vertical, 4)
        ForEach(rows) { row in
          RowLine()
          ReplaceRow(row: row) { rows.removeAll { $0.id == row.id } }.transition(.opacity)
        }
      }
      .card()
    }
    .motion(Motion.smooth, value: rows)
  }

  private func input(_ prompt: String, label: String, text: Binding<String>, field own: Field) -> some View {
    TextField(label, text: text, prompt: Text(prompt).foregroundStyle(Theme.tertiary))
      .font(.ui(.subheadline))
      .autocorrectionDisabled()
      .textInputAutocapitalization(.never)
      .submitLabel(own == .from ? .next : .done)
      .focused($field, equals: own)
      .onSubmit {
        if clean(from).isEmpty, clean(to).isEmpty {
          field = nil
        } else if own == .from {
          field = .to
        } else {
          add()
        }
      }
      .frame(minHeight: 44)
  }

  private func clean(_ text: String) -> String { text.trimmingCharacters(in: .whitespacesAndNewlines) }

  private func add() {
    guard canAdd else { return }
    let new = WordList.Replacement(from: clean(from), to: clean(to))
    rows.removeAll { $0.from.lowercased() == new.from.lowercased() }
    rows.insert(new, at: 0)
    (from, to, field) = ("", "", .from)
  }
}

private struct ReplaceRow: View {
  let row: WordList.Replacement
  let remove: () -> Void

  var body: some View {
    HStack(spacing: 10) {
      SideBySide(spacing: 8) {
        Text(row.from).foregroundStyle(Theme.secondary)
        Image(systemName: "arrow.right").font(.ui(.caption)).foregroundStyle(Theme.tertiary)
          .accessibilityLabel("becomes")
        Text(row.to)
      }
      .font(.ui(.subheadline))
      .frame(maxWidth: .infinity, alignment: .leading)
      .accessibilityElement(children: .combine)
      IconButton("Remove \(row.from)", icon: "xmark", action: remove)
        .font(.ui(.caption, .medium)).foregroundStyle(Theme.tertiary)
    }
    .padding(.leading, 16)
    .padding(.trailing, 6)
    .frame(minHeight: 48)
  }
}
