import LegatoKit
import SwiftUI

/// One action: how it looks, what the model must do, and a place to try it.
struct ActionPage: View {
  let id: WritingAction.ID
  let show: (WritingAction.ID) -> Void
  @Environment(AppModel.self) private var app

  var body: some View {
    @Bindable var store = app.store
    if store.settings.actions.contains(where: { $0.id == id }) {
      ActionForm(action: $store.settings.actions[id: id], others: others, duplicate: duplicate) {
        store.settings.actions.removeAll { $0.id == id }
      }
    } else {
      // Deleted: the page goes away.
      Color.clear.modifier(Leaves())
    }
  }

  private var others: [String] { app.settings.actions.filter { $0.id != id }.compactMap(\.keyword) }

  private func duplicate() {
    guard let index = app.settings.actions.firstIndex(where: { $0.id == id }) else { return }
    var copy = app.settings.actions[index]
    copy.id = UUID().uuidString
    copy.name += " copy"
    copy.keyword = nil
    app.settings.actions.insert(copy, at: index + 1)
    show(copy.id)
  }
}

private struct Leaves: ViewModifier {
  @Environment(\.dismiss) private var dismiss
  func body(content: Content) -> some View { content.onAppear { dismiss() } }
}

private struct ActionForm: View {
  @Binding var action: WritingAction
  /// The keywords of the other actions.
  let others: [String]
  let duplicate: () -> Void
  let remove: () -> Void
  @State private var isRemoving = false
  @Environment(\.accessibilityReduceMotion) private var reduce

  private var standard: WritingAction? {
    guard let builtin = action.builtin else { return nil }
    var standard = WritingAction.standard(builtin)
    standard.isOn = action.isOn
    return standard == action ? nil : standard
  }

  var body: some View {
    // The heading of the try, a little below the title bar.
    let gap = UnitPoint(x: 0.5, y: 0.025)
    ScrollViewReader { scroll in
      page {
        withAnimation(Motion.pick(Motion.smooth, reduce: reduce)) { scroll.scrollTo(TryCard.id, anchor: gap) }
      }
    }
  }

  private func page(showAnswer: @escaping () -> Void) -> some View {
    GroupPage(title: action.name.isEmpty ? "New action" : action.name) {
      ActionHead(name: $action.name, symbol: $action.symbol)
      VStack(alignment: .leading, spacing: 8) {
        CardHeading(title: "What the model must do")
        TextBox(
          label: "What the model must do",
          prompt: "Make the text sound like a short note to a friend. Keep each date and name.",
          text: $action.instruction)
        if action.builtin == .translate {
          Text("\(WritingAction.languageMark) stands for the language that you pick in Settings › Checking.")
            .font(.ui(.footnote)).foregroundStyle(Theme.secondary).padding(.horizontal, 4)
        }
      }
      TryCard(action: action, started: showAnswer)
      VStack(alignment: .leading, spacing: 8) {
        CardHeading(title: "What it does with the text")
        RowGroup {
          ChoiceRow(
            title: "Replaces the text", detail: "It takes the place of what you wrote.",
            isPicked: action.result == .replace, presses: true
          ) { action.result = .replace }
          RowLine()
          ChoiceRow(
            title: "Shows a note", detail: "It says something about the text. The text stays.",
            isPicked: action.result == .note, presses: true
          ) { action.result = .note }
        }
      }
      // The keyboard has no action for a text that the person only reads.
      if !action.isForReading { KeywordField(keyword: $action.keyword, others: others) }
      RowGroup {
        ButtonRow("Duplicate", symbol: "plus.square.on.square", act: duplicate)
        if let standard {
          RowLine()
          ButtonRow("Reset to the original", symbol: "arrow.counterclockwise") { action = standard }
        }
        if action.builtin == nil {
          RowLine()
          ButtonRow("Delete", symbol: "trash", tone: Theme.danger) { isRemoving = true }
            .confirmationDialog(
              "Delete “\(action.shownName)”?", isPresented: $isRemoving, titleVisibility: .visible
            ) {
              Button("Delete", role: .destructive, action: remove)
            }
        }
      }
      .motion(Motion.smooth, value: standard == nil)
    }
  }
}

private struct ActionHead: View {
  @Binding var name: String
  @Binding var symbol: String
  @State private var isPicking = false

  var body: some View {
    HStack(spacing: 12) {
      Button { isPicking = true } label: {
        LegatoIcon(symbol, size: 24).foregroundStyle(Theme.foreground)
          // The box has one size.
          .dynamicTypeSize(...DynamicTypeSize.accessibility1)
          .frame(width: 56, height: 56)
          .card(radius: Theme.panelRadius)
          .contentShape(.rect)
      }
      .buttonStyle(.press)
      .accessibilityLabel("Symbol")
      .accessibilityHint("Picks another one")
      TextField("Name", text: $name, prompt: Text("Name").foregroundStyle(Theme.tertiary))
        .font(.display(.title3))
        .submitLabel(.done)
        .padding(.horizontal, 14)
        .frame(minHeight: 56)
        .card(radius: Theme.panelRadius)
    }
    .sheet(isPresented: $isPicking) {
      SymbolSheet(picked: symbol) {
        symbol = $0
        isPicking = false
      }
    }
  }
}

private struct SymbolSheet: View {
  let picked: String
  let pick: (String) -> Void
  @Environment(\.dismiss) private var dismiss

  var body: some View {
    NavigationStack {
      ScrollView {
        LazyVGrid(columns: [GridItem(.adaptive(minimum: 52), spacing: 8)], spacing: 8) {
          ForEach(ActionTemplates.symbols, id: \.self) { symbol in
            let isPicked = symbol == picked
            Button { pick(symbol) } label: {
              LegatoIcon(symbol, size: 24).dynamicTypeSize(.large)
                .foregroundStyle(isPicked ? Theme.background : Theme.foreground)
                .frame(maxWidth: .infinity, minHeight: 52)
                .background(isPicked ? Theme.foreground : Theme.muted, in: .rect(cornerRadius: Theme.controlRadius))
                .contentShape(.rect)
            }
            .buttonStyle(.press)
            // The words of the system for the sign: the drawing has none.
            .accessibilityLabel(Text(Image(systemName: symbol)))
            .accessibilityAddTraits(isPicked ? .isSelected : [])
          }
        }
        .padding(16)
      }
      .navigationTitle("Symbol")
      .navigationBarTitleDisplayMode(.inline)
      .toolbar {
        ToolbarItem(placement: .topBarLeading) { Button("Close", systemImage: "xmark") { dismiss() } }
      }
    }
    .foregroundStyle(Theme.foreground)
    .presentationDetents([.medium, .large])
    .presentationBackground(Theme.background)
    .presentationDragIndicator(.visible)
  }
}

/// The word that brings the action up in the keyboard. It starts with a slash and has no space.
private struct KeywordField: View {
  @Binding var keyword: String?
  let others: [String]
  @State private var text = ""
  @FocusState private var isFocused: Bool

  private var isTaken: Bool { others.contains { $0.lowercased() == keyword?.lowercased() } }

  var body: some View {
    RowGroup {
      HStack(spacing: 12) {
        Text("Keyword").layoutPriority(1)
        TextField("Keyword", text: $text, prompt: Text("/word").foregroundStyle(Theme.tertiary))
          .font(.code(.subheadline))
          .multilineTextAlignment(.trailing)
          .textInputAutocapitalization(.never)
          .autocorrectionDisabled()
          .submitLabel(.done)
          .focused($isFocused)
      }
      .row()
    } note: {
      if isTaken {
        Text("Another action has this keyword.").foregroundStyle(Theme.danger)
      } else {
        Text("Write it in the keyboard, and this action stands first.")
      }
    }
    .onAppear { text = keyword ?? "" }
    .onChange(of: keyword) { _, new in if Self.clean(text) != new { text = new ?? "" } }
    .onChange(of: text) { _, new in
      let word = Self.clean(new)
      if keyword != word { keyword = word }
    }
    // A change of the text while a person types can lose the next letters.
    .onChange(of: isFocused) { if !isFocused { text = keyword ?? "" } }
  }

  private static func clean(_ text: String) -> String? {
    let word = text.filter { !$0.isWhitespace && $0 != "/" }.prefix(20)
    return word.isEmpty ? nil : "/" + word
  }
}
