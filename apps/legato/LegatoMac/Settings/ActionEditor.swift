import LegatoKit
import SwiftUI

/// One action: its name, what the model must do, and a place to try it. The header of the window has Save.
struct ActionEditor: View {
  @Environment(DeskModel.self) private var app
  @Environment(ActionDraft.self) private var draft
  @State private var isRemoving = false

  var body: some View {
    @Bindable var draft = draft
    // The page is read once more while it goes away.
    let action = Binding {
      draft.action ?? WritingAction(name: "", instruction: "")
    } set: {
      if draft.action != nil { draft.action = $0 }
    }
    let shown = action.wrappedValue
    SettingsPageBody {
      ActionHead(name: action.name, symbol: action.symbol, tone: shown.tone)
      VStack(alignment: .leading, spacing: 8) {
        GroupLabel(title: "What the model must do").padding(.horizontal, 4)
        TextArea(
          label: "What the model must do",
          prompt: "Make the text sound like a short note to a friend. Keep each date and name.",
          text: action.instruction,
          least: 96)
        if shown.builtin == .translate {
          Text(
            "\(WritingAction.languageMark) stands for the language that you pick on the page Languages or in the panel."
          )
          .font(.ui(.footnote)).foregroundStyle(Theme.secondary).padding(.horizontal, 4)
          .fixedSize(horizontal: false, vertical: true)
        }
      }
      TryAction(action: shown)
      RowGroup("What it does with the text") {
        ChoiceRow(
          title: "Replaces the text", detail: "The answer takes the place of what you selected.",
          isPicked: shown.result == .replace, presses: true
        ) { action.wrappedValue.result = .replace }
        RowLine()
        ChoiceRow(
          title: "Shows a note", detail: "The answer says something about the text. The text stays.",
          isPicked: shown.result == .note, presses: true
        ) { action.wrappedValue.result = .note }
      }
      if app.settings.actions.contains(where: { $0.id == shown.id }) {
        RowGroup {
          ButtonRow("Duplicate", symbol: "plus.square.on.square") {
            if let copy = app.settings.duplicate(shown.id) { draft.open(copy) }
          }
          .disabled(draft.isChanged)
          if let original = shown.original {
            RowLine()
            ButtonRow("Reset to the original", symbol: "arrow.counterclockwise") { action.wrappedValue = original }
          }
          if shown.builtin == nil {
            RowLine()
            ButtonRow("Delete", symbol: "trash", tone: Theme.danger) { isRemoving = true }
              .alert("Delete “\(shown.shownName)”?", isPresented: $isRemoving) {
                Button("Delete", role: .destructive) {
                  app.settings.remove(shown.id)
                  draft.discard()
                }
                Button("Cancel", role: .cancel) {}
              }
          }
        }
        .motion(Motion.smooth, value: shown.original == nil)
      }
    }
    .alert("Save the changes of “\(shown.shownName)”?", isPresented: $draft.asks) {
      if shown.isWhole { Button("Save") { draft.save(in: app) } }
      Button("Discard", role: .destructive) { draft.discard() }
      Button("Go on writing", role: .cancel) { draft.stay() }
    } message: {
      if !shown.isWhole { Text("It needs a name and an instruction before Legato can save it.") }
    }
  }
}

private struct ActionHead: View {
  @Binding var name: String
  @Binding var symbol: String
  let tone: Tone
  @State private var isPicking = false
  @FocusState private var isFocused: Bool

  var body: some View {
    HStack(spacing: 10) {
      Button {
        isPicking = true
      } label: {
        Image(systemName: symbol).font(.ui(.title3)).foregroundStyle(tone.color)
          .frame(width: 44, height: 44)
          .card(radius: Theme.controlRadius)
          .contentShape(.rect)
      }
      .buttonStyle(.press)
      .help("Pick another symbol")
      .accessibilityLabel("Symbol")
      .accessibilityHint("Picks another one")
      .popover(isPresented: $isPicking, arrowEdge: .bottom) {
        SymbolGrid(picked: symbol) {
          symbol = $0
          isPicking = false
        }
      }
      TextField("Name", text: $name, prompt: Text("Name").foregroundStyle(Theme.tertiary))
        .textFieldStyle(.plain)
        .font(.display(.title3))
        .focused($isFocused)
        .padding(.horizontal, 12)
        .frame(minHeight: 44)
        .card(radius: Theme.controlRadius)
    }
    .onAppear { if name.isEmpty { isFocused = true } }
  }
}

private struct SymbolGrid: View {
  let picked: String
  let pick: (String) -> Void

  var body: some View {
    LazyVGrid(columns: Array(repeating: GridItem(.fixed(36), spacing: 4), count: 8), spacing: 4) {
      ForEach(ActionTemplates.symbols, id: \.self) { symbol in
        let isPicked = symbol == picked
        Button {
          pick(symbol)
        } label: {
          Image(systemName: symbol).font(.system(size: 15))
            .foregroundStyle(isPicked ? Theme.background : Theme.foreground)
            .frame(width: 36, height: 36)
            .hoverGround(radius: Theme.controlRadius)
            .background(isPicked ? Theme.foreground : .clear, in: .rect(cornerRadius: Theme.controlRadius))
            .contentShape(.rect)
        }
        .buttonStyle(.press)
        .accessibilityAddTraits(isPicked ? .isSelected : [])
      }
    }
    .padding(12)
  }
}

/// A sample text and the live answer under it, so that a person sees what a change of the words does.
private struct TryAction: View {
  let action: WritingAction
  @Environment(DeskModel.self) private var app
  @State private var sample = Self.sample
  @State private var run: ActionRun?
  /// The words that gave the answer on the screen.
  @State private var tried: String?
  @State private var side = AnswerCard.Side.text

  private static let sample = """
    Hi Tom, I just wanted to quickly check if you maybe had some time to look at the plan I sent last week? We really \
    need to order the tiles until Friday, otherwise the bathroom will not be ready before your parents come.
    """

  var body: some View {
    let isOld = tried != nil && tried != action.instruction
    let isWorking = run?.isWorking == true
    VStack(alignment: .leading, spacing: 8) {
      GroupLabel(title: "Try it").padding(.horizontal, 4)
      TextArea(label: "Sample text", prompt: "A text to try it on", text: $sample, least: 40)
      if let run, run.phase != .idle {
        Group {
          if let problem = run.problem {
            HintCard(text: "\(problem.title). \(problem.advice)") {
              if problem.isFixedInApp { PageLink(title: "Open Model", page: .model) }
            }
          } else {
            AnswerCard(run: run, side: $side).opacity(isOld ? 0.55 : 1)
          }
        }
        .transition(.rise)
      }
      HStack(spacing: 12) {
        Button(isWorking ? "Stop" : tried == nil ? "Try" : "Try again") { isWorking ? run?.stop() : start() }
          .buttonStyle(.portato(.secondary, wide: false, scales: true))
          .disabled(action.instruction.allSatisfy(\.isWhitespace) || sample.allSatisfy(\.isWhitespace))
        if isOld {
          Text("You changed the words since this answer.").font(.ui(.footnote)).foregroundStyle(Theme.secondary)
            .transition(.opacity)
        }
      }
    }
    .motion(Motion.smooth, value: run?.phase)
    .motion(Motion.fast, value: isOld)
    .onDisappear { run?.stop() }
  }

  private func start() {
    let run = run ?? ActionRun(engine: app.engine)
    self.run = run
    tried = action.instruction
    run.start(action, on: sample)
  }
}

/// What a new action starts with.
struct NewActionMenu: View {
  let add: (WritingAction) -> Void
  @State private var isOpen = false

  var body: some View {
    Button("New action") { isOpen = true }
      .buttonStyle(.portato(wide: false, scales: true))
      .popover(isPresented: $isOpen, arrowEdge: .bottom) {
        NewActionList {
          isOpen = false
          add($0)
        }
      }
  }
}

private struct NewActionList: View {
  let add: (WritingAction) -> Void

  var body: some View {
    ScrollView {
      VStack(spacing: 2) {
        row("plus", "Empty action", "Say in your own words what the model must do.") {
          add(WritingAction(name: "", symbol: "sparkles", instruction: ""))
        }
        ForEach(ActionTemplates.all) { template in
          row(template.symbol, template.name, template.instruction) {
            // Two actions of one template are two actions.
            var action = template
            action.id = UUID().uuidString
            add(action)
          }
        }
      }
      .padding(6)
    }
    .frame(width: 380, height: 420)
  }

  private func row(_ symbol: String, _ name: String, _ detail: String, pick: @escaping () -> Void) -> some View {
    Button(action: pick) {
      HStack(alignment: .firstTextBaseline, spacing: 10) {
        Image(systemName: symbol).iconColumn(20).foregroundStyle(Theme.secondary)
        VStack(alignment: .leading, spacing: 2) {
          Text(name).font(.ui(.callout, .medium))
          Text(detail).font(.ui(.footnote)).foregroundStyle(Theme.secondary)
            .fixedSize(horizontal: false, vertical: true)
        }
        .multilineTextAlignment(.leading)
        Spacer(minLength: 0)
      }
      .padding(10)
      .contentShape(.rect)
    }
    .buttonStyle(.row)
  }
}
