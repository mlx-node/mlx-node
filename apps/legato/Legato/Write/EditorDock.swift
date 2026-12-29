import LegatoKit
import SwiftUI

/// The bar over the end of the text, and the card of the picked suggestion above it.
struct EditorDock: View {
  let model: EditorModel
  @Binding var sheet: EditorSheet?
  @State private var isProblemOpen = false
  @State private var fixing: ProblemPage?
  @Environment(\.verticalSizeClass) private var height
  @Environment(\.dynamicTypeSize) private var type

  /// A card does not fit between the title bar and the keyboard. The review sheet scrolls, so it shows there.
  private var isTight: Bool { height == .compact || type.isAccessibilitySize }

  var body: some View {
    VStack(spacing: 10) {
      if !isTight, let card = model.card {
        SuggestionCard(
          pieces: card.pieces(in: model.text), kind: card.kind, reason: card.reason, words: card.correction.keptWords,
          fix: { model.fix(card.id) }, skip: { model.skip(card.id) }, keep: { model.keep($0, of: card.id) },
          close: { model.pick(nil) }
        )
        .id(card.id)
        .transition(.dockCard)
      } else if isProblemOpen, let problem = model.problem {
        ProblemCard(problem: problem, page: $fixing, again: model.checkNow) { isProblemOpen = false }
          .padding(16).card()
          .transition(.dockCard)
      }
      DockBar(model: model, sheet: $sheet, isProblemOpen: $isProblemOpen)
    }
    .padding(.horizontal, 16)
    .padding(.top, 28)
    .padding(.bottom, 8)
    .frame(maxWidth: Theme.readableWidth)
    .frame(maxWidth: .infinity)
    .background { BarShade().ignoresSafeArea() }
    .keepsKeyboard()
    .motion(Motion.smooth, value: model.card?.id)
    .motion(Motion.smooth, value: isProblemOpen)
    .onChange(of: model.problem) { _, problem in if problem == nil { isProblemOpen = false } }
    .onChange(of: isTight ? model.picked : nil) { _, id in if id != nil { sheet = .review } }
    .onChange(of: isProblemOpen) { _, isOpen in if isOpen, isTight { Keyboard.hide() } }
    .problemPages($fixing, again: model.checkNow)
  }
}

extension AnyTransition {
  /// The next card comes up from the bar, and the old one goes away under it.
  static var dockCard: AnyTransition {
    AnyTransition(Travel(enter: CGSize(width: 0, height: 28), leave: CGSize(width: 0, height: -10)))
  }
}

private struct DockBar: View {
  let model: EditorModel
  @Binding var sheet: EditorSheet?
  @Binding var isProblemOpen: Bool

  var body: some View {
    HStack(spacing: 4) {
      Button(action: tapMark) {
        AssistantMark(phase: model.phase, side: 26).frame(width: 60, height: 48).contentShape(.rect)
      }
      .buttonStyle(.row)
      .accessibilityHint(hint)
      DockLine(model: model, tapProblem: { isProblemOpen.toggle() })
        .frame(maxWidth: .infinity, minHeight: 48, alignment: .leading)
      if model.isEmpty {
        PasteButton(payloadType: String.self) { texts in
          guard let text = texts.first else { return }
          Task { @MainActor in model.paste(text) }
        }
        .buttonBorderShape(.capsule)
        .pasteTint()
        .padding(.trailing, 6)
      } else {
        Button {
          sheet = .actions
        } label: {
          HStack(spacing: 7) {
            LegatoIcon("wand.and.stars", size: 18)
            Text("Actions").lineLimit(1).fixedSize()
          }
          .padding(.horizontal, 14)
          .frame(minHeight: 40)
          .foregroundStyle(Theme.background)
          .background(Theme.foreground, in: .capsule)
          .contentShape(.capsule)
        }
        .buttonStyle(.press)
        .keyboardShortcut("k")
        .padding(.trailing, 6)
        .accessibilityLabel(model.hasSelection ? "Actions for the selected text" : "Actions")
      }
    }
    .font(.ui(.subheadline, .medium))
    .dynamicTypeSize(...DynamicTypeSize.accessibility1)
    .padding(.vertical, 2)
    .glassEffect(.regular, in: .capsule)
    .motion(Motion.smooth, value: model.isEmpty)
  }

  private var hint: String {
    if !model.open.isEmpty { return "Opens all suggestions" }
    return model.problem == nil ? "Checks the text" : "Says what helps"
  }

  private func tapMark() {
    if !model.open.isEmpty {
      sheet = .review
      if !model.app.settings.checksWhileTyping, !model.isChecked, !model.isChecking { model.checkNow() }
    } else if model.problem != nil {
      isProblemOpen.toggle()
    } else {
      model.checkNow()
    }
  }
}

/// The words of the bar: the first suggestion, or how the check went.
private struct DockLine: View {
  let model: EditorModel
  let tapProblem: () -> Void

  fileprivate enum Line: Hashable {
    case suggestion(OpenCorrection.ID, old: String, new: String)
    case problem(String)
    case checking, clean, selection(Int), check, nothing
  }

  private var line: Line {
    if model.hasSelection { return .selection(WordCount.words(model.target.text)) }
    if let first = model.card ?? model.open.all.first, let edit = first.marks.first?.edit {
      return .suggestion(first.id, old: edit.original, new: edit.replacement)
    }
    if model.isChecking { return .checking }
    if let problem = model.problem { return .problem(problem.title) }
    if model.isChecked { return .clean }
    return model.app.settings.checksWhileTyping || model.isEmpty ? .nothing : .check
  }

  var body: some View {
    let line = line
    ZStack(alignment: .leading) {
      switch line {
      case .suggestion(let id, let old, let new):
        Button { model.pick(model.picked == id ? nil : id) } label: {
          ViewThatFits(in: .horizontal) {
            HStack(spacing: 6) {
              Text(old).strikethrough(color: Theme.danger.opacity(0.7)).foregroundStyle(Theme.danger)
              Image(systemName: "arrow.right").font(.ui(.caption)).foregroundStyle(Theme.tertiary)
              Text(new.isEmpty ? "remove" : new).foregroundStyle(Theme.success)
            }
            .fixedSize()
            Text(new.isEmpty ? "Remove a word" : new).foregroundStyle(Theme.success).truncationMode(.tail)
          }
          .lineLimit(1)
          .frame(maxWidth: .infinity, minHeight: 48, alignment: .leading)
          .contentShape(.rect)
        }
        .buttonStyle(.row)
        .accessibilityLabel(new.isEmpty ? "Remove \(old)" : "Change \(old) to \(new)")
        .accessibilityHint("Opens the suggestion")
      case .problem(let title):
        Button(action: tapProblem) {
          Text(title).lineLimit(2).multilineTextAlignment(.leading)
            .frame(maxWidth: .infinity, minHeight: 48, alignment: .leading).contentShape(.rect)
        }
        .buttonStyle(.row)
        .accessibilityHint("Says what helps")
      case .checking: Text("Checking").foregroundStyle(Theme.secondary).shimmer()
      case .clean: Text("No mistakes found").foregroundStyle(Theme.secondary)
      case .selection(let words):
        Text("\(Formats.counted(words, "word", "words")) selected").foregroundStyle(Theme.secondary)
      case .check: Text("Tap the mark to check").foregroundStyle(Theme.secondary)
      case .nothing: Color.clear.frame(height: 1).accessibilityHidden(true)
      }
    }
    .id(line)
    .transition(.swap)
    .motion(Motion.fast, value: line)
  }
}

