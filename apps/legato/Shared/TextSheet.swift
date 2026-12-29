import LegatoKit
import SwiftUI

/// What happens to the text of ``TextSheet`` in the app that it comes from.
struct TextSheetHost {
  /// Puts a new text in the place of the old one. Nil: the other app does not take one.
  var replace: ((String) -> Void)?
  /// Replace stands behind Copy, with this line about it, when many apps ignore the new text.
  var replaceNote: String?
  /// Nil: the sheet is in one of iOS that has a title and a close button.
  var close: (() -> Void)?
  /// Makes the sheet taller for a long text.
  var expand: () -> Void = {}
}

/// The sheet on a text of another app: the answer of one action at once, and the others one tap away.
struct TextSheet: View {
  enum Start { case translate, check }

  let text: String
  let host: TextSheetHost
  private let store: SettingsStore
  @State private var picked: Choice
  @State private var run: ActionRun
  @State private var check: CheckRun
  @State private var side = AnswerCard.Side.changes
  /// The language that the person picked for this text. It wins, also when the text is in it already: "Portuguese
  /// (Portugal)" for a text from Brazil.
  @State private var to: String?
  /// The text is in the first language. From the first pick on, because that one changes the settings.
  @State private var isBack: Bool?

  enum Choice: Hashable {
    case check
    case action(WritingAction.ID)
  }

  init(text: String, start: Start, engine: any WritingEngine, store: SettingsStore, host: TextSheetHost) {
    self.text = text
    self.host = host
    self.store = store
    _picked = State(initialValue: start == .check ? .check : .action(WritingAction.Builtin.translate.rawValue))
    _run = State(initialValue: ActionRun(engine: engine))
    _check = State(initialValue: CheckRun(engine: engine))
  }

  /// Translate stays here when it is off in the menus or has no words: this sheet is for it.
  private var actions: [WritingAction] {
    let all = store.settings.actions
    let own = all.first { $0.builtin == .translate && !$0.instruction.allSatisfy(\.isWhitespace) }
    return [own ?? .standard(.translate)] + all.filter { $0.isOffered && $0.builtin != .translate }
  }
  private var action: WritingAction? {
    if case .action(let id) = picked { actions.first { $0.id == id } } else { nil }
  }
  private var isLong: Bool { text.count > 260 }

  var body: some View {
    framed
      .font(.ui(.subheadline))
      .foregroundStyle(Theme.foreground)
      .tint(Theme.foreground)
      .onAppear {
        if isLong { host.expand() }
        start()
      }
      .onChange(of: picked) { start() }
      .onChange(of: to) { start() }
      .onDisappear {
        run.stop()
        check.stop()
      }
      .sensoryFeedback(.selection, trigger: picked)
  }

  @ViewBuilder private var framed: some View {
    if let close = host.close {
      NavigationStack {
        page
          .background(Theme.background)
          .navigationTitle(action?.shownName ?? "Check")
          .navigationBarTitleDisplayMode(.inline)
          .toolbar {
            ToolbarItem(placement: .topBarLeading) { Button("Close", systemImage: "xmark", action: close) }
          }
      }
    } else {
      page
    }
  }

  @ViewBuilder private var page: some View {
    let page = ScrollView { content }
      .scrollBounceBehavior(.basedOnSize)
      .safeAreaBar(edge: .top, spacing: 0) {
        ChoiceBar(actions: actions, isCheckFirst: picked == .check, picked: $picked)
      }
    if host.close == nil {
      // The sheet is glass there, and a solid bar would be a white box on it.
      page.safeAreaBar(edge: .bottom, spacing: 0) { buttons.barType().padding(.vertical, 10) }
        .scrollEdgeEffectStyle(.soft, for: .all)
    } else {
      page.bottomBar { buttons }
    }
  }

  private var content: some View {
    VStack(alignment: .leading, spacing: 14) {
      if text.allSatisfy(\.isWhitespace) {
        Text("There is no text to work on.").foregroundStyle(Theme.secondary).padding(.top, 12)
      } else {
        OriginalText(text: text)
        result
      }
    }
    .padding(.horizontal, 16)
    .padding(.top, 6)
    .padding(.bottom, 16)
    .readableWidth()
  }

  private var buttons: some View {
    let canAsk = action != nil && run.phase == .done
    var host = host
    if action != nil, let replace = host.replace {
      host.replace = { [text] in replace(TextFixes.edged($0, like: text)) }
    }
    return SheetButtons(
      answer: answer, isBusy: isBusy, isNote: action?.result == .note, host: host, again: canAsk ? { run.again() } : nil
    )
    .padding(.horizontal, 16)
    .readableWidth()
  }

  @ViewBuilder private var result: some View {
    if let action {
      // Words of the person can name the language themselves, and then a pick here would do nothing.
      if action.builtin == .translate, action.instruction.contains(WritingAction.languageMark) {
        TranslateInto(store: store, text: text, to: $to, isBack: $isBack)
      }
      if let problem = run.problem { SheetProblem(problem: problem, again: run.again) } else {
        AnswerCard(run: run, side: $side)
      }
    } else {
      CheckAnswer(check: check, again: start)
    }
  }

  private var isBusy: Bool { action == nil ? check.isWorking : run.isWorking }
  private var answer: String {
    // Half of an answer must not take the place of the whole text.
    guard action == nil else { return run.phase == .done ? run.answer : "" }
    return check.isComplete || !check.corrections.isEmpty ? check.corrected : ""
  }

  private func start() {
    guard !text.allSatisfy(\.isWhitespace) else { return }
    if let action {
      check.stop()
      run.start(action, on: text, with: RunOptions(to: to))
    } else {
      run.clear()
      check.start(on: text)
    }
  }
}

/// Check and the actions, beside each other.
private struct ChoiceBar: View {
  let actions: [WritingAction]
  @State private var isCheckFirst: Bool
  @Binding var picked: TextSheet.Choice
  @Environment(\.accessibilityReduceMotion) private var reduce

  /// The order comes from the first choice and stays: a chip must not move away under the finger.
  init(actions: [WritingAction], isCheckFirst: Bool, picked: Binding<TextSheet.Choice>) {
    self.actions = actions
    _isCheckFirst = State(initialValue: isCheckFirst)
    _picked = picked
  }

  var body: some View {
    ScrollViewReader { scroll in
      ScrollView(.horizontal) {
        HStack(spacing: 8) {
          if isCheckFirst { check }
          ForEach(actions.prefix(1)) { chip(.action($0.id), $0.shownName, $0.symbol) }
          if !isCheckFirst { check }
          ForEach(actions.dropFirst()) { chip(.action($0.id), $0.shownName, $0.symbol) }
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 8)
      }
      .scrollIndicators(.hidden)
      .scrollClipDisabled()
      .readableWidth()
      .onChange(of: picked) { withAnimation(Motion.pick(Motion.smooth, reduce: reduce)) { scroll.scrollTo(picked) } }
    }
    .dynamicTypeSize(...DynamicTypeSize.accessibility2)
  }

  private var check: some View { chip(.check, "Check", "text.magnifyingglass") }

  private func chip(_ choice: TextSheet.Choice, _ name: String, _ symbol: String) -> some View {
    let isPicked = choice == picked
    return Button { picked = choice } label: {
      HStack(spacing: 6) {
        LegatoIcon(symbol, size: 16)
        Text(name).font(.ui(.subheadline, .medium))
      }
      .foregroundStyle(isPicked ? Theme.background : Theme.foreground)
      .padding(.horizontal, 14)
      .frame(minHeight: 40)
      .background(isPicked ? Theme.foreground : Theme.surface, in: .capsule)
      .overlay { Capsule().strokeBorder(isPicked ? .clear : Theme.border, lineWidth: 1) }
      .contentShape(.capsule)
    }
    .buttonStyle(.press)
    .motion(Motion.press, value: isPicked)
    .accessibilityAddTraits(isPicked ? .isSelected : [])
    .id(choice)
  }
}

/// The text of the other app: its first line, and all of it after a tap.
private struct OriginalText: View {
  let text: String
  @State private var isOpen = false

  var body: some View {
    Button { isOpen.toggle() } label: {
      HStack(alignment: .firstTextBaseline, spacing: 10) {
        Text(isOpen ? text : text.split(whereSeparator: \.isNewline).joined(separator: " "))
          .lineLimit(isOpen ? nil : 1)
          .multilineTextAlignment(.leading)
          .frame(maxWidth: .infinity, alignment: .leading)
        LegatoIcon("chevron.down", size: 14).foregroundStyle(Theme.tertiary)
          .rotationEffect(.degrees(isOpen ? 180 : 0))
      }
      .foregroundStyle(Theme.secondary)
      .padding(.horizontal, 14)
      .padding(.vertical, 12)
      .well(radius: Theme.panelRadius)
      .contentShape(.rect)
    }
    .buttonStyle(.row)
    .motion(Motion.smooth, value: isOpen)
    .accessibilityLabel("Your text")
    .accessibilityValue(text)
    .accessibilityHint(isOpen ? "Shows one line" : "Shows all of it")
  }
}

/// The language that Translate goes to. A new one stays for the next text.
private struct TranslateInto: View {
  let store: SettingsStore
  let text: String
  @Binding var to: String?
  @Binding var isBack: Bool?

  var body: some View {
    let target = to ?? Languages.target(for: text, settings: store.settings)
    let known = LanguageChoices.known(target)
    Menu {
      Picker("Into", selection: Binding(get: { known }, set: { pick($0, instead: target) })) { LanguageRows() }
    } label: {
      HStack(spacing: 6) {
        Text("Into \(Languages.englishName(known ?? target))").font(.ui(.subheadline, .medium))
        Image(systemName: "chevron.up.chevron.down").font(.ui(.caption)).foregroundStyle(Theme.tertiary)
      }
      .frame(minHeight: 36)
      .contentShape(.rect)
    }
  }

  private func pick(_ tag: String?, instead old: String) {
    guard let tag, tag != old else { return }
    let isBack = isBack ?? Languages.isInFirst(text, settings: store.settings)
    self.isBack = isBack
    // The app can have changed the file since this sheet opened, and a write replaces all of it.
    store.reload()
    Languages.save(tag, isBack: isBack, in: &store.settings)
    to = tag
  }
}

/// The corrected text, and why each change is there.
private struct CheckAnswer: View {
  let check: CheckRun
  let again: () -> Void
  @State private var width: CGFloat = 0

  var body: some View {
    VStack(alignment: .leading, spacing: 14) {
      if let problem = check.problem { SheetProblem(problem: problem, again: again) }
      if check.isComplete, check.corrections.isEmpty {
        VStack(spacing: 12) {
          DrawnCheck(size: 56)
          Text("No mistakes found").font(.display(.title3))
        }
        .frame(maxWidth: .infinity)
        .padding(.vertical, 28)
        .accessibilityElement(children: .combine)
      } else if check.problem == nil || !check.corrections.isEmpty {
        VStack(alignment: .leading, spacing: 0) {
          DiffText(pieces: check.changes).font(.ui(.body)).lineSpacing(5)
            .fixedSize(horizontal: false, vertical: true)
            .frame(maxWidth: .infinity, alignment: .leading)
            .shimmer(check.isWorking, low: 0.55)
            // The sheet is narrow for a moment while it opens. The light would grow from there and hide the rest.
            .id(width)
            .padding(16)
          ForEach(check.corrections, id: \.place) { correction in
            Divider().overlay(Theme.border)
            HStack(spacing: 8) {
              SuggestionReason(kind: correction.kind, reason: correction.reason)
                .padding(.vertical, 12)
                .frame(maxWidth: .infinity, alignment: .leading)
              Button("Skip") { check.skip(correction) }
                .font(.ui(.footnote, .medium)).foregroundStyle(Theme.secondary)
                .frame(minWidth: 44, minHeight: 44, alignment: .trailing).contentShape(.rect)
                .buttonStyle(.row)
            }
            .padding(.horizontal, 16)
          }
        }
        .card()
      }
    }
    .onGeometryChange(for: CGFloat.self) { $0.size.width } action: { width = $0 }
    .motion(Motion.smooth, value: check.corrections)
    .motion(Motion.standard, value: check.isComplete)
  }
}

private struct SheetProblem: View {
  let problem: WritingProblem
  let again: () -> Void

  var body: some View {
    VStack(alignment: .leading, spacing: 6) {
      Text(problem.title).font(.ui(.body, .medium))
      Text(problem.advice).foregroundStyle(Theme.secondary)
      Button("Try again", action: again).buttonStyle(.portato(.secondary, wide: false, scales: true)).padding(.top, 8)
    }
    .fixedSize(horizontal: false, vertical: true)
    .frame(maxWidth: .infinity, alignment: .leading)
    .padding(16)
    .card()
  }
}

private struct SheetButtons: View {
  let answer: String
  let isBusy: Bool
  let isNote: Bool
  let host: TextSheetHost
  /// Another answer. Nil: there is none to ask for.
  let again: (() -> Void)?

  private var isOff: Bool { isBusy || answer.isEmpty }

  var body: some View {
    VStack(spacing: 8) {
      HStack(spacing: 8) {
        if let again {
          Button(action: again) {
            Label { Text("Try again") } icon: { LegatoIcon("arrow.clockwise", size: 20) }
          }
          .labelStyle(.iconOnly)
            .buttonStyle(.portato(.secondary, wide: false, scales: true))
        }
        if let replace = host.replace, !isNote {
          if host.replaceNote == nil {
            CopyWide(text: answer)
            Button("Replace") { replace(answer) }.buttonStyle(.portato(scales: true))
          } else {
            Button("Replace") { replace(answer) }.buttonStyle(.portato(.secondary, scales: true))
            CopyWide(text: answer, kind: .primary)
          }
        } else {
          CopyWide(text: answer, kind: .primary)
        }
      }
      .disabled(isOff)
      .motion(Motion.smooth, value: again == nil)
      if let note = host.replaceNote, !isNote {
        Text(note).font(.ui(.footnote)).foregroundStyle(Theme.secondary).multilineTextAlignment(.center)
      }
    }
  }
}
