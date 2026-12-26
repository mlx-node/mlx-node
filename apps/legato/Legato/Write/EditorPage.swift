import LegatoKit
import SwiftUI

/// One text with its suggestions, and the bar over its end.
struct EditorPage: View {
  let model: EditorModel
  @State private var sheet: EditorSheet?
  @State private var covered: CGFloat = 0
  @Environment(\.scenePhase) private var phase

  var body: some View {
    WritingTextView(model: model, covered: covered, startsWriting: model.isEmpty && !AppModel.isDemo)
      .ignoresSafeArea(.all, edges: .vertical)
      .background(Theme.background)
      .overlay(alignment: .bottom) {
        EditorDock(model: model, sheet: $sheet)
          .onGeometryChange(for: CGFloat.self) { $0.size.height + $0.safeAreaInsets.bottom } action: { covered = $0 }
      }
      .overlay(alignment: .top) { TopShade() }
      .toolbar { EditorToolbar(model: model) }
      .toolbar(.hidden, for: .tabBar)
      .navigationBarTitleDisplayMode(.inline)
      .sheet(item: $sheet, onDismiss: model.replaceNow) { sheet in
        switch sheet {
        case .review: ReviewSheet(model: model)
        case .actions: ActionsSheet(model: model)
        }
      }
      .sensoryFeedback(.success, trigger: model.fixes)
      .modifier(ChecksAgain(model: model))
      .onAppear {
        if !model.isEmpty { model.checkUnasked() }
        #if DEBUG
          Demo.prepare(model) { sheet = $0 }
        #endif
      }
      .onDisappear { model.stop() }
      .onChange(of: phase) { old, phase in
        if phase == .background { model.app.drafts.saveAll() } else if old == .background { model.comeBack() }
      }
  }
}

/// The text fades out under the buttons at the top.
private struct TopShade: View {
  var body: some View {
    Color.clear.frame(height: 0)
      .background(alignment: .bottom) {
        LinearGradient(
          stops: [
            .init(color: Theme.background, location: 0), .init(color: Theme.background.opacity(0.9), location: 0.5),
            .init(color: Theme.background.opacity(0), location: 1),
          ], startPoint: .top, endPoint: .bottom
        )
        .ignoresSafeArea(edges: .top)
      }
      .allowsHitTesting(false)
  }
}

enum EditorSheet: Identifiable {
  case review, actions
  var id: Self { self }
}

/// Makes the model of a draft once: the drafts change with each letter, and the page must not start again.
struct EditorHost: View {
  let id: Draft.ID
  @Environment(AppModel.self) private var app
  @State private var model: EditorModel?

  var body: some View {
    ZStack {
      if let model { EditorPage(model: model) }
    }
    .frame(maxWidth: .infinity, maxHeight: .infinity)
    .background(Theme.background)
    .onAppear {
      if model == nil, let draft = app.drafts[id] { model = EditorModel(draft: draft, app: app) }
    }
  }
}

/// Another model, another level or another word gives another result for the same text.
private struct ChecksAgain: ViewModifier {
  let model: EditorModel

  private struct Rules: Equatable {
    var provider: Provider?
    var isReady: Bool
    var level: CheckLevel
    var english: EnglishVariant
    var words: WordList
    var rules: String
  }

  func body(content: Content) -> some View {
    let settings = model.app.settings
    let rules = Rules(
      provider: settings.provider, isReady: model.app.isModelReady, level: settings.level, english: settings.english,
      words: settings.words, rules: settings.rules)
    content.onChange(of: rules) { model.checkUnasked() }
  }
}

private struct EditorToolbar: ToolbarContent {
  let model: EditorModel

  var body: some ToolbarContent {
    ToolbarItemGroup(placement: .topBarTrailing) {
      Button(action: model.undo) { Label("Undo", systemImage: "arrow.uturn.backward").keepsKeyboard() }
        .disabled(!model.canUndo)
      EditorMenu(model: model)
    }
    if model.isFocused {
      ToolbarSpacer(.fixed, placement: .topBarTrailing)
      ToolbarItem(placement: .topBarTrailing) {
        Button("Done", systemImage: "checkmark") { Keyboard.hide() }
      }
    }
  }
}

private struct EditorMenu: View {
  let model: EditorModel

  var body: some View {
    Menu {
      Section(counts) {
        Button("Redo", systemImage: "arrow.uturn.forward", action: model.redo).disabled(!model.canRedo)
        Button("Check now", systemImage: "text.magnifyingglass", action: model.checkNow)
          .keyboardShortcut("r").disabled(model.isEmpty)
      }
      Button("Copy all", systemImage: "square.on.square") { UIPasteboard.general.string = model.text }
        .disabled(model.isEmpty)
      ShareLink(item: model.text) { Label("Share", systemImage: "square.and.arrow.up") }.disabled(model.isEmpty)
    } label: {
      Label("More", systemImage: "ellipsis").keepsKeyboard()
    }
  }

  private var counts: String {
    Formats.counted(model.words, "word", "words") + ", "
      + Formats.counted(model.text.count, "character", "characters")
  }
}
