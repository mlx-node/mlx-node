import LegatoKit
import SwiftUI

/// All suggestions of a text. The text stays in view above it at the medium height, so a fix shows there too.
struct ReviewSheet: View {
  let model: EditorModel
  @State private var fixing: ProblemPage?
  @Environment(\.dismiss) private var dismiss

  var body: some View {
    NavigationStack {
      ScrollViewReader { scroll in
        ScrollView { cards }
          // A tap on a marked word leads here when its card has no room over the bar, and also behind this sheet.
          .onChange(of: model.picked, initial: true) { _, id in
            guard let id else { return }
            scroll.scrollTo(id, anchor: .top)
            model.pick(nil)
          }
      }
      .navigationTitle(title)
      .navigationBarTitleDisplayMode(.inline)
      .toolbar {
        ToolbarItem(placement: .topBarLeading) { Button("Close", systemImage: "xmark") { dismiss() } }
        if model.open.count > 1 {
          ToolbarItem(placement: .confirmationAction) {
            Button("Fix all") { model.fixAll() }.font(.ui(.body, .medium))
          }
        }
      }
    }
    .foregroundStyle(Theme.foreground)
    .problemPages($fixing, again: model.checkNow)
    .presentationDetents([.medium, .large])
    .presentationDragIndicator(.visible)
    // At the medium height a sheet is glass, and the bar and the text would shine through between the cards.
    .presentationBackground(Theme.background)
    .presentationBackgroundInteraction(.enabled(upThrough: .medium))
    .presentationContentInteraction(.scrolls)
    // iOS leaves the keyboard over a sheet that lets touches through to the text, and it would hide Skip and Fix.
    .onAppear { Keyboard.hide() }
    // Not under an open page: it would close with this sheet.
    .task(id: isOver && fixing == nil) {
      guard isOver, fixing == nil else { return }
      try? await Task.sleep(for: .seconds(1.4))
      if !Task.isCancelled { dismiss() }
    }
  }

  private var cards: some View {
    VStack(spacing: 12) {
      if let problem = model.problem, !model.open.isEmpty {
        // The device found these by itself, and the person must know that the model did not look.
        ProblemCard(problem: problem, page: $fixing, again: model.checkNow).padding(16).card()
      }
      ForEach(model.open.all) { correction in
        SuggestionCard(
          pieces: correction.pieces(in: model.text), kind: correction.kind, reason: correction.reason,
          words: correction.correction.keptWords, isShort: false, fix: { model.fix(correction.id) },
          skip: { model.skip(correction.id) }, keep: { model.keep($0, of: correction.id) }
        )
        .transition(.fixed)
      }
      if model.open.isEmpty { AllDone().transition(.swap) }
    }
    .padding(.horizontal, 16)
    .padding(.bottom, 24)
    .readableWidth()
    .motion(Motion.smooth, value: model.open.all.map(\.id))
  }

  private var isOver: Bool { model.open.isEmpty }
  private var title: String {
    isOver ? "Suggestions" : Formats.counted(model.open.count, "suggestion", "suggestions")
  }
}

private struct AllDone: View {
  var body: some View {
    VStack(spacing: 12) {
      DrawnCheck(size: 56)
      Text("All done").font(.display(.title3))
    }
    .frame(maxWidth: .infinity)
    .padding(.top, 40)
    .accessibilityElement(children: .combine)
  }
}

extension AnyTransition {
  /// A card that was fixed closes where it stands, and the next one moves up into its place.
  static var fixed: AnyTransition {
    .asymmetric(insertion: .rise, removal: .opacity.animation(Motion.exit))
  }
}
