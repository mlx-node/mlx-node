import LegatoKit
import SwiftUI

/// The drafts, newest first.
struct WritePage: View {
  @Environment(AppModel.self) private var app

  var body: some View {
    @Bindable var app = app
    NavigationStack(path: $app.writePath) {
      DraftList(drafts: app.drafts)
        .navigationTitle("Write")
        .toolbar {
          ToolbarItem(placement: .primaryAction) {
            Button("New text", systemImage: "square.and.pencil") { app.write() }.keyboardShortcut("n")
          }
        }
        .navigationDestination(for: Draft.ID.self) { id in
          EditorHost(id: id).id(id)
        }
    }
  }
}

private struct DraftList: View {
  let drafts: DraftStore
  @Environment(AppModel.self) private var app
  @State private var query = ""
  @State private var removed: Draft?

  private var shown: [Draft] {
    let words = query.trimmingCharacters(in: .whitespacesAndNewlines)
    return words.isEmpty ? drafts.drafts : drafts.drafts.filter { $0.text.localizedStandardContains(words) }
  }
  private var hasSearch: Bool { drafts.drafts.count > 8 || !query.isEmpty }

  var body: some View {
    let shown = shown
    List {
      if query.isEmpty {
        VStack(spacing: 12) {
          if let step = app.setup.next(app) { SetupCard(step: step) }
          NewTextCard()
        }
        .plainRow()
        .padding(.bottom, 8)
      }
      ForEach(shown) { draft in
        NavigationLink(value: draft.id) { DraftRow(draft: draft) }
          .navigationLinkIndicatorVisibility(.hidden)
          .listRowBackground(Color.clear)
          .listRowInsets(EdgeInsets(top: 14, leading: 20, bottom: 14, trailing: 20))
          .listRowSeparatorTint(Theme.border)
          .alignmentGuide(.listRowSeparatorTrailing) { $0.width }
          .swipeActions(edge: .trailing) {
            Button("Delete", systemImage: "trash", role: .destructive) {
              removed = drafts.remove(draft.id)
            }
            .tint(Theme.danger)
          }
      }
      if shown.isEmpty, !query.isEmpty {
        Text("No text has “\(query)” in it").font(.ui(.subheadline)).foregroundStyle(Theme.secondary)
          .frame(maxWidth: .infinity).padding(.top, 32).plainRow()
      }
    }
    .listStyle(.plain)
    .readableList()
    .background(Theme.background)
    .modifier(SearchField(text: $query, isOn: hasSearch))
    .safeAreaInset(edge: .bottom) {
      if let removed {
        UndoToast(text: "Text deleted") {
          drafts.restore(removed)
          self.removed = nil
        } gone: {
          self.removed = nil
        }
        .id(removed.id)
        .transition(.fromBottom)
      }
    }
    .motion(Motion.smooth, value: removed)
    .motion(Motion.smooth, value: shown.map(\.id))
  }
}

private struct SearchField: ViewModifier {
  @Binding var text: String
  let isOn: Bool
  func body(content: Content) -> some View {
    if isOn { content.searchable(text: $text, prompt: "Search your texts") } else { content }
  }
}

private struct ReadableList: ViewModifier {
  @State private var side: CGFloat = 0
  func body(content: Content) -> some View {
    content
      .contentMargins(.horizontal, side, for: .scrollContent)
      .onGeometryChange(for: CGFloat.self) { max(0, ($0.size.width - Theme.readableWidth) / 2) } action: { side = $0 }
  }
}

extension View {
  /// The rows of a plain list in a readable width, on a wide window.
  func readableList() -> some View { modifier(ReadableList()) }

  /// A row of a plain list that is no row to the eye.
  func plainRow() -> some View {
    listRowBackground(Color.clear).listRowSeparator(.hidden)
      .listRowInsets(EdgeInsets(top: 4, leading: 20, bottom: 4, trailing: 20))
  }
}

/// The way in: a tap opens an empty text, Paste opens one with the text of the pasteboard.
private struct NewTextCard: View {
  @Environment(AppModel.self) private var app
  @Environment(\.dynamicTypeSize) private var type

  var body: some View {
    let layout =
      type.isAccessibilitySize
      ? AnyLayout(VStackLayout(alignment: .leading, spacing: 12)) : AnyLayout(HStackLayout(spacing: 12))
    layout {
      Button { app.write() } label: {
        Text("Write or paste a text").font(.ui(.body)).foregroundStyle(Theme.tertiary)
          .frame(maxWidth: .infinity, minHeight: 56, alignment: .leading)
          .contentShape(.rect)
      }
      .buttonStyle(.row)
      .accessibilityLabel("New text")
      PasteButton(payloadType: String.self) { texts in
        guard let text = texts.first else { return }
        Task { @MainActor in app.write(text) }
      }
      .buttonBorderShape(.capsule)
      .pasteTint()
    }
    .padding(.leading, 16)
    .padding(.trailing, 12)
    .padding(.vertical, type.isAccessibilitySize ? 16 : 0)
    .card(border: Theme.borderStrong)
  }
}

private struct DraftRow: View {
  let draft: Draft
  @Environment(\.dynamicTypeSize) private var type

  var body: some View {
    VStack(alignment: .leading, spacing: 5) {
      let layout =
        type.isAccessibilitySize
        ? AnyLayout(VStackLayout(alignment: .leading, spacing: 4))
        : AnyLayout(HStackLayout(alignment: .firstTextBaseline, spacing: 10))
      layout {
        Text(draft.title.isEmpty ? "Empty text" : draft.title).font(.ui(.body, .medium)).lines(1)
          .frame(maxWidth: .infinity, alignment: .leading)
        HStack(alignment: .firstTextBaseline, spacing: 8) {
          if draft.openCount > 0 {
            Badge(tone: .danger) { Text("\(draft.openCount)") }
              .accessibilityLabel(Formats.counted(draft.openCount, "suggestion", "suggestions"))
          }
          Text(Formats.ago(draft.changed)).font(.ui(.footnote)).foregroundStyle(Theme.tertiary)
        }
      }
      if !draft.rest.isEmpty {
        Text(draft.rest).font(.ui(.subheadline)).foregroundStyle(Theme.secondary).lines(2)
      }
    }
    .contentShape(.rect)
    .accessibilityElement(children: .combine)
  }
}

/// Says what went away, and brings it back for some seconds.
private struct UndoToast: View {
  let text: String
  let undo: () -> Void
  let gone: () -> Void

  var body: some View {
    HStack(spacing: 16) {
      Text(text).font(.ui(.subheadline))
      Button("Undo", action: undo).font(.ui(.subheadline, .medium)).frame(minHeight: 44).contentShape(.rect)
        .buttonStyle(.row)
    }
    .foregroundStyle(Theme.foreground)
    .padding(.horizontal, 20)
    .glassEffect(.regular, in: .capsule)
    .padding(.bottom, 12)
    .task {
      try? await Task.sleep(for: .seconds(6))
      if !Task.isCancelled { gone() }
    }
  }
}
