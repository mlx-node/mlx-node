import PortatoKit
import SwiftUI

/// One conversation: its rows, the open requests and the composer.
struct ConversationView: View {
  let session: HostSession
  let id: String
  let mode: ChatMode
  @Environment(Navigator.self) private var navigator
  @Environment(\.dismiss) private var dismiss
  @Environment(\.dynamicTypeSize) private var type
  @State private var context: ThreadContext
  @State private var edit = ConversationEdit()
  @State private var openTool: OpenTool?
  @State private var selected: SelectedText?
  @State private var heights = Heights(screen: 874, free: 700)

  private nonisolated struct Heights: Equatable {
    let screen: CGFloat
    /// Between the title bar and the home indicator or the keyboard.
    let free: CGFloat
  }
  private struct OpenTool: Identifiable { let id: Int }
  private struct SelectedText: Identifiable {
    let id = UUID()
    let text: String
  }

  init(session: HostSession, id: String, mode: ChatMode) {
    self.session = session
    self.id = id
    self.mode = mode
    _context = State(initialValue: ThreadContext(store: session.thread(id)))
  }

  private var store: ThreadStore { context.store }
  private var conversation: Conversation? {
    store.state.conversation ?? session.conversations(mode)?.first { $0.id == id }
  }

  var body: some View {
    content
      .background(Theme.background)
      .onGeometryChange(for: Heights.self) { geometry in
        let insets = geometry.safeAreaInsets
        return Heights(screen: insets.top + geometry.size.height + insets.bottom, free: geometry.size.height)
      } action: {
        heights = $0
      }
      .linkBanner(session)
      .navigationTitle(title)
      .navigationSubtitle(subtitle)
      .navigationBarTitleDisplayMode(.inline)
      .toolbar { ToolbarItem(placement: .topBarTrailing) { menu } }
      .toolbarVisibility(.hidden, for: .tabBar)
      .conversationEdit($edit, session: session) { dismiss() }
      .sheet(item: $openTool) { ToolSheet(store: store, index: $0.id, folder: conversation?.cwd) }
      .sheet(item: $selected) { SelectTextSheet(text: $0.text) }
      .task(id: id) { await store.follow() }
      .onAppear {
        context.openTool = { openTool = OpenTool(id: $0) }
        context.selectText = { selected = SelectedText(text: $0) }
      }
  }

  @ViewBuilder private var content: some View {
    if let gone = store.state.gone {
      ContentUnavailableView(
        gone == .deleted ? "This conversation was deleted." : "This conversation does not exist.",
        systemImage: "bubble.left.and.exclamationmark.bubble.right")
    } else if store.state.isLoaded {
      TranscriptView(session: session, context: context)
        // Outside the bar: the blur of a bar grows with the text that scrolls inside a card.
        .safeAreaInset(edge: .bottom, spacing: 0) {
          AskStack(session: session, store: store, room: room)
            .padding(.horizontal, 12)
            .readableWidth()
        }
        .safeAreaBar(edge: .bottom, spacing: 0) {
          ConversationBar(session: session, store: store, draft: navigator.draft(id))
        }
        #if DEBUG
          .onAppear { if let index = Demo.openTool { openTool = OpenTool(id: index) } }
        #endif
    } else {
      VStack(alignment: .leading, spacing: 16) {
        ForEach(0..<4, id: \.self) { index in
          Text(index.isMultiple(of: 2) ? "A short question" : "A longer answer that takes two lines of the screen here")
            .frame(maxWidth: .infinity, alignment: index.isMultiple(of: 2) ? .trailing : .leading)
        }
        Spacer()
      }
      .redacted(reason: .placeholder)
      .shimmer()
      .padding(20)
      .readableWidth()
      .accessibilityElement(children: .ignore)
      .accessibilityLabel("Loading the conversation")
    }
  }

  /// The most height a card may take: more with large text, less while the keyboard is open.
  private var room: CGFloat {
    let isLarge = type.isAccessibilitySize
    return min(heights.screen * (isLarge ? 0.75 : 0.55), heights.free - (isLarge ? 160 : 130))
  }

  private var title: String {
    let title = PlainText.oneLine(conversation?.title ?? "")
    return title.isEmpty ? "New conversation" : title
  }

  private var subtitle: String {
    guard let conversation else { return "" }
    if conversation.mode == .work { return conversation.folderName.map(PlainText.oneLine) ?? "No folder" }
    return session.state.modelName(conversation.modelId)
  }

  private var menu: some View {
    Menu("More", systemImage: "ellipsis") {
      if let answer = lastAnswer {
        Button("Copy last answer", systemImage: "square.on.square") { UIPasteboard.general.string = answer }
      }
      if let conversation {
        Button("Rename", systemImage: "pencil") { edit.rename(conversation) }
        Button("Delete", systemImage: "trash", role: .destructive) { edit.deleting = conversation }
      }
    }
  }

  private var lastAnswer: String? {
    let start = store.state.entries.lastIndex(where: \.startsTurn) ?? 0
    let texts = store.state.entries.dropFirst(start).compactMap { entry -> String? in
      if case .assistant(let text) = entry.body, !text.allSatisfy(\.isWhitespace) { text } else { nil }
    }
    return texts.isEmpty ? nil : texts.joined(separator: "\n\n")
  }
}
