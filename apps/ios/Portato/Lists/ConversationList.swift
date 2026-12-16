import PortatoKit
import SwiftUI

/// The conversations of one mode, with their stack.
struct ConversationList: View {
  let session: HostSession
  let mode: ChatMode
  @Environment(Navigator.self) private var navigator
  @State private var query = ""
  @State private var edit = ConversationEdit()

  var body: some View {
    NavigationStack(path: navigator.path(mode)) {
      list
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(Theme.background)
        .navigationTitle(mode == .chat ? "Chat" : "Work")
        .toolbar {
          ToolbarItem(placement: .topBarLeading) { HostMenu(session: session) }
          ToolbarItem(placement: .topBarTrailing) {
            Button(mode == .chat ? "New chat" : "New work", systemImage: "square.and.pencil", action: new)
          }
        }
        .linkBanner(session)
        .navigationDestination(for: Route.self) { route in
          switch route {
          // A copy opens in the place of its original. Without the id it would keep the state of the original.
          case .conversation(let id): ConversationView(session: session, id: id, mode: mode).id(id)
          case .new(let mode): NewConversationView(session: session, mode: mode)
          }
        }
        .conversationEdit($edit, session: session)
    }
  }

  private func new() { navigator.open(.new(mode), in: mode) }

  @ViewBuilder private var list: some View {
    if let all = session.conversations(mode) {
      let groups = ConversationGroup.make(matches(all), session: session)
      if all.isEmpty {
        empty
      } else {
        List {
          ForEach(groups) { group in
            Section {
              ForEach(group.items) { row($0) }
            } header: {
              Text(group.title).font(.ui(.footnote, .medium))
                .foregroundStyle(group.isWaiting ? Theme.warning : Theme.tertiary)
            }
          }
          if let error = session.listError { ProblemLine(text: error.message).plainRow() }
        }
        .listStyle(.plain)
        .scrollContentBackground(.hidden)
        .overlay {
          if groups.isEmpty {
            ContentUnavailableView("No conversation matches “\(query)”.", systemImage: "magnifyingglass")
          }
        }
        .searchable(text: $query, prompt: "Search")
        .refreshable { await session.refreshLists() }
        .motion(Motion.smooth, value: groups.map(\.key))
      }
    } else if let error = session.listError, session.link.isOnline {
      ContentUnavailableView {
        Label("Conversations could not be loaded", systemImage: "exclamationmark.triangle")
      } description: {
        Text(error.message).foregroundStyle(Theme.secondary)
      } actions: {
        AsyncButton("Try again") { await session.refreshLists() }.buttonStyle(.portato(.secondary, wide: false))
      }
    } else {
      List(0..<6, id: \.self) { _ in LoadingRow().plainRow() }
        .listStyle(.plain)
        .scrollContentBackground(.hidden)
        .scrollDisabled(true)
        .accessibilityLabel("Loading conversations")
    }
  }

  private func row(_ conversation: Conversation) -> some View {
    NavigationLink(value: Route.conversation(conversation.id)) {
      ConversationRow(
        conversation: conversation, model: session.state.modelName(conversation.modelId),
        activity: session.state?.active[conversation.id])
    }
    .navigationLinkIndicatorVisibility(.hidden)
    .plainRow()
    .swipeActions(edge: .trailing, allowsFullSwipe: false) {
      Button("Delete", systemImage: "trash") { edit.deleting = conversation }.tint(Theme.danger)
      Button("Rename", systemImage: "pencil") { edit.rename(conversation) }.tint(Theme.accent)
    }
    .contextMenu {
      Button("Rename", systemImage: "pencil") { edit.rename(conversation) }
      Button("Delete", systemImage: "trash", role: .destructive) { edit.deleting = conversation }
    }
  }

  private func matches(_ all: [Conversation]) -> [Conversation] {
    let words = query.trimmingCharacters(in: .whitespaces)
    guard !words.isEmpty else { return all }
    return all.filter {
      $0.title.localizedStandardContains(words) || ($0.folderName?.localizedStandardContains(words) ?? false)
    }
  }

  private var empty: some View {
    ContentUnavailableView {
      Label(
        mode == .chat ? "No chats yet" : "No work yet",
        systemImage: mode == .chat ? "bubble.left.and.bubble.right" : "hammer")
    } description: {
      Text(
        mode == .chat
          ? "Ask your own model anything." : "Give the agent a task in a folder on \(session.host.name).")
        .foregroundStyle(Theme.secondary)
    } actions: {
      Button(mode == .chat ? "New chat" : "New work", action: new).buttonStyle(.portato(.primary, wide: false))
    }
  }
}

extension View {
  fileprivate func plainRow() -> some View {
    listRowBackground(Theme.background).listRowSeparatorTint(Theme.border)
      .alignmentGuide(.listRowSeparatorLeading) { _ in 0 }
      .listRowInsets(EdgeInsets(top: 10, leading: 16, bottom: 10, trailing: 16))
  }
}

/// The conversations of one day range. Those that wait for the person come first, in a group of their own.
struct ConversationGroup: Identifiable {
  let title: String
  let items: [Conversation]
  var isWaiting = false
  var id: String { title }
  var key: String { title + items.map(\.id).joined() }

  static func make(_ all: [Conversation], session: HostSession, now: Date = .now) -> [ConversationGroup] {
    let calendar = Calendar.current
    let today = calendar.startOfDay(for: now)
    let yesterday = calendar.date(byAdding: .day, value: -1, to: today) ?? today
    let week = calendar.date(byAdding: .day, value: -7, to: today) ?? today
    var groups: [[Conversation]] = [[], [], [], [], []]
    for item in all {
      let index =
        session.state?.active[item.id]?.waiting == true
        ? 0 : item.updatedAt >= today ? 1 : item.updatedAt >= yesterday ? 2 : item.updatedAt >= week ? 3 : 4
      groups[index].append(item)
    }
    let titles = ["Needs you", "Today", "Yesterday", "Previous 7 days", "Older"]
    return zip(titles, groups).enumerated().compactMap { index, group in
      group.1.isEmpty ? nil : ConversationGroup(title: group.0, items: group.1, isWaiting: index == 0)
    }
  }
}

extension HostState? {
  /// The model's name without its quantization.
  func modelName(_ id: String?) -> String {
    guard let id, !id.isEmpty else { return "" }
    return self?.model(id)?.base ?? PlainText.lastPart(id)
  }
}
