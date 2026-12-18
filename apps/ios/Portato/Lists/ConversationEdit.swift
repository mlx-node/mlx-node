import PortatoKit
import SwiftUI

/// What the rename and delete dialogs are about.
struct ConversationEdit {
  var deleting: Conversation?
  var renaming: Conversation?
  var title = ""
  var problem: String?

  mutating func rename(_ conversation: Conversation) {
    title = conversation.title
    renaming = conversation
  }
}

private struct ConversationEditModifier: ViewModifier {
  @Binding var edit: ConversationEdit
  let session: HostSession
  let deleted: (Conversation) -> Void
  @Environment(Navigator.self) private var navigator

  func body(content: Content) -> some View {
    content
      .alert("Rename conversation", isPresented: isOn(\.renaming), presenting: edit.renaming) { item in
        TextField("Title", text: $edit.title)
        Button("Cancel", role: .cancel) {}
        Button("Save") { rename(item, to: edit.title) }
      }
      .alert("Delete conversation?", isPresented: isOn(\.deleting), presenting: edit.deleting) { item in
        Button("Delete", role: .destructive) { delete(item) }
        Button("Cancel", role: .cancel) {}
      } message: { item in
        Text(notice(item))
      }
      .alert("It did not work", isPresented: isOn(\.problem), presenting: edit.problem) { _ in
        Button("Close", role: .cancel) {}
      } message: {
        Text($0)
      }
  }

  private func isOn<T>(_ path: WritableKeyPath<ConversationEdit, T?>) -> Binding<Bool> {
    Binding(get: { edit[keyPath: path] != nil }, set: { if !$0 { edit[keyPath: path] = nil } })
  }

  private func notice(_ item: Conversation) -> String {
    let first = "This deletes the conversation on \(session.host.name). This cannot be undone."
    guard item.mode == .work, let folder = item.cwd else { return first }
    let files = "Files in \(PlainText.oneLine(folder)) are not touched."
    let empty = item.noFolder ? " If the folder is empty, it is removed." : ""
    return "\(first)\n\n\(files)\(empty) The prompts you typed stay in the agent’s prompt history for this folder."
  }

  private func rename(_ item: Conversation, to title: String) {
    let title = title.trimmingCharacters(in: .whitespacesAndNewlines)
    guard !title.isEmpty, title != item.title else { return }
    guard title.count <= 100 else { return edit.problem = "Too long. 100 characters at most." }
    Task {
      do throws(RemoteError) {
        try await session.rename(item.id, to: title)
      } catch {
        edit.problem = error.message
      }
    }
  }

  private func delete(_ item: Conversation) {
    Task {
      do throws(RemoteError) {
        try await session.delete(item.id)
        navigator.dropDraft(item.id).forEach(session.uploads.remove)
        deleted(item)
      } catch {
        edit.problem = error.message
      }
    }
  }
}

extension View {
  /// The rename and delete dialogs of a conversation.
  func conversationEdit(
    _ edit: Binding<ConversationEdit>, session: HostSession, deleted: @escaping (Conversation) -> Void
  ) -> some View {
    modifier(ConversationEditModifier(edit: edit, session: session, deleted: deleted))
  }
}
