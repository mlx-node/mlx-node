import PortatoKit
import SwiftUI

/// The messages that wait for the answer to end.
struct QueueRows: View {
  let store: ThreadStore
  let queue: QueueState
  let mode: ChatMode
  /// An answer runs, so a message can go into it.
  let isAnswering: Bool
  let notice: Notice
  let edit: (QueuedMessage) -> Void

  var body: some View {
    VStack(spacing: 0) {
      if let hold {
        bar(hold, icon: "pause.circle", tone: Theme.warning) {
          AsyncButton("Send next") { await act { () throws(RemoteError) in try await store.releaseQueue() } }
        }
        Divider().overlay(Theme.border)
      }
      if queue.items.count > 1 {
        bar("Queued · \(queue.items.count)", icon: "clock", tone: Theme.tertiary) {
          AsyncButton("Clear") { await act { () throws(RemoteError) in try await store.clearQueue() } }
        }
        Divider().overlay(Theme.border)
      }
      ForEach(queue.items) { item in
        if item.id != queue.items.first?.id { Divider().overlay(Theme.border).padding(.leading, 14) }
        row(item)
      }
    }
    .font(.ui(.footnote))
    .card(radius: Theme.panelRadius)
    .accessibilityElement(children: .contain)
    .accessibilityLabel("Queued messages")
  }

  private func bar(_ text: String, icon: String, tone: Color, @ViewBuilder _ button: () -> some View) -> some View {
    HStack(spacing: 8) {
      Image(systemName: icon).foregroundStyle(tone).accessibilityHidden(true)
      Text(text).foregroundStyle(Theme.foreground)
      Spacer(minLength: 8)
      button().font(.ui(.footnote, .medium)).buttonStyle(.plain).frame(minHeight: 44)
    }
    .padding(.horizontal, 14)
  }

  private func row(_ item: QueuedMessage) -> some View {
    HStack(spacing: 0) {
      Menu {
        Button("Edit", systemImage: "pencil") { edit(item) }
        if mode == .work { sendNow(item) }
        Button("Remove", systemImage: "trash", role: .destructive) { remove(item) }
      } label: {
        HStack(spacing: 8) {
          Image(systemName: item.plan ? "list.bullet.clipboard" : "text.bubble")
            .foregroundStyle(item.plan ? Theme.violet : Theme.tertiary)
            .accessibilityLabel(item.plan ? "Plan first" : "")
          Text(text(item)).lineLimit(1).foregroundStyle(Theme.secondary)
          Spacer(minLength: 0)
          Image(systemName: "ellipsis").foregroundStyle(Theme.tertiary).accessibilityHidden(true)
        }
        .padding(.horizontal, 14)
        .frame(minHeight: 44)
        .contentShape(.rect)
      }
      .buttonStyle(.plain)
      .accessibilityHint("Edit, send now or remove")
    }
  }

  private func sendNow(_ item: QueuedMessage) -> some View {
    let off =
      item.isView
      ? "A view action runs as its own turn."
      : !item.files.isEmpty
      ? "A message with files or folders runs as its own turn."
      : Slash.typed(item.text) != nil || item.text.hasPrefix("/")
        ? "A command runs as its own turn." : isAnswering ? nil : "Wait until the answer has started."
    return Button {
      Task { await act { () throws(RemoteError) in try await store.sendQueuedNow(item.id) } }
    } label: {
      Label("Send now", systemImage: "arrow.turn.down.right")
      Text(off ?? "The agent reads it at its next step.")
    }
    .disabled(off != nil)
  }

  private func remove(_ item: QueuedMessage) {
    Task { await act { () throws(RemoteError) in try await store.removeQueued(item.id) } }
  }

  private func act(_ action: () async throws(RemoteError) -> Void) async {
    do throws(RemoteError) {
      try await action()
    } catch {
      // A row that is gone already was sent or removed.
      if case .refused(_, _, _, 404) = error { return }
      notice.say(error.message, error.reason?.hasPrefix("steer-") == true ? .warning : .danger)
    }
  }

  private func text(_ item: QueuedMessage) -> String {
    let files = item.files.isEmpty ? "" : " · \(Formats.counted(item.files.count, "file", "files"))"
    return PlainText.oneLine(item.text) + files
  }

  private var hold: String? {
    switch queue.held {
    case .stopped: "Held: you stopped the answer"
    case .failed: "Held: the last answer failed"
    case .restart: "Held since the app restarted"
    case .blocked(let reason): "Held: \(PlainText.oneLine(reason))"
    case nil: nil
    }
  }
}

/// New text for a queued message. The queue sends nothing while it is open.
struct QueueEdit: View {
  let store: ThreadStore
  let item: QueuedMessage
  /// The text of an edit whose message left the queue goes back to the message box.
  let giveBack: (String) -> Void
  let notice: Notice
  @Environment(\.dismiss) private var dismiss
  @State private var text = ""
  @State private var problem: String?
  @State private var isSaved = false
  @State private var isSaving = false
  @FocusState private var isFocused: Bool

  var body: some View {
    NavigationStack {
      VStack(alignment: .leading, spacing: 12) {
        TextEditor(text: $text)
          .font(.ui(.body))
          .scrollContentBackground(.hidden)
          .padding(8)
          .focused($isFocused)
          .well(radius: Theme.panelRadius)
          .accessibilityLabel("Queued message")
        if let problem { ProblemLine(text: problem) }
      }
      .padding(20)
      .background(Theme.surface)
      .navigationTitle("Edit queued message")
      .navigationBarTitleDisplayMode(.inline)
      .toolbar {
        ToolbarItem(placement: .topBarLeading) { Button("Cancel") { dismiss() } }
        ToolbarItem(placement: .topBarTrailing) {
          AsyncButton("Save") { await save() }.disabled(text.allSatisfy(\.isWhitespace))
        }
      }
    }
    .foregroundStyle(Theme.foreground)
    .presentationDetents([.medium, .large])
    .task {
      text = item.text
      isFocused = true
      do throws(RemoteError) { try await store.startEdit(item.id) } catch { gone(error) }
    }
    // A save can send the message before its own answer is here.
    .onChange(of: store.state.queue.items.contains { $0.id == item.id }) { _, isThere in
      if !isThere, !isSaving, !isSaved { left() }
    }
    .onDisappear {
      guard !isSaved else { return }
      Task { [store, id = item.id] in await store.endEdit(id) }
    }
  }

  private func save() async {
    isSaving = true
    defer { isSaving = false }
    do throws(RemoteError) {
      try await store.setQueued(item.id, text: text.trimmingCharacters(in: .whitespacesAndNewlines))
      isSaved = true
      dismiss()
    } catch {
      gone(error)
    }
  }

  private func gone(_ error: RemoteError) {
    guard case .refused(_, _, _, 404) = error else { return problem = error.message }
    left()
  }

  private func left() {
    guard !isSaved else { return }
    isSaved = true
    if text != item.text {
      giveBack(text)
      notice.say(
        "The message left the queue before your edit was saved. Your edit is in the message box.", .warning)
    } else {
      notice.say("The message left the queue before you could edit it.", .warning)
    }
    dismiss()
  }
}
