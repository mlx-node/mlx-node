import PortatoKit
import SwiftUI

/// Everything that Personal said by itself, newest first.
struct MessagesPage: View {
  let actions: PersonalActions
  private var store: PersonalStore { actions.store }

  var body: some View {
    ScrollView {
      LazyVStack(alignment: .leading, spacing: 0) {
        if let messages = store.messages {
          ForEach(messages) { message in
            row(message)
            Theme.borderSubtle.frame(height: 1).padding(.leading, 44)
          }
          if messages.isEmpty {
            Text("No messages yet.").font(.ui(.subheadline)).foregroundStyle(Theme.secondary)
              .frame(maxWidth: .infinity).padding(40)
          }
          if store.hasMoreMessages { more }
        } else if store.failures[.messages] == nil {
          ProgressView().frame(maxWidth: .infinity).padding(40).accessibilityLabel("Loading the messages")
        }
        if let failure = store.failures[.messages] { ProblemLine(text: failure).padding(16) }
      }
      .padding(.horizontal, 8)
      .readableWidth()
    }
    .navigationTitle("Messages")
    .navigationBarTitleDisplayMode(.inline)
    .task { await store.use(.messages) }
  }

  private var more: some View {
    AsyncButton {
      await actions.notice.run { [store] () throws(RemoteError) in try await store.loadMoreMessages() }
    } label: {
      Text("Show earlier").font(.ui(.footnote, .medium)).foregroundStyle(Theme.secondary)
        .frame(maxWidth: .infinity, minHeight: 44).contentShape(.rect)
    }
    .buttonStyle(.row)
    .disabled(!actions.session.link.isOnline)
  }

  private func row(_ message: PersonalMessage) -> some View {
    Button {
      actions.openMessage(message.id)
    } label: {
      HStack(alignment: .firstTextBaseline, spacing: 10) {
        Image(systemName: PersonalWords.icon(message.kind)).iconColumn(22).foregroundStyle(Theme.secondary)
          .accessibilityLabel(PersonalWords.name(message.kind))
        VStack(alignment: .leading, spacing: 2) {
          Text(title(message)).font(.ui(.subheadline, .medium)).lineLimit(2)
          let text = PlainText.oneLine(message.text)
          if !text.isEmpty { Text(text).font(.ui(.footnote)).foregroundStyle(Theme.secondary).lineLimit(2) }
          if message.state == .later, let until = message.laterUntil {
            Text("Comes back \(PersonalWords.time(until))").font(.ui(.caption)).foregroundStyle(Theme.tertiary)
          }
        }
        Spacer(minLength: 8)
        VStack(alignment: .trailing, spacing: 6) {
          Text(PersonalWords.time(message.at)).font(.ui(.caption)).foregroundStyle(Theme.tertiary)
          if store.isUnread(message.id) {
            Circle().fill(Theme.accentStrong).frame(width: 8, height: 8).accessibilityLabel("New")
          }
        }
      }
      .multilineTextAlignment(.leading)
      .padding(.horizontal, 12)
      .padding(.vertical, 11)
      .frame(minHeight: 48)
      .contentShape(.rect)
    }
    .buttonStyle(.row)
  }

  private func title(_ message: PersonalMessage) -> String {
    let title = PlainText.oneLine(message.title)
    return title.isEmpty ? PersonalWords.name(message.kind) : title
  }
}

/// One message with its whole report.
struct MessagePage: View {
  let id: String
  let actions: PersonalActions
  @State private var problem: String?
  @State private var isGone = false

  private var store: PersonalStore { actions.store }
  private var isOnline: Bool { actions.session.link.isOnline }

  var body: some View {
    let message = store.message(id)
    ScrollView {
      VStack(alignment: .leading, spacing: 16) {
        if let message {
          MessageCard(message: message, actions: actions, isWhole: true)
        } else if isGone {
          Text("This message is no longer there.").foregroundStyle(Theme.secondary).frame(maxWidth: .infinity).padding(40)
        } else if problem == nil, isOnline {
          ProgressView().frame(maxWidth: .infinity).padding(40).accessibilityLabel("Loading the message")
        }
        if let problem { ProblemLine(text: problem) }
        if message == nil, !isOnline {
          ProblemLine(text: "\(actions.session.host.name) is not connected.", tone: .warning)
        }
      }
      .padding(16)
      .readableWidth()
    }
    .navigationTitle(PersonalWords.name(message?.kind))
    .navigationBarTitleDisplayMode(.inline)
    .task(id: isOnline) { await load() }
    .onChange(of: store.isUnread(id), initial: true) { if store.message(id) != nil { store.markRead([id]) } }
  }

  private func load() async {
    guard isOnline else { return }
    if let known = store.message(id), !known.hasReport || known.report != nil { return }
    do throws(RemoteError) {
      try await store.open(message: id)
      problem = nil
      store.markRead([id])
    } catch {
      if case .refused(_, _, _, 404) = error { isGone = true } else if error != .disconnected { problem = error.message }
    }
  }
}
