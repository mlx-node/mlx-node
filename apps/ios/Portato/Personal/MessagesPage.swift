import PortatoKit
import SwiftUI

/// Everything that Personal said by itself, newest first.
struct MessagesPage: View {
  let actions: PersonalActions
  @Environment(\.dynamicTypeSize) private var type
  private var store: PersonalStore { actions.store }

  var body: some View {
    ScrollView {
      VStack(alignment: .leading, spacing: 12) {
        if let messages = store.messages {
          if messages.isEmpty {
            Text("No messages yet.").font(.ui(.subheadline)).foregroundStyle(Theme.secondary)
              .frame(maxWidth: .infinity).padding(40)
          } else {
            LazyVStack(spacing: 0) {
              ForEach(messages) { message in
                VStack(spacing: 0) {
                  if message.id != messages.first?.id {
                    Theme.borderSubtle.frame(height: 1).padding(.leading, 44)
                  }
                  row(message)
                }
              }
            }
            .card(radius: Theme.panelRadius)
          }
          if store.hasMoreMessages { more }
        } else if store.failures[.messages] == nil, actions.session.link.isOnline {
          ProgressView().frame(maxWidth: .infinity).padding(40).accessibilityLabel("Loading the messages")
        }
        if let failure = store.failures[.messages] {
          LoadProblem(title: "The messages did not load", text: failure) { store.reload(.messages) }
        }
      }
      .padding(20)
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
        SideBySide {
          VStack(alignment: .leading, spacing: 2) {
            Text(title(message)).font(.ui(.subheadline, .medium)).lines(2)
            let words = message.text.isEmpty ? message.question ?? "" : message.text
            let text = PersonalPhrases.plain(PlainText.words(words))
            if !text.isEmpty { Text(text).font(.ui(.footnote)).foregroundStyle(Theme.secondary).lines(2) }
            if message.state == .later, let until = message.laterUntil {
              Text("Comes back \(PersonalWords.time(until))").font(.ui(.caption)).foregroundStyle(Theme.tertiary)
            }
          }
          .frame(maxWidth: .infinity, alignment: .leading)
          VStack(alignment: type.isAccessibilitySize ? .leading : .trailing, spacing: 6) {
            Text(PersonalWords.line(PersonalWords.time(message.at))).font(.ui(.caption)).foregroundStyle(Theme.tertiary)
            if store.isUnread(message.id) {
              Circle().fill(Theme.accentStrong).frame(width: 8, height: 8).accessibilityLabel("New")
            }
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
    let title = PlainText.wordsLine(message.title)
    return title.isEmpty ? PersonalWords.name(message.kind) : title
  }
}

/// A page of something that this phone does not keep, while the computer is away.
struct MissingLine: View {
  let host: String
  var name = "It"

  var body: some View {
    Text("\(name) shows when \(host) is connected again.").font(.ui(.subheadline)).foregroundStyle(Theme.secondary)
      .multilineTextAlignment(.center).frame(maxWidth: .infinity).padding(.vertical, 40)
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
          let hasFailed = isGone || (problem != nil && isOnline)
          MessageCard(message: message, actions: actions, isWhole: true, hasFailed: hasFailed)
        } else if problem == nil, !isGone, isOnline {
          ProgressView().frame(maxWidth: .infinity).padding(40).accessibilityLabel("Loading the message")
        }
        if isGone {
          Text("It is not there any more.").foregroundStyle(Theme.secondary).frame(maxWidth: .infinity).padding(40)
        }
        if let problem { LoadProblem(title: "The message did not load", text: problem) { Task { await load() } } }
        if message == nil, !isGone, !isOnline { MissingLine(host: actions.session.host.name) }
      }
      .padding(20)
      .readableWidth()
    }
    .navigationTitle(PersonalWords.name(message?.kind))
    .navigationBarTitleDisplayMode(.inline)
    .task(id: isOnline) { await load() }
    .onChange(of: store.isUnread(id), initial: true) { if store.message(id) != nil { store.markRead([id]) } }
  }

  private func load() async {
    guard isOnline else { return }
    if let known = store.message(id), !known.hasReport || known.report != nil { return problem = nil }
    do throws(RemoteError) {
      try await store.open(message: id)
      problem = nil
      store.markRead([id])
    } catch {
      if case .refused(_, _, _, 404) = error { isGone = true } else if error != .disconnected { problem = error.message }
    }
  }
}
