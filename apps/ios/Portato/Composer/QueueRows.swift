import PortatoKit
import SwiftUI

/// The messages that wait for the answer to end.
struct QueueRows: View {
  let store: ThreadStore
  let queue: QueueState
  let failed: (String?) -> Void

  var body: some View {
    VStack(spacing: 0) {
      if let hold {
        HStack(spacing: 8) {
          Image(systemName: "pause.circle").foregroundStyle(Theme.warning).accessibilityHidden(true)
          Text(hold).foregroundStyle(Theme.foreground)
          Spacer(minLength: 8)
          AsyncButton("Send next") {
            do throws(RemoteError) {
              try await store.releaseQueue()
              failed(nil)
            } catch {
              failed(error.message)
            }
          }
          .font(.ui(.footnote, .medium))
          .buttonStyle(.plain)
          .frame(minHeight: 44)
        }
        .padding(.horizontal, 14)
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

  private func row(_ item: QueuedMessage) -> some View {
    HStack(spacing: 8) {
      Image(systemName: "clock").foregroundStyle(Theme.tertiary).accessibilityHidden(true)
      Text(text(item)).lineLimit(1).foregroundStyle(Theme.secondary)
      Spacer(minLength: 0)
      AsyncButton {
        do throws(RemoteError) {
          try await store.removeQueued(item.id)
          failed(nil)
        } catch {
          failed(error.message)
        }
      } label: {
        Image(systemName: "xmark").foregroundStyle(Theme.tertiary).frame(width: 44, height: 40).contentShape(.rect)
      }
      .buttonStyle(.plain)
      .accessibilityLabel("Remove \(text(item))")
    }
    .padding(.leading, 14)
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
