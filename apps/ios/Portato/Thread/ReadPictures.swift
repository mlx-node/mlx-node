import PortatoKit
import SwiftUI

/// The pictures that the model read in these calls, under their card. One picture has its own size. More are tiles:
/// the first four, then how many more there are.
struct ReadPictures: View {
  let tools: [TranscriptRow.Tool]
  let context: ThreadContext
  @State private var isAll = false

  private struct Shown: Identifiable {
    struct ID: Hashable {
      let call: String
      let number: Int
    }
    let id: ID
    let picture: ToolCall.Picture
  }

  var body: some View {
    let all = tools.flatMap { tool in
      tool.call.pictures.map { Shown(id: .init(call: tool.call.id, number: $0.id), picture: $0) }
    }
    // "+1" would take the room of the picture itself.
    let shown = isAll || all.count <= 5 ? all : Array(all.prefix(4))
    let side: CGFloat = all.count <= 3 ? 112 : 62
    if all.count == 1, let one = all.first {
      loaded(one, .own(one.picture.size))
    } else if !all.isEmpty {
      FlowLayout(spacing: 6) {
        ForEach(shown) { loaded($0, .tile(side)) }
        if shown.count < all.count {
          Button {
            isAll = true
          } label: {
            Text("+\(all.count - shown.count)")
              .font(.ui(.subheadline)).monospacedDigit().foregroundStyle(Theme.secondary)
              .frame(width: side, height: side)
              .background(Theme.muted, in: .rect(cornerRadius: Theme.panelRadius, style: .continuous))
              .overlay {
                RoundedRectangle(cornerRadius: Theme.panelRadius, style: .continuous)
                  .strokeBorder(Theme.border, lineWidth: 1)
              }
          }
          .buttonStyle(.plain)
          .accessibilityLabel("Show \(all.count - shown.count) more pictures")
        }
      }
      .motion(Motion.smooth, value: isAll)
    }
  }

  private func loaded(_ shown: Shown, _ box: LoadedPicture.Box) -> some View {
    LoadedPicture(box: box) { [store = context.store, agent = context.agent, id = shown.id] in
      await store.picture(call: id.call, id.number, session: agent)
    }
  }
}
