import PortatoKit
import SwiftUI

/// An action that sends its message. It stays live after it sent, and a check shows for a moment.
struct UiButton: View {
  let part: UiPart
  let scope: UiScope

  private var kind: PortatoButtonStyle.Kind {
    switch part.node.string("tone") {
    case "info": .primary
    case "danger": .dangerFill
    default: .secondary
    }
  }

  var body: some View {
    let send = part.node.string("send")
    Button {
      guard let fence = scope.sender, let send else { return }
      scope.act.send(send, UiEvent(fence, node: part.id, kind: .send))
    } label: {
      HStack(spacing: 8) {
        Text(part.node.words("label"))
        if part.isFresh { DrawnCheck(size: 18).transition(.opacity) }
      }
    }
    .buttonStyle(.portato(kind, wide: false, scales: true))
    .disabled(scope.sender == nil || send == nil || part.node.flag("disabled"))
    .motion(Motion.smooth, value: part.isFresh)
    .sensoryFeedback(.success, trigger: part.isFresh) { _, isFresh in isFresh }
  }
}

/// Options that answer: the pick sends a message. The sent option keeps the picked look; the others step back.
struct UiChoice: View {
  let part: UiPart
  let scope: UiScope

  var body: some View {
    let options = part.kids.filter { $0.node.tag == "Option" }
    let isAnswered = options.contains(where: \.isSent)
    VStack(alignment: .leading, spacing: 8) {
      if let prompt = part.node.string("prompt"), !prompt.isEmpty {
        Text(prompt).font(.ui(.subheadline, .medium)).fixedSize(horizontal: false, vertical: true)
      }
      VStack(spacing: 0) {
        ForEach(options) { option in
          if option.id != options.first?.id { Divider().overlay(Theme.border) }
          let send = option.node.string("send")
          let isEnabled = scope.sender != nil && send != nil && !option.node.flag("disabled")
          ChoiceRow(
            title: option.node.words("label"), detail: option.node.string("detail"), isPicked: option.isSent,
            presses: true
          ) {
            guard let fence = scope.sender, let send else { return }
            scope.act.send(send, UiEvent(fence, node: option.id, kind: .send))
          }
          .motion(Motion.press, value: option.isSent)
          .overlay(alignment: .trailing) {
            if option.isFresh { DrawnCheck(size: 20).padding(.trailing, 12).transition(.opacity) }
          }
          .motion(Motion.smooth, value: option.isFresh)
          .disabled(!isEnabled)
          .opacity(!isEnabled || isAnswered && !option.isSent ? 0.6 : 1)
          .motion(Motion.smooth, value: isAnswered)
          .arrives(option.id, scope)
        }
      }
      .card(radius: Theme.wellRadius)
    }
    .sensoryFeedback(.success, trigger: options.contains(where: \.isFresh)) { _, isFresh in isFresh }
  }
}
