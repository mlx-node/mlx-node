import PortatoKit
import SwiftUI

/// Offers notifications once, after the person's first message from this device.
struct NotificationOffer: View {
  let push: PushRegistration
  let host: String
  var text = "Get a notification when Portato needs you or is done?"
  @Environment(\.dynamicTypeSize) private var size

  var body: some View {
    let isOffered = push.isOffered(by: host)
    Group {
      if isOffered {
        strip.font(.ui(.footnote)).card(radius: Theme.panelRadius).transition(.opacity)
          .accessibilityElement(children: .contain)
      }
    }
    .motion(Motion.smooth, value: isOffered)
  }

  private var strip: some View {
    let isTall = size.isAccessibilitySize
    let layout =
      isTall ? AnyLayout(VStackLayout(alignment: .leading, spacing: 0)) : AnyLayout(HStackLayout(spacing: 8))
    return layout {
      HStack(alignment: .firstTextBaseline, spacing: 10) {
        Image(systemName: "bell").foregroundStyle(Theme.secondary).accessibilityHidden(true)
        Text(text).fixedSize(horizontal: false, vertical: true)
      }
      .padding(.vertical, 8)
      .padding(.trailing, isTall ? 14 : 0)
      .frame(maxWidth: .infinity, alignment: .leading)
      HStack(spacing: 0) {
        Button { push.answerOffer(true) } label: {
          Text("Turn on").fontWeight(.medium).fixedSize().frame(minWidth: 44, minHeight: 44).contentShape(.rect)
        }
        .buttonStyle(.row)
        .accessibilityLabel("Turn on notifications")
        if isTall { Spacer(minLength: 0) }
        IconButton("No notifications", icon: "xmark") { push.answerOffer(false) }.foregroundStyle(Theme.secondary)
      }
    }
    .padding(.leading, 14)
  }
}
