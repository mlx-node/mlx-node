import SwiftUI

extension View {
  /// Buttons under a page that scrolls. The page fades out over them, and its end scrolls clear of them.
  func bottomBar(
    width: CGFloat = Theme.readableWidth, isOn: Bool = true, @ViewBuilder _ buttons: () -> some View
  ) -> some View {
    let buttons = buttons()
    return safeAreaInset(edge: .bottom, spacing: 0) {
      if isOn {
        buttons
          .barType()
          .padding(.top, 28)
          .padding(.bottom, 10)
          .frame(maxWidth: width)
          .frame(maxWidth: .infinity)
          .background { BarShade().ignoresSafeArea() }
      }
    }
  }
}

extension View {
  /// The type of buttons that stay on the screen. Larger letters would leave no room for the page.
  func barType() -> some View { dynamicTypeSize(...DynamicTypeSize.accessibility1) }
}

/// The fade has a fixed height, because the ground under it goes on behind the keyboard.
struct BarShade: View {
  var body: some View {
    VStack(spacing: 0) {
      LinearGradient(colors: [Theme.background.opacity(0), Theme.background], startPoint: .top, endPoint: .bottom)
        .frame(height: 28)
      Theme.background
    }
    .allowsHitTesting(false)
  }
}
