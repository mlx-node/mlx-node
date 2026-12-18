import PortatoKit
import SwiftUI

/// Keeps the screen on while a file goes to the computer. The upload stops when the device locks.
struct KeepAwake: ViewModifier {
  let session: HostSession?

  private struct Need: Equatable {
    var isUploading: Bool
    var isOnline: Bool
  }
  private var need: Need {
    Need(isUploading: session?.uploads.isActive == true, isOnline: session?.link.isOnline == true)
  }

  func body(content: Content) -> some View {
    content.task(id: need) {
      UIApplication.shared.isIdleTimerDisabled = need.isUploading
      guard need.isUploading, !need.isOnline else { return }
      // A computer that stays away must not empty the battery.
      try? await Task.sleep(for: .seconds(120))
      if !Task.isCancelled { UIApplication.shared.isIdleTimerDisabled = false }
    }
  }
}
