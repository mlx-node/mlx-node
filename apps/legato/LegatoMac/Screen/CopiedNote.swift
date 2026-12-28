import AppKit
import SwiftUI

/// Says for a moment that the text of the screen is on the clipboard.
final class CopiedNote {
  private var window: DeskPanel?
  private var end: Task<Void, Never>?

  func show(beside place: CGRect, _ app: DeskModel) {
    end?.cancel()
    window?.leave()
    guard let screen = NSScreen.with(place) else { return }
    let new = DeskPanel(takesKeys: false, glass: PillView.radius, content: CopiedView().desk(app))
    let pointer = CGPoint(x: place.midX, y: place.minY)
    new.rise(to: PillPlace.frame(of: new.wantedSize, selection: place, pointer: pointer, in: screen.visibleFrame))
    window = new
    NSAccessibility.post(
      element: NSApp as Any, notification: .announcementRequested, userInfo: [.announcement: CopiedView.words])
    end = Task { [weak self] in
      try? await Task.sleep(for: .seconds(1.8))
      guard !Task.isCancelled else { return }
      self?.window?.leave()
      self?.window = nil
    }
  }
}

struct CopiedView: View {
  static let words = "The text is copied"

  var body: some View {
    HStack(spacing: 8) {
      Image(systemName: "checkmark").foregroundStyle(Theme.success)
      Text(Self.words)
    }
    .font(.ui(.callout, .medium))
    .padding(.horizontal, 14)
    .frame(height: 36)
    .fixedSize()
  }
}
