@_exported import Foundation
@_exported import Observation

// The names of UIKit that the model of the keyboard uses. Nothing here reaches the Mac that runs the tests.

public enum UIAccessibility {
  /// Of one task and the ones that it starts, so that tests can run beside each other.
  @TaskLocal public static var isVoiceOverRunning = false
  public static let isReduceMotionEnabled = true
}

public enum AccessibilityNotification {
  public struct Announcement {
    public init(_ text: String) {}
    public func post() {}
  }
}

public final class UIPasteboard {
  public static let general = UIPasteboard()
  public var string: String?
}

public final class UINotificationFeedbackGenerator {
  public enum FeedbackType { case success }
  public init() {}
  public func notificationOccurred(_ type: FeedbackType) {}
}
