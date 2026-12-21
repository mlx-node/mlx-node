import Foundation
import PortatoKit

/// The words of the Images page (`packages/dashboard/ui/src/lib/images/strings.ts`). The result of a run is a "picture".
enum ImageWords {
  static func title(_ prompt: String) -> String {
    prompt.isEmpty ? "A picture" : PlainText.cutMiddle(PlainText.oneLine(prompt), to: 90)
  }

  /// `6 s`, then `2 min`.
  static func time(ms: Double) -> String {
    ms < 90_000 ? "\(max(1, Int((ms / 1_000).rounded()))) s" : "\(Int((ms / 60_000).rounded())) min"
  }

  static func status(_ job: ImageJob?, isShort: Bool = false) -> String {
    guard let job else { return "Starting" }
    switch job.status {
    case .waiting: return "Waiting"
    case .rewriting: return isShort ? "Rewriting…" : "Rewriting prompt…"
    case .loading: return isShort ? "Loading" : job.task == .edit ? "Loading the edit model" : "Loading the model"
    case .drawing where job.step == 0: return "Drawing"
    case .drawing: return isShort ? "\(job.step) of \(job.totalSteps)" : "Step \(job.step) of \(job.totalSteps)"
    case .finishing: return "Finishing"
    }
  }

  static func day(_ date: Date) -> String {
    let calendar = Calendar.current
    if calendar.isDateInToday(date) { return "Today" }
    if calendar.isDateInYesterday(date) { return "Yesterday" }
    let isThisYear = calendar.isDate(date, equalTo: .now, toGranularity: .year)
    return date.formatted(
      isThisYear ? .dateTime.weekday(.wide).month(.wide).day() : .dateTime.month(.wide).day().year())
  }

  static func size(_ size: ImageSize) -> String { "\(size.width) × \(size.height)" }

  static func failure(_ failure: ImageFailure) -> (title: String, note: String) {
    failure.isOutOfMemory
      ? ("Not enough memory", "Close other apps on the computer, or choose a smaller size.")
      : ("The picture was not made", PlainText.visible(failure.message))
  }
}

extension ImageTask {
  var needs: String { self == .create ? "Making a picture from words" : "Changing a picture" }
  var title: String { self == .create ? "Make pictures from words" : "Change and combine pictures" }
}

extension ImageSpeed {
  var name: String { self == .fast ? "Fast" : "Fine" }
}
