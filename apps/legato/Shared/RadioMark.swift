#if os(macOS)
  import SwiftUI

  /// The round mark of one choice in a list.
  struct RadioMark: View {
    let isPicked: Bool
    @ScaledMetric(relativeTo: .body) private var middle = Theme.bodyCap / 2

    var body: some View {
      let middle = middle
      Circle().strokeBorder(isPicked ? Theme.controlOn : Theme.borderStrong, lineWidth: 1.5)
        .overlay {
          Circle().fill(Theme.controlOn).frame(width: 8, height: 8).scaleEffect(isPicked ? 1 : 0.3)
            .opacity(isPicked ? 1 : 0)
        }
        .frame(width: 16, height: 16)
        .alignmentGuide(.firstTextBaseline) { $0[VerticalAlignment.center] + middle }
        .motion(Motion.press, value: isPicked)
        .accessibilityHidden(true)
    }
  }
#endif
