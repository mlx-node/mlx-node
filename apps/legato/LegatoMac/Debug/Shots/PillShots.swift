#if DEBUG
  import LegatoKit
  import SwiftUI

  extension Shot {
    static var pill: [Shot] {
      [
        pill("pill") { _ in }, pill("pill-plain") { $0.pillStyle = .plain },
        pill("pill-icons") { $0.pillShowsNames = false }, pill("pill-word", text: "brisk") { _ in },
        Shot("copied-note", ground: .raised(PillView.radius)) { CopiedView() },
      ]
    }

    private static func pill(
      _ name: String, text: String = PreviewWritingEngine.sampleText, _ change: @escaping (inout MacSettings) -> Void
    ) -> Shot {
      let app = { Demo.app(pace: .zero) { change(&$0.mac) } }
      return Shot(name, ground: .raised(PillView.radius), app: app) {
        PillView(choices: ActionChoice.pill(app().settings, for: text), source: .preview) { _ in }
      }
    }
  }
#endif
