#if DEBUG
  import LegatoDesk
  import LegatoKit
  import SwiftUI

  extension Shot {
    static var setup: [Shot] {
      Show.allCases.map { show in
        Shot("setup-show-\(show)", wait: .seconds(1)) {
          ShowStep(still: show).padding(40).frame(width: show == .translate ? 580 : 660, height: 560, alignment: .top)
        }
      } + [
        step("start", .show, wait: .milliseconds(1600)),
        step("played", .show, wait: .seconds(6)), step("model", .model),
        step("model-missing", .model, state: .missing, problem: .notSetUp), step("control", .control),
        step("control-old", .control, access: PreviewAccess(control: .none, hasAppList: false)), step("try", .test),
        step("control-none", .control, access: PreviewAccess(control: .none)),
        step("try-problem", .test, problem: .notSetUp) { $0.mac.showsPill = false },
        Shot(
          "setup-control-waits", app: { Demo.app(desk: Demo.parts(access: PreviewAccess(control: .none))) }
        ) { ControlLevels(watch: nil, isMain: true, hasAsked: true).padding(40).frame(width: 660) },
      ] + SetupStep.allCases.flatMap { one in
        [
          step("rtl-\(one)", one, state: .missing, wait: .seconds(6), isRightToLeft: true, problem: .notSetUp,
            access: PreviewAccess(control: .none)),
          step("small-\(one)", one, state: .closed, wait: .seconds(6), size: CGSize(width: 580, height: 480)),
        ]
      }
    }

    private static func step(
      _ name: String, _ step: SetupStep, state: PortatoWatch.State = .ready(by: nil),
      wait: Duration = .milliseconds(400), size: CGSize = SetupWindow.size, isRightToLeft: Bool = false,
      problem: WritingProblem? = nil, access: PreviewAccess = PreviewAccess(control: .someApps),
      change: @escaping (inout WritingSettings) -> Void = { _ in }
    ) -> Shot {
      Shot(
        "setup-\(name)", size: size, wait: wait,
        app: { Demo.app(pace: .zero, problem: problem, desk: Demo.parts(access: access), change) }
      ) {
        SetupView(portato: PortatoWatch { state }, step: step).safeAreaPadding(.top, 28)
          .environment(\.layoutDirection, isRightToLeft ? .rightToLeft : .leftToRight)
      }
    }
  }
#endif
