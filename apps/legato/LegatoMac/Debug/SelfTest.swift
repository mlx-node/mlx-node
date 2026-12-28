#if DEBUG
  import AppKit
  import LegatoDesk
  import LegatoKit

  /// One text through the panel and the live engine, without a window. It prints what came of each action, and nothing
  /// of the text or of an answer.
  enum SelfTest {
    static func run(on text: String) {
      NSApp.setActivationPolicy(.prohibited)
      guard DebugArguments.settingsFolder != nil, DebugArguments.isReal else {
        print("It needs -settingsFolder, and -endpointFile or -engineURL. Never the settings of a person.")
        exit(2)
      }
      Task {
        let app = DeskModel.live { _, _ in Demo.parts() }
        if app.settings.provider == nil { app.pick(.thisMac) }
        let model = PanelModel(store: app.store, engine: app.engine, pictures: app.desk.pictures, voice: app.desk.voice)
        var isGood = true
        for id in ["translate", "explain", ActionChoice.checkId] {
          let start = ContinuousClock.now
          model.open(.text(DeskText(text: text, way: .selection, app: .preview, isEditable: true), id))
          while model.isWorking { try? await Task.sleep(for: .milliseconds(20)) }
          let time = start.duration(to: .now).formatted(.units(allowed: [.seconds], fractionalPart: .show(length: 1)))
          let source = model.work?.answers?.main.source?.words ?? "nobody"
          isGood = isGood && model.work?.answers?.isAnswered == true
          print("\(id): \(outcome(of: model)), \(time), by \(source)")
        }
        exit(isGood ? 0 : 1)
      }
    }

    private static func outcome(of model: PanelModel) -> String {
      if let problem = model.work?.problem { return "no answer (\(problem.title))" }
      guard let answers = model.work?.answers, answers.isAnswered else { return "no answer" }
      let place = model.replacement == nil ? "" : ", can be replaced"
      if let check = answers.check { return "corrections: \(check.corrections.count)" + place }
      let language = model.answerLanguage.map { " in \($0)" } ?? ""
      return "\(answers.main.run.answer.count) characters" + language + place
    }
  }
#endif
