import Foundation
import LegatoKit

let usage = """
  Runs the prompts of Legato against a real model and counts what they get right.

  legato-lab <what> --url http://127.0.0.1:18990 [--model <id>]
  legato-lab <what> --provider claude|openAI|gemini [--model <id>]     the key comes from LEGATO_KEY

  <what> is check, rewrite, translate or read (Explain and Define).

    --cases <file>   a file, or the name of one in Cases, such as check-held-out.json
    --only <id,id>   these cases only
    --verbose        also the corrections of the cases that pass, and the texts of the other ones
    --raw            also the answers as they came
  """

struct Options {
  var command = ""
  var values: [String: String] = [:]
  var isVerbose = false
  var isRaw = false

  init?(_ arguments: [String]) {
    var rest = arguments[...]
    guard let command = rest.popFirst(), ["check", "rewrite", "translate", "read"].contains(command) else { return nil }
    self.command = command
    while let name = rest.popFirst() {
      if name == "--verbose" {
        isVerbose = true
      } else if name == "--raw" {
        isRaw = true
      } else if ["--url", "--model", "--provider", "--cases", "--only"].contains(name), let value = rest.popFirst() {
        values[name] = value
      } else {
        return nil
      }
    }
  }

  var place: LabEngine.Place? {
    if let url = values["--url"] { return .engine(url: url, model: values["--model"]) }
    guard let provider = values["--provider"].flatMap(Provider.init), provider.needsKey,
      let key = ProcessInfo.processInfo.environment["LEGATO_KEY"]
    else { return nil }
    return .company(provider, key: key, model: values["--model"])
  }

  func cases<Case: Decodable & Identifiable>(_ standard: String) throws -> [Case] where Case.ID == String {
    let name = values["--cases"] ?? standard
    let own = Bundle.module.url(forResource: "Cases/\(name)", withExtension: nil)
    let file = name.contains("/") ? URL(fileURLWithPath: name) : own ?? URL(fileURLWithPath: name)
    let all = try JSONDecoder().decode([Case].self, from: Data(contentsOf: file))
    guard let only = values["--only"]?.split(separator: ",").map(String.init) else { return all }
    return all.filter { only.contains($0.id) }
  }
}

setlinebuf(stdout)
guard let options = Options(Array(CommandLine.arguments.dropFirst())), let place = options.place else {
  print(usage)
  exit(2)
}
let engine = LabEngine(place)
do {
  let isRight =
    switch options.command {
    case "check": try await CheckLab(engine: engine, options: options).run()
    case "rewrite": try await RewriteLab(engine: engine, options: options).run()
    default: try await AnswerLab(engine: engine, options: options).run()
    }
  exit(isRight ? 0 : 1)
} catch {
  print("\(error)")
  exit(1)
}
