#if DEBUG
  import Foundation
  import LegatoKit

  /// The launch arguments of a debug build.
  ///
  ///     -demo [panel|settings|setup]   invented texts and answers, all in memory. No monitor, no sign in the menu bar.
  ///     -shots <folder> [-only <word>] draws the views of ``Shot`` to PNG files, light and dark, and quits. `-only`
  ///                                    takes those with this word in their name. `-wait <seconds>` waits longer.
  ///     -frames <folder> [-only <word>] draws each ``Film`` at several times to PNG files, and quits.
  ///     -selfTest <text>               sends the text through three actions and prints what came of them, without a
  ///                                    window. It needs the next argument, and one of the last two.
  ///     -lookAt <bundle id>            prints what Legato can read in that app, as roles and lengths, and quits.
  ///                                    `-switch` asks an Electron app for its pages first. Start it with `open`, or
  ///                                    macOS takes the permission of the terminal.
  ///     -settingsFolder <folder>       `settings.json` is there. Keys and pairings are in memory.
  ///     -endpointFile <file>           stands in for the file that Portato writes for programs on this Mac.
  ///     -engineURL <address>           an engine on this Mac without a token, in the place of each Portato.
  enum DebugArguments {
    static let isDemo = all.contains("-demo")
    static let demoScreen = value(of: "-demo") ?? "panel"
    static let shots = file("-shots")
    static let frames = file("-frames")
    static let only = value(of: "-only")
    static let wait = value(of: "-wait").flatMap(Double.init).map { Duration.seconds($0) }
    static let selfTest = value(of: "-selfTest")
    static let lookAt = value(of: "-lookAt")
    static let isSwitching = all.contains("-switch")
    static let settingsFolder = file("-settingsFolder")
    static let localPortato = file("-endpointFile").map { LocalPortato(file: $0) { true } } ?? LocalPortato()
    /// The demo and the shots get their answers from an engine.
    static let isReal = all.contains("-endpointFile") || all.contains("-engineURL")

    private static let all = ProcessInfo.processInfo.arguments

    private static func value(of name: String) -> String? {
      guard let index = all.firstIndex(of: name), index + 1 < all.count, !all[index + 1].hasPrefix("-") else {
        return nil
      }
      return all[index + 1]
    }

    private static func file(_ name: String) -> URL? { value(of: name).map { URL(filePath: $0) } }
  }
#endif
