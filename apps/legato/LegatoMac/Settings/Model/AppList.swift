import AppKit
import LegatoKit

extension MacSettings {
  mutating func exclude(_ app: ExcludedApp) {
    guard !excludedApps.contains(where: { $0.id == app.id }) else { return }
    excludedApps.append(app)
    excludedApps.sort { $0.name.localizedStandardCompare($1.name) == .orderedAscending }
  }
}

/// The apps that a person can pick from.
enum AppList {
  /// The apps with a Dock icon, and the ones that live in the menu bar.
  static func running() -> [ExcludedApp] {
    sorted(
      NSWorkspace.shared.runningApplications.filter { $0.activationPolicy == .regular }.compactMap { app in
        app.bundleIdentifier.map { ExcludedApp(id: $0, name: app.localizedName ?? $0) }
      })
  }

  @concurrent
  static func installed(in folders: [URL] = folders) async -> [ExcludedApp] {
    sorted(folders.flatMap { apps(in: $0, depth: 1) })
  }

  nonisolated static let folders: [URL] = [
    URL(filePath: "/Applications"), URL(filePath: "/System/Applications"),
    .homeDirectory.appending(path: "Applications"),
    URL(filePath: "/System/Library/CoreServices/Finder.app"),
    // A hidden link in the folder of the apps, so the list of the folder leaves it out.
    URL(filePath: "/Applications/Safari.app"),
  ]

  /// Also in the folders that a maker of many apps has.
  nonisolated private static func apps(in folder: URL, depth: Int) -> [ExcludedApp] {
    if folder.pathExtension == "app" { return app(at: folder).map { [$0] } ?? [] }
    let items = try? FileManager.default.contentsOfDirectory(
      at: folder, includingPropertiesForKeys: [.isDirectoryKey], options: .skipsHiddenFiles)
    return (items ?? []).flatMap { item -> [ExcludedApp] in
      if item.pathExtension == "app" { return app(at: item).map { [$0] } ?? [] }
      let isFolder = (try? item.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) == true
      return isFolder && depth > 0 ? apps(in: item, depth: depth - 1) : []
    }
  }

  nonisolated private static func app(at place: URL) -> ExcludedApp? {
    guard let id = Bundle(url: place)?.bundleIdentifier else { return nil }
    let name = FileManager.default.displayName(atPath: place.path(percentEncoded: false))
    return ExcludedApp(id: id, name: name.hasSuffix(".app") ? String(name.dropLast(4)) : name)
  }

  /// Each app once, and never Legato itself.
  nonisolated static func sorted(_ apps: [ExcludedApp]) -> [ExcludedApp] {
    var ids: Set<String> = [Bundle.main.bundleIdentifier ?? ""]
    return apps.filter { ids.insert($0.id).inserted }
      .sorted { $0.name.localizedStandardCompare($1.name) == .orderedAscending }
  }

  /// What a menu has: the `running` ones, and the others after them. An app that is in the list of the person already
  /// is in neither.
  nonisolated static func offers(_ running: [ExcludedApp], _ installed: [ExcludedApp], without known: [String])
    -> (open: [ExcludedApp], others: [ExcludedApp])
  {
    let open = running.filter { !known.contains($0.id) }
    let seen = Set(known + open.map(\.id))
    return (open, installed.filter { !seen.contains($0.id) })
  }
}
