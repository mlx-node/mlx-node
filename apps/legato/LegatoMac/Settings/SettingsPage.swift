/// The pages of the settings, in the order of the sidebar.
enum SettingsPage: Hashable, CaseIterable {
  case model, compare, pill, shortcuts, actions, languages, words, voice, apps, permissions, general

  var title: String {
    switch self {
    case .model: "Model"
    case .compare: "Compare"
    case .pill: "Pill"
    case .shortcuts: "Shortcuts"
    case .actions: "Actions"
    case .languages: "Languages"
    case .words: "Words and rules"
    case .voice: "Voice"
    case .apps: "Apps"
    case .permissions: "Permissions"
    case .general: "General"
    }
  }

  var symbol: String {
    switch self {
    case .model: "cpu"
    case .compare: "rectangle.split.3x1"
    case .pill: "capsule"
    case .shortcuts: "command"
    case .actions: "wand.and.stars"
    case .languages: "globe"
    case .words: "character.book.closed"
    case .voice: "speaker.wave.2"
    case .apps: "square.grid.2x2"
    case .permissions: "hand.raised"
    case .general: "gearshape"
    }
  }

  /// The groups of the sidebar.
  static let groups: [[SettingsPage]] = [
    [.model, .compare], [.pill, .shortcuts, .actions, .languages, .words, .voice], [.apps, .permissions, .general],
  ]
}
