import LegatoKit

nonisolated extension CheckLevel {
  var name: String { self == .standard ? "Standard" : "Thorough" }
}

nonisolated extension EnglishVariant {
  var name: String {
    switch self {
    case .any: "As I write"
    case .american: "American"
    case .british: "British"
    case .canadian: "Canadian"
    case .australian: "Australian"
    case .indian: "Indian"
    }
  }
}
