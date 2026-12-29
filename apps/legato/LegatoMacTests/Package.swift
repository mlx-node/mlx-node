// swift-tools-version: 6.2
import PackageDescription

// The parts of the Mac app that decide something without a view. An app target cannot have a Swift Testing run without a
// window on the screen, so they are built once more here, through links to the same files.
let package = Package(
  name: "LegatoMacTests",
  platforms: [.macOS(.v26)],
  dependencies: [.package(path: "../LegatoKit"), .package(path: "../../ios/PortatoKit")],
  targets: [
    .target(
      name: "LegatoMacParts",
      dependencies: [
        .product(name: "LegatoKit", package: "LegatoKit"), .product(name: "LegatoDesk", package: "LegatoKit"),
        .product(name: "PortatoKit", package: "PortatoKit"),
      ],
      exclude: [
        "Design/Keyboard.swift", "Design/KeyboardFold.swift", "Design/ModelMark.swift", "Shared/AppFonts.swift",
        "Shared/Lucide-ISC.txt", "Shared/TextSheet.swift", "Shared/TranslateNote.swift",
      ],
      swiftSettings: [.defaultIsolation(MainActor.self), .enableUpcomingFeature("NonisolatedNonsendingByDefault")]),
    .testTarget(
      name: "LegatoMacPartsTests", dependencies: ["LegatoMacParts"],
      swiftSettings: [.defaultIsolation(MainActor.self)]),
  ]
)
