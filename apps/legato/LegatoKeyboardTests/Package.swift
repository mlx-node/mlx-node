// swift-tools-version: 6.2
import PackageDescription

// What the keyboard decides without a view: the keys, the words of the bar, the checks and the actions, on an invented
// page. An extension cannot have a test run of its own, so its files are built once more here, through links.
let package = Package(
  name: "LegatoKeyboardTests",
  platforms: [.macOS(.v26)],
  dependencies: [.package(path: "../LegatoKit"), .package(path: "../../ios/PortatoKit")],
  targets: [
    .target(name: "FakeUIKit", swiftSettings: [.defaultIsolation(MainActor.self)]),
    .target(
      name: "LegatoKeyboardParts",
      dependencies: [
        "FakeUIKit", .product(name: "LegatoKit", package: "LegatoKit"),
        .product(name: "LegatoKeys", package: "LegatoKit"), .product(name: "PortatoKit", package: "PortatoKit"),
      ],
      // These need the real UIKit or the app group. `StandIns.swift` has what the model takes from them.
      exclude: ["Model/DeviceSpelling.swift", "Model/KeyboardNote.swift", "Model/ProxyDocument.swift"],
      swiftSettings: [
        .defaultIsolation(MainActor.self), .enableUpcomingFeature("NonisolatedNonsendingByDefault"),
        // A module with the name UIKit would also change what LegatoKit and PortatoKit build here.
        .unsafeFlags(["-module-alias", "UIKit=FakeUIKit"]),
      ]),
    .testTarget(
      name: "LegatoKeyboardPartsTests", dependencies: ["FakeUIKit", "LegatoKeyboardParts"],
      swiftSettings: [.defaultIsolation(MainActor.self), .enableUpcomingFeature("NonisolatedNonsendingByDefault")]),
  ]
)
