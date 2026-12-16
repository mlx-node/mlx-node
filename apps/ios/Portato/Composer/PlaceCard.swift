import PortatoKit
import SwiftUI

/// The folder of a new Work conversation: the picked one, the recent ones, or none.
struct PlaceCard<Branch: View>: View {
  let place: WorkPlace
  let recent: [String]
  let scratchRoot: String
  let choose: (WorkPlace) -> Void
  let browse: () -> Void
  /// The git branch of the picked folder.
  @ViewBuilder let branch: Branch
  @Environment(\.dynamicTypeSize) private var size

  var body: some View {
    VStack(alignment: .leading, spacing: 8) {
      VStack(spacing: 0) {
        Button(action: browse) {
          HStack(spacing: 12) {
            Image(systemName: "folder").font(.ui(.subheadline)).iconColumn(22).foregroundStyle(Theme.secondary)
            VStack(alignment: .leading, spacing: 2) {
              Text("Folder").font(.ui(.footnote)).foregroundStyle(Theme.secondary)
              Text(title).font(.ui(.body, .medium)).lineLimit(size.isAccessibilitySize ? 3 : 1)
                .multilineTextAlignment(.leading)
              if let path = place.path {
                Text(PlainText.oneLine(path)).font(.ui(.footnote)).foregroundStyle(Theme.tertiary)
                  .lineLimit(1).truncationMode(.head)
              }
            }
            Spacer(minLength: 0)
            if !size.isAccessibilitySize { Text("Choose").font(.ui(.subheadline, .medium)).foregroundStyle(Theme.secondary) }
          }
          .padding(.horizontal, 12)
          .padding(.vertical, 14)
          .contentShape(.rect)
        }
        .buttonStyle(.plain)
        branch
        Divider().overlay(Theme.border)
        ChoiceRow(
          title: "No folder", detail: "A new empty folder in \(PlainText.oneLine(scratchRoot))",
          isPicked: place == .noFolder
        ) { choose(.noFolder) }
      }
      .card()
      if !recent.isEmpty {
        GroupLabel(title: "Recent folders").padding(.top, 8)
        VStack(spacing: 0) {
          ForEach(recent, id: \.self) { path in
            if path != recent.first { Divider().overlay(Theme.border) }
            ChoiceRow(
              title: PlainText.oneLine(PlainText.lastPart(path)), detail: PlainText.oneLine(path),
              isPicked: place.path == path
            ) { choose(.folder(path)) }
          }
        }
        .card()
      }
    }
    .sensoryFeedback(.selection, trigger: place)
  }

  private var title: String {
    switch place {
    case .none: "Choose a folder"
    case .folder(let path): PlainText.oneLine(PlainText.lastPart(path))
    case .noFolder: "No folder"
    }
  }
}
