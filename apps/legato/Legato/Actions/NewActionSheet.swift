import LegatoKit
import SwiftUI

/// Starts a new action from an empty page or from a template.
struct NewActionSheet: View {
  let add: (WritingAction) -> Void
  @Environment(\.dismiss) private var dismiss

  var body: some View {
    NavigationStack {
      ScrollView {
        VStack(spacing: 10) {
          Choice(
            symbol: "plus", name: "Empty action", detail: "Say in your own words what the model must do.") {
            add(WritingAction(name: "", symbol: "sparkles", instruction: ""))
          }
          ForEach(ActionTemplates.all) { template in
            Choice(symbol: template.symbol, name: template.name, detail: template.instruction) {
              var action = template
              action.id = UUID().uuidString
              add(action)
            }
          }
        }
        .padding(16)
        .readableWidth()
      }
      .navigationTitle("New action")
      .navigationBarTitleDisplayMode(.inline)
      .toolbar {
        ToolbarItem(placement: .topBarLeading) { Button("Close", systemImage: "xmark") { dismiss() } }
      }
    }
    .foregroundStyle(Theme.foreground)
    .presentationDetents([.large])
    .presentationDragIndicator(.visible)
  }

  private struct Choice: View {
    let symbol: String
    let name: String
    let detail: String
    let pick: () -> Void

    var body: some View {
      Button(action: pick) {
        HStack(alignment: .top, spacing: 12) {
          ActionIconTile(symbol: symbol)
          VStack(alignment: .leading, spacing: 4) {
            Text(name).font(.ui(.body, .medium)).foregroundStyle(Theme.foreground)
            Text(detail).font(.ui(.footnote)).foregroundStyle(Theme.secondary)
              .fixedSize(horizontal: false, vertical: true)
          }
          .multilineTextAlignment(.leading)
          Spacer(minLength: 0)
        }
        .padding(14)
        .card()
        .contentShape(.rect(cornerRadius: Theme.cardRadius))
      }
      .buttonStyle(.press)
    }
  }
}
