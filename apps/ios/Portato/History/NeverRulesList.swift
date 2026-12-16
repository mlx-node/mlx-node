import PortatoKit
import SwiftUI

/// The commands that the app denies by itself in one Work folder.
struct NeverRulesList: View {
  let store: ThreadStore
  let folder: String
  @State private var rules: [NeverRule]?
  @State private var problem: String?

  var body: some View {
    ScrollView {
      VStack(alignment: .leading, spacing: 16) {
        if let rules {
          if rules.isEmpty {
            Text("No rules in this folder.").font(.ui(.subheadline)).foregroundStyle(Theme.secondary)
          } else {
            VStack(spacing: 0) {
              ForEach(rules) { rule in
                if rule.id != rules.first?.id { Divider().overlay(Theme.border) }
                row(rule)
              }
            }
            .card(radius: Theme.panelRadius)
          }
        } else if problem == nil {
          ProgressView().frame(maxWidth: .infinity).padding(40)
        }
        if let problem { ProblemLine(text: problem) }
        Text(
          """
          The app denies commands that start with these words. Not a sandbox: a script or another program can still \
          do the same.
          """
        )
        .font(.ui(.footnote)).foregroundStyle(Theme.secondary)
      }
      .padding(20)
    }
    .background(Theme.surface)
    .navigationTitle("Never allowed in \(folder)")
    .navigationBarTitleDisplayMode(.inline)
    .motion(Motion.smooth, value: rules)
    .task {
      do throws(RemoteError) { rules = try await store.neverRules() } catch { problem = "Could not read the rules." }
    }
  }

  private func row(_ rule: NeverRule) -> some View {
    HStack(spacing: 8) {
      VStack(alignment: .leading, spacing: 2) {
        Text(PlainText.oneLine(rule.words)).font(.code(.footnote))
        Text(rule.at.formatted(date: .abbreviated, time: .shortened)).font(.ui(.caption)).foregroundStyle(Theme.tertiary)
      }
      Spacer(minLength: 8)
      AsyncButton {
        do throws(RemoteError) {
          try await store.removeRule(rule.id)
          rules?.removeAll { $0.id == rule.id }
          problem = nil
        } catch {
          problem = "The rule was not removed. \(error.message)"
        }
      } label: {
        Image(systemName: "trash").foregroundStyle(Theme.secondary).frame(width: 44, height: 44).contentShape(.rect)
      }
      .buttonStyle(.plain)
      .accessibilityLabel("Remove the rule: never allow \(PlainText.oneLine(rule.words))")
    }
    .padding(.leading, 14)
    .padding(.vertical, 6)
  }
}
