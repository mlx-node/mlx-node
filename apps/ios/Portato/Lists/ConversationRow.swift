import PortatoKit
import SwiftUI

struct ConversationRow: View {
  let conversation: Conversation
  let model: String
  let activity: HostState.Active?
  @Environment(\.dynamicTypeSize) private var size

  private var title: String {
    let title = PlainText.oneLine(conversation.title)
    return title.isEmpty ? "New conversation" : title
  }

  var body: some View {
    VStack(alignment: .leading, spacing: 4) {
      HStack(alignment: .firstTextBaseline, spacing: 8) {
        if activity?.waiting == true {
          StatusDot(color: Theme.warning)
        } else if activity?.busy == true {
          Spinner()
        }
        Text(title).font(.body.weight(.medium)).lineLimit(size.isAccessibilitySize ? 2 : 1)
        Spacer(minLength: 8)
        if !size.isAccessibilitySize { time }
      }
      let layout = size.isAccessibilitySize
        ? AnyLayout(VStackLayout(alignment: .leading, spacing: 4))
        : AnyLayout(HStackLayout(alignment: .firstTextBaseline, spacing: 8))
      layout {
        if activity?.waiting == true {
          Text("Needs you").fontWeight(.medium).foregroundStyle(Theme.warning)
        }
        if conversation.mode == .work {
          HStack(alignment: .firstTextBaseline, spacing: 4) {
            Image(systemName: "folder").font(.caption)
            Text(conversation.folderName.map(PlainText.oneLine) ?? "No folder")
          }
        }
        Text(model)
        if size.isAccessibilitySize { time }
      }
      .font(.footnote)
      .foregroundStyle(Theme.secondary)
      .lineLimit(1)
    }
    .contentShape(.rect)
    .accessibilityElement(children: .ignore)
    .accessibilityLabel(spoken)
    .accessibilityAddTraits(.isButton)
  }

  private var time: some View {
    Text(Formats.ago(conversation.updatedAt)).font(.footnote).monospacedDigit().foregroundStyle(Theme.tertiary)
  }

  private var spoken: String {
    var parts = [title]
    if activity?.waiting == true {
      parts.append("Needs you")
    } else if activity?.busy == true {
      parts.append("Running")
    }
    if conversation.mode == .work { parts.append(conversation.folderName.map { "Folder \($0)" } ?? "No folder") }
    parts.append(model)
    parts.append(conversation.updatedAt.formatted(.relative(presentation: .named)))
    return parts.joined(separator: ", ")
  }
}

struct LoadingRow: View {
  var body: some View {
    VStack(alignment: .leading, spacing: 4) {
      Text("A conversation with a title").font(.body.weight(.medium))
      Text("folder and model name").font(.footnote)
    }
    .redacted(reason: .placeholder)
    .shimmer()
  }
}
