import SwiftUI

/// A title, a value at the end, and the arrow of a row that opens a page.
struct LinkRow: View {
  let title: String
  var value: String?
  var detail: String?
  var tone = Tone.neutral

  var body: some View {
    HStack(spacing: 12) {
      VStack(alignment: .leading, spacing: 2) {
        // A value that does not fit beside its title goes under it, and nothing is cut.
        ViewThatFits(in: .horizontal) {
          HStack(spacing: 12) {
            words
            Spacer(minLength: 0)
            state
          }
          .lineLimit(1)
          VStack(alignment: .leading, spacing: 4) {
            words
            state
          }
        }
        if let detail { Text(detail).font(.ui(.footnote)).foregroundStyle(Theme.secondary) }
      }
      .multilineTextAlignment(.leading)
      .frame(maxWidth: .infinity, alignment: .leading)
      Image(systemName: "chevron.right").font(.ui(.footnote, .medium)).foregroundStyle(Theme.tertiary)
        .accessibilityHidden(true)
    }
    .row()
  }

  private var words: some View { Text(title).foregroundStyle(Theme.foreground) }
  @ViewBuilder private var state: some View { if let value { Text(value).foregroundStyle(tone.color) } }
}

struct SwitchRow: View {
  let title: String
  var detail: String?
  @Binding var isOn: Bool

  var body: some View {
    Toggle(isOn: $isOn) {
      VStack(alignment: .leading, spacing: 2) {
        Text(title)
        if let detail {
          Text(detail).font(.ui(.footnote)).foregroundStyle(Theme.secondary)
            .fixedSize(horizontal: false, vertical: true)
        }
      }
    }
    .tint(Theme.success)
    .row()
  }
}

/// A title and a menu with the picked choice.
struct MenuRow<Value: Hashable, Choices: View>: View {
  let title: String
  /// The name of the picked choice.
  let value: String
  @Binding var picked: Value
  @ViewBuilder let choices: Choices
  @Environment(\.dynamicTypeSize) private var type

  var body: some View {
    let layout =
      type.isAccessibilitySize
      ? AnyLayout(VStackLayout(alignment: .leading, spacing: 0)) : AnyLayout(HStackLayout(spacing: 12))
    layout {
      Text(title).padding(.vertical, 12).accessibilityHidden(true)
      if !type.isAccessibilitySize { Spacer(minLength: 0) }
      Menu {
        Picker(title, selection: $picked) { choices }
      } label: {
        HStack(spacing: 6) {
          Text(value).multilineTextAlignment(.leading)
          Image(systemName: "chevron.up.chevron.down").font(.ui(.caption)).foregroundStyle(Theme.tertiary)
        }
        .foregroundStyle(Theme.secondary)
        .frame(minHeight: 44)
        .contentShape(.rect)
      }
      .accessibilityLabel(title)
      .accessibilityValue(value)
    }
    .padding(.horizontal, 16)
    .frame(maxWidth: .infinity, minHeight: 50, alignment: .leading)
    .contentShape(.rect)
  }
}

/// A page of groups under one title.
struct GroupPage<Content: View>: View {
  let title: String
  var mode = NavigationBarItem.TitleDisplayMode.inline
  @ViewBuilder let content: Content

  var body: some View {
    ScrollView {
      VStack(alignment: .leading, spacing: 28) { content }
        .padding(.horizontal, 20)
        .padding(.top, 8)
        .padding(.bottom, 32)
        .readableWidth()
    }
    .scrollDismissesKeyboard(.interactively)
    .font(.ui(.subheadline))
    .foregroundStyle(Theme.foreground)
    .background(Theme.background)
    .navigationTitle(title)
    .navigationBarTitleDisplayMode(mode)
  }
}

/// A box for several lines of text.
struct TextBox: View {
  let label: String
  let prompt: String
  @Binding var text: String
  var lines: ClosedRange<Int> = 5...14

  var body: some View {
    TextField(label, text: $text, prompt: Text(prompt).foregroundStyle(Theme.tertiary), axis: .vertical)
      .lineLimit(lines)
      .font(.ui(.body))
      .lineSpacing(4)
      .padding(16)
      .frame(maxWidth: .infinity, alignment: .topLeading)
      .card()
      .accessibilityLabel(label)
  }
}
