import PortatoKit
import SwiftUI

/// The first run: the same questions as on the computer, on one page, each with its default. It needs no model.
struct PersonalStartView: View {
  let session: HostSession
  @State private var answers = PersonalStart()
  @State private var problem: String?
  @State private var failures = 0

  /// `PERSONAL_LIMITS.name`
  private static let maxName = 40

  var body: some View {
    ScrollView {
      VStack(alignment: .leading, spacing: 24) {
        VStack(alignment: .leading, spacing: 8) {
          Text("Meet Personal").font(.display(.title2)).displayTracking(22).accessibilityAddTraits(.isHeader)
          Text("It remembers, reminds, watches and prepares. It works on \(session.host.name), also when this app is closed.")
            .foregroundStyle(Theme.secondary)
        }
        .fixedSize(horizontal: false, vertical: true)
        you
        style
        morning
        notes
      }
      .padding(20)
      .readableWidth()
    }
    .scrollDismissesKeyboard(.interactively)
    .safeAreaBar(edge: .bottom, spacing: 0) { bar }
    .sensoryFeedback(.error, trigger: failures)
  }

  private var bar: some View {
    VStack(spacing: 8) {
      if let problem { ProblemLine(text: problem) }
      AsyncButton("Start", action: start).buttonStyle(.portato()).disabled(!session.link.isOnline || gap != nil)
      if let line = !session.link.isOnline ? "\(session.host.name) is not connected." : gap {
        Text(line).font(.ui(.footnote)).foregroundStyle(Theme.secondary)
      }
    }
    .padding(.horizontal, 20)
    .padding(.vertical, 12)
    .readableWidth()
  }

  private var gap: String? {
    answers.userName.utf16.count > Self.maxName ? "The name can have \(Self.maxName) characters." : nil
  }

  private func start() async {
    problem = nil
    do throws(RemoteError) {
      try await session.personal.start(answers)
    } catch {
      problem = error.message
      failures += 1
    }
  }

  // MARK: Questions

  private var you: some View {
    section("What should it call you?") {
      TextField("", text: $answers.userName, prompt: Text("Your name").foregroundStyle(Theme.tertiary))
        .textContentType(.givenName)
        .submitLabel(.done)
        .settingsRow()
        .accessibilityLabel("Your name")
      Divider().overlay(Theme.border)
      HStack(spacing: 12) {
        Text("Language of its messages")
        Spacer(minLength: 0)
        Picker("Language of its messages", selection: $answers.language) {
          Text("As on the computer").tag(String?.none)
          ForEach(Self.languages, id: \.tag) { Text($0.name).tag(Optional($0.tag)) }
        }
        .pickerStyle(.menu)
        .labelsHidden()
        .padding(.vertical, -8)
        .padding(.trailing, -12)
      }
      .settingsRow()
    }
  }

  /// In their own words. The computer takes any tag.
  private static let languages: [(tag: String, name: String)] = [
    ("en", "English"), ("de", "Deutsch"), ("es", "Español"), ("fr", "Français"), ("it", "Italiano"),
    ("ja", "日本語"), ("ko", "한국어"), ("nl", "Nederlands"), ("pl", "Polski"), ("pt", "Português"),
    ("sl", "Slovenščina"), ("zh", "中文"),
  ]

  private var style: some View {
    section("How should it write?") {
      ForEach(WritingStyle.allCases, id: \.self) { style in
        ChoiceRow(title: Self.name(style), detail: Self.detail(style), isPicked: answers.style == style) {
          answers.style = style
        }
      }
    }
  }

  private static func name(_ style: WritingStyle) -> String {
    switch style {
    case .short: "Short"
    case .warm: "Warm"
    case .thorough: "Thorough"
    }
  }

  private static func detail(_ style: WritingStyle) -> String {
    switch style {
    case .short: "The answer first, in few words"
    case .warm: "Friendly, like a colleague you like"
    case .thorough: "With the reasons and the details"
    }
  }

  private var morning: some View {
    section("A brief in the morning?") {
      Toggle(isOn: $answers.hasBrief) { title("Brief", "At most three points: what matters today") }
        .tint(Theme.success).settingsRow()
      if answers.hasBrief {
        Divider().overlay(Theme.border)
        ClockRow(title: "Time", time: $answers.briefTime)
        Divider().overlay(Theme.border)
        HStack(spacing: 12) {
          Text("Days")
          Spacer(minLength: 0)
          Picker("Days", selection: $answers.briefDays) {
            Text("Every day").tag(PersonalStart.Days.daily)
            Text("Monday to Friday").tag(PersonalStart.Days.weekdays)
          }
          .pickerStyle(.menu)
          .labelsHidden()
          .padding(.vertical, -8)
          .padding(.trailing, -12)
        }
        .settingsRow()
      }
      Divider().overlay(Theme.border)
      Toggle(isOn: $answers.isQuietAtNight) { title("Quiet hours", "Only reminders and tasks notify you then") }
        .tint(Theme.success).settingsRow()
      if answers.isQuietAtNight {
        Divider().overlay(Theme.border)
        ClockRow(title: "From", time: $answers.quietFrom)
        Divider().overlay(Theme.border)
        ClockRow(title: "To", time: $answers.quietTo)
      }
    } note: {
      Text("Times are those of \(session.host.name).")
    }
    .motion(Motion.smooth, value: answers.hasBrief)
    .motion(Motion.smooth, value: answers.isQuietAtNight)
  }

  private var notes: some View {
    section("May it keep notes from what you type?") {
      Toggle(isOn: $answers.learns) { title("Learn from what I type", "Each note shows your own words, with Undo") }
        .tint(Theme.success).settingsRow()
    } note: {
      Text("They stay on \(session.host.name). A web search sends its words to your search provider.")
    }
  }

  private func title(_ title: String, _ detail: String) -> some View {
    VStack(alignment: .leading, spacing: 2) {
      Text(title)
      Text(detail).font(.ui(.footnote)).foregroundStyle(Theme.secondary)
    }
  }

  private func section(
    _ title: String, @ViewBuilder rows: () -> some View, @ViewBuilder note: () -> some View = { EmptyView() }
  ) -> some View {
    VStack(alignment: .leading, spacing: 8) {
      GroupLabel(title: title)
      VStack(alignment: .leading, spacing: 0, content: rows).card()
      note().font(.ui(.footnote)).foregroundStyle(Theme.secondary)
    }
  }
}

/// A clock time `HH:MM` of the computer. The wheel has no zone, so this phone's zone and its summer time do not count.
struct ClockRow: View {
  let title: String
  @Binding var time: String

  var body: some View {
    ClockPicker(
      title: title,
      minutes: Binding(get: { PlanEdit.minutes(time) ?? 0 }, set: { time = PlanEdit.time($0) }))
  }
}

struct ClockPicker: View {
  let title: String
  /// Since 00:00.
  @Binding var minutes: Int

  private static let zone = TimeZone(secondsFromGMT: 0) ?? .current

  var body: some View {
    DatePicker(title, selection: date, displayedComponents: .hourAndMinute)
      .environment(\.timeZone, Self.zone)
      .padding(.vertical, -4)
      .settingsRow()
  }

  private var date: Binding<Date> {
    Binding(
      get: { Date(timeIntervalSince1970: Double(minutes) * 60) },
      set: { minutes = ((Int($0.timeIntervalSince1970) / 60) % 1440 + 1440) % 1440 })
  }
}
