import PortatoKit
import SwiftUI

/// The small editor: the title, the days and the time of a reminder or a plan. Everything else is changed in words.
struct PlanEditor: View {
  enum Subject {
    case job(PersonalJob)
    /// A new reminder: with the words of the person from the message of `at`, or an empty one.
    case reminder(String, at: Date?)

    fileprivate var key: String {
      switch self {
      case .job(let job): job.id
      case .reminder(_, let at): "new:\(at?.timeIntervalSince1970 ?? 0)"
      }
    }
    /// Another one is another plan, and what was typed for the last one does not fit it.
    fileprivate var version: Date? { if case .job(let job) = self { job.updatedAt } else { nil } }
  }

  let session: HostSession
  let subject: Subject
  let saved: () -> Void
  @Environment(\.dismiss) private var dismiss
  @State private var edit: PlanEdit
  /// Before the person changed anything.
  @State private var first: PlanEdit
  @State private var problem: String?
  @State private var isSaving = false
  @State private var failures = 0
  @FocusState private var isTitleFocused: Bool
  @Environment(\.dynamicTypeSize) private var type

  init(session: HostSession, subject: Subject, saved: @escaping () -> Void) {
    self.session = session
    self.subject = subject
    self.saved = saved
    let first =
      switch subject {
      case .job(let job): PlanEdit(job.input)
      case .reminder(let words, _):
        PlanEdit(reminder: words.split(whereSeparator: \.isWhitespace).joined(separator: " "))
      }
    _first = State(initialValue: first)
    _edit = State(initialValue: session.personal.keptEdit(of: subject.key, version: subject.version) ?? first)
  }

  private var store: PersonalStore { session.personal }
  private var job: PersonalJob? { if case .job(let job) = subject { job } else { nil } }
  private var kind: JobKind { job?.kind ?? .reminder }

  private var input: JobInput {
    guard let job else { return JobInput(reminder: edit.cleanTitle, plan: edit.plan) }
    var input = job.input
    (input.title, input.plan) = (edit.cleanTitle, edit.plan)
    return input
  }

  /// Why Save is off. An empty form says nothing before the person wrote in it.
  private var gap: String? {
    if session.tellsLinkIsDown { return "\(session.host.name) is not connected." }
    return edit == first ? nil : edit.gap
  }

  var body: some View {
    NavigationStack {
      ScrollView {
        VStack(alignment: .leading, spacing: 24) {
          VStack(alignment: .leading, spacing: 8) {
            GroupLabel(title: kind == .reminder ? "Remind me of" : "Title")
            TextField("", text: $edit.title, prompt: Text("What is it?").foregroundStyle(Theme.tertiary), axis: .vertical)
              .lineLimit(1...4)
              .focused($isTitleFocused)
              .settingsRow()
              .card(radius: Theme.panelRadius)
              .accessibilityLabel("Title")
          }
          VStack(alignment: .leading, spacing: 0) {
            VStack(alignment: .leading, spacing: 8) {
              GroupLabel(title: "When")
              VStack(alignment: .leading, spacing: 0) {
                if edit.choices.count > 1 {
                  choice("Repeat", $edit.repeats, edit.choices, Self.name)
                  Divider().overlay(Theme.border)
                }
                plan
              }
              .card(radius: Theme.panelRadius)
              if edit.repeats != .never, edit.repeats != .minutes {
                Text("The time is that of \(session.host.name).").font(.ui(.footnote)).foregroundStyle(Theme.secondary)
              }
            }
            if edit.gap == nil {
              NextTimes(input: input, job: job?.id, store: store, isOnline: session.link.isOnline, gap: 24)
            }
          }
          if let job, job.state == .ended {
            Text(job.wasNeverOn ? "A new time turns it on." : "It ended. A new time turns it on again.").font(.ui(.footnote)).foregroundStyle(Theme.secondary)
          }
          if kind == .reminder {
            Text("It comes while Portato runs on \(session.host.name).").font(.ui(.footnote)).foregroundStyle(Theme.secondary)
            SilentLine(session: session)
          }
          if let line = problem ?? gap { ProblemLine(text: line, tone: problem == nil ? .warning : .danger) }
        }
        .padding(20)
        .readableWidth()
      }
      .scrollDismissesKeyboard(.interactively)
      .background(Theme.surface)
      .motion(Motion.smooth, value: edit.repeats)
      .motion(Motion.smooth, value: edit.isAtOnce)
      .navigationTitle(title)
      .navigationBarTitleDisplayMode(.inline)
      .toolbar {
        ToolbarItem(placement: .topBarLeading) { Button("Cancel", action: close) }
        ToolbarItem(placement: .topBarTrailing) {
          Button("Save", action: save).disabled(isSaving || edit.gap != nil || !session.link.isOnline)
        }
      }
    }
    .foregroundStyle(Theme.foreground)
    .tint(Theme.foreground)
    .presentationDetents([.medium, .large])
    // A pull does not lose what the person typed. Cancel does.
    .interactiveDismissDisabled(isSaving || edit != first)
    .sensoryFeedback(.error, trigger: failures)
    .onAppear { if case .reminder = subject, edit.title.isEmpty { isTitleFocused = true } }
    .onChange(of: edit) {
      problem = nil
      // A notification that the person opens closes this sheet.
      keep(edit == first ? nil : edit)
    }
  }

  private func keep(_ edit: PlanEdit?) { store.keep(edit, of: subject.key, version: subject.version) }

  private func close() {
    keep(nil)
    dismiss()
  }

  private var title: String {
    job.map { "Change \(PersonalWords.name($0.kind).lowercased())" } ?? "New reminder"
  }

  private func save() {
    isSaving = true
    Task {
      do throws(RemoteError) {
        switch subject {
        case .job(let job): try await store.change(job, title: edit.cleanTitle, plan: edit.plan)
        case .reminder: try await store.add(input)
        }
        saved()
        close()
      } catch {
        problem = error.message
        failures += 1
      }
      isSaving = false
    }
  }

  // MARK: Plan

  @ViewBuilder private var plan: some View {
    switch edit.repeats {
    case .never:
      if edit.canStartAtOnce { Toggle("Start at once", isOn: $edit.isAtOnce).tint(Theme.success).settingsRow() }
      if !edit.isAtOnce {
        if edit.canStartAtOnce { Divider().overlay(Theme.border) }
        DatePicker("Time", selection: $edit.at, in: Date.now..., displayedComponents: [.date, .hourAndMinute])
          .settingsRow()
      }
    case .week:
      days
      Divider().overlay(Theme.border)
      ClockPicker(title: "Time", minutes: $edit.clock)
      Divider().overlay(Theme.border)
      Toggle("Every second week", isOn: $edit.isEverySecondWeek).tint(Theme.success).settingsRow()
    case .month:
      choice("Day", $edit.day, Array(1...31)) { $0 == 31 ? "31, or the last day" : "\($0)" }
      Divider().overlay(Theme.border)
      ClockPicker(title: "Time", minutes: $edit.clock)
    case .year:
      choice("Month", $edit.month, Array(1...12)) { Calendar.current.gregorian.standaloneMonthSymbols[$0 - 1] }
      Divider().overlay(Theme.border)
      choice("Day", $edit.day, Array(1...31)) { "\($0)" }
      Divider().overlay(Theme.border)
      ClockPicker(title: "Time", minutes: $edit.clock)
    case .minutes: choice("Every", $edit.interval, edit.intervals, Self.interval)
    }
  }

  private func choice<Value: Hashable>(
    _ title: String, _ value: Binding<Value>, _ all: [Value], _ name: @escaping (Value) -> String
  ) -> some View {
    MenuRow(title: title, value: name(value.wrappedValue)) {
      Picker(title, selection: value) { ForEach(all, id: \.self) { Text(name($0)).tag($0) } }
    }
  }

  private var days: some View {
    // The week starts as on this phone.
    let first = Calendar.current.firstWeekday
    let week = (0..<7).map { Weekday(calendarNumber: (first - 1 + $0) % 7 + 1) }
    let isLarge = type.isAccessibilitySize
    // One row on every phone, and as many as it takes for a large type.
    let layout = isLarge ? AnyLayout(FlowLayout(spacing: 6)) : AnyLayout(HStackLayout(spacing: 4))
    return layout {
      ForEach(week, id: \.self) { day in
        let isOn = edit.days.contains(day)
        Button {
          if isOn { edit.days.remove(day) } else { edit.days.insert(day) }
        } label: {
          Text(day.short).font(.ui(.footnote, .medium)).lineLimit(1).minimumScaleFactor(0.8)
            .foregroundStyle(isOn ? Theme.background : Theme.foreground)
            .padding(.horizontal, isLarge ? 10 : 0)
            .frame(minWidth: isLarge ? 44 : 0, maxWidth: isLarge ? nil : .infinity, minHeight: 44)
            .background(isOn ? Theme.foreground : Theme.muted, in: .capsule)
            .contentShape(.capsule)
        }
        .buttonStyle(.plain)
        .accessibilityLabel(day.long)
        .accessibilityAddTraits(isOn ? .isSelected : [])
      }
    }
    .padding(12)
    .frame(maxWidth: .infinity, alignment: .leading)
    .motion(Motion.snappy, value: edit.days)
    .sensoryFeedback(.selection, trigger: edit.days)
  }

  private static func name(_ repeats: PlanEdit.Repeats) -> String {
    switch repeats {
    case .never: "Never"
    case .week: "On days of the week"
    case .month: "Every month"
    case .year: "Every year"
    case .minutes: "Every few minutes or hours"
    }
  }

  private static func interval(_ minutes: Int) -> String {
    if minutes % 1440 == 0 { return Formats.counted(minutes / 1440, "day", "days") }
    if minutes % 60 == 0 { return Formats.counted(minutes / 60, "hour", "hours") }
    return Formats.counted(minutes, "minute", "minutes")
  }
}
