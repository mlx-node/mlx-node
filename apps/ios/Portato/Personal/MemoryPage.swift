import PortatoKit
import SwiftUI

/// The notes that Personal keeps, by kind, with search. Each one can be changed, or deleted with Undo.
struct MemoryPage: View {
  let actions: PersonalActions
  @State private var query = ""
  @State private var kind: NoteKind?
  @State private var editing: Editing?

  private enum Editing: Identifiable {
    case new, note(PersonalNote)
    var id: String { if case .note(let note) = self { note.id } else { "" } }
  }

  private var store: PersonalStore { actions.store }
  private var isOnline: Bool { actions.session.link.isOnline }
  private var filter: PersonalStore.NoteFilter { PersonalStore.NoteFilter(query: query, kind: kind) }

  var body: some View {
    ScrollView {
      LazyVStack(alignment: .leading, spacing: 24) {
        if let notes = store.notes {
          ForEach(NoteKind.allCases, id: \.self) { kind in
            let some = notes.filter { $0.kind == kind }
            if !some.isEmpty { group(kind, some) }
          }
          if notes.isEmpty { empty }
          if store.hasMoreNotes { more }
          if store.noteCount > 0 {
            Text(Formats.counted(store.noteCount, "note", "notes")).font(.ui(.footnote))
              .foregroundStyle(Theme.tertiary).frame(maxWidth: .infinity)
          }
        } else if store.failures[.notes] == nil, isOnline {
          ProgressView().frame(maxWidth: .infinity).padding(40).accessibilityLabel("Loading the notes")
        }
        if let failure = store.failures[.notes] {
          LoadProblem(title: "The notes did not load", text: failure) { store.reload(.notes) }
        }
      }
      .padding(20)
      .readableWidth()
    }
    .scrollDismissesKeyboard(.interactively)
    .motion(Motion.smooth, value: store.notes)
    .navigationTitle("Memory")
    .navigationBarTitleDisplayMode(.inline)
    .searchable(text: $query, prompt: "Search notes")
    // Beside the search, so that the title and Close stand as on the other pages of the sheet.
    .toolbar {
      ToolbarItem(placement: .bottomBar) {
        Menu("Show", systemImage: "line.3.horizontal.decrease\(kind == nil ? "" : ".circle.fill")") {
          Picker("Show", selection: $kind) {
            Text("All notes").tag(NoteKind?.none)
            ForEach(NoteKind.allCases, id: \.self) { Text(PersonalWords.title($0)).tag(Optional($0)) }
          }
        }
        .accessibilityValue(kind.map(PersonalWords.title) ?? "All notes")
      }
      ToolbarSpacer(.fixed, placement: .bottomBar)
      DefaultToolbarItem(kind: .search, placement: .bottomBar)
      ToolbarSpacer(.fixed, placement: .bottomBar)
      ToolbarItem(placement: .bottomBar) {
        Button("New note", systemImage: "plus") { editing = .new }.disabled(!isOnline)
      }
    }
    .sheet(item: $editing) { editing in
      if case .note(let note) = editing { NoteEditor(store: store, note: note) } else { NoteEditor(store: store, note: nil) }
    }
    .task { await store.use(.notes) }
    .task(id: filter) {
      // The first look asks for what the last one left behind. Later ones wait for a pause in the typing.
      if filter != store.filter { try? await Task.sleep(for: .milliseconds(300)) }
      if !Task.isCancelled { store.find(filter) }
    }
  }

  private var empty: some View {
    let text =
      filter == PersonalStore.NoteFilter()
      ? "No notes yet. Say “remember that …” in the message box." : "No note matches."
    return Text(text).font(.ui(.subheadline)).foregroundStyle(Theme.secondary).multilineTextAlignment(.center)
      .frame(maxWidth: .infinity).padding(.vertical, 40)
  }

  private var more: some View {
    AsyncButton {
      await actions.notice.run { [store] () throws(RemoteError) in try await store.loadMoreNotes() }
    } label: {
      Text("Show more").font(.ui(.footnote, .medium)).foregroundStyle(Theme.secondary)
        .frame(maxWidth: .infinity, minHeight: 44).contentShape(.rect)
    }
    .buttonStyle(.row)
    .disabled(!isOnline)
  }

  private func group(_ kind: NoteKind, _ notes: [PersonalNote]) -> some View {
    VStack(alignment: .leading, spacing: 8) {
      GroupLabel(title: PersonalWords.title(kind))
      VStack(spacing: 0) {
        ForEach(notes) { note in
          if note.id != notes.first?.id { Theme.borderSubtle.frame(height: 1).padding(.leading, 12) }
          row(note)
        }
      }
      .card(radius: Theme.panelRadius)
    }
  }

  private func row(_ note: PersonalNote) -> some View {
    HStack(alignment: .firstTextBaseline, spacing: 0) {
      VStack(alignment: .leading, spacing: 4) {
        Text(PlainText.words(note.text)).font(.ui(.subheadline))
        if let quote = note.quote, !quote.isEmpty, quote != note.text {
          Text("“\(PlainText.words(quote))”").font(.ui(.footnote)).foregroundStyle(Theme.secondary)
        }
        Text(origin(note)).font(.ui(.caption)).foregroundStyle(Theme.tertiary)
      }
      .fixedSize(horizontal: false, vertical: true)
      .frame(maxWidth: .infinity, alignment: .leading)
      .accessibilityElement(children: .combine)
      Menu {
        Button("Change", systemImage: "pencil") { editing = .note(note) }
        Button("Copy", systemImage: "square.on.square") { UIPasteboard.general.string = note.text }
        Button("Delete", systemImage: "trash", role: .destructive) { Task { await actions.delete(note) } }
      } label: {
        Image(systemName: "ellipsis").foregroundStyle(Theme.secondary).frame(width: 44, height: 44).contentShape(.rect)
      }
      // The touch area is taller than the line, and does not move the text down.
      .padding(.vertical, -12)
      .buttonStyle(.row)
      .disabled(!isOnline)
      .accessibilityLabel("Actions for this note")
    }
    .padding(.leading, 12)
    .padding(.vertical, 11)
  }

  private func origin(_ note: PersonalNote) -> String {
    let agent = PersonalWords.name(store.state)
    var parts = [PersonalWords.by(note), PersonalWords.line(PersonalWords.day(note.updatedAt))]
    // A rule has no pin: it is always in mind.
    if note.isPinned, note.kind != .rule {
      parts.append("Pinned: \(agent) always has this in mind")
    } else if note.inPrompt {
      parts.append("\(agent) has this in mind now")
    }
    if let end = note.expiresAt { parts.append("Until \(PersonalWords.day(end))") }
    return parts.joined(separator: " · ")
  }
}

/// A new note, or new words for one.
struct NoteEditor: View {
  let store: PersonalStore
  let note: PersonalNote?
  /// The message that the new note begins with.
  let notSet: PersonalState.NotSet?
  let saved: () -> Void
  @Environment(\.dismiss) private var dismiss
  @State private var text: String
  @State private var kind = NoteKind.fact
  @State private var problem: String?
  @State private var isSaving = false
  @FocusState private var isFocused: Bool

  init(
    store: PersonalStore, note: PersonalNote?, notSet: PersonalState.NotSet? = nil, saved: @escaping () -> Void = {}
  ) {
    self.store = store
    self.note = note
    self.notSet = notSet
    self.saved = saved
    _text = State(initialValue: note?.text ?? notSet?.text ?? "")
  }

  private var words: String { text.trimmingCharacters(in: .whitespacesAndNewlines) }
  private var gap: String? {
    let most = PersonalNote.maxText, count = words.utf16.count
    return count > most ? "A note can have \(most) characters. This one has \(count)." : nil
  }

  var body: some View {
    NavigationStack {
      VStack(alignment: .leading, spacing: 12) {
        TextEditor(text: $text)
          .font(.ui(.body))
          .scrollContentBackground(.hidden)
          .padding(8)
          .focused($isFocused)
          .well(radius: Theme.panelRadius)
          .accessibilityLabel("Note")
        if note == nil {
          Picker("Kind", selection: $kind) {
            ForEach(NoteKind.allCases, id: \.self) { Text(PersonalWords.one($0)).tag($0) }
          }
          .pickerStyle(.menu)
        }
        if let line = problem ?? gap { ProblemLine(text: line) }
      }
      .padding(20)
      .background(Theme.surface)
      .navigationTitle(note == nil ? "New note" : "Change note")
      .navigationBarTitleDisplayMode(.inline)
      .toolbar {
        ToolbarItem(placement: .topBarLeading) { Button("Cancel") { dismiss() } }
        ToolbarItem(placement: .topBarTrailing) {
          Button("Save", action: save).disabled(isSaving || words.isEmpty || words == note?.text || gap != nil)
        }
      }
    }
    .foregroundStyle(Theme.foreground)
    .tint(Theme.foreground)
    .presentationDetents([.medium, .large])
    .interactiveDismissDisabled(isSaving || words != (note?.text ?? ""))
    .onAppear { isFocused = true }
    .onChange(of: text) { problem = nil }
  }

  private func save() {
    isSaving = true
    Task {
      do throws(RemoteError) {
        if let note {
          try await store.change(note: note.id, text: words)
        } else if let notSet {
          try await store.saveNote(notSet, as: words, kind)
        } else {
          try await store.add(note: words, kind)
        }
        saved()
        dismiss()
      } catch {
        problem = error.message
      }
      isSaving = false
    }
  }
}
