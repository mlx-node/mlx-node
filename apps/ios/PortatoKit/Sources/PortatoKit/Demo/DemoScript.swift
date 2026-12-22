/// What the agent of the demo does with a message of the person. It does not pretend to understand the message.
enum DemoScript {
  static func steps(for thread: DemoThread, plan: Bool) -> [DemoStep] {
    thread.mode == .chat ? chat(thread) : work(thread, plan: plan)
  }

  private static func chat(_ thread: DemoThread) -> [DemoStep] {
    let text = thread.entries.last?.text.string ?? ""
    if text.contains("genui-broken") { return [.replay(.broken)] }
    if text.contains("genui") { return [.replay(.genui)] }
    let isFirst = thread.prompts.count % 2 == 1
    return [
      .think(
        """
        Many models think before they answer, and their thoughts are here. You can choose how long a model thinks, or \
        turn it off.

        This is the demo, so these thoughts were written in advance.
        """), .say(isFirst ? first : second),
    ]
  }

  private static let first = """
    This is the demo, so **no model read your message**. This answer was written in advance.

    With your own computer it works like this:

    1. You write a message here.
    2. It goes to your computer over an encrypted connection.
    3. A model on that computer writes the answer, word by word, as you see now.

    To start, leave the demo and pair this device with your computer.
    """

  private static let second = """
    This answer is from the demo too. With your own models you can, for example:

    - ask about a picture, a PDF or a text file
    - change the model, and how long it thinks
    - send the next message while an answer runs
    - go back to an earlier message

    | In the demo | With your computer |
    | --- | --- |
    | Answers written in advance | Answers from your own models |
    | Nothing is saved | Conversations stay on your computer |

    You can try all the controls here.
    """

  private static func work(_ thread: DemoThread, plan: Bool) -> [DemoStep] {
    let look =
      thread.folder.map { folder in
        DemoCall(
          name: "list_dir", input: ["target_directory": .string(folder + "/src")], output: "index.ts\nsettings.ts")
      }
    let command = thread.folder == nil ? "mkdir notes" : "yarn test"
    let run = DemoCall(
      name: "run_terminal_command", input: ["command": .string(command)],
      output: thread.folder == nil ? "" : " Tests  12 passed (12)", seconds: 1.8, card: DemoData.command(command),
      ifNot: [
        .say(
          """
          I did not run the command, and I read your note.

          *This is the demo, so the task ends here.*
          """)
      ])
    let mark: [DemoStep] = plan == thread.isPlanning ? [] : [.entry("plan-mode", ["mode": plan ? "plan" : "default"])]
    let start: [DemoStep] =
      mark + [.think("I look at the folder first. Then I know what the task needs.")] + (look.map { [.call($0)] } ?? [])
    let end: [DemoStep] = [
      .call(run),
      .say(
        """
        This is the demo, so **no model read your task**, and nothing changed on any computer.

        On your own computer the agent reads the files in the folder, changes them and runs commands. It asks you first, \
        as it did now. You decide how much it may do alone.
        """),
    ]
    guard plan else { return start + end }
    return start + [
      .ask(
        [
          "kind": "plan",
          "plan": .string(
            """
            ## Plan

            1. Read the files that the task names
            2. Make the smallest change that works
            3. Run `\(command)`

            *The demo shows this plan for every task.*
            """),
        ],
        ifNot: [.say("The plan stays a plan, and nothing runs.")]),
      .entry("plan-mode", ["mode": "default"]),
    ] + end
  }
}
