using System.Runtime.CompilerServices;
using System.Text;
using LegatoCore.Model;
using LegatoCore.Prompts;
using LegatoCore.Providers;

namespace LegatoCore.Rewrite;

/// <summary>Runs one action on one text.</summary>
public static class Rewriter
{
    public static async IAsyncEnumerable<string> RunAsync(
        WritingAction action,
        string text,
        IReadOnlyList<string> earlier,
        WritingSettings settings,
        ITextModel model,
        RunOptions? options = null,
        IReadOnlyList<string>? device = null,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        options ??= new RunOptions();
        var prompt = new PromptSpec(
            Task: PromptTask.Rewrite,
            System: RewritePrompt.System(action, settings, device),
            User: RewritePrompt.User(action, text, earlier, settings, options, device),
            Schema: null,
            OutputTokens: Math.Min(16_000, 1024 + Encoding.UTF8.GetByteCount(text)),
            Temperature: earlier.Count == 0 ? (action.IsForReading ? 0.0 : 0.3) : null);

        var cleaner = new AnswerCleaner(text, keepsQuotes: action.Builtin is null);
        var asked = RewritePrompt.TaskInUser(prompt.User);
        bool IsQuestion(string answer) =>
            answer.Contains(asked, StringComparison.Ordinal) && !text.Contains(asked, StringComparison.Ordinal);

        var clean = "";
        for (var attempt = 1; attempt <= 2 && string.IsNullOrEmpty(clean); attempt++)
        {
            var raw = new StringBuilder();
            await foreach (var piece in model.AnswerAsync(prompt, cancellationToken))
            {
                raw.Append(piece);
                var next = cleaner.Clean(raw.ToString(), isOver: false);
                if (IsQuestion(next)) break;
                if (next != clean)
                {
                    clean = next;
                    yield return clean;
                }
            }

            cancellationToken.ThrowIfCancellationRequested();
            var last = cleaner.Clean(raw.ToString(), isOver: true);
            if (IsQuestion(last))
            {
                clean = "";
                yield return "";
            }
            else
            {
                if (last != clean && !string.IsNullOrEmpty(last))
                    yield return last;
                clean = last;
            }

            if (prompt.Temperature == 0.0)
                prompt = prompt with { Temperature = 0.3 };
        }

        if (string.IsNullOrEmpty(clean))
            throw WritingProblem.BadAnswer().ToException();
    }
}
