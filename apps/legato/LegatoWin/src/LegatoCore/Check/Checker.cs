using System.Runtime.CompilerServices;
using System.Text;
using System.Threading.Channels;
using LegatoCore.Model;
using LegatoCore.Prompts;
using LegatoCore.Providers;
using LegatoCore.Text;

namespace LegatoCore.Check;

/// <summary>
/// Checks a text sentence by sentence and remembers each one. The memory lives as long as this object,
/// and nothing of it goes to a file.
/// </summary>
public sealed class Checker
{
    private readonly record struct CacheKey(string Sentence, CheckRules Rules, string Model);

    private sealed record Verdict(string? Corrected, CorrectionKind Kind, string Reason, int Age);

    private sealed record Local(string Text, string Prepared, string Spelled);

    private readonly record struct SpelledKey(string Sentence, string Language, EnglishVariant English);

    private const int MaxVerdicts = 2000;

    private readonly ISpellChecker _spelling;
    private readonly object _lock = new();
    private readonly Dictionary<SpelledKey, IReadOnlyList<WordFix>> _spelled = [];
    private readonly Dictionary<string, string?> _languages = [];
    private readonly Dictionary<CacheKey, Verdict> _verdicts = [];
    private readonly HashSet<string> _dismissed = new(StringComparer.Ordinal);
    private int _age;

    public Checker(ISpellChecker? spelling = null)
    {
        _spelling = spelling ?? NoSpellChecker.Instance;
    }

    public void Dismiss(Correction correction)
    {
        lock (_lock) _dismissed.Add(correction.BaseId);
    }

    /// <summary><paramref name="model"/> null: only the device looks, and <paramref name="problem"/> says why.</summary>
    public async IAsyncEnumerable<CheckResult> CheckAsync(
        string text,
        CheckRules rules,
        WordList words,
        ITextModel? model,
        WritingProblem? problem,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        var sentences = Sentence.Split(text);
        var whole = Languages.Detect(text);
        var locals = new List<Local>(sentences.Count);
        foreach (var sentence in sentences)
        {
            locals.Add(CheckLocal(sentence, rules, words, whole));
            await Task.Yield();
            cancellationToken.ThrowIfCancellationRequested();
        }

        var modelName = model?.NameFor(PromptTask.Check) ?? "";
        var keys = locals.Select(l => new CacheKey(l.Prepared, rules, modelName)).ToList();

        List<int> missing;
        lock (_lock)
        {
            missing = [];
            for (var i = 0; i < sentences.Count; i++)
            {
                if (!_verdicts.ContainsKey(keys[i]) && HasWords(sentences[i].Text))
                    missing.Add(i);
            }
        }

        if (missing.Count == 0)
        {
            yield return new CheckResult(text, BuildCorrections(sentences, locals, keys), IsComplete: true);
            yield break;
        }

        yield return new CheckResult(text, BuildCorrections(sentences, locals, keys), IsComplete: false);

        if (model is null)
            throw (problem ?? WritingProblem.NotSetUp()).ToException();

        // The same sentence twice in a text is one question.
        var seen = new HashSet<CacheKey>();
        var asked = missing.Where(i => seen.Add(keys[i])).ToList();
        var windows = CheckWindow.Windows(asked, sentences.Select(s => s.Text.Length).ToList());

        var channel = Channel.CreateUnbounded<CheckResult>(new UnboundedChannelOptions { SingleReader = true });
        var windowQueue = new Queue<CheckWindow>(windows);
        var queueLock = new object();

        var workerCount = Math.Min(Math.Max(1, model.Width), windows.Count);
        var workerTask = Task.Run(async () =>
        {
            try
            {
                var workers = new Task[workerCount];
                for (var w = 0; w < workerCount; w++)
                {
                    workers[w] = Task.Run(async () =>
                    {
                        while (true)
                        {
                            CheckWindow? next;
                            lock (queueLock)
                                next = windowQueue.Count > 0 ? windowQueue.Dequeue() : null;
                            if (next is null) break;
                            await AskWindowAsync(next, text, sentences, locals, keys, rules, model, channel.Writer, cancellationToken);
                        }
                    }, cancellationToken);
                }
                await Task.WhenAll(workers);
                cancellationToken.ThrowIfCancellationRequested();
                channel.Writer.TryWrite(new CheckResult(text, BuildCorrections(sentences, locals, keys), IsComplete: true));
                channel.Writer.TryComplete();
            }
            catch (Exception ex)
            {
                channel.Writer.TryComplete(ex);
            }
        }, cancellationToken);

        await foreach (var item in channel.Reader.ReadAllAsync(cancellationToken))
            yield return item;

        await workerTask;
    }

    private async Task AskWindowAsync(
        CheckWindow window,
        string fullText,
        List<Sentence> sentences,
        List<Local> locals,
        List<CacheKey> keys,
        CheckRules rules,
        ITextModel model,
        ChannelWriter<CheckResult> writer,
        CancellationToken cancellationToken)
    {
        var texts = window.Places.Select(p => sentences[p].Mark + locals[p].Prepared).ToList();
        var hasEnglish = window.Asked.Any(num =>
        {
            var prep = locals[window.Places[num - 1]].Prepared;
            return Languages.IsSame(DetectCached(prep) ?? "en", "en");
        });

        var askedSet = new HashSet<int>(window.Asked);
        var utf8Total = texts.Sum(t => Encoding.UTF8.GetByteCount(t));
        var prompt = new PromptSpec(
            Task: PromptTask.Check,
            System: CheckPrompt.System(rules, model.Format),
            User: CheckPrompt.User(texts, window.Asked, rules.Keep, hasEnglish ? rules.English : EnglishVariant.Any),
            Schema: model.Format == AnswerFormat.Schema ? CheckPrompt.AnswerSchema(rules.Level) : null,
            OutputTokens: Math.Min(8192, 512 + utf8Total),
            Temperature: 0);

        var guards = new Guards(rules.Keep, !string.IsNullOrEmpty(rules.Rules));

        void Take(IEnumerable<CheckEntry> entries)
        {
            foreach (var entry in entries)
            {
                if (!askedSet.Contains(entry.Number)) continue;
                var place = window.Places[entry.Number - 1];
                var sentence = sentences[place] with { Text = locals[place].Prepared };
                var kind = rules.Level == CheckLevel.Thorough ? entry.Kind : CorrectionKind.Mistake;
                var corrected = guards.Corrected(sentence, entry.Corrected, kind);
                if (corrected is null) continue;
                KeepVerdict(new Verdict(corrected, kind, entry.Reason, 0), keys[place]);
                writer.TryWrite(new CheckResult(fullText, BuildCorrections(sentences, locals, keys), IsComplete: false));
            }
        }

        async Task<CheckAnswerReader> ReadAsync(PromptSpec p)
        {
            var reader = new CheckAnswerReader(model.Format, texts);
            await foreach (var piece in model.AnswerAsync(p, cancellationToken))
                Take(reader.Add(piece));
            cancellationToken.ThrowIfCancellationRequested();
            return reader;
        }

        var reader = await ReadAsync(prompt);
        if (reader.IsEmpty)
        {
            prompt = prompt with { Temperature = 0.3 };
            reader = await ReadAsync(prompt);
        }
        Take(reader.End());

        lock (_lock)
        {
            foreach (var number in window.Asked)
            {
                var key = keys[window.Places[number - 1]];
                if (!_verdicts.ContainsKey(key))
                    KeepVerdictLocked(new Verdict(null, CorrectionKind.Mistake, "", 0), key);
            }
        }
    }

    private void KeepVerdict(Verdict verdict, CacheKey key)
    {
        lock (_lock) KeepVerdictLocked(verdict, key);
    }

    private void KeepVerdictLocked(Verdict verdict, CacheKey key)
    {
        _age++;
        _verdicts[key] = verdict with { Age = _age };
        if (_verdicts.Count > MaxVerdicts)
        {
            var oldest = _age - MaxVerdicts / 2;
            var toRemove = _verdicts.Where(kv => kv.Value.Age <= oldest).Select(kv => kv.Key).ToList();
            foreach (var k in toRemove) _verdicts.Remove(k);
        }
    }

    private static bool HasWords(string sentence)
    {
        var rest = sentence;
        foreach (var link in Fixed.Parts(sentence))
            rest = rest.Replace(link, " ", StringComparison.Ordinal);

        var letters = 0;
        foreach (var rune in rest.EnumerateRunes())
        {
            if (Rune.IsLetter(rune))
                letters += Script.IsEastAsian(rune) ? 2 : 1;
        }
        return letters >= 3;
    }

    private string? DetectCached(string sentence)
    {
        lock (_lock)
        {
            if (_languages.TryGetValue(sentence, out var known)) return known;
            if (_languages.Count >= MaxVerdicts) _languages.Clear();
        }
        var found = Languages.Detect(sentence);
        lock (_lock) _languages[sentence] = found;
        return found;
    }

    private Local CheckLocal(Sentence sentence, CheckRules rules, WordList words, string? wholeLanguage)
    {
        var prepared = Spelling.Applied(words.OwnFixes(sentence.Text), sentence.Text);
        var text = sentence.Text;
        var preparedSentence = sentence with { Text = prepared };
        var own = prepared.Length >= 24 ? DetectCached(prepared) ?? wholeLanguage : wholeLanguage;
        if (own is null) return new Local(text, prepared, prepared);

        var key = new SpelledKey(prepared, own, rules.English);
        IReadOnlyList<WordFix> rawFixes;
        lock (_lock)
        {
            if (!_spelled.TryGetValue(key, out rawFixes!))
            {
                if (_spelled.Count >= MaxVerdicts) _spelled.Clear();
                rawFixes = Spelling.Fixes(prepared, own, rules.English, _spelling);
                _spelled[key] = rawFixes;
            }
        }
        var fixes = Spelling.Filtered(rawFixes, preparedSentence, rules.Keep);
        return new Local(text, prepared, Spelling.Applied(fixes, prepared));
    }

    private List<Correction> BuildCorrections(
        List<Sentence> sentences,
        List<Local> locals,
        List<CacheKey> keys)
    {
        var seen = new Dictionary<string, int>(StringComparer.Ordinal);
        var result = new List<Correction>();
        lock (_lock)
        {
            for (var index = 0; index < sentences.Count; index++)
            {
                var local = locals[index];
                string corrected;
                CorrectionKind kind;
                var reason = "";
                if (_verdicts.TryGetValue(keys[index], out var verdict))
                {
                    corrected = verdict.Corrected ?? local.Prepared;
                    kind = verdict.Corrected is null ? CorrectionKind.OwnWord : verdict.Kind;
                    reason = verdict.Reason;
                }
                else
                {
                    corrected = local.Spelled;
                    kind = local.Spelled == local.Prepared ? CorrectionKind.OwnWord : CorrectionKind.Spelling;
                }

                if (corrected == local.Text) continue;
                var correction = Correction.FromSentence(sentences[index], corrected, kind, reason);
                if (_dismissed.Contains(correction.Id)) continue;

                var count = seen.GetValueOrDefault(correction.Id) + 1;
                seen[correction.Id] = count;
                if (count > 1) correction = correction with { Id = $"{correction.Id}#{count}" };
                result.Add(correction);
            }
        }
        return result;
    }
}
