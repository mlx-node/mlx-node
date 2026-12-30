using System.Runtime.CompilerServices;
using LegatoCore.Model;

namespace LegatoCore.Engine;

public enum ShowExample
{
    Translate,
    Explain,
    Improve
}

/// <summary>First-run interactive onboarding examples.</summary>
public static class ShowExamples
{
    private const string German = "Nimm einen warmen Mantel mit, auf dem Oberdeck weht ein starker Wind.";
    private const string English = "Take a warm coat with you. There is a strong wind on the upper deck.";

    public static IReadOnlyList<ShowExample> All { get; } =
        [ShowExample.Translate, ShowExample.Explain, ShowExample.Improve];

    public static ActionBuiltin Action(this ShowExample example) => example switch
    {
        ShowExample.Translate => ActionBuiltin.Translate,
        ShowExample.Explain => ActionBuiltin.Explain,
        ShowExample.Improve => ActionBuiltin.Improve,
        _ => ActionBuiltin.Improve
    };

    public static string Name(this ShowExample example) =>
        WritingAction.Standard(example.Action()).ShownName;

    public static string Text(this ShowExample example, bool isGerman) => example switch
    {
        ShowExample.Translate => isGerman ? English : German,
        ShowExample.Explain => "We will cross that bridge when we come to it.",
        ShowExample.Improve => "Sorry for late answer, I have seen your mail only this morning.",
        _ => ""
    };

    public static string Answer(this ShowExample example, bool isGerman) => example switch
    {
        ShowExample.Translate => isGerman ? German : English,
        ShowExample.Explain =>
            "An idiom. The writer does not want to think about a problem before it is really there. It sounds relaxed, and " +
            "it ends the topic for now.",
        ShowExample.Improve => "Sorry for the late answer. I only saw your email this morning.",
        _ => ""
    };
}

/// <summary>Has the canned answers of <see cref="ShowExamples"/> for onboarding and asks no network.</summary>
public sealed class ShowEngine : IWritingEngine
{
    private readonly bool _isGerman;
    private readonly TimeSpan _pace;

    public ShowEngine(bool isGerman, TimeSpan pace)
    {
        _isGerman = isGerman;
        _pace = pace;
    }

    public WritingProblem? Problem => null;
    public WritingProblem? ProblemOf(EnginePick? pick) => null;
    public AnswerSource? SourceOf(EnginePick? pick = null, bool isCheck = false) => new(Provider.Portato);
    public Task<IReadOnlyList<ModelInfo>> ModelsOfAsync(Provider provider, CancellationToken cancellationToken = default) =>
        Task.FromResult<IReadOnlyList<ModelInfo>>([]);
    public Task TestKeyAsync(string key, Provider provider, CancellationToken cancellationToken = default) =>
        Task.CompletedTask;
    public void WarmUp() { }
    public void Dismiss(Correction correction) { }

    public async IAsyncEnumerable<CheckResult> CheckAsync(
        string text,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        await Task.CompletedTask;
        yield break;
    }

    public async IAsyncEnumerable<string> RunAsync(
        WritingAction action,
        string text,
        IReadOnlyList<string>? earlier = null,
        RunOptions? options = null,
        [EnumeratorCancellation] CancellationToken cancellationToken = default)
    {
        var show = ShowExamples.All.FirstOrDefault(s => s.Action() == action.Builtin);
        if (action.Builtin is not (ActionBuiltin.Translate or ActionBuiltin.Explain or ActionBuiltin.Improve))
            show = ShowExample.Improve;

        var words = show.Answer(_isGerman).Split(' ');
        if (_pace > TimeSpan.Zero)
            await Task.Delay(_pace * 12, cancellationToken);

        for (var i = 0; i < words.Length; i++)
        {
            yield return string.Join(' ', words.Take(i + 1));
            if (_pace > TimeSpan.Zero)
                await Task.Delay(_pace, cancellationToken);
        }
    }
}
