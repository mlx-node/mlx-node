using LegatoCore.Model;

namespace LegatoCore.Engine;

/// <summary>Checks and rewrites texts with the model that the person picked.</summary>
public interface IWritingEngine
{
    /// <summary>What keeps the engine from its work now, without asking the network. Null: ready.</summary>
    WritingProblem? Problem { get; }

    /// <summary>Problem for one model. Null is the model picked in settings.</summary>
    WritingProblem? ProblemOf(EnginePick? pick);

    /// <summary>
    /// The corrections of <paramref name="text"/>. Each yielded value is the whole list so far, first what the device
    /// finds locally. Ends with <c>IsComplete = true</c>, or throws <see cref="WritingProblemException"/>.
    /// </summary>
    IAsyncEnumerable<CheckResult> CheckAsync(string text, CancellationToken cancellationToken = default);

    /// <summary>Never offers this correction again until the sentence changes.</summary>
    void Dismiss(Correction correction);

    /// <summary>
    /// The answer of <paramref name="action"/> for <paramref name="text"/>. Each yielded value is the whole answer so far,
    /// clean. <paramref name="earlier"/> has the earlier answers the person did not take.
    /// </summary>
    IAsyncEnumerable<string> RunAsync(
        WritingAction action,
        string text,
        IReadOnlyList<string>? earlier = null,
        RunOptions? options = null,
        CancellationToken cancellationToken = default);

    /// <summary>Where the text of a run goes, for the line under its answer. Null: nothing is set up.</summary>
    AnswerSource? SourceOf(EnginePick? pick = null, bool isCheck = false);

    /// <summary>Opens the connection before the first request.</summary>
    void WarmUp();

    /// <summary>The models that <paramref name="provider"/> offers to this person, best for writing first.</summary>
    Task<IReadOnlyList<ModelInfo>> ModelsOfAsync(Provider provider, CancellationToken cancellationToken = default);

    /// <summary>Verifies an API key before storing it. Returns when the key works.</summary>
    Task TestKeyAsync(string key, Provider provider, CancellationToken cancellationToken = default);
}
