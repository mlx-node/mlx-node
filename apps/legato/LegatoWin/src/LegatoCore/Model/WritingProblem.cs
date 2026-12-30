using LegatoCore.Providers;

namespace LegatoCore.Model;

public enum WritingProblemKind
{
    NotSetUp,
    NeedsConsent,
    Offline,
    Timeout,
    WrongKey,
    NoCredit,
    RateLimited,
    Overloaded,
    ModelNotFound,
    RegionNotSupported,
    TextTooLong,
    Declined,
    BadAnswer,
    HostAway,
    EngineOff,
    EngineStarting,
    NoModel,
    NotPaired,
    SharingOff,
    Other
}

/// <summary>Why the model gave no answer. The views have the words for each one.</summary>
public sealed record WritingProblem(
    WritingProblemKind Kind,
    Provider? Provider = null,
    string? Model = null,
    string? HostName = null,
    TimeSpan? RetryAfter = null,
    string? Message = null)
{
    public static WritingProblem NotSetUp() => new(WritingProblemKind.NotSetUp);
    public static WritingProblem NeedsConsent(Provider provider) => new(WritingProblemKind.NeedsConsent, Provider: provider);
    public static WritingProblem Offline() => new(WritingProblemKind.Offline);
    public static WritingProblem Timeout() => new(WritingProblemKind.Timeout);
    public static WritingProblem WrongKey(Provider provider) => new(WritingProblemKind.WrongKey, Provider: provider);
    public static WritingProblem NoCredit(Provider provider) => new(WritingProblemKind.NoCredit, Provider: provider);
    public static WritingProblem RateLimited(Provider provider, TimeSpan? retryAfter = null) =>
        new(WritingProblemKind.RateLimited, Provider: provider, RetryAfter: retryAfter);
    public static WritingProblem Overloaded(Provider provider) => new(WritingProblemKind.Overloaded, Provider: provider);
    public static WritingProblem ModelNotFound(Provider provider, string model) =>
        new(WritingProblemKind.ModelNotFound, Provider: provider, Model: model);
    public static WritingProblem RegionNotSupported(Provider provider) =>
        new(WritingProblemKind.RegionNotSupported, Provider: provider);
    public static WritingProblem TextTooLong() => new(WritingProblemKind.TextTooLong);
    public static WritingProblem Declined() => new(WritingProblemKind.Declined);
    public static WritingProblem BadAnswer() => new(WritingProblemKind.BadAnswer);
    public static WritingProblem HostAway(string name) => new(WritingProblemKind.HostAway, HostName: name);
    public static WritingProblem EngineOff(string name) => new(WritingProblemKind.EngineOff, HostName: name);
    public static WritingProblem EngineStarting(string name) => new(WritingProblemKind.EngineStarting, HostName: name);
    public static WritingProblem NoModel(string name) => new(WritingProblemKind.NoModel, HostName: name);
    public static WritingProblem NotPaired(string name) => new(WritingProblemKind.NotPaired, HostName: name);
    public static WritingProblem SharingOff(string name) => new(WritingProblemKind.SharingOff, HostName: name);
    public static WritingProblem Other(string message) => new(WritingProblemKind.Other, Message: message);

    /// <summary>Portato on this computer is not open, so "Open Portato" helps.</summary>
    public bool IsPortatoClosed =>
        Kind == WritingProblemKind.HostAway && HostName == LocalPortato.AppName;

    /// <summary>The problem is on this computer, and not on "that computer".</summary>
    public bool IsOnThisDevice => Kind switch
    {
        WritingProblemKind.HostAway or WritingProblemKind.EngineOff or WritingProblemKind.EngineStarting or WritingProblemKind.NoModel =>
            HostName == LocalPortato.AppName || HostName == LocalPortato.PlaceName,
        _ => false
    };

    /// <summary>Nobody got the text.</summary>
    public bool IsBeforeSending => Kind is
        WritingProblemKind.NotSetUp or
        WritingProblemKind.NeedsConsent or
        WritingProblemKind.Offline or
        WritingProblemKind.HostAway or
        WritingProblemKind.EngineOff or
        WritingProblemKind.NoModel or
        WritingProblemKind.NotPaired or
        WritingProblemKind.SharingOff or
        WritingProblemKind.TextTooLong;

    public WritingProblemException ToException() => new(this);

    public static WritingProblem FromException(Exception error) =>
        error is WritingProblemException wpe
            ? wpe.Problem
            : Other("The model gave no answer. Try again.");
}

public sealed class WritingProblemException : Exception
{
    public WritingProblem Problem { get; }

    public WritingProblemException(WritingProblem problem)
        : base(problem.Message ?? problem.Kind.ToString())
    {
        Problem = problem;
    }

    public WritingProblemException(WritingProblem problem, Exception innerException)
        : base(problem.Message ?? problem.Kind.ToString(), innerException)
    {
        Problem = problem;
    }
}
