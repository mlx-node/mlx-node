using LegatoCore.Model;

namespace LegatoCore.Shared;

public static class ProblemWords
{
    public static string DisplayName(this Provider provider) => provider switch
    {
        Provider.Portato => "Portato",
        Provider.Claude => "Claude",
        Provider.OpenAI => "OpenAI",
        Provider.Gemini => "Gemini",
        _ => provider.ToString()
    };

    /// <summary>Who gets the text.</summary>
    public static string Company(this Provider provider) => provider switch
    {
        Provider.Portato => "your own computer",
        Provider.Claude => "Anthropic",
        Provider.OpenAI => "OpenAI",
        Provider.Gemini => "Google",
        _ => provider.ToString()
    };

    public static string DisplayName(this CheckLevel level) =>
        level == CheckLevel.Standard ? "Standard" : "Thorough";

    public static string DisplayName(this EnglishVariant variant) => variant switch
    {
        EnglishVariant.Any => "As I write",
        EnglishVariant.American => "American",
        EnglishVariant.British => "British",
        EnglishVariant.Canadian => "Canadian",
        EnglishVariant.Australian => "Australian",
        EnglishVariant.Indian => "Indian",
        _ => "As I write"
    };

    public static string Title(this WritingProblem problem)
    {
        if (problem.IsPortatoClosed) return "Portato is not open";
        if (problem.Kind == WritingProblemKind.NoModel && problem.IsOnThisDevice) return "This PC has no model";

        return problem.Kind switch
        {
            WritingProblemKind.NotSetUp => "Pick a model first",
            WritingProblemKind.NeedsConsent => $"Allow {problem.Provider?.Company() ?? "the provider"} to get your text",
            WritingProblemKind.Offline => "No internet connection",
            WritingProblemKind.Timeout => "The model took too long",
            WritingProblemKind.WrongKey => $"{problem.Provider?.DisplayName() ?? "The provider"} refused the key",
            WritingProblemKind.NoCredit => $"No credit left at {problem.Provider?.DisplayName() ?? "the provider"}",
            WritingProblemKind.RateLimited => $"{problem.Provider?.DisplayName() ?? "The provider"} asks for a pause",
            WritingProblemKind.Overloaded => $"{problem.Provider?.DisplayName() ?? "The provider"} is busy",
            WritingProblemKind.ModelNotFound => $"{problem.Model} is not available",
            WritingProblemKind.RegionNotSupported => $"{problem.Provider?.DisplayName() ?? "The provider"} does not work in your region",
            WritingProblemKind.TextTooLong => "The text is too long",
            WritingProblemKind.Declined => "The model did not want to do this",
            WritingProblemKind.BadAnswer => "The answer was no use",
            WritingProblemKind.HostAway => $"{problem.HostName} does not answer",
            WritingProblemKind.EngineOff => $"The engine on {problem.HostName} is off",
            WritingProblemKind.EngineStarting => $"The engine on {problem.HostName} is starting",
            WritingProblemKind.NoModel => $"{problem.HostName} has no model",
            WritingProblemKind.NotPaired => $"{problem.HostName} does not know this device",
            WritingProblemKind.SharingOff => $"Sharing is off on {problem.HostName}",
            _ => "That did not work"
        };
    }

    public static string Advice(this WritingProblem problem)
    {
        return problem.Kind switch
        {
            WritingProblemKind.NotSetUp => "Connect Portato or add an API key in Settings.",
            WritingProblemKind.NeedsConsent => "Allow it in Settings.",
            WritingProblemKind.Offline => "Check the connection, then try again.",
            WritingProblemKind.Timeout or WritingProblemKind.Overloaded => "Try again in a moment.",
            WritingProblemKind.WrongKey => "Enter the key again in Settings.",
            WritingProblemKind.NoCredit => $"Add credit to your {problem.Provider?.Company() ?? "provider"} account, or pick another model.",
            WritingProblemKind.RateLimited => "You sent many requests. Wait a minute, then try again.",
            WritingProblemKind.ModelNotFound or WritingProblemKind.RegionNotSupported => "Pick another model in Settings.",
            WritingProblemKind.TextTooLong => "Select a part of the text.",
            WritingProblemKind.Declined => "Try other words, or another action.",
            WritingProblemKind.BadAnswer => "Try again. When it happens often, pick a larger model.",
            WritingProblemKind.HostAway when problem.IsPortatoClosed => "Open it, and try again.",
            WritingProblemKind.HostAway => "Check that the computer is on and that Portato runs there.",
            WritingProblemKind.EngineOff when problem.IsOnThisDevice => "Start the engine in Portato.",
            WritingProblemKind.EngineOff => "Start the engine in Portato on that computer.",
            WritingProblemKind.EngineStarting => "This can take a minute.",
            WritingProblemKind.NoModel when problem.IsOnThisDevice => "Download a model in Portato.",
            WritingProblemKind.NoModel => "Download a model in Portato on that computer.",
            WritingProblemKind.NotPaired => "Pair the computer again in Settings.",
            WritingProblemKind.SharingOff => "In Portato on that computer, open Settings › Remote and turn on sharing.",
            WritingProblemKind.Other => problem.Message ?? "Try again.",
            _ => "Try again."
        };
    }

    /// <summary>The app has the page that fixes it.</summary>
    public static bool IsFixedInApp(this WritingProblem problem) => problem.Kind is
        WritingProblemKind.NotSetUp or
        WritingProblemKind.NeedsConsent or
        WritingProblemKind.WrongKey or
        WritingProblemKind.NoCredit or
        WritingProblemKind.ModelNotFound or
        WritingProblemKind.RegionNotSupported or
        WritingProblemKind.NotPaired;
}
